"""Recompute the article tables, figures and run-level metrics from per-image counts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scale_report import NAMES

MODES = ("source", "coral", "entropy", "consistency", "mix_source", "classmix")
LABELS = (
    "Только GTA5",
    "Согласование ковариаций",
    "Энтропия",
    "Псевдометки без смешивания",
    "Смешивание, только вставка",
    "Смешивание с псевдометками",
)
SEEDS = {"r34": (17, 29, 43), "r50": (17, 29, 43, 61, 83)}


def ious(cm):
    diag = np.diagonal(cm, axis1=-2, axis2=-1)
    union = cm.sum(-1) + cm.sum(-2) - diag
    return np.divide(
        100 * diag, union, out=np.full(diag.shape, np.nan), where=union > 0
    )


def m(cm):
    return float(np.nanmean(ious(cm)))


def ru(x):
    return f"{x:.2f}".replace(".", ",")


def signed(x):
    return ("+" if x >= 0 else "$-$") + ru(abs(x))


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def quota_report(folder, root):
    rows = []
    cost = json.loads((folder / "quota-cost.json").read_text())
    with np.load(folder / "gta-crop-counts.npz") as source:
        rare = np.argsort(source["native"].sum(0))[:5]
    print("Five source-rare classes", [list(NAMES)[k] for k in rare])
    with np.load(folder / "quota-counts.npz") as archive:
        for seed in SEEDS["r50"]:
            for mode in ("mix_half_global", "mix_half_class"):
                key = f"r50_{seed}_{mode}_"
                cm = archive[key + "target-val"].sum(0, dtype=np.int64)
                gta = archive[key + "source-val"].sum((0, 1), dtype=np.int64)
                assert cm.sum() == 57410976
                per_class = ious(cm.sum(0))
                row = dict(
                    seed=seed,
                    mode=mode,
                    city=m(cm.sum(0)),
                    edge=m(cm[1]),
                    interior=m(cm[0]),
                    gta=m(gta),
                )
                meta = next(r for r in cost if (r["mode"], r["seed"]) == (mode, seed))
                selected = np.array(meta["selected_by_prediction"])
                exposed = np.array(meta["exposed_by_prediction"])
                assert (selected <= exposed).all() and np.all(selected >= 0)
                row.update(
                    rare_iou=per_class[rare].mean(),
                    selected=int(selected.sum()),
                    exposed=int(exposed.sum()),
                    rare_share=100 * selected[rare].sum() / selected.sum(),
                )
                row.update(dict(zip(NAMES, per_class)))
                rows.append(row)
    save_csv(folder / "quota-runs.csv", list(rows[0]), rows)

    def vector(mode, key):
        return np.array([r[key] for r in rows if r["mode"] == mode])

    a, b = "mix_half_global", "mix_half_class"
    for field in ("exposed", "selected"):
        assert np.array_equal(vector(a, field), vector(b, field))
    lines = [
        r"\begin{table}[!ht]",
        r"\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Два правила отбора половины доступного фона. Среднее перекрытие масок по всем классам ($Q$) и по пяти редким классам в процентах. Последний столбец показывает число редких псевдометок на миллион принятых.}",
        r"\label{tab:quota}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Отбор & $Q$ & По редким & Редких на 1 млн\\",
        r"\midrule",
    ]
    for mode, label in ((a, "Общий"), (b, "Поклассовый")):
        lines.append(
            " & ".join(
                [
                    label,
                    ru(vector(mode, "city").mean()),
                    ru(vector(mode, "rare_iou").mean()),
                    str(round(10000 * vector(mode, "rare_share").mean())),
                ]
            )
            + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (root / "sections/quota-table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    diff = vector(b, "city") - vector(a, "city")
    print(
        "class quotas minus global half", diff.round(3), diff.mean(), diff.std(ddof=1)
    )
    print(
        "Contributions to the overall mIoU change (pp): rare classes, sidewalk",
        (vector(b, "rare_iou") - vector(a, "rare_iou")).mean() * len(rare) / len(NAMES),
        (vector(b, "sidewalk") - vector(a, "sidewalk")).mean() / len(NAMES),
    )
    print(
        "quota groups",
        [
            (
                mode,
                {
                    k: round(vector(mode, k).mean(), 2)
                    for k in ("city", "gta", "edge", "interior")
                },
            )
            for mode in (a, b)
        ],
    )
    print(
        "quota class differences",
        [(k, round((vector(b, k) - vector(a, k)).mean(), 2)) for k in NAMES],
    )


def run(folder, root):
    cities = np.array(
        [
            s.split("_")[0]
            for s in (folder / "city-val-order.txt").read_text().splitlines()
        ]
    )
    timing = json.loads((folder / "adaptation-cost.json").read_text())
    rows, classes, geo, pseudo, changes = [], [], [], [], []
    truth_ref = {}
    with np.load(folder / "adaptation-counts.npz") as archive:
        for encoder, seeds in SEEDS.items():
            for seed in seeds:
                for mode in MODES:
                    prefix = f"{encoder}_{seed}_{mode}_"
                    city = archive[prefix + "target-val"].astype(np.int64)
                    gta = archive[prefix + "source-val"].sum((0, 1), dtype=np.int64)
                    totals = city.sum((0, 1))
                    # GT counts must agree per scene and region in every run.
                    for name, counts in (("city", city.sum(-1)), ("gta", gta.sum(-1))):
                        if name not in truth_ref:
                            truth_ref[name] = counts
                        assert np.array_equal(truth_ref[name], counts)
                    assert totals.sum() == 57410976
                    metrics = dict(
                        gta=m(gta),
                        city=m(totals),
                        edge=m(city[:, 1].sum(0)),
                        interior=m(city[:, 0].sum(0)),
                    )
                    meta = next(
                        r
                        for r in timing
                        if (r["encoder"], r["seed"], r["mode"]) == (encoder, seed, mode)
                    )
                    rows.append(
                        dict(
                            encoder=encoder,
                            seed=seed,
                            mode=mode,
                            **metrics,
                            seconds=meta["seconds"],
                        )
                    )
                    for c, val in zip(NAMES, ious(totals)):
                        classes.append(
                            dict(
                                encoder=encoder,
                                seed=seed,
                                mode=mode,
                                category=c,
                                iou=val,
                            )
                        )
                    for cityname in sorted(set(cities)):
                        cm = city[cities == cityname].sum((0, 1))
                        keep = cm.sum(1) > 0
                        geo.append(
                            dict(
                                encoder=encoder,
                                seed=seed,
                                mode=mode,
                                city=cityname,
                                n=int((cities == cityname).sum()),
                                classes=int(keep.sum()),
                                miou=ious(cm)[keep].mean(),
                            )
                        )
            if encoder == "r50":
                for seed in seeds:
                    prefix = f"r50_{seed}_"
                    changes_by_frame = archive[
                        prefix + "classmix_target-val_transitions"
                    ]
                    totals = changes_by_frame.sum((0, 2), dtype=np.int64)
                    for mode, same_as_truth in (
                        ("source", (0, 2)),
                        ("classmix", (0, 1)),
                    ):
                        matrix = archive[prefix + mode + "_target-val"]
                        correct = np.diagonal(matrix, axis1=-2, axis2=-1).sum((0, 2))
                        assert np.array_equal(totals[:, same_as_truth].sum(1), correct)
                    for region, states in (
                        ("all", totals.sum(0)),
                        ("interior", totals[0]),
                        ("boundary", totals[1]),
                    ):
                        changes.append(
                            dict(
                                seed=seed,
                                region=region,
                                valid=int(states.sum()),
                                corrected=int(states[1]),
                                newly_wrong=int(states[2]),
                                corrected_pct=100 * states[1] / states.sum(),
                                newly_wrong_pct=100 * states[2] / states.sum(),
                            )
                        )
                    pre = f"r50_{seed}_warm_target-val"
                    cm = archive[pre].sum(0, dtype=np.int64)
                    ac = archive[pre + "_accepted"]
                    for region, allpix, sel in (
                        ("all", cm.sum(0), ac.sum(0)),
                        ("interior", cm[0], ac[0]),
                        ("boundary", cm[1], ac[1]),
                    ):
                        pseudo.append(
                            dict(
                                seed=seed,
                                region=region,
                                coverage=100 * sel.sum() / allpix.sum(),
                                precision=100 * np.trace(sel) / sel.sum(),
                            )
                        )
    for name, collection in (
        ("adaptation-runs", rows),
        ("adaptation-classes", classes),
        ("adaptation-cities", geo),
        ("adaptation-confidence", pseudo),
        ("adaptation-transitions", changes),
    ):
        save_csv(folder / (name + ".csv"), list(collection[0]), collection)

    def vals(data, enc, mode, col, **filters):
        sel = [
            r
            for r in data
            if r["encoder"] == enc
            and r["mode"] == mode
            and all(r[k] == v for k, v in filters.items())
        ]
        assert [r["seed"] for r in sel] == list(SEEDS[enc])
        return np.array([r[col] for r in sel])

    zones = [
        r"\begin{table}[!ht]",
        r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{Оценка на 500 фотографиях Cityscapes, \%. Первые две строки характеризуют начального учителя при пороге 0,90. Далее приведены показатель $Q$ после обучения и доли изменений при смешивании относительно базы. Результаты усреднены по пяти запускам основной сети.}",
        r"\label{tab:zones}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        r"Показатель & Граница & Внутри\\",
        r"\midrule",
    ]
    for label, records, metric, mode in [
        ("Доля принятых пикселей", pseudo, "coverage", None),
        ("Верных среди принятых", pseudo, "precision", None),
        ("Только GTA5", rows, None, "source"),
        ("Согласование ковариаций", rows, None, "coral"),
        ("Смешивание с метками", rows, None, "classmix"),
        ("Исправлено пикселей", changes, "corrected_pct", None),
        ("Новых ошибок", changes, "newly_wrong_pct", None),
    ]:
        if label in ("Только GTA5", "Исправлено пикселей"):
            zones.append(r"\midrule")
        values = []
        for region in ("boundary", "interior"):
            if mode is None:
                mean = np.mean([r[metric] for r in records if r["region"] == region])
            else:
                field = "edge" if region == "boundary" else region
                mean = vals(rows, "r50", mode, field).mean()
            values.append(ru(mean))
        zones.append(" & ".join([label, *values]) + r"\\")
    zones.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (root / "sections/zone-table.tex").write_text(
        "\n".join(zones) + "\n", encoding="utf-8"
    )

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small\setlength{\tabcolsep}{4.7pt}",
        r"\caption{Средний коэффициент перекрытия по классам (\%) на проверочных кадрах GTA5 и Cityscapes. В столбцах $\Delta$ указана средняя парная разность с обучением только на GTA5 для той же сети (п.~п.). Для основной сети отдельно приведены стандартное отклонение разностей ($s_\Delta$, п.~п.) и число пар с улучшением. Время второго этапа указано в секундах. Разности рассчитаны до округления.}",
        r"\label{tab:adaptmain}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{6}{c}{Основная сеть, пять запусков} & \multicolumn{2}{c}{Компактная, три}\\",
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-9}",
        r"Обучение & GTA5 & Cityscapes & $\Delta$ & $s_\Delta$ & Улучшений & Время & Cityscapes & $\Delta$\\",
        r"\midrule",
    ]
    for mode, label in zip(MODES, LABELS):
        columns = [label]
        for enc in ("r50", "r34"):
            q = vals(rows, enc, mode, "city")
            delta = q - vals(rows, enc, "source", "city")
            if enc == "r50":
                columns.append(ru(vals(rows, enc, mode, "gta").mean()))
            columns.extend(
                [ru(q.mean()), "---" if mode == "source" else signed(delta.mean())]
            )
            if enc == "r50":
                columns.extend(
                    [
                        "---" if mode == "source" else ru(delta.std(ddof=1)),
                        "---" if mode == "source" else f"{(delta > 0).sum()} из 5",
                        ru(vals(rows, enc, mode, "seconds").mean()),
                    ]
                )
        lines.append(" & ".join(columns) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (root / "sections/adaptation-table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # Keep one class order and one horizontal scale in both panels.
    def class_delta(mode, category):
        return vals(classes, "r50", mode, "iou", category=category) - vals(
            classes, "r50", "source", "iou", category=category
        )

    categories = sorted(NAMES, key=lambda c: class_delta("classmix", c).mean())
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 5.45), sharex=True, sharey=True)
    offsets = np.linspace(-0.15, 0.15, len(SEEDS["r50"]))
    for ax, (mode, title, color) in zip(
        axes,
        (
            ("coral", "Согласование ковариаций", "#385877"),
            ("classmix", "Смешивание с псевдометками", "#12645f"),
        ),
    ):
        for k, category in enumerate(categories):
            ds = class_delta(mode, category)
            ax.plot([ds.min(), ds.max()], [k, k], color="#acb6bd", lw=1, zorder=1)
            ax.scatter(ds, k + offsets, s=12, color="#77818a", zorder=2)
            ax.scatter(ds.mean(), k, marker="D", s=28, color=color, zorder=3)
        ax.axvline(0, color="#37434a", linewidth=1)
        ax.set_title(title, fontsize=11, color=color, weight="bold", pad=10)
        ax.set_yticks(
            range(len(categories)), [NAMES[c] for c in categories], fontsize=9
        )
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(axis="both", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [
        Line2D([], [], marker=m, linestyle="", color=c, label=t)
        for m, c, t in (
            ("o", "#77818a", "Одна инициализация"),
            ("D", "#39434c", "Среднее пяти"),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.supxlabel("Изменение перекрытия масок, п. п.", fontsize=10)
    fig.tight_layout(rect=(0, 0.025, 1, 0.94))
    fig.savefig(root / "figures/adaptation-classes.png", dpi=250, bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(
            root / "figures/adaptation-classes.pdf",
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None},
        )
    plt.close(fig)
    for enc in SEEDS:
        for mode, base in [(mode, "source") for mode in MODES] + [
            ("classmix", "mix_source"),
            ("classmix", "consistency"),
            ("coral", "classmix"),
        ]:
            delta = vals(rows, enc, mode, "city") - vals(rows, enc, base, "city")
            print(enc, mode, base, np.round(delta, 3), delta.mean(), delta.std(ddof=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("article", type=Path)
    a = p.parse_args()
    run(a.data, a.article)
    if (a.data / "quota-counts.npz").exists():
        quota_report(a.data, a.article)

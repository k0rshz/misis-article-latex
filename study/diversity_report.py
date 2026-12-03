"""Audit class coverage, compare paired models, and recreate the sample-size table."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scale_report import NAMES

SEEDS = (17, 29, 43, 61, 83)
METHODS = ("source", "coral", "mix_half_global", "mix_half_class")
PROTOCOLS = ("original", "independent", "expanded", "geography")


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage(data):
    base = np.loadtxt(data / "gta1792.txt", dtype=int)
    extra = np.array(
        [
            i
            for part in json.loads((data / "gta-extension.json").read_text()).values()
            for i in part
        ]
    )
    held = np.loadtxt(data / "gta-val256.txt", dtype=int)
    assert (
        len(set(np.r_[base, extra, held])) == 3840
        and len(base) == len(extra) == 1792
        and len(held) == 256
    )
    rows = []
    with np.load(data / "gta-crop-counts.npz") as stats:
        ids = stats["ids"]
        counts = stats["native"].astype(np.int64)
        total_share = counts.sum(0) / counts.sum()
        pool = np.flatnonzero(~np.isin(ids, held))
        rng = np.random.default_rng(20261206)
        resamples = []
        for n in (1792, 3584):
            distances = []
            for _ in range(1000):
                ix = rng.choice(pool, n, replace=False)
                pixels = counts[ix].sum(0)
                distances.append(50 * np.abs(pixels / pixels.sum() - total_share).sum())
            p05, median, p95 = np.quantile(distances, [0.05, 0.50, 0.95])
            resamples.append(
                dict(frames=n, draws=len(distances), p05=p05, median=median, p95=p95)
            )
        write(data / "source-random-reference.csv", resamples)
        for group, members in (
            ("all", ids),
            ("original", base),
            ("independent", extra),
            ("expanded", np.r_[base, extra]),
            ("gta_val", held),
        ):
            ix = np.isin(ids, members)
            assert ix.sum() == len(members)
            hist = counts[ix]
            props = 100 * hist.sum(0) / hist.sum()
            prevalence = 100 * (hist > 0).mean(0)
            for name, pixel, frame, n in zip(
                NAMES, props, prevalence, (hist > 0).sum(0)
            ):
                rows.append(
                    dict(
                        group=group,
                        frames=len(hist),
                        category=name,
                        pixel_pct=pixel,
                        frames_with_class=n,
                        frame_pct=frame,
                    )
                )
    with np.load(data / "grid-source-counts.npz") as grid:
        ids = grid["ids"]
        counts = grid["counts"]
        assert (
            len(ids) == len(np.unique(ids)) == 3584
            and np.isin(ids, np.r_[base, extra]).all()
        )
        for group, members in (
            ("original_512", base),
            ("independent_512", extra),
            ("expanded_512", ids),
        ):
            hist = counts[np.isin(ids, members)]
            for k, name in enumerate(NAMES):
                n = int((hist[:, k] > 0).sum())
                rows.append(
                    dict(
                        group=group,
                        frames=len(hist),
                        category=name,
                        pixel_pct=100 * hist[:, k].sum() / hist.sum(),
                        frames_with_class=n,
                        frame_pct=100 * n / len(hist),
                    )
                )
    write(data / "source-coverage.csv", rows)
    return rows


def score(cm, keep):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    assert (union[keep] > 0).all()
    return float((100 * tp[keep] / union[keep]).mean())


def previous(data):
    results = {}
    for archive, methods in (("adaptation", METHODS[:2]), ("quota", METHODS[2:])):
        with np.load(data / (archive + "-counts.npz")) as stored:
            for name in methods:
                for seed in SEEDS:
                    for part, out in (("target-val", "city"), ("source-val", "gta")):
                        results[f"{out}_{seed}_{name}"] = stored[
                            f"r50_{seed}_{name}_{part}"
                        ].sum(1, dtype=np.int32)
    return results


def regions(cities):
    yield "all", np.ones(len(cities), dtype=bool)
    for name in sorted(set(cities)):
        yield name, cities == name
        yield "without_" + name, cities != name


def measure(data):
    city_ids = (data / "city-val-order.txt").read_text().splitlines()
    held_ids = (data / "city-held.txt").read_text().splitlines()
    train_ids = set((data / "city-train-order.txt").read_text().splitlines())
    assert len(set(held_ids)) == 437 and set(held_ids).issubset(train_ids)
    assert not train_ids.intersection(city_ids)
    assert not {x.split("_")[0] for x in held_ids}.intersection(
        x.split("_")[0] for x in train_ids - set(held_ids)
    )
    truth = {}
    rows = []
    for protocol in PROTOCOLS:
        if protocol == "original":
            stored = previous(data)
        else:
            with np.load(data / (protocol + "-counts.npz")) as z:
                stored = {k: z[k] for k in z.files}
        splits = ("held",) if protocol == "geography" else ("city", "gta")
        methods = (
            METHODS
            if protocol in ("original", "expanded")
            else ("source", "mix_half_global", "mix_half_class")
        )
        assert set(stored) == {
            f"{part}_{seed}_{method}"
            for part in splits
            for seed in SEEDS
            for method in methods
        }
        for key, frames in stored.items():
            split, seed, method = key.split("_", 2)
            names = held_ids if split == "held" else city_ids
            actual = frames.sum(-1, dtype=np.int64)
            if split not in truth:
                truth[split] = actual
            assert np.array_equal(truth[split], actual)
            subsets = (
                regions(np.array([s.split("_")[0] for s in names]))
                if split != "gta"
                else [("all", np.ones(len(frames), dtype=bool))]
            )
            for region, mask in subsets:
                matrix = frames[mask].sum(0, dtype=np.int64)
                supported = matrix.sum(1) > 0
                rows.append(
                    dict(
                        protocol=protocol,
                        split=split,
                        region=region,
                        scenes=int(mask.sum()),
                        classes=int(supported.sum()),
                        seed=int(seed),
                        method=method,
                        miou=score(matrix, supported),
                    )
                )
    coverage_rows = []
    for split, names in (("city", city_ids), ("held", held_ids)):
        counts = truth[split]
        cities = np.array([s.split("_")[0] for s in names])
        for city in ("all", *sorted(set(cities))):
            mask = np.ones(len(cities), dtype=bool) if city == "all" else cities == city
            group = counts[mask]
            for k, category in enumerate(NAMES):
                coverage_rows.append(
                    dict(
                        split=split,
                        region=city,
                        frames=int(mask.sum()),
                        category=category,
                        frames_with_class=int((group[:, k] > 0).sum()),
                        pixel_pct=100 * group[:, k].sum() / group.sum(),
                    )
                )
    write(data / "city-coverage.csv", coverage_rows)
    write(data / "diversity-runs.csv", rows)
    return rows


def summary(rows):
    groups = sorted({(r["protocol"], r["split"], r["region"]) for r in rows})
    result = []
    for protocol, split, region in groups:
        subset = [
            r
            for r in rows
            if (r["protocol"], r["split"], r["region"]) == (protocol, split, region)
        ]
        values = {}
        for method in dict.fromkeys(r["method"] for r in subset):
            paired = sorted(
                (r["seed"], r["miou"]) for r in subset if r["method"] == method
            )
            assert [s for s, _ in paired] == list(SEEDS)
            values[method] = np.array([v for _, v in paired])
        for method, v in values.items():
            base = v - values["source"]
            relative = v - values["mix_half_global"]
            result.append(
                dict(
                    protocol=protocol,
                    split=split,
                    region=region,
                    scenes=subset[0]["scenes"],
                    classes=subset[0]["classes"],
                    method=method,
                    mean=v.mean(),
                    delta_source=base.mean(),
                    sd_vs_source=base.std(ddof=1),
                    wins_vs_source=int((base > 0).sum()),
                    delta_global=relative.mean(),
                    sd_vs_global=relative.std(ddof=1),
                    wins_vs_global=int((relative > 0).sum()),
                )
            )
    return result


def plot_cities(runs, path):
    groups = (
        (
            "original",
            (("frankfurt", "Франкфурт"), ("lindau", "Линдау"), ("munster", "Мюнстер")),
        ),
        (
            "geography",
            (("krefeld", "Крефельд"), ("weimar", "Веймар"), ("stuttgart", "Штутгарт")),
        ),
    )
    fig, ax = plt.subplots(figsize=(4.50, 3.12))
    ticks, labels = [], []
    for block, (protocol, cities) in enumerate(groups):
        heading = "Стандартная валидация" if block == 0 else "Города вне адаптации"
        top = 7 - 4.2 * block
        ax.text(
            0,
            top + 0.62,
            heading,
            transform=ax.get_yaxis_transform(),
            fontsize=8.5,
            fontweight="bold",
            color="#354048",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
        for j, (city, russian) in enumerate(cities):
            rows = [
                r for r in runs if r["protocol"] == protocol and r["region"] == city
            ]
            lookup = {(r["method"], r["seed"]): r["miou"] for r in rows}
            effects = np.array(
                [
                    lookup["mix_half_class", s] - lookup["mix_half_global", s]
                    for s in SEEDS
                ]
            )
            pos = top - j
            ticks.append(pos)
            labels.append(f"{russian} ({rows[0]['scenes']})")
            ax.plot(
                [min(effects), max(effects)],
                [pos, pos],
                color="#9daab1",
                linewidth=1,
                zorder=1,
            )
            ax.scatter(
                effects,
                pos + np.linspace(-0.11, 0.11, len(SEEDS)),
                s=15,
                color="#707d84",
                zorder=2,
            )
            ax.scatter(effects.mean(), pos, marker="D", s=27, color="#12645f", zorder=3)
            mean_label = f"{effects.mean():+.2f}".replace(".", ",").replace("-", "−")
            ax.text(
                1.02,
                pos,
                mean_label,
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8.5,
                color="#175a57",
            )
    ax.text(1.02, 7.62, "Среднее", transform=ax.get_yaxis_transform(), fontsize=8)
    ax.set_ylim(0.15, 8.15)
    ax.axvline(0, color="#354048", lw=0.95)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xticks([-2.5, 0, 2.5, 5, 7.5], ["−2,5", "0", "2,5", "5", "7,5"])
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.set_xlabel("Поклассовый отбор минус общий, п. п. mIoU", fontsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=240, bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(
            path.with_suffix(".pdf"),
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None},
        )
    plt.close(fig)


def make_table(data, sections):
    runs = measure(data)
    plot_cities(runs, sections.parent / "figures" / "diversity-cities.png")
    rows = summary(runs)
    write(data / "diversity-summary.csv", rows)

    def fmt(number):
        return f"{number:.2f}".replace(".", ",")

    table = [
        r"\begin{table*}[t]",
        r"\centering\small\setlength{\tabcolsep}{4pt}",
        r"\caption{Проверка состава и размера выборки. Средний mIoU по пяти запускам ResNet-50, \%. Последние два столбца показывают, сколько п.~п. даёт поклассовый отбор относительно указанной базы. Прочерк означает, что вариант не запускался.}",
        r"\label{tab:sample}",
        r"\begin{tabularx}{\textwidth}{@{}Xrrrrrr@{}}",
        r"\toprule",
        r"Источник и проверка & Только GTA5 & CORAL & Общий & Поклассовый & К GTA5 & К общему\\",
        r"\midrule",
    ]
    labels = {
        "original": r"A, 1\,792, Cityscapes val",
        "independent": r"B, 1\,792, Cityscapes val",
        "expanded": r"A+B, 3\,584, Cityscapes val",
        "geography": r"A, 1\,792, новые города ($n=437$)",
    }
    for protocol in PROTOCOLS:
        label = labels[protocol]
        subset = {
            r["method"]: r
            for r in rows
            if r["protocol"] == protocol
            and r["region"] == "all"
            and r["split"] in ("held", "city")
        }
        class_row = subset["mix_half_class"]
        values = [fmt(subset[m]["mean"]) if m in subset else "---" for m in METHODS]
        diffs = [
            ("+" if class_row[k] >= 0 else "$-$") + fmt(abs(class_row[k]))
            for k in ("delta_source", "delta_global")
        ]
        table.append(" & ".join([label, *values, *diffs]) + r"\\")
    table.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    (sections / "diversity-table.tex").write_text(
        "\n".join(table) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("sections", type=Path)
    args = p.parse_args()
    coverage(args.data)
    make_table(args.data, args.sections)

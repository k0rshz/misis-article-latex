"""Recreate the resolution table and per-class figure from the reported CSV files."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

SEEDS = (17, 29, 43)
NAMES = dict(
    zip(
        "road sidewalk building wall fence pole traffic_light traffic_sign vegetation terrain sky person rider car truck bus train motorcycle bicycle".split(),
        (
            "Дорога",
            "Тротуар",
            "Здание",
            "Стена",
            "Ограждение",
            "Столб",
            "Светофор",
            "Дорожный знак",
            "Растительность",
            "Грунт",
            "Небо",
            "Пешеход",
            "Водитель двухколёсного ТС",
            "Автомобиль",
            "Грузовик",
            "Автобус",
            "Поезд",
            "Мотоцикл",
            "Велосипед",
        ),
    )
)


def read(folder, name):
    with (folder / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def value(rows, width, mode, view, column):
    values = {
        int(r["seed"]): float(r[column])
        for r in rows
        if int(r["train_width"]) == width and r["mode"] == mode and r["view"] == view
    }
    return np.array([values[k] for k in SEEDS])


def ru(number):
    return f"{number:.2f}".replace(".", ",")


def report(folder, article):
    metrics = read(folder, "scale-metrics")
    source = read(folder, "scale-source")
    classes = read(folder, "scale-classes")
    with np.load(folder / "scale-counts.npz") as archive:
        for row in metrics:
            key = "_".join(row[k] for k in ("seed", "train_width", "mode", "view"))
            hist = archive[key].sum(0)
            tp = np.diag(hist)
            assert np.isclose(
                100 * np.mean(tp / (hist.sum(0) + hist.sum(1) - tp)), float(row["miou"])
            )
    table = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Влияние разрешения. Средний mIoU трёх инициализаций, \%. В каждом столбце используются одни и те же эталонные маски $512\times256$ для обеих строк разрешения.}",
        r"\label{tab:scale}",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabularx}{\textwidth}{@{}lXrrrr@{}}",
        r"\toprule",
        r"Вход & Обучение & GTA5 & Cityscapes & У границ (Cityscapes) & Внутри (Cityscapes)\\",
        r"\midrule",
    ]
    for width in (256, 512):
        for mode, label in (
            ("source", "Только GTA5"),
            ("classmix", "Смешивание с псевдометками"),
        ):
            vals = [
                np.mean(
                    [
                        float(r["gta_miou"])
                        for r in source
                        if int(r["width"]) == width and r["mode"] == mode
                    ]
                )
            ]
            vals += [
                value(metrics, width, mode, f"native{width}", col).mean()
                for col in ("miou", "edge", "interior")
            ]
            table.append(
                " & ".join(
                    [rf"\({width}\times{width // 2}\)", label] + list(map(ru, vals))
                )
                + r"\\"
            )
            print(width, mode, "GTA, City, edge, interior", np.round(vals, 3))
        if width == 256:
            table.append(r"\midrule")
    table.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])
    (article / "sections/scale-table.tex").write_text(
        "\n".join(table) + "\n", encoding="utf-8"
    )

    def compare(a, b):
        return value(metrics, *a, "miou") - value(metrics, *b, "miou")

    for mode in ("source", "classmix"):
        d = compare((512, mode, "native512"), (256, mode, "native256"))
        print("resolution", mode, d.round(3), d.mean(), d.std(ddof=1))
        for w in (256, 512):
            print(
                "fixed weights",
                w,
                mode,
                [
                    value(metrics, w, mode, v, "miou").mean()
                    for v in ("native256", "up256", "native512")
                ],
            )
    for w in (256, 512):
        d = compare((w, "classmix", f"native{w}"), (w, "source", f"native{w}"))
        print("adaptation", w, d.round(3), d.mean(), d.std(ddof=1))
    by_class = []
    for cls in NAMES:
        filt = [r for r in classes if r["class"] == cls]
        d = value(filt, 512, "classmix", "native512", "iou") - value(
            filt, 256, "classmix", "native256", "iou"
        )
        by_class.append((d.mean(), d, cls))
    by_class.sort(key=lambda t: t[0])
    fig, ax = plt.subplots(figsize=(7, 5.25))
    for k, (avg, triplet, cls) in enumerate(by_class):
        ax.plot(
            [min(triplet), max(triplet)], [k, k], color="#a0a9b5", linewidth=1, zorder=1
        )
        ax.scatter(triplet, [k] * 3, s=9, color="#647587", zorder=2)
        ax.scatter(avg, k, marker="D", s=27, color="#15645f", zorder=3)
    ax.axvline(0, color="#333b43", linewidth=0.9)
    ax.set_yticks(
        range(len(by_class)), [NAMES[item[2]] for item in by_class], fontsize=9
    )
    ax.set_xlabel("Изменение IoU при переходе к 512 × 256, п.п.")
    ax.grid(axis="x", alpha=0.22)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    handles = [
        Line2D([], [], marker=m, linestyle="", color=c, label=t)
        for m, c, t in (
            ("o", "#647587", "Одна инициализация"),
            ("D", "#15645f", "Среднее трёх"),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(article / "figures/scale-classes.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("class changes", [(k, round(v, 2)) for v, _, k in by_class])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("article", type=Path)
    a = p.parse_args()
    report(a.data, a.article)

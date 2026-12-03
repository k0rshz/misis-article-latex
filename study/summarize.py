"""Recompute both article tables and class plots from the saved pixel counts."""

import argparse
import csv
from pathlib import Path
import numpy as np
from sampling import policies

HERE = Path(__file__).parent
SEEDS = (17, 29, 43, 61, 83)
RULES = ("uniform", "rare_crop", "balanced_pixel")
MODES = ("source", "hard_global", "hard_class", "soft_class", "entropy_class")
RU = [
    "Дорога",
    "Тротуар",
    "Здание",
    "Стена",
    "Ограда",
    "Столб",
    "Светофор",
    "Знак",
    "Растительность",
    "Грунт",
    "Небо",
    "Человек",
    "Наездник",
    "Автомобиль",
    "Грузовик",
    "Автобус",
    "Поезд",
    "Мотоцикл",
    "Велосипед",
]


def pack(folder, archive):
    counts, diag, sel, sec = [], [], [], []
    truth = None
    for rule in RULES:
        blocks = [[], [], [], []]
        for seed in SEEDS:
            with np.load(folder / f"{rule}_{seed}.npz") as r:
                np.testing.assert_array_equal(r["modes"], MODES)
                assert r["seed"] == seed and r["rule"] == rule
                c = r["counts"]
                assert c.shape == (5, 500, 19, 19)
                if truth is None:
                    truth = c[0].sum(-1)
                for m in c:
                    np.testing.assert_array_equal(m.sum(-1), truth)
                for buf, item in zip(
                    blocks, (c, r["diagnostic"], r["selected"], r["seconds"])
                ):
                    buf.append(item)
        for out, buf in zip((counts, diag, sel, sec), blocks):
            out.append(buf)
    np.savez_compressed(
        archive,
        counts=counts,
        diagnostic=diag,
        selected=sel,
        seconds=sec,
        seeds=SEEDS,
        rules=RULES,
        modes=MODES,
    )


def scores(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    union = c.sum(-1) + c.sum(-2) - tp
    assert (union > 0).all()
    return 100 * tp / union


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main(args):
    input_masks = np.load(HERE / "gta-crop-counts.npz")
    stats, _ = policies(input_masks["native"], input_masks["crops"])
    rare = np.argsort(input_masks["native"].sum(0))[:5]
    if args.collect:
        pack(args.collect, args.archive)
    data = np.load(args.archive)
    c = data["counts"].sum(axis=3)
    iou = scores(c)
    miou = iou.mean(-1)
    pa = 100 * np.diagonal(c, axis1=-2, axis2=-1).sum(-1) / c.sum((-1, -2))
    names = input_masks["classes"]
    rows = []
    for j, rule in enumerate(RULES):
        for k, mode in enumerate(MODES):
            s = miou[j, :, k]
            effect = s - miou[j, :, 0]
            vals = [
                s.mean(),
                effect.mean(),
                effect.std(ddof=1),
                s.min(),
                s.max(),
                pa[j, :, k].mean(),
                iou[j, :, k, :][:, rare].mean(),
                np.median(data["seconds"][j, :, k]),
            ]
            rows.append([rule, mode, *[f"{v:.4f}" for v in vals]])
            print(
                rule,
                mode,
                "mIoU, paired gain/SD, min/max, pixel accuracy, rare IoU, seconds:",
                np.round(vals, 3),
            )
    print(
        "RCS minus uniform for each mode (mean, SD):",
        np.round(
            np.stack([(miou[1] - miou[0]).mean(0), (miou[1] - miou[0]).std(0, ddof=1)]),
            3,
        ),
    )
    for j, rule in enumerate(RULES):
        d = data["diagnostic"][j]
        nt = d.sum((-1, -2))
        prec = np.diagonal(d, axis1=-2, axis2=-1).sum(-1) / nt
        print(
            rule,
            "diagnostic retained / precision (%)",
            np.round(100 * (nt / nt[:, [0]]).mean(0), 2),
            np.round(100 * prec.mean(0), 2),
        )
        sel = data["selected"][j]
        print(
            "share of 5 rare classes in retained target positions (%)",
            np.round(100 * (sel[:, :, rare].sum(-1) / sel.sum(-1)).mean(0), 3),
        )
        print(
            rule,
            "hard_class minus source per class:",
            np.round((iou[j, :, 2] - iou[j, :, 0]).mean(0), 2),
        )
    crop_rows = []
    for i, name in enumerate(names):
        crop_rows.append([name, *[f"{100 * stats[s][0][i]:.5f}" for s in stats]])
    if args.tables:
        write_csv(
            HERE / "metrics.csv",
            [
                "source",
                "target",
                "mean_miou",
                "paired_delta",
                "paired_sd",
                "min_miou",
                "max_miou",
                "pixel_accuracy",
                "rare_miou",
                "median_seconds_160_steps",
            ],
            rows,
        )
        write_csv(HERE / "coverage.csv", ["class", *stats.keys()], crop_rows)
        full = [
            [rule, mode, int(seed), *[f"{v:.5f}" for v in iou[j, k, m]]]
            for j, rule in enumerate(RULES)
            for k, seed in enumerate(SEEDS)
            for m, mode in enumerate(MODES)
        ]
        write_csv(HERE / "class-iou.csv", ["source", "target", "seed", *names], full)
    if args.figures:
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 8})
        fig, ax = plt.subplots(figsize=(3.47, 2.1), layout="constrained")
        y = np.arange(5)
        for j, (s, label, m) in enumerate(
            [
                ("uniform", "Случайное окно", "o"),
                ("rare_image", "Выбор кадра", "s"),
                ("rare_crop", "Кадр и окно", "D"),
            ]
        ):
            ax.scatter(
                100 * stats[s][0][rare],
                y + (j - 1) * 0.16,
                s=13,
                marker=m,
                label=label,
                zorder=3,
            )
        ax.set_yticks(y, [RU[i] for i in rare])
        ax.invert_yaxis()
        ax.set_xlabel("Окна с достаточной площадью класса, %")
        ax.legend(
            fontsize=6,
            frameon=False,
            ncols=3,
            loc="lower center",
            bbox_to_anchor=(0.44, 1.01),
            handletextpad=0.15,
            columnspacing=0.6,
        )
        ax.grid(axis="x", alpha=0.27)
        fig.savefig(args.figures / "crop-exposure.png", dpi=350)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.1, 2.6), layout="constrained")
        x = np.arange(19)
        for j, (label, mark) in enumerate(
            [
                ("Случайное окно", "o"),
                ("Редкий класс в окне", "D"),
                ("Балансировка позиций", "s"),
            ]
        ):
            diff = iou[j, :, 2] - iou[j, :, 0]
            ax.errorbar(
                x + (j - 1) * 0.23,
                diff.mean(0),
                yerr=diff.std(0, ddof=1),
                fmt=mark,
                ms=3,
                capsize=1.5,
                lw=0.8,
                label=label,
            )
        ax.axhline(0, color="0.35", lw=0.8)
        ax.set_xticks(x, RU, rotation=40, ha="right")
        ax.set_ylabel("Изменение IoU, п. п.")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7, frameon=False, ncols=3)
        fig.savefig(args.figures / "target-class-effects.png", dpi=350)
        plt.close(fig)

        # Row-normalize each run separately so the denominator is the true class.
        counts = c[RULES.index("balanced_pixel")]
        row_rates = (100 * counts / counts.sum(-1, keepdims=True)).mean(0)
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        group = np.arange(len(pairs))
        fig, ax = plt.subplots(figsize=(3.47, 2.1), layout="constrained")
        before, after = [
            [row_rates[MODES.index(mode), truth, pred] for truth, pred in pairs]
            for mode in ("source", "entropy_class")
        ]
        ax.hlines(
            group,
            np.minimum(before, after),
            np.maximum(before, after),
            color="0.72",
            linewidth=1.5,
        )
        ax.scatter(before, group, s=22, label="Только GTA5", marker="o", zorder=3)
        ax.scatter(after, group, s=22, label="С энтропией", marker="D", zorder=3)
        ax.set_yticks(
            group, [f"{RU[truth]} → {RU[pred].lower()}" for truth, pred in pairs]
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("Доля пикселей истинного класса, %")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncols=2,
            fontsize=6,
            frameon=False,
        )
        ax.grid(axis="x", alpha=0.25)
        fig.savefig(args.figures / "road-sidewalk-errors.png", dpi=350)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE / "transfer-counts.npz")
    p.add_argument("--collect", type=Path)
    p.add_argument("--tables", action="store_true")
    p.add_argument("--figures", type=Path)
    main(p.parse_args())

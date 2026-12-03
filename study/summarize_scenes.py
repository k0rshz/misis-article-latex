"""Recompute the GPU study from paired, per-image confusion matrices."""

import argparse
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
SEEDS = (17, 29, 43)
CONDITIONS = (
    (384, "source"),
    (384, "classmix"),
    (1792, "source"),
    (1792, "consistency"),
    (1792, "mix_source"),
    (1792, "classmix"),
    (1792, "classmix496"),
    (1792, "entropy"),
    (1792, "weighted_source"),
    (1792, "weighted_entropy"),
    (1792, "weighted_classmix"),
)
NAMES = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "light",
    "sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
)


def collect(folder, output):
    arrays = {}
    for split, n in [("target-val", 500), ("source-val", 256)]:
        counts = []
        for size, mode in CONDITIONS:
            rows = []
            for seed in SEEDS:
                with np.load(folder / f"s{size}-{seed}-{mode}-{split}.npz") as f:
                    c = f["counts"]
                    assert c.shape == (n, 19, 19)
                    rows.append(c)
            counts.append(rows)
        counts = np.array(counts, dtype=np.int32)
        for setting in counts:
            for run in setting:
                np.testing.assert_array_equal(run.sum(-1), counts[0, 0].sum(-1))
        arrays[split.replace("-", "_")] = counts
    examples = []
    for mode in ("source", "classmix", "weighted_source", "weighted_classmix"):
        with np.load(folder / f"s1792-17-{mode}-target-val.npz") as f:
            examples.append(f["examples"])
            np.testing.assert_array_equal(f["rows"], [38, 49, 249, 449])
    trans, group = [], []
    for seed in SEEDS:
        with np.load(folder / f"boundary-{seed}.npz") as d:
            trans.append(d["transitions"])
            group.append(d["counts"])
    group = np.array(group)
    for k, i in enumerate((2, 5)):
        np.testing.assert_array_equal(group[:, :, k].sum(2), arrays["target_val"][i])
    trans = np.array(trans)
    np.testing.assert_array_equal(trans.sum(-1), group[:, :, 0].sum(-1))
    np.savez_compressed(
        output,
        **arrays,
        transitions=trans,
        boundary_counts=group,
        sizes=[s for s, _ in CONDITIONS],
        modes=[m for _, m in CONDITIONS],
        seeds=SEEDS,
        classes=NAMES,
        example_masks=examples[:2],
        weighted_masks=examples[2:],
        example_rows=[38, 49, 249, 449],
    )


def iou(counts):
    hit = np.diagonal(counts, axis1=-2, axis2=-1)
    union = counts.sum(-2) + counts.sum(-1) - hit
    assert (union > 0).all()
    return 100 * hit / union


def paired_frame_interval(counts):
    # Reuse each sampled frame list for all six models in this comparison.
    pair = counts[[2, 5]]
    tp = pair.diagonal(axis1=-2, axis2=-1).astype("float64")
    union = pair.sum(-2) + pair.sum(-1) - tp
    n = tp.shape[2]
    rng = np.random.default_rng(20261203)
    boot = rng.multinomial(n, np.full(n, 1 / n), size=2000)

    def summed(a):
        return (boot @ a.transpose(2, 0, 1, 3).reshape(n, -1)).reshape(-1, 2, 3, 19)

    denominators = summed(union)
    assert np.all(denominators > 0)
    scores = (100 * summed(tp) / denominators).mean((-1, -2))
    return np.quantile(scores[:, 1] - scores[:, 0], [0.025, 0.975])


def article_table(rows):
    labels = {
        "source": "Только GTA5",
        "entropy": "Энтропия",
        "consistency": "Псевдометки",
        "mix_source": "Смешивание, метки только вставки",
        "classmix": "Смешивание с псевдометками",
        "classmix496": "Смешивание с псевдометками",
    }

    def ru(number):
        return f"{number:.2f}".replace(".", ",")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Сквозное обучение. Средний mIoU трёх инициализаций на отложенных сценах каждого домена, \%. Изменение на Cityscapes рассчитано относительно обучения только на GTA5 при том же объёме источника. В двух правых столбцах показаны средняя парная разность и её выборочное стандартное отклонение (SD), в процентных пунктах.}",
        r"\label{tab:gpu}",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\textwidth}{@{}rXrrrrr@{}}",
        r"\toprule",
        r"GTA5, кадров & Вариант обучения & Фото & GTA5, \% & Cityscapes, \% & Средняя $\Delta$ & SD\\",
        r"\midrule",
    ]
    for i in [0, 1, 2, 7, 3, 4, 6, 5]:
        size, mode, gta, city, gain, sd, _ = rows[i]
        if i == 2:
            lines.append(r"\midrule")
        amount = {"source": "0", "classmix496": "496"}.get(mode, r"2\,975")
        n = r"1\,792" if size == 1792 else "384"
        effect = (
            "---" if mode == "source" else ("+" if gain >= 0 else "$-$") + ru(abs(gain))
        )
        spread = "---" if mode == "source" else ru(sd)
        lines.append(
            " & ".join((n, labels[mode], amount, ru(gta), ru(city), effect, spread))
            + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    (HERE.parent / "sections" / "gpu-table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def weights_table(rows):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Взвешивание исходной потери. mIoU на Cityscapes по всем 19 и пяти редким классам, \%. В каждой паре сравниваются равные и скорректированные веса.}",
        r"\label{tab:weights}",
        r"\begin{tabularx}{\columnwidth}{@{}Xrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{19 классов} & \multicolumn{2}{c}{5 редких}\\",
        r"Целевой сигнал & Равные & С весами & Равные & С весами\\",
        r"\midrule",
    ]
    for a, b, name in (
        (2, 8, "Только GTA5"),
        (7, 9, "Энтропия"),
        (5, 10, "Смешивание с метками"),
    ):
        vals = [rows[a][3], rows[b][3], rows[a][6], rows[b][6]]
        lines.append(
            " & ".join([name] + [f"{v:.2f}".replace(".", ",") for v in vals]) + r"\\"
        )
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (HERE.parent / "sections" / "weights-table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def summary(archive, tables):
    with np.load(archive) as d:
        target = iou(d["target_val"].sum(2))
        print(
            "Frame bootstrap, 95% empirical interval:",
            paired_frame_interval(d["target_val"]),
        )
        source = iou(d["source_val"].sum(2))
        transitions = d["transitions"].sum((1, 3))
        boundary = iou(d["boundary_counts"].sum(1)).mean(-1)
    mean = target.mean(-1)
    rare = [7, 12, 16, 17, 18]
    cols = [
        "n_source",
        "variant",
        "gta_miou",
        "city_miou",
        "gain",
        "paired_sd",
        "rare_miou",
    ]
    rows = []
    for n, (size, mode) in enumerate(CONDITIONS):
        base = 8 if mode.startswith("weighted_") else (0 if size == 384 else 2)
        gain = mean[n] - mean[base]
        rows.append(
            [
                size,
                mode,
                source[n].mean(),
                mean[n].mean(),
                gain.mean(),
                gain.std(ddof=1),
                target[n][:, rare].mean(),
            ]
        )
    if tables:
        article_table(rows)
        weights_table(rows)
        with (HERE / "gpu-metrics.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for s, m, *vs in rows:
                wr.writerow([s, m, *[f"{v:.4f}" for v in vs]])
        with (HERE / "gpu-class-iou.csv").open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["source", "mode", "seed", "domain", *NAMES])
            for n, (size, mode) in enumerate(CONDITIONS):
                for j, seed in enumerate(SEEDS):
                    for domain, mat in (("GTA5", source), ("Cityscapes", target)):
                        wr.writerow(
                            [size, mode, seed, domain, *[f"{v:.4f}" for v in mat[n, j]]]
                        )
    for s, m, *v in rows:
        print(s, m, "GTA / City / paired gain / SD / rare", np.round(v, 3))
    for a, b in (
        (5, 4),
        (5, 3),
        (5, 6),
        (2, 0),
        (5, 1),
        (8, 2),
        (9, 7),
        (10, 5),
        (10, 8),
    ):
        delta = mean[a] - mean[b]
        print(
            CONDITIONS[a],
            "-",
            CONDITIONS[b],
            delta.round(3),
            delta.mean(),
            delta.std(ddof=1),
        )
    print(
        "weighted source minus unweighted source per class",
        (target[8] - target[2]).mean(0).round(2),
    )
    print("weighted classmix IoU", target[10].mean(0).round(2))
    print("class changes vs source", np.round((target[5] - target[2]).mean(0), 2))
    print("band share", transitions[0, 1].sum() / transitions[0].sum())
    rates = 100 * transitions / transitions.sum(-1, keepdims=True)
    print(
        "fraction both right, corrected, broken, both wrong (%); interior and boundary",
        np.round(rates.mean(0), 2),
    )
    print(
        "regional mIoU [base and adapted], [interior, boundary]",
        boundary.mean(0).round(2),
    )
    print("all-frame deltas", np.round(mean[5] - mean[2], 2))
    print("paired GTA to City gap", np.round((source.mean(-1) - mean).mean(1), 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--archive", type=Path, default=HERE / "scene-counts.npz")
    p.add_argument("--tables", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.archive)
    summary(args.archive, args.tables)

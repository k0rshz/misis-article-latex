"""Label the direction of paired changes in pixel accuracy for each validation scene."""

import csv
from pathlib import Path

import numpy as np

from adaptation_report import SEEDS

DATA = Path(__file__).resolve().parent
PAIRS = (
    ("mix_source", "classmix", "Метки фона"),
    ("source", "classmix", "Смешивание"),
    ("mix_half_global", "mix_half_class", "Отбор по классам"),
)


def scene_counts():
    """Count correct pixels per scene, avoiding comparisons across unequal masks."""
    expected = None
    correct = {}
    with (
        np.load(DATA / "adaptation-counts.npz") as main,
        np.load(DATA / "quota-counts.npz") as quota,
    ):
        for mode in sorted({m for left, right, _ in PAIRS for m in (left, right)}):
            archive = quota if mode.startswith("mix_half_") else main
            runs = []
            for seed in SEEDS["r50"]:
                cm = archive[f"r50_{seed}_{mode}_target-val"].astype(np.int64)
                support = cm.sum(-1)
                if expected is None:
                    expected = support
                np.testing.assert_array_equal(support, expected)
                runs.append(np.trace(cm, axis1=-2, axis2=-1))
            correct[mode] = np.stack(runs)
    return expected.sum(-1), correct


def label(delta):
    if np.all(delta > 0):
        return "gain"
    if np.all(delta < 0):
        return "loss"
    return "other"


def main():
    scenes = (DATA / "city-val-order.txt").read_text().splitlines()
    valid, correct = scene_counts()
    assert len(set(scenes)) == len(scenes) == len(valid) == 500
    assert valid.sum() == 57410976 and valid.min() > 0
    fields = ["scene", "region", "baseline", "method", "valid_pixels"]
    fields.extend(f"delta_{seed}" for seed in SEEDS["r50"])
    fields.append("label")
    summary = []
    with (DATA / "scene-stability.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(fields)
        for baseline, method, name in PAIRS:
            delta = correct[method] - correct[baseline]
            regions = (
                ("all", "Кадр", delta.sum(-1), valid.sum(-1)),
                ("boundary", "Граница", delta[:, :, 1], valid[:, 1]),
                ("interior", "Внутри", delta[:, :, 0], valid[:, 0]),
            )
            for region, title, values, support in regions:
                labels = [label(row) for row in values.T]
                if region == "all":
                    wins = (values > 0).sum(axis=0)
                    histogram = np.bincount(wins, minlength=len(values) + 1)
                    assert histogram.sum() == len(scenes)
                    print(baseline, method, "frames with 0 to 5 wins:", histogram)
                    for city in sorted({s.split("_")[0] for s in scenes}):
                        group = [
                            i for i, s in enumerate(scenes) if s.startswith(city + "_")
                        ]
                        idx = group[len(group) // 2]
                        print(scenes[idx], "paired changes:", values[:, idx])
                for scene, pixels, row, tag in zip(
                    scenes, support, values.T, labels, strict=True
                ):
                    writer.writerow(
                        [scene, region, baseline, method, pixels, *row, tag]
                    )
                counts = [labels.count(key) for key in ("gain", "loss", "other")]
                summary.append(" & ".join([name, title, *map(str, counts)]) + r"\\")
            summary.append(r"\addlinespace[2pt]")
    lines = [
        r"\begin{table}[!ht]",
        r"\centering\small\setlength{\tabcolsep}{2.6pt}",
        r"\caption{Устойчивость изменения пиксельной точности на 500 фотографиях. Рост и спад означают совпадение знака во всех пяти парах запусков. В последнем столбце учтены остальные кадры, включая равенства.}",
        r"\label{tab:stability}",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Сравнение & Зона & Рост & Спад & Прочие\\",
        r"\midrule",
        *summary[:-1],
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    table = DATA.parent / "sections/stability-table.tex"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

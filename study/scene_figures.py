"""Generate article illustrations from the measured data. Rows and sampling rules are fixed."""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

HERE = Path(__file__).parent
PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[:19] = [
    (128, 64, 128),
    (244, 35, 232),
    (70, 70, 70),
    (102, 102, 156),
    (190, 153, 153),
    (153, 153, 153),
    (250, 170, 30),
    (220, 220, 0),
    (107, 142, 35),
    (152, 251, 152),
    (70, 130, 180),
    (220, 20, 60),
    (255, 0, 0),
    (0, 0, 142),
    (0, 0, 70),
    (0, 60, 100),
    (0, 80, 100),
    (0, 0, 230),
    (119, 11, 32),
]
NAMES = [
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
DPI = 300


def panel(ax, img, title=None):
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, pad=5, fontweight="semibold")


def save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)


def dataset_figures(source, target, out):
    with np.load(source) as s:
        x, y, ids = s["x"], s["y"], s["ids"]
    with np.load(target) as t:
        example = t["x"][131]
    fig, ax = plt.subplots(1, 3, figsize=(7.05, 1.56), layout="constrained")
    panel(ax[0], x[22], "Кадр из GTA5")
    panel(ax[1], PALETTE[y[22]], "Разметка того же кадра")
    panel(ax[2], example, "Фотография Cityscapes")
    save(fig, out / "domain-frames.png")

    with np.load(HERE / "gta-crop-counts.npz") as stats:
        # First of the fixed 384 images with a visible motorcycle and both a complete hit and a miss.
        area = stats["crops"][np.searchsorted(stats["ids"], ids), :, 17]
        eligible = (area.max(1) >= 350) & (area.min(1) == 0)
        row = int(np.flatnonzero(eligible)[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 1.85), layout="constrained")
    panel(axes[0], x[row], "Исходный кадр")
    for ax, win, title, color in [
        (axes[1], area[row].argmin(), "Окно без мотоцикла", "#dd612f"),
        (axes[2], area[row].argmax(), "Окно с мотоциклом", "#007568"),
    ]:
        top = (0, 26, 52)[win // 3]
        left = (0, 96, 192)[win % 3]
        a, b, c, d = (
            round(left * 256 / 320),
            round(top * 128 / 180),
            round((left + 128) * 256 / 320),
            round((top + 128) * 128 / 180),
        )
        axes[0].add_patch(
            Rectangle((a, b), c - a, d - b, fill=False, edgecolor=color, linewidth=1.6)
        )
        crop = x[row, b:d, a:c].copy()
        mask = y[row, b:d, a:c] == 17
        crop[mask] = np.rint(0.3 * crop[mask] + 0.7 * np.array([255, 202, 45])).astype(
            "uint8"
        )
        panel(ax, crop, title)
        ax.set_xlabel(f"{int(area[row, win])} ячеек класса", fontsize=8, color=color)
    save(fig, out / "gta-windows.png")
    print(
        "GTA5 source and Cityscapes training rows",
        ids[22],
        131,
        "crop case",
        ids[row],
        area[row].min(),
        area[row].max(),
    )


def gallery(city, summary, out):
    with np.load(city) as data, np.load(summary) as result:
        show = result["example_rows"] != 38
        ids = result["example_rows"][show]
        rgb, truth = data["x"][ids], data["y"][ids]
        before, after = result["example_masks"][:, show]
        weighted = result["weighted_masks"][1, show]
    fig, axes = plt.subplots(5, len(ids), figsize=(7.08, 5.75), layout="constrained")
    for col, idx in enumerate(ids):
        for row, img in enumerate(
            (
                rgb[col],
                PALETTE[truth[col]],
                PALETTE[before[col]],
                PALETTE[after[col]],
                PALETTE[weighted[col]],
            )
        ):
            panel(axes[row, col], img, f"Сцена {idx + 1}" if row == 0 else None)
        for ax, label in zip(
            axes[:, 0], ("Фото", "Эталон", "Только GTA5", "Смешивание", "Веса + смесь")
        ):
            ax.set_ylabel(label, fontsize=8, fontweight="semibold", labelpad=4)
    save(fig, out / "city-predictions.png")
    fig, ax = plt.subplots(figsize=(7.05, 0.60))
    ax.axis("off")
    patches = [
        Patch(facecolor=PALETTE[i] / 255, label=name) for i, name in enumerate(NAMES)
    ]
    patches.append(Patch(facecolor="black", label="Вне оценки"))
    ax.legend(
        handles=patches,
        loc="center",
        ncols=5,
        fontsize=7.6,
        frameon=False,
        handlelength=1,
        columnspacing=1.1,
        labelspacing=0.33,
    )
    save(fig, out / "city-legend.png")


def mixed_figure(work, out):
    with np.load(work / "mixed-example.npz") as sample:
        y = sample["labels"]
        fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.65), layout="constrained")
        panel(axes[0, 0], sample["source"], "GTA5 после преобразований")
        axes[0, 0].contour(
            sample["pasted"], levels=[0.5], colors="white", linewidths=0.65
        )
        panel(axes[0, 1], sample["city"], "Cityscapes после преобразований")
        panel(axes[1, 0], sample["mix"], "Изображение, полученное учеником")
        rgb = PALETTE[y].copy()
        void = y == 255
        row, col = np.indices(y.shape)
        rgb[void] = np.where((((row[void] + col[void]) // 3) % 2)[:, None], 22, 56)
        panel(axes[1, 1], rgb, "Метки для функции потерь")
        save(fig, out / "actual-classmix.png")
        print(
            "Observed batch: source row, target row, share pasted, ignored",
            int(sample["source_row"]),
            int(sample["target_row"]),
            sample["pasted"].mean(),
            void.mean(),
        )


def change_figure(city, archive, out):
    with np.load(city) as data, np.load(archive) as study:
        ix = np.flatnonzero(study["example_rows"] == 449)[0]
        row = study["example_rows"][ix]
        truth = data["y"][row]
        rgb = data["x"][row]
        before, after = study["example_masks"][:, ix]
    valid = truth < 19
    corrected = valid & (before != truth) & (after == truth)
    broken = valid & (before == truth) & (after != truth)
    level = np.dot(rgb, [0.30, 0.59, 0.11])
    backdrop = np.repeat((0.27 * level + 37)[:, :, None], 3, axis=-1).astype("uint8")
    backdrop[corrected] = [45, 203, 177]
    backdrop[broken] = [255, 139, 52]
    fig, ax = plt.subplots(1, 2, figsize=(6.95, 1.92), layout="constrained")
    panel(ax[0], rgb, "Фотография")
    panel(ax[1], backdrop, "Что изменилось после адаптации")
    ax[1].legend(
        handles=[
            Patch(facecolor="#2dcbb1", label="Исправлено"),
            Patch(facecolor="#ff8b34", label="Новая ошибка"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncols=2,
        frameon=False,
        fontsize=8,
    )
    save(fig, out / "changes-on-frame.png")
    print(
        "Scene",
        row + 1,
        "corrected and newly wrong, % of valid",
        100 * corrected.sum() / valid.sum(),
        100 * broken.sum() / valid.sum(),
    )


def bicycle_detail(city, archive, out):
    with np.load(city) as data, np.load(archive) as study:
        y = data["y"]
        row = int(np.flatnonzero((y == 18).sum((1, 2)) >= 500)[0])
        ix = np.flatnonzero(study["example_rows"] == row)[0]
        area = np.s_[22:105, 25:108]
        rgb = data["x"][row][area]
        gt = y[row][area] == 18
        p, q = study["example_masks"][:, ix]
        weighted = study["weighted_masks"][1, ix]
        masks = (gt, p[area] == 18, q[area] == 18, weighted[area] == 18)
    fig, axes = plt.subplots(1, 5, figsize=(7.05, 1.69), layout="constrained")
    panel(axes[0], rgb, "Фрагмент кадра")
    level = np.dot(rgb, [0.30, 0.59, 0.11])
    backdrop = np.repeat((0.7 * level + 24)[:, :, None], 3, axis=-1).astype("uint8")
    for ax, mask, title in zip(
        axes[1:], masks, ("Эталон", "Только GTA5", "Смешивание", "Веса + смесь")
    ):
        img = backdrop.copy()
        img[mask] = [255, 191, 46]
        panel(ax, img, title)
        ax.set_xlabel(f"{int(mask.sum())} пикселей класса", fontsize=8)
    for name, pred in zip(("source", "mix", "weighted mix"), masks[1:]):
        print(
            "Bicycle crop",
            name,
            "TP,FP,FN",
            int((gt & pred).sum()),
            int((~gt & pred).sum()),
            int((gt & ~pred).sum()),
        )
    save(fig, out / "bicycle-detail.png")


def class_effects(archive, out):
    from summarize_scenes import iou

    with np.load(archive) as d:
        counts = d["target_val"].sum(2)
        modes = d["modes"]
        sizes = d["sizes"]
    base = np.flatnonzero((sizes == 1792) & (modes == "source"))[0]
    adapted = np.flatnonzero((sizes == 1792) & (modes == "classmix"))[0]
    gain = (iou(counts[adapted]) - iou(counts[base])).mean(0)
    order = np.argsort(gain)
    keep = np.r_[order[-3:][::-1], order[:3][::-1]]
    fig, ax = plt.subplots(figsize=(3.45, 2.1), layout="constrained")
    span = max(1.0, np.ptp(gain[keep]))
    for row, idx in enumerate(keep):
        val = gain[idx]
        ax.barh(row, val, color="#14786f" if val >= 0 else "#bc5b31", height=0.55)
        ax.text(
            val + (0.035 * span if val >= 0 else -0.035 * span),
            row,
            f"{val:+.1f}".replace(".", ","),
            ha="left" if val >= 0 else "right",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(range(len(keep)), [NAMES[i] for i in keep], fontsize=8)
    ax.set_xlim(
        min(0, gain[keep].min()) - 0.18 * span, max(0, gain[keep].max()) + 0.22 * span
    )
    ax.invert_yaxis()
    ax.axvline(0, color="#353c40", lw=0.8)
    ax.set_xlabel("Изменение IoU, п. п.", fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=8)
    ax.grid(axis="x", alpha=0.12)
    ax.set_axisbelow(True)
    save(fig, out / "gpu-class-effects.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": "#202830",
            "text.color": "#202830",
            "font.size": 9,
        }
    )
    dataset_figures(
        args.work / "source384.npz", args.work / "target-train.npz", args.figures
    )
    if (args.work / "mixed-example.npz").exists():
        mixed_figure(args.work, args.figures)
    if args.results:
        bicycle_detail(args.work / "target-val.npz", args.results, args.figures)
        class_effects(args.results, args.figures)
        change_figure(args.work / "target-val.npz", args.results, args.figures)
        gallery(args.work / "target-val.npz", args.results, args.figures)


if __name__ == "__main__":
    main()

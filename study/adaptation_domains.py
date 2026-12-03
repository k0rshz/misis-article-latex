"""Make the problem illustration using only source RGB/masks and target training RGB."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = [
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
    (0, 0, 0),
]


def draw_domains(work, dest):
    with np.load(work / "source1792.npz") as f:
        source = f["x"][0]
        truth = f["y"][0]
        idx = int(f["ids"][0])
    with np.load(work / "target-train.npz") as f:
        target = f["x"][0]
    target_id = (work / "city-train-order.txt").read_text().splitlines()[0]
    panel = Image.new("RGB", (1226, 286), "white")
    d = ImageDraw.Draw(panel)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    arrays = (source, np.array(COLORS, dtype=np.uint8)[np.minimum(truth, 19)], target)
    for i, (rgb, title, subtitle) in enumerate(
        zip(
            arrays,
            ("Сцена GTA5", "Исходная разметка", "Сцена Cityscapes"),
            (f"Кадр {idx:05d}", "Обучение по истинным классам", target_id),
        )
    ):
        x = 8 + i * 406
        d.text((x, 8), title, font=font, fill="#182938")
        panel.paste(
            Image.fromarray(rgb).resize(
                (396, 198),
                Image.Resampling.NEAREST if i == 1 else Image.Resampling.BILINEAR,
            ),
            (x, 42),
        )
        d.text((x, 250), subtitle, font=small, fill="#485765")
    panel.save(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    draw_domains(a.work, a.dest)

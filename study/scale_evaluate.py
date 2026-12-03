"""Evaluate train and input resolution separately against one set of 512-wide masks."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.nn import functional as F
from boundary_errors import transition_band
from train_scenes import K, SEEDS, Segmenter, configure

NAMES = (
    "road sidewalk building wall fence pole traffic_light traffic_sign vegetation terrain sky "
    "person rider car truck bus train motorcycle bicycle"
).split()
PALETTE = np.array(
    [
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
    ],
    dtype=np.uint8,
)
ROWS = (49, 249)
MODES = ("source", "classmix")
VIEWS = ("native256", "up256", "native512")


def iou(counts):
    tp = np.diag(counts)
    union = counts.sum(0) + counts.sum(1) - tp
    return np.divide(100 * tp, union, out=np.full(K, np.nan), where=union > 0)


def gallery(examples, x, y, ids, dest):
    tile_w, tile_h, left, top = 300, 184, 12, 49
    canvas = Image.new(
        "RGB", (4 * (tile_w + 8) + left + 4, 2 * (tile_h + 38) + top + 6), "white"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for col, name in enumerate(
        ("Фотография", "Эталон", "Обучение 256 × 128", "Обучение 512 × 256")
    ):
        draw.text((left + col * (tile_w + 8), 11), name, font=font, fill="#192531")
    for row_index, idx in enumerate(ROWS):
        yy = top + row_index * (tile_h + 38)
        draw.text(
            (left, yy),
            ids[idx],
            font=ImageFont.truetype("DejaVuSans.ttf", 17),
            fill="#263646",
        )
        arrays = (
            x[idx],
            PALETTE[np.minimum(y[idx], K)],
            PALETTE[examples[idx, 256]],
            PALETTE[examples[idx, 512]],
        )
        for col, array in enumerate(arrays):
            crop = Image.fromarray(array).crop((106, 58, 406, 242))
            canvas.paste(crop, (left + col * (tile_w + 8), yy + 27))
    canvas.save(dest)


def evaluate(work):
    configure()
    low, high = (work / f"scale{w}" for w in (256, 512))
    with np.load(low / "target-val.npz") as f:
        xl = f["x"]
    with np.load(high / "target-val.npz") as f:
        xh, y = f["x"], f["y"]
    ids = (high / "city-val-order.txt").read_text().splitlines()
    cities = np.array([name.split("_")[0] for name in ids])
    assert len(set(ids)) == len(xl) == len(xh) == len(y) == 500
    band = np.concatenate(
        [transition_band(torch.from_numpy(z)).numpy() for z in np.array_split(y, 40)]
    )
    # Keep one frame as the resampling unit and both disjoint spatial regions.
    model = Segmenter().cuda().eval()
    examples, summary, class_rows, city_rows = {}, [], [], []
    archive = {}
    with torch.inference_mode():
        for seed in SEEDS:
            for width in (256, 512):
                for mode in MODES:
                    path = work / f"scale{width}/models/s1792-{seed}-{mode}.pth"
                    model.load_state_dict(
                        torch.load(path, map_location="cuda", weights_only=True)
                    )
                    for view in VIEWS:
                        key = f"{seed}_{width}_{mode}_{view}"
                        cache = high / (key + ".counts.npz")
                        if cache.exists():
                            with np.load(cache) as f:
                                counts = f["counts"]
                                if "pred" in f:
                                    for idx, pred in zip(ROWS, f["pred"]):
                                        examples[idx, width] = pred
                        else:
                            counts = np.zeros((len(y), 2, K, K), np.int32)
                            keep = (
                                seed == 17
                                and mode == "classmix"
                                and view == f"native{width}"
                            )
                            for first in range(0, len(y), 8):
                                images = (xh if view == "native512" else xl)[
                                    first : first + 8
                                ]
                                batch = (
                                    torch.from_numpy(images)
                                    .cuda()
                                    .permute(0, 3, 1, 2)
                                    .float()
                                    / 255
                                )
                                if view == "up256":
                                    batch = F.interpolate(
                                        batch,
                                        size=(256, 512),
                                        mode="bilinear",
                                        align_corners=False,
                                    )
                                logits = model(batch)
                                if logits.shape[-2:] != (256, 512):
                                    logits = F.interpolate(
                                        logits,
                                        size=(256, 512),
                                        mode="bilinear",
                                        align_corners=False,
                                    )
                                pred = logits.argmax(1).byte().cpu().numpy()
                                for j, p in enumerate(pred, first):
                                    truth = y[j]
                                    use = truth < K
                                    code = (
                                        band[j][use].astype(np.int32) * K + truth[use]
                                    ) * K + p[use]
                                    counts[j] = np.bincount(
                                        code, minlength=2 * K * K
                                    ).reshape(2, K, K)
                                    if keep and j in ROWS:
                                        examples[j, width] = p
                            extra = (
                                {
                                    "pred": np.stack(
                                        [examples[idx, width] for idx in ROWS]
                                    )
                                }
                                if keep
                                else {}
                            )
                            np.savez_compressed(cache, counts=counts, **extra)
                        archive[key] = counts.sum(0, dtype=np.int64)
                        assert counts.sum() == np.count_nonzero(y < K)
                        total = counts.sum((0, 1), dtype=np.int64)
                        regions = counts.sum(0, dtype=np.int64)
                        values = iou(total)
                        prefix = [seed, width, mode, view]
                        summary.append(
                            prefix
                            + [
                                values.mean(),
                                np.nanmean(iou(regions[1])),
                                np.nanmean(iou(regions[0])),
                            ]
                        )
                        class_rows.extend(
                            prefix + [name, value] for name, value in zip(NAMES, values)
                        )
                        for city in sorted(set(cities)):
                            use = cities == city
                            city_rows.append(
                                prefix
                                + [
                                    city,
                                    use.sum(),
                                    np.nanmean(
                                        iou(counts[use].sum((0, 1), dtype=np.int64))
                                    ),
                                ]
                            )
                        print(key, round(values.mean(), 3), flush=True)
    for filename, columns, rows in (
        ("scale-metrics", ["miou", "edge", "interior"], summary),
        ("scale-classes", ["class", "iou"], class_rows),
        ("scale-cities", ["city", "frames", "miou_present"], city_rows),
    ):
        with (high / (filename + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["seed", "train_width", "mode", "view"] + columns)
            writer.writerows(rows)
    np.savez_compressed(high / "scale-counts.npz", **archive)
    gallery(examples, xh, y, ids, high / "scale-detail.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    evaluate(p.parse_args().work)

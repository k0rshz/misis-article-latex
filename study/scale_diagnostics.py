"""Measure held-out GTA5 quality and audit the initial pseudo-labels on Cityscapes val."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from boundary_errors import transition_band
from scale_evaluate import NAMES, iou
from train_scenes import K, SEEDS, Segmenter, configure


def write_rows(dest, header, rows):
    with dest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def diagnostics(work):
    configure()
    high = work / "scale512"
    with np.load(high / "target-val.npz") as f:
        city_y = f["y"]
    with np.load(high / "source-val.npz") as f:
        gta_y = f["y"]
    band = np.concatenate(
        [
            transition_band(torch.from_numpy(chunk)).numpy()
            for chunk in np.array_split(city_y, 40)
        ]
    )
    # Nearest point sampling of the common grid, then replicate exactly 2x2.
    proxy = city_y[:, 1::2, 1::2].repeat(2, axis=1).repeat(2, axis=2)
    valid = city_y < K
    # Include void predictions as false negatives where the original pixel is valid.
    sampled = np.minimum(proxy[valid], K)
    matrix = np.bincount(
        city_y[valid].astype(np.int32) * (K + 1) + sampled, minlength=K * (K + 1)
    ).reshape(K, K + 1)
    tp = np.diag(matrix[:, :K])
    reconstruction = 100 * tp / (matrix.sum(1) + matrix[:, :K].sum(0) - tp)
    write_rows(
        high / "scale-label-grid.csv",
        ["class", "reconstructed_iou"],
        zip(NAMES, reconstruction),
    )
    model = Segmenter().cuda().eval()
    source_rows, pseudo_rows = [], []
    with torch.inference_mode():
        for width in (256, 512):
            folder = work / f"scale{width}"
            with np.load(folder / "source-val.npz") as f:
                sx = f["x"]
            with np.load(folder / "target-val.npz") as f:
                tx = f["x"]
            for seed in SEEDS:
                for mode in ("warm", "source", "classmix"):
                    model.load_state_dict(
                        torch.load(
                            folder / f"models/s1792-{seed}-{mode}.pth",
                            map_location="cuda",
                            weights_only=True,
                        )
                    )
                    warm = mode == "warm"
                    rgb, gt = (tx, city_y) if warm else (sx, gta_y)
                    hist = np.zeros((K, K), np.int64)
                    regions = np.zeros((3, 3), np.int64)
                    for i in range(0, len(rgb), 8):
                        xx = (
                            torch.from_numpy(rgb[i : i + 8])
                            .cuda()
                            .permute(0, 3, 1, 2)
                            .float()
                            / 255
                        )
                        scores = model(xx)
                        scores = F.interpolate(
                            scores, (256, 512), mode="bilinear", align_corners=False
                        )
                        confidence, pred = scores.softmax(1).max(1)
                        p = pred.byte().cpu().numpy()
                        y = gt[i : i + 8]
                        valid = y < K
                        if warm:
                            accepted = confidence.cpu().numpy() >= 0.90
                            edge = band[i : i + 8]
                            for j, region in enumerate(
                                (valid, valid & edge, valid & ~edge)
                            ):
                                selected = accepted & region
                                regions[j] += [
                                    region.sum(),
                                    selected.sum(),
                                    ((p == y) & selected).sum(),
                                ]
                        else:
                            hist += np.bincount(
                                y[valid].astype(np.int32) * K + p[valid],
                                minlength=K * K,
                            ).reshape(K, K)
                    if warm:
                        for name, (n, selected, right) in zip(
                            ("all", "boundary", "interior"), regions
                        ):
                            pseudo_rows.append(
                                [
                                    seed,
                                    width,
                                    name,
                                    n,
                                    selected,
                                    right,
                                    100 * selected / n,
                                    100 * right / selected,
                                ]
                            )
                    else:
                        source_rows.append([seed, width, mode, iou(hist).mean()])
    write_rows(
        high / "scale-source.csv", ["seed", "width", "mode", "gta_miou"], source_rows
    )
    write_rows(
        high / "scale-confidence.csv",
        [
            "seed",
            "width",
            "region",
            "valid",
            "selected",
            "correct",
            "coverage",
            "precision",
        ],
        pseudo_rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    diagnostics(p.parse_args().work)

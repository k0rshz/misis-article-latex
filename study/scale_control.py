"""Equal-compute control: train on enlarged low-resolution RGB with genuine 512-wide GTA masks."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scale_evaluate import iou
from train_scenes import K, SEEDS, Segmenter, configure
from boundary_errors import transition_band


def prepare(work, dst):
    dst.mkdir(exist_ok=True)
    lo, hi = work / "scale256", work / "scale512"
    with np.load(lo / "source1792.npz") as a, np.load(hi / "source1792.npz") as b:
        assert np.array_equal(a["ids"], b["ids"])
        np.savez(dst / "source1792.npz", ids=a["ids"], x=a["x"], y=b["y"])
    for filename, src in (("resnet34-b627a593.pth", work), ("target-train.npz", lo)):
        dest = dst / filename
        if not dest.exists():
            dest.symlink_to((src / filename).resolve())


def evaluate(work, dst):
    configure()
    with np.load(work / "scale256" / "target-val.npz") as f:
        xl = f["x"]
    with np.load(work / "scale512" / "target-val.npz") as f:
        xh, y = f["x"], f["y"]
    band = np.concatenate(
        [transition_band(torch.from_numpy(z)).numpy() for z in np.array_split(y, 40)]
    )
    model = Segmenter().cuda().eval()
    rows = []
    with torch.inference_mode():
        for seed in SEEDS:
            for mode in ("source", "classmix"):
                model.load_state_dict(
                    torch.load(
                        dst / f"models/s1792-{seed}-{mode}.pth",
                        map_location="cuda",
                        weights_only=True,
                    )
                )
                for view in ("up256", "native512"):
                    data = xl if view == "up256" else xh
                    hist = np.zeros((2, K, K), np.int64)
                    for i in range(0, len(y), 8):
                        xx = (
                            torch.from_numpy(data[i : i + 8])
                            .cuda()
                            .permute(0, 3, 1, 2)
                            .float()
                            / 255
                        )
                        if view == "up256":
                            xx = F.interpolate(
                                xx, (256, 512), mode="bilinear", align_corners=False
                            )
                        prediction = model(xx).argmax(1).byte().cpu().numpy()
                        truth = y[i : i + 8]
                        valid = truth < K
                        code = (
                            band[i : i + 8][valid].astype(np.int32) * K + truth[valid]
                        ) * K + prediction[valid]
                        hist += np.bincount(code, minlength=2 * K * K).reshape(2, K, K)
                    scores = [
                        iou(hist.sum(0)).mean(),
                        iou(hist[1]).mean(),
                        iou(hist[0]).mean(),
                    ]
                    rows.append([seed, mode, view, *scores])
    with (dst / "scale-interpolation-control.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "mode", "view", "miou", "edge", "interior"])
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("action", choices=("prepare", "evaluate"))
    args = p.parse_args()
    (prepare if args.action == "prepare" else evaluate)(
        args.work, args.work / "scale-control"
    )

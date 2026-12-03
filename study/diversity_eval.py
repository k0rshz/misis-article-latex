"""Confusion matrices for the nested-source experiment and the new city holdout."""

import argparse
from pathlib import Path
import numpy as np
import torch

from train_scenes import K, Segmenter, configure

SEEDS = (17, 29, 43, 61, 83)
MAIN = ("source", "coral", "mix_half_global", "mix_half_class")
GEOGRAPHIC = ("source", "mix_half_global", "mix_half_class")


def evaluate(work, dest, mode):
    configure()
    hold = mode == "geography"
    size = 3584 if mode == "expanded" else 1792
    sources = (
        {"held": work / "target-held.npz"}
        if hold
        else {"city": work / "target-val.npz", "gta": work / "source-val.npz"}
    )
    net = Segmenter(encoder="r50").cuda().eval()
    entries = {}
    for split, pack in sources.items():
        with np.load(pack) as f:
            x, y = f["x"], f["y"]
        assert len(y) == {"held": 437, "city": 500, "gta": 256}[split]
        for seed in SEEDS:
            for method in MAIN if mode == "expanded" else GEOGRAPHIC:
                file = work / "models" / f"s{size}-{seed}-r50_{method}.pth"
                net.load_state_dict(
                    torch.load(file, map_location="cuda", weights_only=True)
                )
                hist = np.zeros((len(y), K, K), np.int32)
                with torch.inference_mode():
                    for start in range(0, len(x), 8):
                        xx = (
                            torch.from_numpy(x[start : start + 8])
                            .permute(0, 3, 1, 2)
                            .cuda()
                            .float()
                            / 255
                        )
                        pred = net(xx).argmax(1).byte().cpu().numpy()
                        for offset, p in enumerate(pred):
                            gt = y[start + offset]
                            valid = gt < K
                            hist[start + offset] = np.bincount(
                                gt[valid].astype(np.int32) * K + p[valid],
                                minlength=K * K,
                            ).reshape(K, K)
                assert hist.sum() == np.count_nonzero(y < K)
                key = f"{split}_{seed}_{method}"
                entries[key] = hist
                print(key, flush=True)
    np.savez_compressed(dest, **entries)
    if mode == "expanded":
        source_counts(work, dest.with_name("grid-source-counts.npz"))


def source_counts(work, dest):
    with np.load(work / "source3584.npz") as training:
        ids = training["ids"]
        counts = np.stack(
            [np.bincount(y.ravel(), minlength=256)[:K] for y in training["y"]]
        )
    np.savez_compressed(dest, ids=ids, counts=counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("mode", choices=("geography", "expanded", "independent"))
    args = p.parse_args()
    evaluate(args.work, args.dest, args.mode)

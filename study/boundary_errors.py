"""Localize paired errors on Cityscapes near and far from GT semantic boundaries."""

import argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_scenes import K, SEEDS, Segmenter, configure


def transition_band(y):
    valid = y < K
    edge = torch.zeros_like(valid)
    horizontal = (y[:, :, 1:] != y[:, :, :-1]) & valid[:, :, 1:] & valid[:, :, :-1]
    vertical = (y[:, 1:, :] != y[:, :-1, :]) & valid[:, 1:, :] & valid[:, :-1, :]
    edge[:, :, 1:] |= horizontal
    edge[:, :, :-1] |= horizontal
    edge[:, 1:, :] |= vertical
    edge[:, :-1, :] |= vertical
    return (
        F.max_pool2d(edge[:, None].float(), 3, stride=1, padding=1)[:, 0].bool() & valid
    )


def main(work):
    configure()
    with np.load(work / "target-val.npz") as d:
        x, y = d["x"], d["y"]
    for seed in SEEDS:
        models = [Segmenter().cuda().eval(), Segmenter().cuda().eval()]
        for model, mode in zip(models, ("source", "classmix")):
            model.load_state_dict(
                torch.load(
                    work / "models" / f"s1792-{seed}-{mode}.pth",
                    map_location="cuda",
                    weights_only=True,
                )
            )
        transition, confusion = [], []
        with torch.inference_mode():
            for start in range(0, len(x), 12):
                rgb = (
                    torch.from_numpy(x[start : start + 12])
                    .cuda()
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                truth = torch.from_numpy(y[start : start + 12])
                p, q = [m(rgb).argmax(1).cpu().numpy() for m in models]
                band = transition_band(truth).numpy()
                for yy, b, a, z in zip(truth.numpy(), band, p, q):
                    valid = yy < K
                    # 0 both right, 1 corrected, 2 newly wrong, 3 both wrong.
                    state = 2 * (z != yy).astype(int) + (a != yy).astype(int)
                    reg = b[valid].astype(int)
                    classes = yy[valid].astype(int)
                    transition.append(
                        np.bincount(
                            (reg * K + classes) * 4 + state[valid], minlength=2 * K * 4
                        ).reshape(2, K, 4)
                    )
                    confusion.append(
                        [
                            np.bincount(
                                (reg * K + classes) * K + pred[valid],
                                minlength=2 * K * K,
                            ).reshape(2, K, K)
                            for pred in (a, z)
                        ]
                    )
        np.savez_compressed(
            work / "evaluation" / f"boundary-{seed}.npz",
            transitions=np.asarray(transition, dtype="int32"),
            counts=np.asarray(confusion, dtype="int32"),
        )
        print("Boundary evaluation", seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    main(p.parse_args().work)

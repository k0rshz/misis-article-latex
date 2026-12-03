"""Paired frame bootstrap conditional on five fitted pairs, using the saved confusion counts."""

from pathlib import Path
import numpy as np


def main():
    archive = Path(__file__).with_name("transfer-counts.npz")
    with np.load(archive) as data:
        counts = data["counts"]
        rules = data["rules"].tolist()
        modes = data["modes"].tolist()
    rng = np.random.default_rng(20261203)
    frames = counts.shape[3]
    draws = rng.multinomial(frames, np.full(frames, 1 / frames), size=2000)
    for rule in ("uniform", "rare_crop", "balanced_pixel"):
        for comparison in ("hard_class", "entropy_class"):
            pairs = counts[rules.index(rule)][:, [0, modes.index(comparison)]]
            tp = pairs.diagonal(axis1=-2, axis2=-1).astype(np.float64)
            union = pairs.sum(-2) + pairs.sum(-1) - tp

            def resample(arr):
                cols = arr.transpose(2, 0, 1, 3).reshape(frames, -1)
                return (draws @ cols).reshape(-1, *tp.shape[:2], 19)

            sampled_union = resample(union)
            if np.any(sampled_union == 0):
                raise ValueError("A resample omits a class entirely.")
            miou = (100 * resample(tp) / sampled_union).mean(-1)
            difference = (miou[:, :, 1] - miou[:, :, 0]).mean(1)
            lower, upper = np.quantile(difference, [0.025, 0.975])
            print(f"{rule:16} {comparison:14} {lower:6.2f} {upper:6.2f}")


if __name__ == "__main__":
    main()

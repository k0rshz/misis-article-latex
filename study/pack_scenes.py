"""Build the nested source splits and RGB-only target training pack used on the GPU."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).parent


def read_source(folder, ids, suffix):
    images = []
    for idx in ids:
        with Image.open(folder / f"{idx:05d}{suffix}.png") as im:
            images.append(np.array(im))
    return np.stack(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.target:
        train = np.load(args.target / "adapt_x.npy", mmap_mode="r")
        assert train.shape == (2975, 128, 256, 3)
        np.savez_compressed(args.out / "target-train.npz", x=train)
        np.savez_compressed(
            args.out / "target-val.npz",
            x=np.load(args.target / "val_x.npy"),
            y=np.load(args.target / "val_y.npy"),
        )
    if args.source:
        ids = np.loadtxt(args.source / "ids.txt", dtype=int)
        first = np.loadtxt(HERE / "gta384.txt", dtype=int)
        assert np.isin(first, ids).all() and len(np.unique(ids)) == len(ids)
        if len(ids) == 384:
            splits = {"source384": first}
        elif len(ids) == 2048:
            extra = np.setdiff1d(ids, first)
            held = np.sort(
                np.random.default_rng(20261204).choice(extra, 256, replace=False)
            )
            splits = {"source1792": np.setdiff1d(ids, held), "source-val": held}
        else:
            raise ValueError("Expected 384 or 2048 collected source frames")
        for name, selected in splits.items():
            np.savez_compressed(
                args.out / (name + ".npz"),
                ids=selected,
                x=read_source(args.source, selected, ""),
                y=read_source(args.source, selected, "_mask"),
            )
            np.savetxt(args.out / (name + ".txt"), selected, fmt="%05d")


if __name__ == "__main__":
    main()

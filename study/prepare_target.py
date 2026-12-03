"""Read the pinned 256x128 Cityscapes data; load labels only for the evaluation split."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def vectors(column, shape):
    for _ in shape:
        column = column.flatten()
    return column.to_numpy().reshape((-1, *shape))


def convert(path, out, evaluation):
    table = pq.ParquetFile(path)
    cols = ["image", "segmentation_19"] if evaluation else ["image"]
    images, masks = [], []
    for batch in table.iter_batches(batch_size=8, columns=cols):
        rgb = vectors(batch["image"], (3, 128, 256))
        assert np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1
        images.append(np.rint(rgb * 255).astype(np.uint8).transpose(0, 2, 3, 1))
        if evaluation:
            y = vectors(batch["segmentation_19"], (128, 256))
            assert np.all(y == np.rint(y)) and y.min() >= -1 and y.max() < 19
            masks.append(np.where(y == -1, 255, y).astype(np.uint8))
    x = np.concatenate(images)
    prefix = "val" if evaluation else "adapt"
    np.save(out / (prefix + "_x.npy"), x)
    if evaluation:
        np.save(out / "val_y.npy", np.concatenate(masks))
    return [hashlib.sha256(im.tobytes()).hexdigest() for im in x]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train = convert(args.raw / "train-00000-of-00006.parquet", args.out, False)
    val = convert(args.raw / "validation-00000-of-00001.parquet", args.out, True)
    assert (len(train), len(val)) == (496, 500)
    assert len(set(train + val)) == len(train) + len(val)
    print("Distinct adaptation and validation RGBs:", len(train), len(val))

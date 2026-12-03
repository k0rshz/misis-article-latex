"""Exclude whole cities before adaptation; reconstruct their labels only for evaluation."""

import argparse
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from measure_masks import IDS


def prepare(work, dest):
    dest.mkdir(parents=True, exist_ok=True)
    ids = (work / "city-train-order.txt").read_text().splitlines()
    cities = np.array([s.split("_")[0] for s in ids])
    counts = Counter(cities)
    order = sorted(counts, key=lambda city: (counts[city], city))
    held = [order[i] for i in (4, 8, 13)]
    assert len(order) == 18 and held == ["krefeld", "weimar", "stuttgart"]
    use = np.isin(cities, held)
    val = set((work / "city-val-order.txt").read_text().splitlines())
    assert len(ids) == len(set(ids)) == 2975 and not val.intersection(ids)
    with np.load(work / "target-train.npz") as train:
        x = train["x"]
    for name, mask in (("train", ~use), ("held", use)):
        (dest / ("city-" + name + ".txt")).write_text(
            "\n".join(np.array(ids)[mask]) + "\n"
        )
    np.savez(dest / "target-train.npz", x=x[~use])
    lut = np.full(256, 255, np.uint8)
    lut[IDS] = np.arange(19)
    labels = []
    with ZipFile(work / "gtFine_trainvaltest.zip") as archive:
        for i in np.flatnonzero(use):
            with Image.open(
                io.BytesIO(
                    archive.read(
                        f"gtFine/train/{cities[i]}/{ids[i]}_gtFine_labelIds.png"
                    )
                )
            ) as image:
                labels.append(
                    lut[np.asarray(image.resize((512, 256), Image.Resampling.NEAREST))]
                )
    np.savez(dest / "target-held.npz", x=x[use], y=np.stack(labels))
    print(
        "Adaptation",
        len(x) - len(labels),
        "held",
        [(c, counts[c]) for c in held],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.work, args.dest)

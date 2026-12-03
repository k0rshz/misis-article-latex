"""Rebuild the same GTA5 splits from original pixels at the chosen resolution."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from measure_masks import IDS
from pack_scenes import read_source
from prepare_source import BASE, RemoteDirectory, fetch_image


def collect(work, out, width):
    size = (width, width // 2)
    folder = out / "source"
    folder.mkdir(parents=True, exist_ok=True)
    lut = np.full(256, 255, dtype=np.uint8)
    lut[IDS] = np.arange(19)
    for group in json.loads((work / "gpu-source-manifest.json").read_text()):
        part = group["part"]
        url = BASE + f"{part:02d}_images.zip"
        with ZipFile(work / f"{part:02d}_labels.zip") as labels:
            for i in group["ids"]:
                dest = folder / f"{i:05d}_mask.png"
                if not dest.exists():
                    with Image.open(
                        io.BytesIO(labels.read(f"labels/{i:05d}.png"))
                    ) as im:
                        mask = lut[
                            np.asarray(im.resize(size, Image.Resampling.NEAREST))
                        ]
                    Image.fromarray(mask).save(dest)
        missing = [i for i in group["ids"] if not (folder / f"{i:05d}.png").exists()]
        if missing:
            with ZipFile(RemoteDirectory(url)) as central:
                jobs = [
                    (
                        url,
                        central.getinfo(f"images/{i:05d}.png"),
                        folder / f"{i:05d}.png",
                    )
                    for i in missing
                ]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(partial(fetch_image, size=size), jobs))
        print("GTA5 archive complete:", part, flush=True)
    for split in ("source1792", "source-val"):
        ids = np.loadtxt(work / (split + ".txt"), dtype=int)
        np.savez(
            out / (split + ".npz"),
            ids=ids,
            x=read_source(folder, ids, ""),
            y=read_source(folder, ids, "_mask"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=512)
    args = p.parse_args()
    collect(args.work, args.out, args.width)

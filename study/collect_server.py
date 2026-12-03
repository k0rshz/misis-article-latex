"""Fetch only the missing GTA5 frames on the training server, reusing the 384-frame pack."""

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image
from fetch_data import fetch
from measure_masks import IDS
from prepare_source import BASE, RemoteDirectory, fetch_image
from pack_scenes import read_source


def main(work, manifest):
    groups = json.loads(manifest.read_text())
    out = work / "gta2048"
    out.mkdir(exist_ok=True)
    with np.load(work / "source384.npz") as source:
        small = source["ids"]
        for idx, rgb, y in zip(small, source["x"], source["y"]):
            Image.fromarray(rgb).save(out / f"{idx:05d}.png")
            Image.fromarray(y).save(out / f"{idx:05d}_mask.png")
    ids = np.array(sorted(i for g in groups for i in g["ids"]))
    assert len(np.unique(ids)) == len(ids) == 2048 and np.isin(small, ids).all()
    lookup = np.full(256, 255, dtype="uint8")
    lookup[IDS] = np.arange(19)
    for group in groups:
        part = group["part"]
        name = f"{part:02d}_labels.zip"
        fetch(BASE + name, work / name, group["sha256"])
        with ZipFile(work / name) as archive:
            for idx in group["ids"]:
                dest = out / f"{idx:05d}_mask.png"
                if dest.exists():
                    continue
                with Image.open(
                    io.BytesIO(archive.read(f"labels/{idx:05d}.png"))
                ) as im:
                    y = lookup[
                        np.asarray(im.resize((256, 128), Image.Resampling.NEAREST))
                    ]
                Image.fromarray(y).save(dest)
        url = BASE + f"{part:02d}_images.zip"
        with ZipFile(RemoteDirectory(url)) as central:
            jobs = [
                (url, central.getinfo(f"images/{i:05d}.png"), out / f"{i:05d}.png")
                for i in group["ids"]
                if not (out / f"{i:05d}.png").exists()
            ]
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(fetch_image, jobs))
        print("Source archive", part, "of 10 complete", flush=True)
    extra = np.setdiff1d(ids, small)
    held = np.sort(np.random.default_rng(20261204).choice(extra, 256, replace=False))
    for name, subset in (("source1792", np.setdiff1d(ids, held)), ("source-val", held)):
        np.savez_compressed(
            work / (name + ".npz"),
            ids=subset,
            x=read_source(out, subset, ""),
            y=read_source(out, subset, "_mask"),
        )
        np.savetxt(work / (name + ".txt"), subset, fmt="%05d")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    main(args.work, args.manifest)

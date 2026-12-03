"""Download only additional GTA5 ZIP members and build a nested training split."""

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

SIZE = (512, 256)


def choose(archive, train, held):
    with np.load(archive) as stats:
        ids, parts = stats["ids"], stats["part"]
    eligible = ~np.isin(ids, np.r_[train, held])
    groups = [ids[eligible & (parts == p)] for p in range(1, 11)]
    exact = np.array([len(g) for g in groups]) * 1792 / eligible.sum()
    n = np.floor(exact).astype(int)
    n[np.argsort(n - exact, kind="stable")[: 1792 - n.sum()]] += 1
    rng = np.random.default_rng(20261205)
    return {
        str(p): sorted(rng.choice(g, k, replace=False).tolist())
        for p, (g, k) in enumerate(zip(groups, n), 1)
    }


def collect(work, plan, dest):
    dest.mkdir(parents=True, exist_ok=True)
    photos = dest / "extra"
    photos.mkdir(exist_ok=True)
    lut = np.full(256, 255, np.uint8)
    lut[IDS] = np.arange(19)
    all_ids = []
    sizes = []
    for part, ids in json.loads(plan.read_text()).items():
        part = int(part)
        all_ids.extend(ids)
        with ZipFile(work / f"{part:02d}_labels.zip") as labels:
            for i in ids:
                path = photos / f"{i:05d}_mask.png"
                if not path.exists():
                    with Image.open(
                        io.BytesIO(labels.read(f"labels/{i:05d}.png"))
                    ) as im:
                        mask = lut[
                            np.asarray(im.resize(SIZE, Image.Resampling.NEAREST))
                        ]
                    Image.fromarray(mask).save(path)
        url = BASE + f"{part:02d}_images.zip"
        with ZipFile(RemoteDirectory(url)) as central:
            jobs = [
                (url, central.getinfo(f"images/{i:05d}.png"), photos / f"{i:05d}.png")
                for i in ids
            ]
        sizes.extend(j[1].compress_size for j in jobs)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(partial(fetch_image, size=SIZE), jobs))
        print("part", part, "prepared", len(ids), flush=True)
    new = np.array(sorted(all_ids))
    assert len(np.unique(new)) == len(new) == 1792
    with (
        np.load(work / "scale512/source1792.npz") as old,
        np.load(work / "scale512/source-val.npz") as held,
    ):
        ids = np.r_[old["ids"], new]
        assert (
            len(np.unique(ids)) == len(ids) == 3584
            and not np.isin(ids, held["ids"]).any()
        )
        x = np.concatenate((old["x"], read_source(photos, new, "")))
        y = np.concatenate((old["y"], read_source(photos, new, "_mask")))
    order = np.argsort(ids)
    pending = dest / "source3584.pending.npz"
    np.savez(pending, ids=ids[order], x=x[order], y=y[order])
    pending.replace(dest / "source3584.npz")
    print("New RGB compressed member bytes", sum(sizes), flush=True)


def independent(expanded, plan, dest):
    dest.mkdir(parents=True, exist_ok=True)
    requested = [i for ids in json.loads(plan.read_text()).values() for i in ids]
    with np.load(expanded / "source3584.npz") as data:
        rows = np.isin(data["ids"], requested)
        assert rows.sum() == len(set(requested)) == 1792
        pending = dest / "source1792.pending.npz"
        np.savez(pending, ids=data["ids"][rows], x=data["x"][rows], y=data["y"][rows])
    pending.replace(dest / "source1792.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--independent",
        action="store_true",
        help="Extract only the new scenes from the completed expanded pack.",
    )
    args = p.parse_args()
    if args.independent:
        independent(args.work, args.plan, args.dest)
    else:
        collect(args.work, args.plan, args.dest)

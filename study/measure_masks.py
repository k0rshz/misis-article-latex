"""Count original pixels and nine training-window histograms from the official GTA5 ZIPs."""

import argparse
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

IDS = np.array(
    [7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33]
)
NAMES = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "light",
    "sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
]


def windows(image, factor=1):
    reduced = image.resize((320 * factor, 180 * factor), Image.Resampling.NEAREST)
    result = []
    for y in (0, 26, 52):
        for x in (0, 96, 192):
            box = tuple(factor * k for k in (x, y, x + 128, y + 128))
            result.append(np.asarray(reduced.crop(box).histogram())[IDS])
    return np.array(result, dtype=np.int32)


def one_archive(path):
    ids, original, crops, area, audit, high = [], [], [], [], [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.startswith("labels/") or not name.endswith(".png"):
                continue
            idx = int(Path(name).stem)
            with Image.open(io.BytesIO(archive.read(name))) as mask:
                if mask.mode not in ("P", "L"):
                    raise ValueError(f"{name}: unexpected label encoding {mask.mode}")
                ids.append(idx)
                original.append(np.asarray(mask.histogram())[IDS])
                crops.append(windows(mask))
                area.append(mask.width * mask.height)
                if idx % 50 == 0:
                    audit.append(idx)
                    high.append(windows(mask, 4))
    print(path.name, len(ids), flush=True)
    return ids, original, crops, area, audit, high


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    paths = [args.raw / f"{n:02d}_labels.zip" for n in range(1, 11)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = list(pool.map(one_archive, paths))
    ids, original, crops, area, audit, high = [np.concatenate(a) for a in zip(*parts)]
    assert len(np.unique(ids)) == len(ids) == 24966
    assert np.all(original.sum(axis=-1) <= area)
    assert np.all(crops.sum(axis=-1) <= 128**2)
    checksums = []
    for path in paths:
        with path.open("rb") as src:
            digest = hashlib.sha256()
            for chunk in iter(lambda: src.read(1048576), b""):
                digest.update(chunk)
            checksums.append(digest.hexdigest())
    np.savez_compressed(
        args.output,
        ids=ids,
        native=original.astype(np.int32),
        crops=crops,
        area=area,
        audit_ids=audit,
        high=high,
        classes=NAMES,
        raw_ids=IDS,
        archive_sha256=checksums,
        part=np.repeat(np.arange(1, 11), [len(p[0]) for p in parts]),
    )

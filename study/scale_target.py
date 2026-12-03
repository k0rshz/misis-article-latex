"""Pair original Cityscapes PNGs to compact rows and prepare both input scales."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from measure_masks import IDS

RGB = "leftImg8bit_trainvaltest.zip"
GT = "gtFine_trainvaltest.zip"
MD5 = {RGB: "0a6e97e94b616a514066c9e2adb0c97f", GT: "4237c19de34c8a376e9ba46b495d6f66"}


def thumb(image):
    small = np.asarray(
        image.resize((48, 24), Image.Resampling.BILINEAR), dtype=np.float32
    )
    gray = small.mean(2)
    return ((gray - gray.mean()) / max(gray.std(), 1)).ravel()


def pair(compact, native):
    a = np.stack([thumb(Image.fromarray(x)) for x in compact])
    b = np.stack([thumb(Image.fromarray(x)) for x in native])
    d = (
        np.maximum(0, (a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T)
        / a.shape[1]
    )
    matches = d.argmin(1)
    print(
        "Scene matches",
        len(set(matches)),
        len(a),
        "mutual",
        np.count_nonzero(d.argmin(0)[matches] == np.arange(len(a))),
        flush=True,
    )
    if len(set(matches)) != len(a) or not np.array_equal(
        d.argmin(0)[matches], np.arange(len(a))
    ):
        raise ValueError(
            f"Unresolved scene identity: {len(set(matches))}/{len(a)} unique"
        )
    nearest = np.sqrt(d[np.arange(len(a)), matches])
    next_best = np.sqrt(np.partition(d, 1, axis=1)[:, 1])
    return matches, {
        "max_normalized_rmse": float(nearest.max()),
        "min_margin": float((next_best - nearest).min()),
    }


def prepare(work, archives, low, high):
    for name, expected in MD5.items():
        with (archives / name).open("rb") as f:
            digest = hashlib.md5()
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Original archive checksum mismatch: {name}")
    lut = np.full(256, 255, np.uint8)
    lut[IDS] = np.arange(19)
    low.mkdir(parents=True, exist_ok=True)
    high.mkdir(parents=True, exist_ok=True)
    audit = {}
    with ZipFile(archives / RGB) as photos, ZipFile(archives / GT) as labels:
        for split, expected in (("train", 2975), ("val", 500)):
            paths = sorted(
                p
                for p in photos.namelist()
                if f"/{split}/" in p and p.endswith("_leftImg8bit.png")
            )
            assert len(paths) == expected

            def payload(name):
                if split == "train":
                    return photos.read(name), None
                maskname = name.replace("leftImg8bit/", "gtFine/").replace(
                    "_leftImg8bit.png", "_gtFine_labelIds.png"
                )
                return photos.read(name), labels.read(maskname)

            def decode(entry):
                png, gt = entry
                with Image.open(io.BytesIO(png)) as im:
                    assert im.size == (2048, 1024) and im.mode == "RGB"
                    small, large = [
                        np.array(im.resize((w, w // 2), Image.Resampling.BILINEAR))
                        for w in (256, 512)
                    ]
                if split == "train":
                    return small, large, None
                with Image.open(io.BytesIO(gt)) as im:
                    return (
                        small,
                        large,
                        lut[
                            np.asarray(im.resize((512, 256), Image.Resampling.NEAREST))
                        ],
                    )

            cache = high / ("native-" + split + ".npz")
            if cache.exists():
                with np.load(cache) as data:
                    assert data["names"].tolist() == paths
                    rows = list(
                        zip(
                            data["small"],
                            data["large"],
                            data["labels"] if split == "val" else [None] * expected,
                        )
                    )
            else:
                rows = []
                with ThreadPoolExecutor(max_workers=5) as pool:
                    for start in range(0, len(paths), 32):
                        rows.extend(
                            pool.map(
                                decode, (payload(n) for n in paths[start : start + 32])
                            )
                        )
                fields = {
                    "small": np.stack([r[0] for r in rows]),
                    "large": np.stack([r[1] for r in rows]),
                    "names": paths,
                }
                if split == "val":
                    fields["labels"] = np.stack([r[2] for r in rows])
                np.savez(cache, **fields)
                del fields
            base = f"target-{split}"
            with np.load(work / (base + ".npz")) as prior:
                compact = prior["x"]
                order, audit[split] = pair(compact, [r[0] for r in rows])
                audit[split]["reversed_channel_mae"] = float(
                    np.mean(
                        [
                            np.abs(
                                compact[k].astype(np.int16) - rows[j][0][:, :, ::-1]
                            ).mean()
                            for k, j in enumerate(order)
                        ]
                    )
                )
                for i, folder in enumerate((low, high)):
                    output = {"x": np.stack([rows[j][i] for j in order])}
                    if split == "val":
                        output["y"] = np.stack(
                            [rows[j][2] for j in order]
                        )  # common GT grid in both packs
                    np.savez(folder / (base + ".npz"), **output)
                audit[split]["rgb_mae_256"] = float(
                    np.mean(
                        [
                            np.abs(compact[k].astype(np.int16) - rows[j][0]).mean()
                            for k, j in enumerate(order)
                        ]
                    )
                )
            manifest = (
                "\n".join(
                    Path(paths[j]).name.removesuffix("_leftImg8bit.png") for j in order
                )
                + "\n"
            )
            (high / f"city-{split}-order.txt").write_text(manifest)
            print(split, audit[split], flush=True)
            del rows, output, compact
    (high / "pairing.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "archives", "low", "high"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    prepare(a.work, a.archives, a.low, a.high)

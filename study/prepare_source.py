"""Download only the selected GTA5 RGB ZIP entries and resize images locally."""

import argparse
import io
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np
from PIL import Image
import requests

from measure_masks import IDS

BASE = "https://download.visinf.tu-darmstadt.de/data/from_games/data/"


def span(url, start, end):
    for attempt in range(5):
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(15, 60),
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError("Server does not support partial ZIP downloads")
                data = response.content
                if len(data) != end - start + 1:
                    raise OSError("Incomplete ZIP range")
                return data
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


class RemoteDirectory(io.RawIOBase):
    """Seekable access for Python's ZIP64 central-directory reader."""

    def __init__(self, url):
        self.url = url
        with requests.get(
            url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30
        ) as resp:
            resp.raise_for_status()
            self.size = int(resp.headers["Content-Range"].split("/")[-1])
        self.pos = self.size
        self.tail_start = max(0, self.size - 1048576)
        self.tail = span(url, self.tail_start, self.size - 1)

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b""
        if self.pos >= self.tail_start:
            out = self.tail[self.pos - self.tail_start : end - self.tail_start]
        else:
            out = span(self.url, self.pos, end - 1)
        self.pos = end
        return out

    def seekable(self):
        return True


def select_ids(counts, size=384):
    rng = np.random.default_rng(20261203)
    selected = set(rng.choice(len(counts), 256, replace=False).tolist())
    for cls in range(19):
        qualified = np.flatnonzero(counts[:, cls] > 3000)
        selected.update(
            rng.choice(qualified, min(6, len(qualified)), replace=False).tolist()
        )
    remainder = np.setdiff1d(np.arange(len(counts)), list(selected))
    selected.update(rng.choice(remainder, 384 - len(selected), replace=False).tolist())
    if not 384 <= size <= len(counts):
        raise ValueError("Size must be between 384 and the number of source frames")
    if size > 384:
        remaining = np.setdiff1d(np.arange(len(counts)), list(selected))
        selected.update(rng.choice(remaining, size - 384, replace=False).tolist())
    return np.array(sorted(selected))


def fetch_image(args, size=(256, 128)):
    url, info, dest = args
    if dest.exists():
        return
    start = info.header_offset
    raw = span(url, start, start + info.compress_size + 1023)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(info.filename)
    name_size, extra_size = struct.unpack_from("<HH", raw, 26)
    pos = 30 + name_size + extra_size
    payload = raw[pos : pos + info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    elif info.compress_type != ZIP_STORED:
        raise ValueError("Unsupported compression")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError("ZIP checksum mismatch")
    with Image.open(io.BytesIO(payload)) as im:
        resized = im.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        resized.save(pending, format="PNG")
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    stats = np.load(args.counts)
    indices = select_ids(stats["native"], args.size)
    ids, parts = stats["ids"][indices], stats["part"][indices]
    lookup = np.full(256, 255, dtype=np.uint8)
    lookup[IDS] = np.arange(19)
    for part in np.unique(parts):
        these = ids[parts == part]
        url = BASE + f"{part:02d}_images.zip"
        with ZipFile(args.raw / f"{part:02d}_labels.zip") as labels:
            for i in these:
                with Image.open(io.BytesIO(labels.read(f"labels/{i:05d}.png"))) as im:
                    target = lookup[
                        np.asarray(im.resize((256, 128), Image.Resampling.NEAREST))
                    ]
                Image.fromarray(target).save(args.out / f"{i:05d}_mask.png")
        if any(not (args.out / f"{i:05d}.png").exists() for i in these):
            with ZipFile(RemoteDirectory(url)) as info:
                jobs = [
                    (
                        url,
                        info.getinfo(f"images/{i:05d}.png"),
                        args.out / f"{i:05d}.png",
                    )
                    for i in these
                ]
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(fetch_image, jobs))
        print(f"Part {part:02d}: {len(these)} RGB/mask pairs", flush=True)
    np.savetxt(args.out / "ids.txt", ids, fmt="%05d")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("counts", "raw", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--size", type=int, default=384)
    main(p.parse_args())

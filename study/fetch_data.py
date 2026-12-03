"""Fetch the ten GTA5 label archives, two Cityscapes parts, and the feature weights."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import requests

HERE = Path(__file__).parent
CITY = "https://huggingface.co/datasets/tanganke/cityscapes/resolve/9489fa78507f939420ccb72670132c622180ccbf/data/"
GTA = "https://download.visinf.tu-darmstadt.de/data/from_games/data/"
WEIGHTS = "https://download.pytorch.org/models/resnet34-b627a593.pth"


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def fetch(url, dest, expected):
    if dest.exists() and digest(dest) == expected:
        print("Verified", dest.name)
        return
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with requests.get(url, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with path.open("wb") as file:
                for part in response.iter_content(1024 * 1024):
                    file.write(part)
        if digest(path) != expected:
            raise OSError("SHA-256 mismatch for " + dest.name)
        path.replace(dest)
        print("Downloaded", dest.name, flush=True)
    finally:
        path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--parts",
        nargs="+",
        choices=("city", "city-rest", "gta", "weights"),
        default=("city", "gta", "weights"),
    )
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    if "city" in args.parts:
        for name, checksum in (
            (
                "train-00000-of-00006.parquet",
                "371750725cd8f96272a2ecd6f9cae03438002a3ec88aba12007e8cfe0842c28b",
            ),
            (
                "validation-00000-of-00001.parquet",
                "64308b029efb0593896b9c0fcfeebac9d39d1b1d44b1d0a57b164f33a2b0e760",
            ),
        ):
            fetch(CITY + name, args.folder / name, checksum)
    if "city-rest" in args.parts:
        checksums = (
            "2d26b3b2b2eaa2d6eac85dc25646476ee2176a920d28604abaed14f4d8eb5652",
            "0ef57ca441d87d55869dd6ac0328026726062fb2b6ee7a76e0bfb0406a194628",
            "6837e7a3592938c50b951c2feb0e29b2a06f56126a0346f472d4c4100129466e",
            "5ba7b6a261e6664531cbed685b04f44958766d92b3046f7740b8d773f796484b",
            "524f7bfbf5f4b8ad82222593d5e010b999138c286118755e14b0a27ca42df875",
        )
        for part, checksum in enumerate(checksums, 1):
            name = f"train-{part:05d}-of-00006.parquet"
            fetch(CITY + name, args.folder / name, checksum)
    if "gta" in args.parts:
        with np.load(HERE / "gta-crop-counts.npz") as stats:
            checksums = stats["archive_sha256"]
        for number, checksum in enumerate(checksums, start=1):
            name = f"{number:02d}_labels.zip"
            fetch(GTA + name, args.folder / name, checksum)
    if "weights" in args.parts:
        fetch(
            WEIGHTS,
            args.folder / WEIGHTS.rsplit("/", 1)[-1],
            "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f",
        )


if __name__ == "__main__":
    main()

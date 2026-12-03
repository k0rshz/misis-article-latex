"""Evaluate the frozen end-to-end checkpoints on two held-out sets."""

import argparse
from pathlib import Path
import numpy as np
import torch
from train_scenes import K, Segmenter, configure

EXAMPLES = (38, 49, 249, 449)


def evaluate(model, x, y, keep):
    counts, examples = [], []
    with torch.inference_mode():
        for start in range(0, len(x), 12):
            images = (
                torch.from_numpy(x[start : start + 12])
                .cuda()
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            predictions = model(images).argmax(1).cpu().numpy().astype("uint8")
            for offset, pred in enumerate(predictions):
                row = start + offset
                truth = y[row]
                valid = truth < K
                counts.append(
                    np.bincount(
                        truth[valid].astype("int32") * K + pred[valid], minlength=K * K
                    ).reshape(K, K)
                )
                if row in keep:
                    examples.append(pred)
    counts = np.array(counts, dtype=np.int32)
    assert counts.sum() == np.count_nonzero(y < K)
    return counts, np.array(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--split",
        nargs="+",
        choices=("source-val", "target-val"),
        default=["source-val", "target-val"],
    )
    args = parser.parse_args()
    configure()
    work = args.work
    output = work / "evaluation"
    output.mkdir(exist_ok=True)
    model = Segmenter().cuda().eval()
    for split in args.split:
        with np.load(work / (split + ".npz")) as data:
            x, y = data["x"], data["y"]
        files = sorted(
            p for p in (work / "models").glob("*.pth") if not p.stem.endswith("warm")
        )
        for path in files:
            dest = output / (path.stem + "-" + split + ".npz")
            if dest.exists():
                continue
            model.load_state_dict(
                torch.load(path, map_location="cuda", weights_only=True)
            )
            keep = (
                EXAMPLES
                if split == "target-val"
                and path.stem
                in (
                    "s1792-17-source",
                    "s1792-17-classmix",
                    "s1792-17-weighted_source",
                    "s1792-17-weighted_classmix",
                )
                else ()
            )
            counts, examples = evaluate(model, x, y, keep)
            np.savez_compressed(
                dest, counts=counts, examples=examples, rows=np.array(keep, dtype=int)
            )
            print(dest.name, flush=True)


if __name__ == "__main__":
    main()

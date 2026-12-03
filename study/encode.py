"""Cache fixed ResNet-34 features for reproducible CPU experiments."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torchvision.models import resnet34


def encode(model, images, flip, out):
    with torch.inference_mode():
        store = np.lib.format.open_memmap(
            out, mode="w+", dtype=np.float16, shape=(len(images), 32, 64, 448)
        )
        for start in range(0, len(images), 8):
            x = (
                torch.from_numpy(np.ascontiguousarray(images[start : start + 8]))
                .permute(0, 3, 1, 2)
                .float()
                / 255
            )
            if flip:
                x = x.flip((-1,))
            x = (
                x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
            ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            a = model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(x)))))
            b = model.layer2(a)
            c = model.layer3(b)
            fused = torch.cat(
                [
                    F.avg_pool2d(a, 2),
                    b,
                    F.interpolate(
                        c, size=b.shape[-2:], mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
            store[start : start + len(x)] = fused.permute(0, 2, 3, 1).numpy()
        store.flush()
        print(out.name, len(images), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "weights", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--split",
        nargs="+",
        choices=["source", "adapt", "adapt_flip", "val"],
        default=["source", "adapt", "adapt_flip", "val"],
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    net = resnet34(weights=None)
    net.load_state_dict(torch.load(args.weights, weights_only=True, map_location="cpu"))
    net.eval()
    for split in args.split:
        if split == "source":
            ids = np.loadtxt(args.source / "ids.txt", dtype=int)

            def load(i, suffix):
                with Image.open(args.source / f"{i:05d}{suffix}.png") as img:
                    return np.array(img)

            images = np.stack([load(i, "") for i in ids])
            y = np.stack([load(i, "_mask") for i in ids])
            np.save(args.out / "source_y.npy", y[:, 2::4, 2::4])
            np.save(args.out / "source_ids.npy", ids)
        else:
            images = np.load(
                args.target / ("val_x.npy" if split == "val" else "adapt_x.npy"),
                mmap_mode="c",
            )
        encode(net, images, split.endswith("flip"), args.out / (split + ".npy"))

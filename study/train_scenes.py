"""End-to-end, paired GTA5 -> Cityscapes training. No validation labels in this program."""

import argparse
import copy
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34, resnet50

K = 19
BATCH = 8
WARM = 800
FOLLOW = 520
MODES = (
    "source",
    "entropy",
    "consistency",
    "mix_source",
    "classmix",
    "classmix496",
    "mix_half_global",
    "mix_half_class",
    "coral",
)
SEEDS = (17, 29, 43)


class Segmenter(nn.Module):
    """ImageNet residual encoder with a multiscale stride-four decoder."""

    def __init__(self, weights=None, encoder="r34"):
        super().__init__()
        if encoder == "r50":
            backbone = resnet50(weights=None)
            stages = [
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            ]
            channels = (256, 512, 1024, 2048)
        else:
            backbone = resnet34(weights=None)
            stages = [backbone.layer1, backbone.layer2, backbone.layer3]
            channels = (64, 128, 256)
        if weights:
            backbone.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.stages = nn.ModuleList(stages)
        self.projections = nn.ModuleList(nn.Conv2d(c, 48, 1) for c in channels)
        self.head = nn.Sequential(
            nn.Conv2d(48 * len(channels), 96, 3, padding=1, bias=False),
            nn.GroupNorm(12, 96),
            nn.ReLU(),
            nn.Conv2d(96, K, 1),
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "sd", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def forward(self, rgb, with_features=False):
        x = self.stem((rgb - self.mean) / self.sd)
        maps = []
        for stage, project in zip(self.stages, self.projections):
            x = stage(x)
            level = project(x)
            if maps:
                level = F.interpolate(
                    level, maps[0].shape[-2:], mode="bilinear", align_corners=False
                )
            maps.append(level)
        fused = torch.cat(maps, 1)
        out = F.interpolate(
            self.head(fused), rgb.shape[-2:], mode="bilinear", align_corners=False
        )
        return (out, fused) if with_features else out


def configure():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single available GPU")
    torch.set_num_threads(3)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 12 * 1024**3 / total), 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True


def schedule(rng, length, steps):
    total = BATCH * steps
    return np.concatenate(
        [rng.permutation(length) for _ in range((total + length - 1) // length)]
    )[:total].reshape(steps, BATCH)


def loss_map(logits, labels):
    loss = F.cross_entropy(logits, labels, ignore_index=255, reduction="none")
    return loss.sum() / (labels != 255).sum().clamp(min=1)


def covariance(features):
    positions = (
        features[:, :, ::4, ::4].permute(0, 2, 3, 1).reshape(-1, features.shape[1])
    )
    centered = positions - positions.mean(0)
    return centered.T @ centered / (len(centered) - 1)


def select_half(confidence, labels, eligible, by_class):
    """Keep exactly floor(n/2) exposed target pixels; break score ties by position."""
    flat_ids = eligible.flatten().nonzero().flatten()
    order = confidence.flatten()[flat_ids].argsort(descending=True, stable=True)
    ranked = flat_ids[order]
    budget = len(ranked) // 2
    if by_class:
        classes = labels.flatten()[ranked]
        grouped = classes.argsort(stable=True)
        counts = torch.bincount(classes, minlength=K)
        quota = counts // 2
        # The odd-sized groups have identical fractional remainders.
        odd = counts.remainder(2)
        quota += odd * (odd.cumsum(0) <= budget - quota.sum())
        starts = counts.cumsum(0) - counts
        c = classes[grouped]
        positions = torch.arange(len(c), device=c.device) - starts[c]
        chosen = ranked[grouped[positions < quota[c]]]
    else:
        chosen = ranked[:budget]
    mask = torch.zeros_like(eligible).flatten()
    mask[chosen] = True
    return mask.reshape_as(eligible)


def save_weights(model, path):
    ptr = path.with_suffix(".tmp")
    torch.save(model.state_dict(), ptr)
    os.replace(ptr, path)


def optimize(
    model,
    sx,
    sy,
    tx,
    mode,
    seed,
    steps,
    warm,
    example=None,
    source_weights=None,
    upsample_inputs=False,
    quota_tally=None,
):
    model.train()
    # Fixed BN running moments remove an implicit adaptation from target batches.
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    teacher = (
        copy.deepcopy(model).eval().requires_grad_(False)
        if mode not in ("source", "coral")
        else None
    )
    r = np.random.default_rng(seed + (0 if warm else 10000))
    source_order = schedule(r, len(sx), steps)
    target_rng = np.random.default_rng(seed + 15243)
    target_size = 496 if mode == "classmix496" else len(tx)
    target_order = (
        schedule(target_rng, target_size, steps) if mode != "source" else None
    )
    source_aug = r.uniform(size=(steps, 3))
    target_aug = target_rng.uniform(size=(steps, 2))
    class_rng = np.random.default_rng(seed + 27432)
    class_priority = torch.from_numpy(
        class_rng.random((steps, BATCH, K)).astype("float32")
    ).cuda()
    slow = list(model.stem.parameters()) + list(model.stages.parameters())
    fast = list(model.projections.parameters()) + list(model.head.parameters())
    lr = 0.0002 if warm else 0.0001
    optimizer = torch.optim.AdamW(
        [{"params": slow, "lr": lr}, {"params": fast, "lr": 4 * lr}], weight_decay=0.01
    )
    fixed_half = mode in ("mix_half_global", "mix_half_class")
    coverage_sum = torch.zeros((), device="cuda")
    for step, indices in enumerate(source_order):
        ix = torch.as_tensor(indices, device="cuda")
        x = sx[ix].permute(0, 3, 1, 2).float() / 255
        y = sy[ix].long()
        if upsample_inputs:
            x = F.interpolate(
                x, size=y.shape[-2:], mode="bilinear", align_corners=False
            )
        flip, contrast, brightness = source_aug[step]
        if flip > 0.5:
            x, y = x.flip([-1]), y.flip([-1])
        x = (
            (x - 0.5) * (0.8 + 0.4 * contrast) + 0.5 + 0.15 * (brightness - 0.5)
        ).clamp(0, 1)
        if mode == "coral":
            source_scores, source_features = model(x, with_features=True)
        else:
            source_scores = model(x)
        loss = (
            loss_map(source_scores, y)
            if source_weights is None
            else F.cross_entropy(
                source_scores, y, weight=source_weights, ignore_index=255
            )
        )
        if mode == "coral":
            idx = torch.as_tensor(target_order[step], device="cuda")
            weak = tx[idx].permute(0, 3, 1, 2).float() / 255
            _, target_features = model(weak, with_features=True)
            loss += (
                10.0
                * (covariance(source_features) - covariance(target_features))
                .square()
                .mean()
                / 4
            )
        if teacher is not None:
            idx = torch.as_tensor(target_order[step], device="cuda")
            weak = tx[idx].permute(0, 3, 1, 2).float() / 255
            if upsample_inputs:
                weak = F.interpolate(
                    weak, size=y.shape[-2:], mode="bilinear", align_corners=False
                )
            with torch.no_grad():
                confidence, target_y = teacher(weak).softmax(1).max(1)
                accepted = confidence >= 0.90
                if not fixed_half:
                    coverage_sum += accepted.float().mean()
                    target_y = torch.where(accepted, target_y, 255)
                target_y = target_y.flip([-1])
            strong = weak.flip([-1])
            contrast, brightness = target_aug[step]
            strong = (
                (strong - 0.5) * (0.65 + 0.7 * contrast)
                + 0.5
                + 0.25 * (brightness - 0.5)
            ).clamp(0, 1)
            if mode not in ("consistency", "entropy"):
                # Random half of the source classes present in each image (ignoring void).
                index = y.clamp(max=K)
                counts = torch.zeros(BATCH, K + 1, device="cuda", dtype=torch.int32)
                counts.scatter_add_(
                    1,
                    index.flatten(1),
                    torch.ones_like(index.flatten(1), dtype=torch.int32),
                )
                present = counts[:, :K] > 0
                order = (
                    class_priority[step]
                    .masked_fill(~present, 2.0)
                    .argsort(1)
                    .argsort(1)
                )
                take = present & (order < (present.sum(1, keepdim=True) + 1) // 2)
                pasted = F.pad(take, (0, 1)).gather(1, index.flatten(1)).reshape_as(y)
                if fixed_half:
                    eligible = ~pasted
                    selected = select_half(
                        confidence.flip([-1]),
                        target_y,
                        eligible,
                        mode == "mix_half_class",
                    )
                    coverage_sum += selected.sum() / eligible.sum().clamp(min=1)
                    if quota_tally is not None:
                        quota_tally[0] += torch.bincount(
                            target_y[eligible], minlength=K
                        )
                        quota_tally[1] += torch.bincount(
                            target_y[selected], minlength=K
                        )
                    target_y = torch.where(selected, target_y, 255)
                background = strong
                strong = torch.where(pasted[:, None], x, background)
                if mode == "mix_source":
                    target_y = torch.full_like(target_y, 255)
                target_y = torch.where(pasted, y, target_y)
            if example is not None and step == 0:

                def rgb_image(batch):
                    return (
                        (batch[0].detach().permute(1, 2, 0) * 255)
                        .round()
                        .byte()
                        .cpu()
                        .numpy()
                    )

                np.savez_compressed(
                    example,
                    source=rgb_image(x),
                    city=rgb_image(background),
                    mix=rgb_image(strong),
                    pasted=pasted[0].cpu().numpy(),
                    labels=target_y[0].byte().cpu().numpy(),
                    source_row=indices[0],
                    target_row=target_order[step, 0],
                )
            scores = model(strong)
            if mode == "entropy":
                logprob = scores.log_softmax(1)
                entropy = -(logprob.exp() * logprob).sum(1) / np.log(K)
                keep = target_y != 255
                loss += (entropy * keep).sum() / keep.sum().clamp(min=1)
            else:
                loss += loss_map(scores, target_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if teacher is not None:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(teacher.parameters()), list(model.parameters()), 0.01
                )
    torch.cuda.synchronize()
    return float(coverage_sum.item() / steps) if teacher else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--size", choices=(384, 1792, 3584), type=int, required=True)
    parser.add_argument("--target-size", type=int, default=2975)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument(
        "--weight-source",
        action="store_true",
        help="Inverse square-root class weights on the full GTA loss only.",
    )
    parser.add_argument(
        "--upsample-inputs",
        action="store_true",
        help="Use 256-wide RGB enlarged to the 512-wide source annotation grid.",
    )
    parser.add_argument("--encoder", choices=("r34", "r50"), default="r34")
    args = parser.parse_args()
    configure()
    work = args.work
    with np.load(work / f"source{args.size}.npz") as source:
        x = torch.from_numpy(source["x"]).cuda()
        y = torch.from_numpy(source["y"]).cuda()
    with np.load(work / "target-train.npz") as target:
        tx = torch.from_numpy(target["x"]).cuda()
    assert len(x) == args.size and len(tx) == args.target_size
    if args.upsample_inputs and not (
        x.shape[1:3] == tx.shape[1:3] == (128, 256) and y.shape[1:3] == (256, 512)
    ):
        raise ValueError(
            "The interpolation control requires 256-wide RGB and 512-wide masks."
        )
    prefix = "weighted_" if args.weight_source else ""
    if args.encoder == "r50":
        prefix = "r50_" + prefix
    source_weights = None
    if args.weight_source:
        frequencies = torch.bincount(y[y < K].long(), minlength=K).double()
        assert (frequencies > 0).all()
        source_weights = (
            (frequencies.median() / frequencies).sqrt().clamp(0.25, 4).float()
        )
        print("Source class weights:", source_weights.tolist(), flush=True)
    output = work / "models"
    output.mkdir(exist_ok=True)
    print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
    for seed in args.seeds:
        torch.manual_seed(seed)
        weight_file = (
            "resnet50-11ad3fa6.pth"
            if args.encoder == "r50"
            else "resnet34-b627a593.pth"
        )
        model = Segmenter(work / weight_file, args.encoder).cuda()
        warm = output / f"s{args.size}-{seed}-{prefix}warm.pth"
        if not warm.exists():
            started = perf_counter()
            optimize(
                model,
                x,
                y,
                tx,
                "source",
                seed,
                WARM,
                True,
                source_weights=source_weights,
                upsample_inputs=args.upsample_inputs,
            )
            save_weights(model, warm)
            print(warm.name, round(perf_counter() - started, 1), flush=True)
        else:
            model.load_state_dict(
                torch.load(warm, map_location="cuda", weights_only=True)
            )
        for mode in args.modes:
            path = output / f"s{args.size}-{seed}-{prefix}{mode}.pth"
            if path.exists():
                continue
            student = copy.deepcopy(model)
            started = perf_counter()
            example = (
                work / (prefix + "mixed-example.npz")
                if not args.weight_source
                and (args.size, seed, mode) == (1792, 17, "classmix")
                else None
            )
            quota_tally = (
                torch.zeros(2, K, dtype=torch.int64, device="cuda")
                if mode in ("mix_half_global", "mix_half_class")
                else None
            )
            coverage = optimize(
                student,
                x,
                y,
                tx,
                mode,
                seed,
                FOLLOW,
                False,
                example,
                source_weights,
                args.upsample_inputs,
                quota_tally,
            )
            seconds = perf_counter() - started
            save_weights(student, path)
            metrics = dict(
                seconds=seconds,
                accepted=coverage,
                seed=seed,
                source=args.size,
                mode=prefix + mode,
                gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__,
                peak_mib=round(torch.cuda.max_memory_allocated() / (1024**2)),
                trainable=sum(
                    p.numel() for p in student.parameters() if p.requires_grad
                ),
            )
            if quota_tally is not None:
                metrics["exposed_by_prediction"], metrics["selected_by_prediction"] = (
                    quota_tally.tolist()
                )
            path.with_suffix(".json").write_text(json.dumps(metrics), encoding="utf-8")
            print(path.name, metrics, flush=True)
            del student


if __name__ == "__main__":
    main()

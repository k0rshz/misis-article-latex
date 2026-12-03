"""Evaluate the fixed-resolution UDA comparison after training; no checkpoints are selected here."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from boundary_errors import transition_band
from scale_evaluate import PALETTE
from train_scenes import K, Segmenter, configure

MODES = ("source", "coral", "entropy", "consistency", "mix_source", "classmix")
SEEDS = {"r34": (17, 29, 43), "r50": (17, 29, 43, 61, 83)}


def counts(pred, truth, region):
    valid = truth < K
    code = (region[valid].astype(np.int32) * K + truth[valid]) * K + pred[valid]
    return np.bincount(code, minlength=2 * K * K).reshape(2, K, K)


def gallery(ids, frames, labels, preds, chosen, dest):
    # Middle frame in the original order of each val city, chosen before inference.
    size = (324, 162)
    canvas = Image.new("RGB", (5 * 332 + 12, 3 * 202 + 73), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for col, name in enumerate(
        (
            "Фотография",
            "Разметка",
            "Только GTA5",
            "Смешивание с метками",
            "Изменение ошибок",
        )
    ):
        draw.text((10 + col * 332, 7), name, font=font, fill="#182938")
    for row, idx in enumerate(chosen):
        y = 41 + 202 * row
        draw.text(
            (10, y),
            ids[idx],
            font=ImageFont.truetype("DejaVuSans.ttf", 16),
            fill="#3e4c57",
        )
        masks = [labels[idx], preds["source"][row], preds["classmix"][row]]
        images = [Image.fromarray(frames[idx]).resize(size, Image.Resampling.BILINEAR)]
        images.extend(
            Image.fromarray(PALETTE[np.minimum(mask, K)]).resize(
                size, Image.Resampling.NEAREST
            )
            for mask in masks
        )
        truth, base, adapted = masks
        gray = np.asarray(Image.fromarray(frames[idx]).convert("L"))
        overlay = np.repeat((gray // 2 + 45)[..., None], 3, axis=2)
        valid = truth < K
        overlay[valid & (base != truth) & (adapted == truth)] = (18, 159, 142)
        overlay[valid & (base == truth) & (adapted != truth)] = (218, 103, 54)
        images.append(Image.fromarray(overlay).resize(size, Image.Resampling.NEAREST))
        for j, image in enumerate(images):
            canvas.paste(image, (10 + j * 332, y + 25))
    for x, color, label in (
        (1000, "#129f8e", "Исправлено"),
        (1225, "#da6736", "Новая ошибка"),
        (1460, "#868686", "Без смены статуса"),
    ):
        draw.rectangle((x, 651, x + 16, 667), fill=color)
        draw.text(
            (x + 22, 648),
            label,
            font=ImageFont.truetype("DejaVuSans.ttf", 16),
            fill="#182938",
        )
    canvas.save(dest)


def show_training_pair(work, dest):
    with np.load(work / "r50_mixed-example.npz") as f:
        source, city, mixed = (f[k] for k in ("source", "city", "mix"))
        pasted, labels = f["pasted"], f["labels"]
    assert np.array_equal(mixed, np.where(pasted[..., None], source, city))

    def color(valid):
        image = PALETTE[np.minimum(labels, K)].copy()
        image[~valid] = (220, 220, 220)
        return image

    panels = [
        (source, "Синтетический кадр"),
        (city, "Фотография"),
        (mixed, "Смешанный вход"),
        (color(pasted), "Исходные метки на вставке"),
        (color(~pasted & (labels < K)), "Принятые метки учителя"),
        (color(labels < K), "Итоговые метки ученика"),
    ]
    canvas = Image.new("RGB", (1222, 480), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for i, (rgb, title) in enumerate(panels):
        x, y = 8 + (i % 3) * 406, 8 + (i // 3) * 237
        draw.text((x, y), title, font=font, fill="#182938")
        sampler = Image.Resampling.BILINEAR if i < 3 else Image.Resampling.NEAREST
        canvas.paste(Image.fromarray(rgb).resize((396, 198), sampler), (x, y + 30))
    canvas.save(dest / "adaptation-training.png")


def evaluate(work, dest, quota=False):
    configure()
    dest.mkdir(parents=True, exist_ok=True)
    if not quota:
        show_training_pair(work, dest)
    ids = (work / "city-val-order.txt").read_text().splitlines()
    cities = np.array([i.split("_")[0] for i in ids])
    chosen = [
        np.flatnonzero(cities == c)[sum(cities == c) // 2] for c in sorted(set(cities))
    ]
    counts_by_run, timing, masks = {}, [], {}
    for split in ("target-val", "source-val"):
        with np.load(work / (split + ".npz")) as f:
            x, y = f["x"], f["y"]
        target = split == "target-val"
        assert (
            x.shape == (500 if target else 256, 256, 512, 3) and y.shape == x.shape[:3]
        )
        bands = np.concatenate(
            [
                transition_band(torch.from_numpy(chunk)).numpy()
                for chunk in np.array_split(y, 40)
            ]
        )
        for enc, seeds in SEEDS.items():
            if quota and enc != "r50":
                continue
            net = Segmenter(encoder=enc).cuda().eval()
            prefix = "r50_" if enc == "r50" else ""
            for seed in seeds:
                trace_pair = target and enc == "r50" and not quota
                baseline = np.empty_like(y) if trace_pair else None
                if trace_pair:
                    transitions = np.zeros((len(y), 2, K, 4), dtype=np.int32)
                modes = (*MODES, "warm") if target and enc == "r50" else MODES
                if quota:
                    modes = ("mix_half_global", "mix_half_class")
                for mode in modes:
                    key = f"{enc}_{seed}_{mode}_{split}"
                    path = work / "models" / f"s1792-{seed}-{prefix}{mode}.pth"
                    net.load_state_dict(
                        torch.load(path, map_location="cuda", weights_only=True)
                    )
                    hist = np.zeros((len(y), 2, K, K), np.int32)
                    selected_hist = np.zeros((2, K, K), np.int64)
                    examples = []
                    with torch.inference_mode():
                        for start in range(0, len(x), 8):
                            images = (
                                torch.from_numpy(x[start : start + 8])
                                .permute(0, 3, 1, 2)
                                .cuda()
                                .float()
                                / 255
                            )
                            logits = net(images)
                            predictions = logits.argmax(1).byte().cpu().numpy()
                            if mode == "warm":
                                accepted = (
                                    logits.softmax(1).amax(1).ge(0.9).cpu().numpy()
                                )
                            for j, p in enumerate(predictions):
                                i = start + j
                                hist[i] = counts(p, y[i], bands[i])
                                if trace_pair and mode == "source":
                                    baseline[i] = p
                                if trace_pair and mode == "classmix":
                                    truth = y[i]
                                    valid = truth < K
                                    # 0 both right, 1 corrected, 2 newly wrong, 3 both wrong.
                                    state = 2 * (p != truth).astype(np.int32) + (
                                        baseline[i] != truth
                                    )
                                    code = (
                                        bands[i][valid].astype(np.int32) * K
                                        + truth[valid]
                                    ) * 4 + state[valid]
                                    transitions[i] = np.bincount(
                                        code, minlength=2 * K * 4
                                    ).reshape(2, K, 4)
                                if mode == "warm":
                                    truth = np.where(accepted[j], y[i], 255)
                                    selected_hist += counts(p, truth, bands[i])
                                if (
                                    target
                                    and enc == "r50"
                                    and seed == 17
                                    and mode in ("source", "classmix")
                                    and i in chosen
                                ):
                                    examples.append(p)
                    assert hist.sum() == np.count_nonzero(y < K)
                    counts_by_run[key] = hist
                    if trace_pair and mode == "classmix":
                        assert transitions.sum() == hist.sum()
                        counts_by_run[key + "_transitions"] = transitions
                    if mode == "warm":
                        counts_by_run[key + "_accepted"] = selected_hist
                    if examples:
                        masks[mode] = examples
                    if target and mode != "warm":
                        meta = json.loads(path.with_suffix(".json").read_text())
                        timing.append(
                            dict(
                                encoder=enc,
                                seed=seed,
                                mode=mode,
                                seconds=meta["seconds"],
                                peak_mib=meta["peak_mib"],
                                accepted=meta["accepted"],
                                parameters=meta["trainable"],
                                **{
                                    k: meta[k]
                                    for k in (
                                        "exposed_by_prediction",
                                        "selected_by_prediction",
                                    )
                                    if k in meta
                                },
                            )
                        )
                    print(key, flush=True)
            del net
        if target and not quota:
            gallery(ids, x, y, masks, chosen, dest / "adaptation-scenes.png")
    stem = "quota" if quota else "adaptation"
    np.savez_compressed(dest / (stem + "-counts.npz"), **counts_by_run)
    (dest / (stem + "-cost.json")).write_text(json.dumps(timing, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--quota", action="store_true")
    a = p.parse_args()
    evaluate(a.work, a.dest, a.quota)

"""Paired source-sampling and target-loss experiments. Validation labels are evaluation-only."""

import argparse
import copy
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (17, 29, 43, 61, 83)
RULES = ("uniform", "rare_crop", "balanced_pixel")
MODES = ("source", "hard_global", "hard_class", "soft_class", "entropy_class")
K = 19
BATCH = 1024
WARM = 320
ADAPT = 160


def tensor(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32))


def prob_pixel(weight, y):
    # A window is chosen first; valid feature centres inside it are equiprobable.
    n, h, w = y.shape
    x = (np.arange(w) + 0.5) * 320 / w
    v = (np.arange(h) + 0.5) * 180 / h
    result = np.zeros_like(y, dtype=np.float64)
    for j, (top, left) in enumerate((a, b) for a in (0, 26, 52) for b in (0, 96, 192)):
        mask = (
            (y < K)
            & ((x >= left) & (x < left + 128))[None, None, :]
            & ((v >= top) & (v < top + 128))[None, :, None]
        )
        count = mask.sum((1, 2))
        result += mask * (weight[:, j] / np.maximum(count, 1))[:, None, None]
    return (result / result.sum()).ravel()


def sampling_weights(native, crops, y):
    n, m, k = crops.shape
    f = native.sum(0) / native.sum()
    p = np.exp(-(f - f.min()) / 0.01)
    p /= p.sum()
    good = native > 3000
    conditional = good / np.maximum(good.sum(0), 1)
    assert np.all(good.sum(0) > 0)
    rare = np.zeros((n, m))
    for c in range(k):
        wins = crops[:, :, c] >= 94
        num = wins.sum(1)
        miss = (1 - num / m) ** 10
        rare += (p[c] * conditional[:, c])[:, None] * np.where(
            wins,
            ((1 - miss) / np.maximum(num, 1))[:, None],
            (miss / np.maximum(m - num, 1))[:, None],
        )
    valid = y < K
    counts = np.bincount(y[valid], minlength=K)
    if (counts == 0).any():
        raise ValueError("Class-balanced control requires all source classes")
    balanced = np.zeros(y.shape, dtype=np.float64)
    balanced[valid] = 1 / (K * counts[y[valid]])
    return {
        "uniform": prob_pixel(np.full((n, m), 1 / (n * m)), y),
        "rare_crop": prob_pixel(rare, y),
        "balanced_pixel": balanced.ravel(),
    }


def train(start, xs, ys, src, rate, target=None):
    net = copy.deepcopy(start)
    optimizer = torch.optim.AdamW(net.parameters(), lr=rate)
    for i, ix in enumerate(src):
        out = net(tensor(xs[ix]))
        loss = F.cross_entropy(out, torch.from_numpy(ys[ix].astype(np.int64)))
        if target is not None:
            mode, flip, q, indices, rows = target
            sel = indices[rows[i]]
            # Flip indices refer to the reflected feature map, probabilities to the original.
            reflected = sel - sel % 64 + 63 - sel % 64
            logits = net(tensor(flip[reflected]))
            if mode.startswith("hard"):
                extra = F.cross_entropy(logits, torch.from_numpy(q[sel].argmax(1)))
            elif mode == "soft_class":
                extra = F.kl_div(
                    logits.log_softmax(1),
                    torch.from_numpy(q[sel]),
                    reduction="batchmean",
                )
            else:
                extra = -(logits.softmax(1) * logits.log_softmax(1)).sum(
                    1
                ).mean() / np.log(K)
            loss = loss + extra
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net


def predict(net, cache, *, full=False):
    with torch.inference_mode():
        for i in range(0, len(cache), 8):
            p = net(tensor(cache[i : i + 8])).softmax(-1)
            if full:
                p = F.interpolate(
                    p.permute(0, 3, 1, 2),
                    size=(128, 256),
                    mode="bilinear",
                    align_corners=False,
                ).permute(0, 2, 3, 1)
            yield p.numpy()


def select(q):
    labels = q.argmax(1)
    conf = q.max(1)
    count = len(labels) // 4
    idx = np.argsort(-conf, kind="stable")[:count]
    bins = np.bincount(labels, minlength=K)
    quotas = bins // 4
    extras = np.argsort(-(bins % 4), kind="stable")[: count - sum(quotas)]
    quotas[extras] += 1
    picks = []
    thresholds = np.full(K, np.inf)
    for c, quota in enumerate(quotas):
        if quota:
            pool = np.flatnonzero(labels == c)
            keep = pool[np.argsort(-conf[pool], kind="stable")[:quota]]
            picks.append(keep)
            thresholds[c] = conf[keep[-1]]
    per_class = np.concatenate(picks)
    assert len(per_class) == len(idx)
    return (idx, per_class), (np.full(K, conf[idx[-1]]), thresholds)


def confusion(pred, true):
    valid = true < K
    return np.bincount(
        (true[valid].astype(int) * K + pred[valid]).ravel(), minlength=K * K
    ).reshape(K, K)


def evaluate(net, x, y):
    counts = []
    for i, p in enumerate(predict(net, x, full=True)):
        counts.extend(
            confusion(a, b) for a, b in zip(p.argmax(-1), y[8 * i : 8 * (i + 1)])
        )
    return np.array(counts, dtype=np.int32)


def quality(teacher, x, y, thresholds):
    # Independent diagnostic at feature centres, after thresholds were set on adaptation RGB.
    counts = np.zeros((3, K, K), dtype=np.int64)
    for i, p in enumerate(predict(teacher, x)):
        label = p.argmax(-1)
        conf = p.max(-1)
        truth = y[8 * i : 8 * (i + 1), 2::4, 2::4]
        for j, t in enumerate((np.zeros(K), *thresholds)):
            keep = conf >= t[label]
            counts[j] += confusion(label[keep], truth[keep])
    return counts


def main(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)

    def cache(name):
        return np.load(args.features / (name + ".npy"), mmap_mode="r")

    xs = cache("source").reshape(-1, 448)
    y = cache("source_y")
    stats = np.load(args.counts)
    loc = np.searchsorted(stats["ids"], cache("source_ids"))
    np.testing.assert_array_equal(stats["ids"][loc], cache("source_ids"))
    weights = sampling_weights(stats["native"][loc], stats["crops"][loc], y)
    if args.shares:
        shares = [
            np.bincount(y.ravel(), weights=p, minlength=256)[:K]
            for p in weights.values()
        ]
        with args.shares.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["class", *weights])
            writer.writerows(zip(stats["classes"], *shares))
        return
    val = cache("val")
    target = cache("adapt")
    flip = cache("adapt_flip").reshape(-1, 448)
    val_y = np.load(args.target / "val_y.npy", mmap_mode="r")
    ys = y.ravel()
    total = np.bincount(val_y[val_y < K], minlength=K)
    for seed in args.seeds:
        torch.manual_seed(seed)
        initial = nn.Sequential(nn.Linear(448, 96), nn.ReLU(), nn.Linear(96, K))
        for rule in args.rules:
            file = args.out / f"{rule}_{seed}.npz"
            src = np.random.default_rng(seed).choice(
                len(ys), size=(WARM + ADAPT, BATCH), p=weights[rule]
            )
            teacher = train(initial, xs, ys, src[:WARM], 0.001)
            q = np.concatenate(list(predict(teacher, target))).reshape(-1, K)
            indices, thresholds = select(q)
            rows = np.random.default_rng(seed + 700).integers(
                len(indices[0]), size=(ADAPT, BATCH)
            )
            diag = quality(teacher, val, val_y, thresholds)
            scores = []
            seconds = []
            for mode in MODES:
                group = 0 if mode == "hard_global" else 1
                setting = (
                    None if mode == "source" else (mode, flip, q, indices[group], rows)
                )
                start_time = perf_counter()
                net = train(teacher, xs, ys, src[WARM:], 0.0004, setting)
                seconds.append(perf_counter() - start_time)
                counts = evaluate(net, val, val_y)
                np.testing.assert_array_equal(counts.sum((0, 2)), total)
                scores.append(counts)
            np.savez_compressed(
                file,
                counts=scores,
                diagnostic=diag,
                selected=np.stack(
                    [np.bincount(q[ix].argmax(1), minlength=K) for ix in indices]
                ),
                modes=MODES,
                seconds=seconds,
                seed=seed,
                rule=rule,
            )
            print(rule, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("counts", "features", "target", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--rules", nargs="+", choices=RULES, default=RULES)
    p.add_argument(
        "--shares",
        type=Path,
        help="Write source class probabilities and stop before training.",
    )
    main(p.parse_args())

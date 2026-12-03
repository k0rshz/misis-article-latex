"""Exact expected exposure of 19 GTA5 classes under four crop-sampling rules."""

from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
STEPS = 10


def policies(native, crops, temperature=0.01, threshold=94):
    n, m, k = crops.shape
    freq = native.sum(0, dtype=np.float64)
    freq /= freq.sum()
    logits = -freq / temperature
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    ok = native > 3000
    cond = ok / ok.sum(axis=0)
    present = crops >= threshold
    uniform = np.full((n, m), 1 / (n * m))
    strategies = {
        "uniform": uniform,
        "class_uniform": (cond @ np.full(k, 1 / k))[:, None] * np.ones(m) / m,
        "rare_image": (cond @ prob)[:, None] * np.ones(m) / m,
    }
    weight = np.zeros((n, m))
    failure = 0.0
    for c in range(k):
        good = present[:, :, c]
        count = good.sum(1)
        miss = (1 - count / m) ** STEPS
        # First successful window wins. On ten failures retain the last rejected window.
        accepted = (1 - miss) / np.maximum(count, 1)
        rejected = miss / np.maximum(m - count, 1)
        w = prob[c] * cond[:, c]
        weight += w[:, None] * np.where(good, accepted[:, None], rejected[:, None])
        failure += w @ miss
    strategies["rare_crop"] = weight
    measures = {}
    for name, w in strategies.items():
        np.testing.assert_allclose(w.sum(), 1)
        exposure = np.einsum("ij,ijk->k", w, present)
        pixels = np.einsum("ij,ijk->k", w, crops)
        ess = 1 / np.sum(w.sum(1) ** 2)
        measures[name] = (exposure, pixels / pixels.sum(), ess)
    return measures, failure


if __name__ == "__main__":
    d = np.load(HERE / "gta-crop-counts.npz")
    stats, fail = policies(d["native"], d["crops"])
    rare = np.argsort(d["native"].sum(0))[:5]
    print("Five least frequent classes:", d["classes"][rare])
    for key, (exposure, pixels, ess) in stats.items():
        print(
            key,
            "ESS",
            round(ess),
            "rare coverage (%)",
            np.round(100 * exposure[rare], 2),
            "rare average",
            round(100 * exposure[rare].mean(), 2),
        )
    print("Targeted class below threshold after ten attempts (%)", 100 * fail)
    ix = np.searchsorted(d["ids"], d["audit_ids"])
    a, b = d["crops"][ix] >= 94, d["high"] >= 1500
    print(
        "Scale audit:",
        len(ix),
        "masks, decision agreement",
        np.mean(a == b),
        "Jaccard for positive decisions",
        np.sum(a & b) / np.sum(a | b),
    )
    for temp in [0.005, 0.01, 0.05, 0.1]:
        out, _ = policies(d["native"], d["crops"], temperature=temp)
        print(
            "T",
            temp,
            "rare coverage",
            100 * out["rare_crop"][0][rare].mean(),
            "ESS",
            out["rare_crop"][2],
        )

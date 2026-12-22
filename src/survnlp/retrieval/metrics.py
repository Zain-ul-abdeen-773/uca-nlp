"""Ranking metrics with uncertainty.

Each query has exactly one relevant record, so Recall@k is the hit rate and
MRR = mean(1 / rank). Ties are broken pessimistically (the relevant record is
ranked after every record with an equal score), so a method cannot gain from
constant scores.
"""
from __future__ import annotations

import numpy as np


def ranks_from_scores(S: np.ndarray, target: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """S: (Q, D) scores, target: (Q,) index of the relevant doc.
    valid: optional (Q, D) boolean mask of docs that pass the filters."""
    S = S.astype(np.float64, copy=True)
    if valid is not None:
        S[~valid] = -np.inf
    t = S[np.arange(len(target)), target]
    return (S >= t[:, None]).sum(1)  # docs scoring >= target, target included


def summarize(ranks: np.ndarray, ks=(1, 5, 10)) -> dict:
    r = np.asarray(ranks, dtype=float)
    out = {f"R@{k}": round(100 * float(np.mean(r <= k)), 2) for k in ks}
    out["MRR"] = round(100 * float(np.mean(1.0 / r)), 2)
    out["MedR"] = float(np.median(r))
    out["n"] = int(len(r))
    return out


def bootstrap_ci(ranks: np.ndarray, metric="MRR", n_boot: int = 1000, seed: int = 0, alpha=0.05):
    rng = np.random.default_rng(seed)
    r = np.asarray(ranks, dtype=float)
    f = (lambda x: np.mean(1.0 / x)) if metric == "MRR" else (lambda x: np.mean(x <= int(metric.split("@")[1])))
    vals = [f(r[rng.integers(0, len(r), len(r))]) for _ in range(n_boot)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return round(100 * lo, 2), round(100 * hi, 2)


def paired_randomization(ranks_a, ranks_b, n: int = 5000, seed: int = 0) -> float:
    """Two-sided paired randomization (sign-flip) test on reciprocal ranks."""
    rng = np.random.default_rng(seed)
    d = 1.0 / np.asarray(ranks_a, float) - 1.0 / np.asarray(ranks_b, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((np.sum(null >= obs) + 1) / (n + 1))

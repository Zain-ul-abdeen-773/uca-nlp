"""Rank fusion.

* Reciprocal rank fusion (Cormack, Clarke & Buettcher, 2009):
      RRF(d) = sum_m w_m / (k + rank_m(d))
* Convex combination of min-max normalised scores (per query).
Both operate on full (Q, D) score matrices; filtered-out docs should already be
-inf in the inputs and stay excluded.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def score_to_rank(S: np.ndarray) -> np.ndarray:
    """Row-wise 1-based ranks (ties share the best rank)."""
    order = np.argsort(-S, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(S.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, S.shape[1] + 1)[None, :]
    return ranks


def rrf(score_mats: Sequence[np.ndarray], k: float = 60.0, weights: Sequence[float] | None = None) -> np.ndarray:
    weights = weights or [1.0] * len(score_mats)
    out = np.zeros_like(score_mats[0], dtype=np.float64)
    for S, w in zip(score_mats, weights):
        out += w / (k + score_to_rank(S))
        out[~np.isfinite(S)] = -np.inf
    return out


def minmax(S: np.ndarray) -> np.ndarray:
    S = S.astype(np.float64, copy=True)
    fin = np.isfinite(S)
    lo = np.where(fin, S, np.inf).min(1, keepdims=True)
    hi = np.where(fin, S, -np.inf).max(1, keepdims=True)
    out = (S - lo) / np.maximum(hi - lo, 1e-12)
    out[~fin] = -np.inf
    return out


def convex(S_a: np.ndarray, S_b: np.ndarray, alpha: float) -> np.ndarray:
    """alpha * norm(S_a) + (1 - alpha) * norm(S_b)."""
    return alpha * minmax(S_a) + (1 - alpha) * minmax(S_b)

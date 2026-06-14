"""Top-K ranking metrics for the leave-one-out / sampled-negatives protocol.

In this protocol each example has exactly one held-out positive ranked against a
fixed candidate set. Given the **rank** of that positive (1 = top) within the
candidate list, the metrics reduce to simple closed forms:

* ``HR@k``   (hit rate / recall@k) — 1 if rank ≤ k else 0.
* ``NDCG@k`` — 1/log2(rank + 1) if rank ≤ k else 0 (single relevant item).
* ``MRR``    — 1/rank.
"""
from __future__ import annotations

import numpy as np


def ranks_from_scores(scores: np.ndarray, target_col: int = 0) -> np.ndarray:
    """Rank of the target candidate per row (1-based).

    ``scores``: (N, C) where column ``target_col`` is the held-out positive. The
    rank counts how many candidates score strictly higher, plus one.
    """
    target = scores[:, target_col][:, None]
    return (scores > target).sum(axis=1) + 1


def hit_rate(ranks: np.ndarray, k: int) -> float:
    return float(np.mean(ranks <= k))


def ndcg(ranks: np.ndarray, k: int) -> float:
    gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0)
    return float(np.mean(gains))


def mrr(ranks: np.ndarray) -> float:
    return float(np.mean(1.0 / ranks))


def compute_metrics(ranks: np.ndarray, ks=(5, 10)) -> dict[str, float]:
    """Bundle HR@k / NDCG@k for each k, plus MRR."""
    out: dict[str, float] = {}
    for k in ks:
        out[f"HR@{k}"] = hit_rate(ranks, k)
        out[f"NDCG@{k}"] = ndcg(ranks, k)
    out["MRR"] = mrr(ranks)
    return out

"""Leave-one-out evaluation with sampled negatives (the SASRec/Bert4Rec protocol).

For each user we rank the held-out item against ``n_neg`` random items the user
has never interacted with (default 100). The positive is placed at column 0 of the
candidate matrix; :mod:`recsys.metrics` turns the resulting ranks into HR/NDCG/MRR.

The candidate sets are sampled once with a fixed seed, so evaluation is
deterministic and comparable across runs and configurations.
"""
from __future__ import annotations

import numpy as np
import torch

from recsys.data.dataset import EvalDataset
from recsys.metrics import compute_metrics, ranks_from_scores


def _sample_candidates(
    eval_ds: EvalDataset, num_items: int, n_neg: int, seed: int
) -> np.ndarray:
    """Build (N, 1 + n_neg) candidate ids; column 0 is the positive."""
    rng = np.random.default_rng(seed)
    candidates = np.empty((len(eval_ds), 1 + n_neg), dtype=np.int64)
    for i, (target, seen) in enumerate(zip(eval_ds.targets, eval_ds.seen)):
        negs: set[int] = set()
        while len(negs) < n_neg:
            draw = rng.integers(1, num_items + 1, size=n_neg - len(negs))
            negs.update(int(x) for x in draw if x not in seen)
        candidates[i, 0] = target
        candidates[i, 1:] = list(negs)
    return candidates


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    eval_ds: EvalDataset,
    num_items: int,
    device: torch.device,
    n_neg: int = 100,
    ks=(5, 10),
    batch_size: int = 256,
    seed: int = 42,
) -> dict[str, float]:
    """Return a dict of HR@k / NDCG@k / MRR over the evaluation set."""
    model.eval()
    candidates = _sample_candidates(eval_ds, num_items, n_neg, seed)
    all_scores = np.empty((len(eval_ds), 1 + n_neg), dtype=np.float32)

    for start in range(0, len(eval_ds), batch_size):
        end = min(start + batch_size, len(eval_ds))
        tokens = torch.stack([eval_ds[i][1] for i in range(start, end)]).to(device)
        cand = torch.from_numpy(candidates[start:end]).to(device)
        scores = model.predict(tokens, cand)          # (b, 1 + n_neg)
        all_scores[start:end] = scores.float().cpu().numpy()

    ranks = ranks_from_scores(all_scores, target_col=0)
    return compute_metrics(ranks, ks)

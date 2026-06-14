"""Ranking losses — the second axis of the benchmark.

Each loss consumes pre-computed scores so it stays orthogonal to the model and the
negative sampler:

* ``pos_score``  (B, L)        — score of the ground-truth item at each position.
* ``neg_score``  (B, L, n_neg) — scores of sampled negatives.
* ``mask``       (B, L) bool   — which positions actually carry a label (non-pad /
                                 masked positions); everything else is ignored.

The losses differ in what signal they extract from the same scores:

* ``bce``             — point-wise: push σ(pos)→1 and σ(neg)→0 independently. The
                        original SASRec objective (with a single negative).
* ``bpr``             — pair-wise: maximise σ(pos − neg); only the *gap* matters.
* ``sampled_softmax`` — list-wise: cross-entropy over [pos, negs]; the pos must win
                        the softmax against the sampled candidates.
* ``full_softmax``    — list-wise over the entire catalogue (no sampling); the exact
                        objective the others approximate, feasible on small catalogues.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(per_position: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average a (B, L) loss over valid positions only."""
    mask = mask.float()
    denom = mask.sum().clamp(min=1.0)
    return (per_position * mask).sum() / denom


def bce_loss(pos_score: torch.Tensor, neg_score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy on (positive, one negative) — original SASRec loss."""
    neg = neg_score[..., 0]  # a single negative per position
    pos_term = F.binary_cross_entropy_with_logits(
        pos_score, torch.ones_like(pos_score), reduction="none"
    )
    neg_term = F.binary_cross_entropy_with_logits(
        neg, torch.zeros_like(neg), reduction="none"
    )
    return _masked_mean(pos_term + neg_term, mask)


def bpr_loss(pos_score: torch.Tensor, neg_score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking: -log σ(pos - neg), averaged over negatives."""
    diff = pos_score.unsqueeze(-1) - neg_score          # (B, L, n_neg)
    per_neg = -F.logsigmoid(diff)
    per_position = per_neg.mean(dim=-1)                  # average over negatives
    return _masked_mean(per_position, mask)


def sampled_softmax_loss(
    pos_score: torch.Tensor, neg_score: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy over [pos, neg_1..neg_K]; the positive is class 0."""
    logits = torch.cat([pos_score.unsqueeze(-1), neg_score], dim=-1)  # (B, L, 1 + K)
    log_probs = F.log_softmax(logits, dim=-1)
    per_position = -log_probs[..., 0]                    # -log p(positive)
    return _masked_mean(per_position, mask)


def full_softmax_loss(
    logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy over the full catalogue. ``logits``: (B, L, V), ``labels``: (B, L)."""
    v = logits.size(-1)
    flat_logits = logits.reshape(-1, v)
    flat_labels = labels.reshape(-1)
    per_position = F.cross_entropy(flat_logits, flat_labels, reduction="none")
    return _masked_mean(per_position.view_as(mask), mask)


LOSSES = {
    "bce": bce_loss,
    "bpr": bpr_loss,
    "sampled_softmax": sampled_softmax_loss,
}


def get_loss(name: str):
    """Look up a score-based loss by name (full_softmax is handled separately)."""
    try:
        return LOSSES[name.lower()]
    except KeyError:
        raise ValueError(f"unknown loss {name!r}; choices: {list(LOSSES)} or 'full_softmax'")

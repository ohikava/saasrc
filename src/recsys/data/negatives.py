"""Negative samplers — the first axis of the benchmark.

All samplers share one interface so the loss code stays agnostic::

    neg = sampler(positives, n_neg)   # positives: (B, L) long, 0 = padding
                                      # returns:  (B, L, n_neg) long

A returned negative is never equal to the positive at the same position. Padding
positions (positive == 0) get arbitrary negatives; the loss masks them out anyway.

Three strategies:

* ``uniform``     — every item equally likely. Simple, unbiased, but wastes
                    capacity on items the model already ranks low.
* ``popularity``  — sample ``p(i) ∝ count(i) ** alpha``. Harder negatives (popular
                    items are plausible), closer to the test-time candidate
                    distribution; ``alpha`` interpolates uniform (0) ↔ raw pop (1).
* ``in-batch``    — reuse the other sequences' positive items in the same batch as
                    negatives. Zero sampling cost, implicitly popularity-weighted by
                    batch composition; the workhorse of large-scale retrieval.
"""
from __future__ import annotations

import torch


class NegativeSampler:
    """Base class. Subclasses implement :meth:`sample`."""

    def __init__(self, num_items: int) -> None:
        self.num_items = num_items

    def __call__(self, positives: torch.Tensor, n_neg: int) -> torch.Tensor:
        neg = self.sample(positives, n_neg)
        return self._resolve_collisions(positives, neg, n_neg)

    def sample(self, positives: torch.Tensor, n_neg: int) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def _candidate(self, shape, device) -> torch.Tensor:  # pragma: no cover
        """Draw a fresh batch of candidate ids — used to patch collisions."""
        raise NotImplementedError

    def _resolve_collisions(
        self, positives: torch.Tensor, neg: torch.Tensor, n_neg: int, max_tries: int = 10
    ) -> torch.Tensor:
        """Redraw any negative that collides with its position's positive."""
        pos = positives.unsqueeze(-1)  # (B, L, 1)
        for _ in range(max_tries):
            clash = (neg == pos) & (pos != 0)
            if not clash.any():
                break
            replacement = self._candidate(neg.shape, neg.device)
            neg = torch.where(clash, replacement, neg)
        return neg


class UniformSampler(NegativeSampler):
    def sample(self, positives: torch.Tensor, n_neg: int) -> torch.Tensor:
        shape = (*positives.shape, n_neg)
        return self._candidate(shape, positives.device)

    def _candidate(self, shape, device) -> torch.Tensor:
        # ids in [1, num_items]; 0 is padding and never sampled.
        return torch.randint(1, self.num_items + 1, shape, device=device)


class PopularitySampler(NegativeSampler):
    """Sample ``p(i) ∝ count(i) ** alpha``."""

    def __init__(self, num_items: int, item_pop, alpha: float = 0.75) -> None:
        super().__init__(num_items)
        self.alpha = alpha
        weights = torch.as_tensor(item_pop, dtype=torch.float64).clone()
        weights[0] = 0.0  # padding id never sampled
        weights = weights.clamp(min=0) ** alpha
        self.weights = (weights / weights.sum()).float()  # (num_items + 1,)

    def sample(self, positives: torch.Tensor, n_neg: int) -> torch.Tensor:
        shape = (*positives.shape, n_neg)
        return self._candidate(shape, positives.device)

    def _candidate(self, shape, device) -> torch.Tensor:
        n = int(torch.tensor(shape).prod())
        # multinomial runs on CPU for portability (MPS lacks it), then moves.
        flat = torch.multinomial(self.weights, n, replacement=True)
        return flat.view(shape).to(device)


class InBatchSampler(NegativeSampler):
    """Negatives drawn from the pool of positive items present in the batch."""

    def sample(self, positives: torch.Tensor, n_neg: int) -> torch.Tensor:
        pool = positives[positives != 0].reshape(-1)
        if pool.numel() == 0:  # all-padding batch (shouldn't happen in practice)
            return torch.zeros((*positives.shape, n_neg), dtype=torch.long, device=positives.device)
        self._pool = pool
        shape = (*positives.shape, n_neg)
        return self._candidate(shape, positives.device)

    def _candidate(self, shape, device) -> torch.Tensor:
        n = int(torch.tensor(shape).prod())
        idx = torch.randint(0, self._pool.numel(), (n,), device=self._pool.device)
        return self._pool[idx].view(shape).to(device)


def build_sampler(name: str, num_items: int, item_pop=None, alpha: float = 0.75) -> NegativeSampler:
    """Factory used by training/benchmark code."""
    name = name.lower()
    if name == "uniform":
        return UniformSampler(num_items)
    if name == "popularity":
        if item_pop is None:
            raise ValueError("popularity sampler needs item_pop")
        return PopularitySampler(num_items, item_pop, alpha)
    if name in ("in-batch", "in_batch", "inbatch"):
        return InBatchSampler(num_items)
    raise ValueError(f"unknown negative sampler {name!r}")

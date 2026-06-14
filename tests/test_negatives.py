import numpy as np
import torch

from recsys.data.negatives import build_sampler


def test_uniform_excludes_positive_and_padding():
    torch.manual_seed(0)
    sampler = build_sampler("uniform", num_items=20)
    pos = torch.randint(1, 21, (8, 10))
    neg = sampler(pos, n_neg=5)
    assert neg.shape == (8, 10, 5)
    assert (neg != pos.unsqueeze(-1)).all()  # never equals its own positive
    assert (neg >= 1).all() and (neg <= 20).all()  # padding id 0 never sampled


def test_popularity_follows_frequency():
    torch.manual_seed(0)
    num_items = 5
    # item 1 is overwhelmingly popular; alpha=1 -> sampled far more often.
    item_pop = np.array([0, 1000, 1, 1, 1, 1], dtype=np.int64)
    sampler = build_sampler("popularity", num_items, item_pop=item_pop, alpha=1.0)
    pos = torch.full((200, 50), 3)  # positive=3 so it is excluded
    neg = sampler(pos, n_neg=1).flatten()
    counts = torch.bincount(neg, minlength=num_items + 1)
    assert counts[1] > counts[2] * 10  # item 1 dominates
    assert counts[3] == 0  # excluded positive


def test_in_batch_draws_from_batch_positives():
    torch.manual_seed(0)
    sampler = build_sampler("in-batch", num_items=1000)
    pos = torch.tensor([[7, 8, 9], [10, 11, 12]])
    neg = sampler(pos, n_neg=4)
    pool = set(pos.flatten().tolist())
    assert set(neg.flatten().tolist()) <= pool  # only batch items used
    assert (neg != pos.unsqueeze(-1)).all()

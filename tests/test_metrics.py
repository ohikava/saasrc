import numpy as np

from recsys.metrics import compute_metrics, mrr, ndcg, ranks_from_scores, hit_rate


def test_ranks_from_scores():
    # column 0 is the positive; counts strictly-higher candidates + 1.
    scores = np.array(
        [
            [5.0, 1.0, 2.0],  # positive is top -> rank 1
            [1.0, 9.0, 2.0],  # two higher -> rank 3
            [1.0, 1.0, 0.0],  # one tie (not strictly higher) -> rank 1
        ]
    )
    assert list(ranks_from_scores(scores)) == [1, 3, 1]


def test_metric_closed_forms():
    ranks = np.array([1, 2, 11])
    assert hit_rate(ranks, 10) == 2 / 3            # ranks 1 and 2 hit @10, 11 misses
    assert mrr(ranks) == np.mean([1.0, 0.5, 1 / 11])
    # NDCG@10: 1/log2(2) + 1/log2(3) + 0, averaged.
    expected = (1.0 / np.log2(2) + 1.0 / np.log2(3) + 0.0) / 3
    assert abs(ndcg(ranks, 10) - expected) < 1e-12


def test_perfect_and_bundle():
    ranks = np.ones(50, dtype=int)
    m = compute_metrics(ranks, ks=(5, 10))
    assert m["HR@10"] == 1.0 and m["NDCG@10"] == 1.0 and m["MRR"] == 1.0
    assert set(m) == {"HR@5", "NDCG@5", "HR@10", "NDCG@10", "MRR"}

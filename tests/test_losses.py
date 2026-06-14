import torch

from recsys.losses import bce_loss, bpr_loss, full_softmax_loss, get_loss, sampled_softmax_loss


def _scores(pos_val, neg_val, shape=(2, 3), n_neg=4):
    pos = torch.full(shape, float(pos_val), requires_grad=True)
    neg = torch.full((*shape, n_neg), float(neg_val), requires_grad=True)
    mask = torch.ones(shape, dtype=torch.bool)
    return pos, neg, mask


def test_ranking_losses_prefer_higher_positive():
    # A larger positive-vs-negative gap must lower every ranking loss.
    for loss in (bpr_loss, sampled_softmax_loss, bce_loss):
        good = loss(*_scores(5.0, -5.0))
        bad = loss(*_scores(-5.0, 5.0))
        assert good < bad, loss.__name__


def test_losses_are_scalar_and_differentiable():
    pos, neg, mask = _scores(1.0, 0.0)
    for loss in (bpr_loss, sampled_softmax_loss, bce_loss):
        out = loss(pos, neg, mask)
        assert out.ndim == 0
        out.backward(retain_graph=True)
        assert pos.grad is not None
        pos.grad = None


def test_mask_excludes_padding_positions():
    # Garbage scores at masked-out positions must not affect the loss.
    pos = torch.tensor([[2.0, 99.0]])
    neg = torch.tensor([[[-2.0], [99.0]]])
    mask_all = torch.tensor([[True, True]])
    mask_first = torch.tensor([[True, False]])
    assert bpr_loss(pos, neg, mask_first) < bpr_loss(pos, neg, mask_all)


def test_full_softmax_matches_cross_entropy():
    logits = torch.randn(2, 3, 7)
    labels = torch.randint(1, 7, (2, 3))
    mask = torch.ones(2, 3, dtype=torch.bool)
    loss = full_softmax_loss(logits, labels, mask)
    manual = torch.nn.functional.cross_entropy(logits.reshape(-1, 7), labels.reshape(-1))
    assert torch.allclose(loss, manual, atol=1e-6)


def test_get_loss_lookup():
    assert get_loss("bpr") is bpr_loss
    try:
        get_loss("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")

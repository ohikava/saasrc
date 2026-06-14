import torch

from recsys.models import build_model
from recsys.models.bert4rec import Bert4Rec
from recsys.models.sasrec import SASRec


def _cfg(name, **over):
    cfg = {
        "model": {"name": name, "d_model": 16, "n_blocks": 2, "n_heads": 2, "dropout": 0.0},
        "data": {"maxlen": 12},
        "num_items": 50,
    }
    cfg["model"].update(over)
    return cfg


def test_forward_and_predict_shapes():
    model = SASRec(num_items=50, maxlen=12, d_model=16, n_blocks=2, n_heads=2)
    tokens = torch.randint(1, 51, (4, 12))
    assert model(tokens).shape == (4, 12, 16)
    cand = torch.randint(1, 51, (4, 101))
    assert model.predict(tokens, cand).shape == (4, 101)


def test_sasrec_is_causal():
    # Changing a future token must not alter past positions' representations.
    torch.manual_seed(0)
    model = SASRec(num_items=50, maxlen=8, d_model=16, n_blocks=2, n_heads=2, dropout=0.0).eval()
    tokens = torch.randint(1, 51, (1, 8))
    with torch.no_grad():
        h1 = model(tokens)
        changed = tokens.clone()
        changed[0, -1] = (changed[0, -1] % 50) + 1
        h2 = model(changed)
    assert torch.allclose(h1[:, :-1], h2[:, :-1], atol=1e-6)  # past unchanged
    assert not torch.allclose(h1[:, -1], h2[:, -1])           # the edited position moved


def test_bert4rec_is_bidirectional():
    # Without a causal mask, editing the last token changes earlier positions too.
    torch.manual_seed(0)
    model = Bert4Rec(num_items=50, maxlen=8, d_model=16, n_blocks=2, n_heads=2, dropout=0.0).eval()
    tokens = torch.randint(1, 51, (1, 8))
    with torch.no_grad():
        h1 = model(tokens)
        changed = tokens.clone()
        changed[0, -1] = (changed[0, -1] % 50) + 1
        h2 = model(changed)
    assert not torch.allclose(h1[:, 0], h2[:, 0], atol=1e-6)


def test_apply_mask_marks_positions():
    model = Bert4Rec(num_items=50, maxlen=8, d_model=16, mask_prob=0.5)
    tokens = torch.randint(1, 51, (4, 8))
    corrupted, labels = model.apply_mask(tokens)
    masked = labels != 0
    assert masked.any(dim=1).all()                       # every row has a label
    assert (corrupted[masked] == model.mask_id).all()    # masked inputs are [MASK]
    assert (labels[masked] == tokens[masked]).all()      # labels recover originals


def test_padding_embedding_stays_zero():
    model = build_model(_cfg("sasrec"))
    assert torch.all(model.item_emb.weight[0] == 0)
    tokens = torch.zeros(2, 12, dtype=torch.long)  # all padding
    out = model(tokens)
    assert torch.isfinite(out).all()  # no NaN from fully-masked attention rows

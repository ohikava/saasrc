"""Config-driven training loop for SASRec / Bert4Rec.

One loop serves both architectures and every (negative sampler × loss) cell of the
benchmark. The model produces hidden states; the negative sampler produces
candidates; the loss turns scores into a scalar. Swapping any axis is a config
change, never a code change.

Usage::

    python -m recsys.train --config configs/sasrec_ml1m.yaml
    python -m recsys.train --config configs/sasrec_ml1m.yaml --epochs 2 --smoke
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from recsys.data.dataset import EvalDataset, SeqDataset
from recsys.data.download import load_processed
from recsys.data.negatives import build_sampler
from recsys.eval import evaluate
from recsys.losses import full_softmax_loss, get_loss
from recsys.models import build_model
from recsys.utils import REPO_ROOT, count_params, get_device, load_config, seed_everything


def _score_batch(model, hidden, pos, neg):
    """Dot-product scores for positives (B, L) and negatives (B, L, K)."""
    pos_emb = model.item_embeddings(pos)             # (B, L, D)
    neg_emb = model.item_embeddings(neg)             # (B, L, K, D)
    pos_score = (hidden * pos_emb).sum(-1)           # (B, L)
    neg_score = (hidden.unsqueeze(2) * neg_emb).sum(-1)  # (B, L, K)
    return pos_score, neg_score


def compute_loss(model, batch, sampler, loss_name, loss_fn, n_neg, device):
    """Forward + loss for one batch, dispatching on task and loss type."""
    if model.task == "causal":
        tokens, labels = batch
        tokens, labels = tokens.to(device), labels.to(device)
    else:  # masked (Bert4Rec): corrupt the input, reconstruct masked positions
        tokens = batch.to(device)
        tokens, labels = model.apply_mask(tokens)

    mask = labels != 0
    hidden = model(tokens)

    if loss_name == "full_softmax":
        logits = model.all_item_logits(hidden)
        return full_softmax_loss(logits, labels, mask)

    neg = sampler(labels, n_neg)                     # (B, L, n_neg)
    pos_score, neg_score = _score_batch(model, hidden, labels, neg)
    return loss_fn(pos_score, neg_score, mask)


def train(cfg: dict, smoke: bool = False) -> dict:
    """Train one configuration; return best-validation and test metrics."""
    tr, dcfg = cfg["train"], cfg["data"]
    seed_everything(tr["seed"])
    device = get_device(tr.get("device", "auto"))

    data = load_processed(dcfg["dataset"])
    cfg["num_items"] = data["num_items"]
    user_seqs = data["user_seqs"]

    model = build_model(cfg).to(device)
    task = model.task
    print(f"model={cfg['model']['name']} params={count_params(model):,} device={device}")

    train_ds = SeqDataset(user_seqs, dcfg["maxlen"], task)
    mask_id = getattr(model, "mask_id", None)
    valid_ds = EvalDataset(user_seqs, dcfg["maxlen"], "valid", task, mask_id)
    test_ds = EvalDataset(user_seqs, dcfg["maxlen"], "test", task, mask_id)
    loader = DataLoader(train_ds, batch_size=dcfg["batch_size"], shuffle=True, drop_last=True)

    sampler = build_sampler(
        cfg["negatives"]["name"], data["num_items"],
        item_pop=data["item_pop"], alpha=cfg["negatives"].get("alpha", 0.75),
    )
    loss_name = cfg["loss"]["name"]
    loss_fn = None if loss_name == "full_softmax" else get_loss(loss_name)
    n_neg = tr.get("n_neg", 1)

    opt = torch.optim.Adam(
        model.parameters(), lr=tr["lr"], betas=(0.9, 0.98),
        weight_decay=tr.get("weight_decay", 0.0),
    )

    ecfg = cfg.get("eval", {})
    ks = tuple(ecfg.get("ks", [5, 10]))
    eval_kwargs = dict(num_items=data["num_items"], device=device,
                       n_neg=ecfg.get("n_neg", 100), ks=ks, seed=tr["seed"])

    epochs = tr["epochs"]
    eval_every = 1 if smoke else tr.get("eval_every", 20)
    patience = tr.get("patience", 20)
    best_metric, best_state, best_epoch, stale = -1.0, None, 0, 0
    monitor = f"NDCG@{max(ks)}"

    for epoch in range(1, epochs + 1):
        model.train()
        running, steps = 0.0, 0
        for batch in loader:
            opt.zero_grad()
            loss = compute_loss(model, batch, sampler, loss_name, loss_fn, n_neg, device)
            loss.backward()
            opt.step()
            running += loss.item()
            steps += 1
            if smoke and steps >= 20:
                break
        avg = running / max(steps, 1)

        if epoch % eval_every == 0 or epoch == epochs:
            val = evaluate(model, valid_ds, **eval_kwargs)
            print(f"epoch {epoch:3d} loss {avg:.4f} "
                  + " ".join(f"{k} {v:.4f}" for k, v in val.items()))
            if val[monitor] > best_metric:
                best_metric, best_epoch = val[monitor], epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += eval_every
                if stale >= patience and not smoke:
                    print(f"early stop at epoch {epoch} (best {monitor}={best_metric:.4f})")
                    break
        else:
            print(f"epoch {epoch:3d} loss {avg:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = evaluate(model, valid_ds, **eval_kwargs)
    test_metrics = evaluate(model, test_ds, **eval_kwargs)
    print("best epoch", best_epoch)
    print("valid", {k: round(v, 4) for k, v in val_metrics.items()})
    print("test ", {k: round(v, 4) for k, v in test_metrics.items()})
    return {"best_epoch": best_epoch, "valid": val_metrics, "test": test_metrics}


def apply_overrides(cfg: dict, args) -> dict:
    cfg = copy.deepcopy(cfg)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.loss is not None:
        cfg["loss"]["name"] = args.loss
    if args.negatives is not None:
        cfg["negatives"]["name"] = args.negatives
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--loss", default=None, help="override loss.name")
    parser.add_argument("--negatives", default=None, help="override negatives.name")
    parser.add_argument("--smoke", action="store_true", help="tiny run for a sanity check")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    cfg = apply_overrides(cfg, args)
    if args.smoke:
        cfg["train"]["epochs"] = cfg["train"]["epochs"] if args.epochs else 2
    train(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()

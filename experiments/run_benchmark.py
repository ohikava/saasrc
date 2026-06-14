"""Run the negative-sampling x ranking-loss grid and render the comparison page.

Trains the same SASRec architecture once per (sampler, loss) cell, holding seed,
data split and evaluation fixed, so the resulting table isolates the effect of the
two axes. Writes per-cell JSON to ``results/`` and a markdown table to
``docs/benchmarks.md``.

Usage::

    python experiments/run_benchmark.py --config configs/benchmark.yaml
    python experiments/run_benchmark.py --config configs/benchmark.yaml --epochs 1 --smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

# Make ``src`` importable when run as a script.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from recsys.train import train  # noqa: E402
from recsys.utils import load_config  # noqa: E402

RESULTS_DIR = REPO / "results"
DOCS = REPO / "docs" / "benchmarks.md"


def build_cell_config(base: dict, neg: str, loss: str, epochs: int, n_neg_ranking: int) -> dict:
    """Clone the base config and set the two axes for one grid cell."""
    cfg = copy.deepcopy(base)
    cfg["negatives"]["name"] = neg
    cfg["loss"]["name"] = loss
    cfg["train"]["epochs"] = epochs
    cfg["train"]["n_neg"] = 1 if loss == "bce" else n_neg_ranking
    return cfg


COLS = ["HR@10", "NDCG@10", "HR@5", "NDCG@5", "MRR"]


def _group_means(rows: list[dict], axis: str, metric: str) -> dict[str, float]:
    """Mean of ``metric`` over each value of ``axis`` (e.g. per loss / per sampler)."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r[axis], []).append(r["test"][metric])
    return {k: sum(v) / len(v) for k, v in by.items()}


def _summary(rows: list[dict]) -> list[str]:
    """Auto-derived takeaways: best cell, best loss, best sampler (by NDCG@10)."""
    best = max(rows, key=lambda r: r["test"]["NDCG@10"])
    loss_means = _group_means(rows, "loss", "NDCG@10")
    neg_means = _group_means(rows, "negatives", "NDCG@10")
    best_loss = max(loss_means, key=loss_means.get)
    best_neg = max(neg_means, key=neg_means.get)
    fmt = lambda d: ", ".join(f"`{k}` {v:.4f}" for k, v in sorted(d.items(), key=lambda x: -x[1]))
    return [
        "## Summary (auto-derived)",
        "",
        f"- **Best cell:** `{best['negatives']}` + `{best['loss']}` — "
        f"NDCG@10 {best['test']['NDCG@10']:.4f}, HR@10 {best['test']['HR@10']:.4f}.",
        f"- **Best loss** (mean NDCG@10 over samplers): `{best_loss}` — {fmt(loss_means)}.",
        f"- **Best negatives** (mean NDCG@10 over losses): `{best_neg}` — {fmt(neg_means)}.",
        "",
    ]


def render_table(rows: list[dict], smoke: bool) -> str:
    """Render results as a markdown table, bolding the best value per metric column."""
    note = " *(smoke run — not converged, illustrative only)*" if smoke else ""
    best_val = {c: max(r["test"][c] for r in rows) for c in COLS}

    def cell(r: dict, c: str) -> str:
        v = r["test"][c]
        return f"**{v:.4f}**" if v == best_val[c] else f"{v:.4f}"

    lines = [
        "# Benchmark: negatives x losses (SASRec, MovieLens-1M)",
        "",
        f"Test set, leave-one-out, ranked against 100 sampled negatives.{note}",
        "",
        "| Negatives | Loss | HR@10 | NDCG@10 | HR@5 | NDCG@5 | MRR | best epoch |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        cells = " | ".join(cell(r, c) for c in COLS)
        lines.append(f"| {r['negatives']} | {r['loss']} | {cells} | {r['best_epoch']} |")

    lines += [""]
    if not smoke:
        lines += _summary(rows)
    lines += [
        "## How to read this",
        "",
        "- **Negatives** controls *which* items the loss contrasts the positive "
        "against: `uniform` (easy, unbiased), `popularity` (harder, biased toward "
        "frequent items), `in-batch` (free, popularity-shaped by the batch).",
        "- **Loss** controls *how* the contrast is scored: `bce` (point-wise, 1 "
        "negative), `bpr` (pair-wise gap), `sampled_softmax` (list-wise over the "
        "sampled candidates).",
        "- Same architecture, seed, split and evaluation across every row — "
        "differences come only from these two axes.",
        "",
        "**Caveat — sampler vs. evaluation distribution.** Here evaluation ranks the "
        "positive against *uniformly* sampled negatives, so a model trained on uniform "
        "negatives is matched to the test distribution and tends to win; `popularity` / "
        "`in-batch` push the model to over-penalise popular items, which costs accuracy "
        "under this metric. The right sampler depends on the serving/eval distribution — "
        "the benchmark exists to make that trade-off measurable, not to crown a universal "
        "winner.",
        "",
        f"Regenerate with `python experiments/run_benchmark.py --config "
        f"configs/benchmark.yaml{' --smoke --epochs 1' if smoke else ''}` "
        "(add `--render-only` to rebuild this page from saved `results/*.json`).",
        "",
    ]
    return "\n".join(lines)


def load_saved_rows(negatives: list[str], losses: list[str], tag: str) -> list[dict]:
    """Reload finished cells from ``results/`` for --render-only."""
    rows = []
    for neg in negatives:
        for loss in losses:
            path = RESULTS_DIR / f"bench_{neg}_{loss}_{tag}.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
            else:
                print(f"[skip] missing {path.name}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="override grid epochs")
    parser.add_argument("--smoke", action="store_true", help="tiny runs to validate plumbing")
    parser.add_argument("--negatives", nargs="*", default=None, help="subset of samplers")
    parser.add_argument("--losses", nargs="*", default=None, help="subset of losses")
    parser.add_argument("--render-only", action="store_true",
                        help="rebuild docs/benchmarks.md from saved results/*.json (no training)")
    args = parser.parse_args()

    spec = load_config(REPO / args.config)
    base = load_config(REPO / spec["base_config"])
    epochs = args.epochs if args.epochs is not None else spec["epochs"]
    negatives = args.negatives or spec["negatives"]
    losses = args.losses or spec["losses"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS.parent.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        tag = "smoke" if args.smoke else "full"
        rows = load_saved_rows(negatives, losses, tag)
        DOCS.write_text(render_table(rows, args.smoke))
        print(f"[wrote] {DOCS} from {len(rows)} saved cells")
        return

    rows: list[dict] = []
    for neg in negatives:
        for loss in losses:
            print(f"\n=== negatives={neg} loss={loss} epochs={epochs} ===")
            cfg = build_cell_config(base, neg, loss, epochs, spec["n_neg_for_ranking"])
            result = train(cfg, smoke=args.smoke)
            row = {"negatives": neg, "loss": loss, **result}
            rows.append(row)
            tag = "smoke" if args.smoke else "full"
            with open(RESULTS_DIR / f"bench_{neg}_{loss}_{tag}.json", "w") as fh:
                json.dump(row, fh, indent=2)

    DOCS.write_text(render_table(rows, args.smoke))
    print(f"\n[wrote] {DOCS}")


if __name__ == "__main__":
    main()

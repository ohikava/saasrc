# SASRec & Bert4Rec from scratch — with a negatives × losses benchmark

Two sequential recommenders implemented in plain PyTorch (no RecBole, no
recommenders library, no `nn.TransformerEncoder` — attention is written by hand),
plus the part most repos skip: a controlled comparison of **negative sampling
strategies** and **ranking losses** on the same model and split.

- **SASRec** (Kang & McAuley, 2018) — a causal transformer trained next-item.
- **Bert4Rec** (Sun et al., 2019) — the same block without the causal mask, trained
  as a masked-LM (Cloze).
- **[The benchmark →](docs/benchmarks.md)** — `uniform` vs `popularity` vs
  `in-batch` negatives, crossed with `BPR` vs `sampled softmax` vs `BCE`, one row
  per cell, everything else held fixed.

Evaluation follows the papers: leave-one-out, the held-out item ranked against 100
sampled negatives, reported as HR@10 / NDCG@10 (and @5, MRR).

## Why this exists

Two things are easy to claim and hard to show: that you can build a model from
scratch, and that you understand the training-time choices around it. This repo is
the evidence. The architectures are small and readable; the benchmark page isolates
two design axes that usually get buried in a paper's appendix.

## Install

Requires Python 3.12 (PyTorch has no 3.13/3.14 wheels yet). Uses [`uv`](https://github.com/astral-sh/uv).

```bash
make venv          # .venv on python3.12
make install       # deps + editable install of the recsys package
```

Runs on CUDA, Apple MPS, or CPU automatically (`train.device: auto`).

## Quickstart

```bash
make test                              # 16 unit tests (~1s)
make data                              # download + preprocess MovieLens-1M
make smoke                             # 2-epoch sanity run of SASRec

# full reproduction runs (hours on CPU/MPS):
.venv/bin/python -m recsys.train --config configs/sasrec_ml1m.yaml
.venv/bin/python -m recsys.train --config configs/bert4rec_ml1m.yaml

# the headline artefact — the negatives × losses grid:
.venv/bin/python experiments/run_benchmark.py --config configs/benchmark.yaml
```

`--smoke` (1–2 epochs, 20 steps each) validates the whole pipeline in seconds; drop
it for real runs. `--render-only` rebuilds the benchmark page from saved
`results/*.json` without retraining.

**Current numbers** in [`docs/benchmarks.md`](docs/benchmarks.md) are a 50-epoch grid
(every cell still improving at the cap — 200 epochs lifts the absolutes). Best cell:
`uniform` + `sampled_softmax`, **HR@10 0.815 / NDCG@10 0.612** — at/above the paper's
SASRec while changing only the loss. Headline reads:

- **Loss** (mean NDCG@10): `sampled_softmax` 0.558 > `bpr` 0.537 > `bce` 0.531 — the
  list-wise loss sharpens ranking most.
- **Negatives** (mean NDCG@10): `uniform` 0.592 > `popularity` 0.542 > `in-batch` 0.492
  — under a *uniform*-negative eval, training on uniform negatives matches the test
  distribution (see the caveat on the benchmark page).

## Reproducing the paper numbers

| Model    | Dataset | config                      | paper HR@10 | paper NDCG@10 |
| -------- | ------- | --------------------------- | ----------- | ------------- |
| SASRec   | ML-1M   | `configs/sasrec_ml1m.yaml`  | ~0.82       | ~0.59         |
| Bert4Rec | ML-1M   | `configs/bert4rec_ml1m.yaml`| ~0.69       | ~0.48         |
| SASRec   | Beauty  | `configs/sasrec_beauty.yaml`| ~0.49       | ~0.34         |

Amazon Beauty ships as a ready loader + config but no trained numbers; check the
download URL first (`--url`), Amazon re-hosts these files periodically.

## How it fits together

```
src/recsys/
  data/
    download.py    ML-1M / Amazon Beauty -> contiguous, time-ordered sequences
    dataset.py     leave-one-out split, left-padding, causal & masked tasks
    negatives.py   UniformSampler · PopularitySampler(alpha) · InBatchSampler
  models/
    layers.py      hand-written multi-head attention + pre-LN TransformerBlock
    sasrec.py      causal model
    bert4rec.py    bidirectional masked-LM (adds a [MASK] token)
  losses.py        bce · bpr · sampled_softmax · full_softmax
  metrics.py       HR@k · NDCG@k · MRR from leave-one-out ranks
  eval.py          sampled-100 evaluation
  train.py         one config-driven loop for both models and every grid cell
experiments/
  run_benchmark.py runs the 3×3 grid, writes results/ + docs/benchmarks.md
```

The design keeps the three concerns orthogonal: the **model** emits hidden states,
the **sampler** emits candidate negatives, the **loss** turns scores into a scalar.
Swapping any axis is a config edit, not a code change — which is exactly what makes
the benchmark a fair comparison.

### Design notes

- **One prediction position.** Sequences are left-padded so the answer is always
  the last column. SASRec reads the last real item; Bert4Rec appends a `[MASK]` and
  reads that. Both share `model.predict(tokens, candidates)`.
- **Weight tying.** Output scores reuse the input item-embedding table, so a score
  is a dot product between a sequence state and a candidate embedding.
- **Padding safety.** The padding embedding is pinned to zero and fully-masked
  attention rows are `nan_to_num`'d, so all-padding inputs don't poison the batch.
- **Deterministic eval.** Candidate negatives are sampled once with a fixed seed, so
  every config is judged against the same 100 distractors per user.

## Tests

```bash
make test
```

Covers: metric closed-forms against hand calculations; samplers excluding the
positive and popularity tracking frequency; **the causal mask not leaking the
future** (and Bert4Rec being bidirectional); masking marking the right positions;
and ranking losses preferring a higher-scored positive.

## References

- Kang & McAuley, *Self-Attentive Sequential Recommendation*, ICDM 2018.
- Sun et al., *BERT4Rec: Sequential Recommendation with Bidirectional Encoder
  Representations from Transformer*, CIKM 2019.
- Krichene & Rendle, *On Sampled Metrics for Item Recommendation*, KDD 2020 —
  why sampled-negative metrics can mislead (this repo reports them to match the
  papers; full-ranking is a natural extension).

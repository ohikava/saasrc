# Benchmark: negatives x losses (SASRec, MovieLens-1M)

Test set, leave-one-out, ranked against 100 sampled negatives.

| Negatives | Loss | HR@10 | NDCG@10 | HR@5 | NDCG@5 | MRR | best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| uniform | bce | 0.8089 | 0.5770 | 0.7056 | 0.5434 | 0.5124 | 50 |
| uniform | bpr | 0.8137 | 0.5864 | 0.7046 | 0.5507 | 0.5233 | 50 |
| uniform | sampled_softmax | **0.8146** | **0.6119** | **0.7207** | **0.5813** | **0.5561** | 50 |
| popularity | bce | 0.7682 | 0.5349 | 0.6579 | 0.4990 | 0.4712 | 50 |
| popularity | bpr | 0.7700 | 0.5333 | 0.6548 | 0.4956 | 0.4689 | 50 |
| popularity | sampled_softmax | 0.7666 | 0.5563 | 0.6675 | 0.5242 | 0.4995 | 50 |
| in-batch | bce | 0.7089 | 0.4800 | 0.5987 | 0.4441 | 0.4192 | 50 |
| in-batch | bpr | 0.7232 | 0.4901 | 0.6051 | 0.4519 | 0.4285 | 50 |
| in-batch | sampled_softmax | 0.7205 | 0.5053 | 0.6124 | 0.4702 | 0.4486 | 50 |

## Summary (auto-derived)

- **Best cell:** `uniform` + `sampled_softmax` — NDCG@10 0.6119, HR@10 0.8146.
- **Best loss** (mean NDCG@10 over samplers): `sampled_softmax` — `sampled_softmax` 0.5578, `bpr` 0.5366, `bce` 0.5306.
- **Best negatives** (mean NDCG@10 over losses): `uniform` — `uniform` 0.5918, `popularity` 0.5415, `in-batch` 0.4918.

## How to read this

- **Negatives** controls *which* items the loss contrasts the positive against: `uniform` (easy, unbiased), `popularity` (harder, biased toward frequent items), `in-batch` (free, popularity-shaped by the batch).
- **Loss** controls *how* the contrast is scored: `bce` (point-wise, 1 negative), `bpr` (pair-wise gap), `sampled_softmax` (list-wise over the sampled candidates).
- Same architecture, seed, split and evaluation across every row — differences come only from these two axes.

**Caveat — sampler vs. evaluation distribution.** Here evaluation ranks the positive against *uniformly* sampled negatives, so a model trained on uniform negatives is matched to the test distribution and tends to win; `popularity` / `in-batch` push the model to over-penalise popular items, which costs accuracy under this metric. The right sampler depends on the serving/eval distribution — the benchmark exists to make that trade-off measurable, not to crown a universal winner.

Regenerate with `python experiments/run_benchmark.py --config configs/benchmark.yaml` (add `--render-only` to rebuild this page from saved `results/*.json`).

# Saved English test run

The [experiment](../README.md) asks whether Llama gives higher confidence to predicted replies that are closer to the replies people actually wrote. The saved run from **2 December 2026** covers all **650** test records. It pairs each predicted reply with the recorded reply, measures their embedding similarity with Qwen, and compares that similarity with Llama's confidence score.

The result is a small positive association: Spearman's **rho = 0.1056**, with a two-sided **p = 0.0070**. Mean similarity rises from **0.570** in the lowest confidence group to **0.606** in the highest. The [experiment README](../README.md) explains the prediction, confidence, and comparison steps.

## Files

All four outputs from this run are in [`test-run-2026-12-02/`](test-run-2026-12-02/). Each JSONL file has one row for every source index from **0 through 649**.

| File | What it contains |
| --- | --- |
| [`full_generation.jsonl`](test-run-2026-12-02/full_generation.jsonl) | Predicted reply, recorded reply, confidence, and five confidence-label probabilities for each record |
| [`full_scored.jsonl`](test-run-2026-12-02/full_scored.jsonl) | The same rows after Qwen embedding similarity was added |
| [`full_scores.jsonl`](test-run-2026-12-02/full_scores.jsonl) | Source index, confidence, similarity, and label probabilities, without the reply text |
| [`full_summary.json`](test-run-2026-12-02/full_summary.json) | Sample size, Spearman correlation and p-value, dataset fingerprint, model IDs, and run settings |

The final cell of the [evaluation notebook](../notebooks/02_embedding_similarity_and_evaluation.ipynb) produces the numeric scores and summary from the scored rows. A new execution of the two notebooks writes its own four files to `runs/<run_id>/` in the runner's mounted Drive. The same `run_id` is used in both notebooks so the embedding stage reads the generation file from that run.

## File fingerprints

SHA-256 checksums for the four files in `test-run-2026-12-02/`:

```text
4e72309f53fdc625a2056d7092e4922758d52eb1bf5bd61067173fb9085b5d08  full_generation.jsonl
c8dbe7b64c5b442b8be1a76421899c4114bc2950ed43b7bd6a897878916b88f8  full_scored.jsonl
d0140ffab1642c5582589c140b980e5c98d6e2281102a5879cf1564a20b5829d  full_scores.jsonl
5d9806f459c9944d71890c74e8eb2b0227de5f3459e7d3d4292c130e7cdb668c  full_summary.json
```

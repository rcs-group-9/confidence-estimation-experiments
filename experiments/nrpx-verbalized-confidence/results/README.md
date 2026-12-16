# Saved NRP-X English test run

The [experiment](../README.md) applies the English verbalized-confidence procedure to the public NRP-X dataset. Its completed **16 December 2026** run covers **1,000** source indices, from 0 to 999. Spearman's **rho = −0.0996** (two-sided **p = 0.0016**) indicates a small negative association between Llama's confidence and Qwen embedding similarity to the person's recorded reply.

## Files

The five files below are in [`test-run-2026-12-16/`](test-run-2026-12-16/). They are the saved result of this experiment, rather than a template for a new run. A new execution writes to `runs/<run_id>/` in the runner's own Drive.

| File | Contents |
| --- | --- |
| [`run_manifest.json`](test-run-2026-12-16/run_manifest.json) | Pinned dataset URL and fingerprint, model names, prompt policy, generation settings, and score definitions |
| [`nrpx_generation.jsonl`](test-run-2026-12-16/nrpx_generation.jsonl) | One generated reply, verbalized confidence, and five label probabilities for every source index |
| [`nrpx_scored.jsonl`](test-run-2026-12-16/nrpx_scored.jsonl) | The generation rows with the matching recorded reply and embedding similarity added |
| [`nrpx_scores.jsonl`](test-run-2026-12-16/nrpx_scores.jsonl) | Source index and numeric confidence, similarity, and label probabilities, without reply text |
| [`nrpx_summary.json`](test-run-2026-12-16/nrpx_summary.json) | Aggregate correlation, p-value, means, confidence groups, settings, and recorded runtime versions |

The generation file does not include the recorded reply. The scoring stage reads that reply from the CSV only after prediction and confidence are complete. The numeric file is a projection of the scored rows; it lets readers inspect or recompute the reported result without reading the reply text. The [notebook](../notebooks/01_verbalized_confidence_and_similarity.ipynb) contains the generation, scoring, and summary steps.

## File fingerprints

SHA-256 checksums for the committed files:

```text
330e61b4214383ba9e360d2cfe5ed856cf8bba058000650eac68143d88f0a013  run_manifest.json
bf7bf03bcd14ad24f4f9c81b399faca106d4ad051f077bb3cd3e56b9fce61f85  nrpx_generation.jsonl
0c762f888819709171e2feedbdb7e07a198d7816ddb7bc0fbfd90468b31a0842  nrpx_scored.jsonl
0b8516bdb74e976cca955cd71c0e6dcd2d3131e24e745ffe4804b0212fed51ab  nrpx_scores.jsonl
ca0dcb10fcf8446adb8e9ea590c8927f92c4a8e74f0d733881921e21d6aa9d5a  nrpx_summary.json
```

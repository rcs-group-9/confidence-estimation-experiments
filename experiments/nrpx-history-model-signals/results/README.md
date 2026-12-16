# Saved NRP-X history and model signal comparison

The [experiment](../README.md) compares history features, fixed-reply Llama scores, their hybrid, two length measures, and saved verbalized confidence on the same **200 held-out NRP-X records**. The completed **16 December 2026** run gives the hybrid Spearman **rho = +0.2619** and the two-length-feature control **rho = +0.2950**. Its paired 95% bootstrap interval for hybrid minus length is **−0.1212 to +0.0661**. The additional hybrid features did not establish an improvement over the length control on this split.

## Completed-run files

All six files below are in [`test-run-2026-12-16/`](test-run-2026-12-16/). They are the saved result, not a template for a new run. The [notebook](../notebooks/01_history_model_signals.ipynb) writes a new execution into `runs/<run_id>/` in the runner's own Drive.

| File | Contents | Rows |
| --- | --- | ---: |
| [`signals_manifest.json`](test-run-2026-12-16/signals_manifest.json) | Input fingerprints, Llama model, deterministic history swap, fixed-reply scoring rule, seeds, and outcome | 1 object |
| [`fixed_reply_model_scores.jsonl`](test-run-2026-12-16/fixed_reply_model_scores.jsonl) | Mean log probability for each saved reply under real, absent, and swapped histories, plus token entropy and donor index | 1,000 |
| [`features.jsonl`](test-run-2026-12-16/features.jsonl) | The lexical, model-score, and length inputs for each source index; no recorded target reply or similarity | 1,000 |
| [`signals_results.json`](test-run-2026-12-16/signals_results.json) | Exact split indices, selected ridge settings, held-out correlations and fifth gaps, bootstrap intervals, and limits | 1 object |
| [`heldout_predictions.csv`](test-run-2026-12-16/heldout_predictions.csv) | Source index, observed Qwen similarity, saved verbalized confidence, and four fitted scores for every test row | 200 |
| [`heldout_comparison.png`](test-run-2026-12-16/heldout_comparison.png) | Chart of the five held-out Spearman correlations | 1 figure |

The first two JSONL files contain **features and model scores**, not the generated or recorded reply texts. The preceding NRP-X study holds the saved reply pairs and Qwen similarities used as inputs and outcomes here. The CSV includes the observed similarity on the test rows so a reviewer can recompute the displayed correlations from the exact records compared. The chart and aggregate report are derived from those same test rows.

The manifest and aggregate report use this study's repository name. Their split indices, model settings, and numeric results are unchanged from the completed run.

The saved chart uses “history only,” “model only,” and “hybrid” as short labels. Each of those fitted models **also includes the two length measures**, as the [experiment guide](../README.md) and JSON report specify. The notebook uses the full labels when drawing a new chart.

## File fingerprints

SHA-256 checksums for the committed outputs:

```text
20739909124f3531b35f7f00078e93872fc1386ba3b632899f5dd6e714b62a20  signals_manifest.json
234c06a6352bf9387d373da94181e5e814ab7cd44d0ca2530760329c25b4a0c3  fixed_reply_model_scores.jsonl
0b35771c9ee06f3b104644a0f61e1dc11c4e250a9c83cc0751522b48664a91eb  features.jsonl
3544e8069c5db223c317e37db593000c62dc067ac94409eaa877baad04ac9e4b  signals_results.json
235b420e260c5b04916f910203a0c8eb3ae47961d87236fd0e746e8a2ab894e3  heldout_predictions.csv
22c206d4966125c9f26ed67fc2b7d5f78595c1da6d8f3cea4f4e00bd22985714  heldout_comparison.png
```

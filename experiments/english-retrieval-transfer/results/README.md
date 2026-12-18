# Saved English retrieval-transfer result

The [experiment](../README.md) applies the fixed NRP-X history-retrieval rule to **650** saved English replies. It compares retrieval with the NRP-X-trained two-word-count control and the earlier English verbalized-confidence score. Retrieval reached Spearman's **rho = +0.3629**; length reached **+0.3441**. The paired difference is **+0.0188** (95% bootstrap interval **−0.0601 to +0.0932**). The English outcomes had already been examined in the initial study, so this is an exploratory transfer comparison.

## Completed-run files

The five files below are in [`test-run-2026-12-16/`](test-run-2026-12-16/). They are the saved result of the **16 December 2026** run. A new execution writes into a separate `runs/<run_id>/` folder in the runner's own Drive.

| File | Contents | Rows |
| --- | --- | ---: |
| [`english_retrieval_transfer_manifest.json`](test-run-2026-12-16/english_retrieval_transfer_manifest.json) | Input fingerprints, frozen retrieval settings, length-control description, bootstrap seed, and outcome | 1 object |
| [`english_retrieval_features.jsonl`](test-run-2026-12-16/english_retrieval_features.jsonl) | Retrieval score, two word counts, and number of history pairs available for every English source index | 650 |
| [`english_retrieval_transfer_results.json`](test-run-2026-12-16/english_retrieval_transfer_results.json) | Exact correlations, top-fifth comparisons, paired bootstrap interval, decision rule, and limits | 1 object |
| [`english_retrieval_predictions.csv`](test-run-2026-12-16/english_retrieval_predictions.csv) | Each source index with saved Qwen outcome, all three predictor scores, and the two word counts | 650 |
| [`english_retrieval_transfer.png`](test-run-2026-12-16/english_retrieval_transfer.png) | Chart of the three Spearman correlations on the same English rows | 1 figure |

The feature table contains no recorded human reply text. The English [saved reply pairs and Qwen outcomes](../../english-verbalized-confidence/results/README.md) come from the earlier experiment. The [NRP-X signal result](../../nrpx-history-model-signals/results/README.md) supplies the selected length-model penalty and development split. The row-level CSV permits independent recalculation of the three correlations.

The manifest and report identify the preceding study's committed `signals_results.json` by its SHA-256 fingerprint and record the **3,000** paired bootstrap resamples. The **650 feature rows, CSV values, figure, and all reported numeric findings are unchanged** from the completed run.

## File fingerprints

SHA-256 checksums for the committed outputs:

```text
f056e72952c7a80dabacec74f5c1e9b204d2903640b1db44c2024885ab38c566  english_retrieval_transfer_manifest.json
d6b51463f9284571bebca1daf2cf71ad8c801b877b45d63c873dc5d57666977a  english_retrieval_features.jsonl
37f9d255b100387e4d55df74c5f2083142943502d9a57324222ad66d44d6ffa6  english_retrieval_transfer_results.json
93e7c86a62637ee887297a75479bafe736f3e78715de5258c99766de1d175091  english_retrieval_predictions.csv
75ef1e29b98866fbf0f18a5281fc7d9b12e6ca1d29427bedfcfd914393d9eb15  english_retrieval_transfer.png
```

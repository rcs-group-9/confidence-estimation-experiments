# Saved NRP-X retrieval and agreement result

The [experiment](../README.md) scores all **1,000** saved NRP-X replies using retrieval from their three earlier post–reply examples and agreement with two new Llama samples. It compares those scores with the prior length control and verbalized confidence on the **same 200 previously viewed rows**. Retrieval's Spearman **rho = +0.3104**, versus **+0.2950** for length; the paired difference is **+0.0153** (95% interval **−0.1354 to +0.1696**). Sample agreement's rho is **−0.1242**. The comparison is exploratory.

## Completed-run files

The six files below are in [`test-run-2026-12-16/`](test-run-2026-12-16/). They are the saved result of the **16 December 2026** run. A new execution writes to `runs/<run_id>/` in the runner's own Drive, as described in the [notebook](../notebooks/01_retrieval_and_agreement.ipynb).

| File | Contents | Rows |
| --- | --- | ---: |
| [`retrieval_agreement_manifest.json`](test-run-2026-12-16/retrieval_agreement_manifest.json) | Input fingerprints, two model IDs, generation settings, score temperature, bootstrap seed, and comparison status | 1 object |
| [`additional_samples.jsonl`](test-run-2026-12-16/additional_samples.jsonl) | Two new Llama replies and their seeds for every source index | 1,000 rows, 2,000 replies |
| [`retrieval_agreement_features.jsonl`](test-run-2026-12-16/retrieval_agreement_features.jsonl) | Retrieval and sample-agreement scores, pairwise diagnostic, nearest-history similarities, and two word counts | 1,000 |
| [`retrieval_agreement_results.json`](test-run-2026-12-16/retrieval_agreement_results.json) | Exact 200 comparison indices, correlations, fifth gaps, paired intervals, length-adjusted diagnostics, and limits | 1 object |
| [`heldout_predictions.csv`](test-run-2026-12-16/heldout_predictions.csv) | Source index, observed Qwen similarity, saved verbalized and length scores, and the two new signals | 200 |
| [`heldout_comparison.png`](test-run-2026-12-16/heldout_comparison.png) | Chart of the four Spearman correlations on those 200 rows | 1 figure |

The new samples are generated from the earlier conversation and final post without the recorded target reply. The feature file contains numeric values only. The prior [NRP-X verbalized result](../../nrpx-verbalized-confidence/results/README.md) contains the original saved reply pairs and Qwen outcomes; the prior [signal comparison](../../nrpx-history-model-signals/results/README.md) provides the length predictions and the 200 indices reused here. The CSV places the four compared scores and the observed outcome on the same row for independent recalculation.

The manifest and report point to the current repository fingerprint for the preceding study's renamed result JSON. The split, generated samples, feature rows, predictions, and numeric findings from the completed retrieval run are unchanged.

## File fingerprints

SHA-256 checksums for the committed outputs:

```text
940925688b3905cea88f5075ecd7a495ca854c1882c229648e8ad7e3298277c7  retrieval_agreement_manifest.json
779c4ce4012614db36bbd24dff689ebca8347d149b981c4687434cfa46a78e97  additional_samples.jsonl
8b8ace0207f8804f2f1529431016534df2def3a98853705ab01895f240a25797  retrieval_agreement_features.jsonl
dff7c654e7cc8de838da2daa9cee7f03eb9ccc73f0f622842252cd68bfa97fe2  retrieval_agreement_results.json
48360d15006046a20ba46b082699f9d90d6ef21f58c2d1d48f5cd0ee54e822d5  heldout_predictions.csv
5924e179fb6d7f18ed6aab4a30ba008c9201382bda42c10e1af8ee07222f7a88  heldout_comparison.png
```

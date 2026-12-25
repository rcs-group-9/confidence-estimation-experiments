# Saved NRP-X hidden-state probe results

These files are the completed runs of 22, 23 and 25 December 2026 described in the [experiment README](../README.md). A new run writes to its own folder.

| File in [`test-run-2026-12-22/`](test-run-2026-12-22/) | Contents | Rows |
| --- | --- | ---: |
| [`evaluation_results.json`](test-run-2026-12-22/evaluation_results.json) | Correlations, PRR, bootstrap intervals, the handle check, and the comparison on the shared 200 rows | 1 object |
| [`out_of_fold_predictions.csv`](test-run-2026-12-22/out_of_fold_predictions.csv) | Inferred user, fold, saved Qwen similarity, and each method's held-out prediction for seed 0 | 1,000 |
| [`extraction_manifest.json`](test-run-2026-12-22/extraction_manifest.json) | Input fingerprints, model revisions, layer, pooling, and software versions | 1 object |

| File in [`english-transfer-2026-12-23/`](english-transfer-2026-12-23/) | Contents | Rows |
| --- | --- | ---: |
| [`english_transfer_results.json`](english-transfer-2026-12-23/english_transfer_results.json) | English results for both outcomes, the check without linked users, and the reply-only comparison on NRP-X | 1 object |
| [`english_transfer_predictions.csv`](english-transfer-2026-12-23/english_transfer_predictions.csv) | Saved Qwen similarity and each method's score | 650 |

| File in [`person-aware-2026-12-25/`](person-aware-2026-12-25/) | Contents | Rows |
| --- | --- | ---: |
| [`person_aware_results.json`](person-aware-2026-12-25/person_aware_results.json) | All methods on three outcomes, the writer and outsider comparison, and the check of training on one score and testing on the other | 1 object |
| [`person_aware_predictions.csv`](person-aware-2026-12-25/person_aware_predictions.csv) | Each method's held-out prediction for seed 0, trained on the outcome named in `trained_on` | 3,000 |
| [`extraction_manifest.json`](person-aware-2026-12-25/extraction_manifest.json) | Same manifest as the NRP-X run | 1 object |

The CSV files contain no post or reply text. `inferred_user` is a number assigned by this study, not a platform ID. For NRP-X, the README reports averages over five seeds, so correlations recomputed from the one-seed CSV differ slightly.

SHA-256 fingerprints:

```text
7329b53fd3198c711449abbf46dc93e443c0cf5b63379457969aa24bb40b0749  evaluation_results.json
ffe9031afc864598587b6cab5a8c8fe3ba634219c3f3e17e68964df38eb6cfff  extraction_manifest.json
071eb9735380f3e8eedaf39446b78bdb4f81433702ec38baa9395993aa37584d  out_of_fold_predictions.csv
835cdf1b408f1b6e426d9ab1f72df254c0f3baa3a918aeceb5ae2d3de843f8f1  english_transfer_predictions.csv
e8ac9bc9f9cf13333024ab74f1ee9aa751111347f9e1ae21d54e3fbe4a74f9e1  english_transfer_results.json
1889cb05a833a984cc4666f2851c63372537d3ea3f48246b3c3710769e9f8a41  person_aware_predictions.csv
a6e61f7241413b23bcbf70969fdc1ab2e9d4604055d42b95cc39005b26eaaf6c  person_aware_results.json
```

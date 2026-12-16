# History and model signals for NRP-X reply similarity

The preceding [NRP-X verbalized-confidence study](../nrpx-verbalized-confidence/README.md) asked Llama to write a reply to each final post and then rate its own confidence. On that set, higher confidence was weakly associated with *lower* embedding similarity to the person's recorded reply. This study asks a follow-up question: if we keep those same generated replies, can the earlier conversation and Llama's scores for the fixed reply give a better ranking of which predictions resemble the recorded responses?

The completed run uses **1,000 NRP-X English records**. It builds features for every saved prediction, trains small ridge models on **600** records, chooses regularization on **200** validation records, and compares the methods on the same **200 held-out records**. The hybrid model, which combines history and model scores with two length measures, reached **Spearman's rho = +0.262**. The two-length-feature control reached **+0.295**. Their paired bootstrap difference includes zero, so the additional features did not establish an improvement on this split. The run was completed on **16 December 2026**.

## The prediction and the data unit

Each row of [`dataset.english.csv`](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) is one conversation example: three earlier posts with the person's replies, then a final post requiring a new reply. The `authentic_reply` column contains what the person wrote to that final post. The preceding study generated one Llama reply per row and saved a confidence score and a Qwen embedding similarity to the recorded reply. This study reuses those saved outputs, so its **unit of analysis is a source row and its one final-post prediction**, not a person. The file has no verified person identifier; 1,000 records do not imply 1,000 distinct people.

The initial system message in each CSV prompt is a generic social-media instruction. As in the preceding NRP-X run, it is omitted when scoring the saved reply. Llama sees the three earlier post–reply pairs and the final post in the real-history condition. The recorded target reply is held aside from all feature construction and model scoring. It enters only as the reference used to calculate the saved Qwen similarity outcome.

```mermaid
flowchart LR
    A[Three earlier posts and replies] --> C[Saved Llama reply]
    B[Final post] --> C
    A --> D[History features and fixed-reply scores]
    B --> D
    C --> D
    D --> E[Predicted similarity]
    C --> F[Qwen comparison]
    G[Recorded reply, held aside] --> F
    F --> H[Observed similarity]
    E --> I[Held-out ranking comparison]
    H --> I
```

### A worked held-out record

Source index **617** is one of the 200 held-out records. The messages below are the actual CSV contents, with the three earlier post–reply pairs followed by the final post. The generic system instruction is omitted from this display because the study does not pass it to Llama.

```text
Earlier post 1
>peterdaou: I still see the strong possibility of a 2024 election without Biden or Trump.
Person's reply 1
@peterdaou Sure.

Earlier post 2
>RockyMountViews: So, what is the word out of Georgia?
Person's reply 2
@RockyMountViews Mum

Earlier post 3
>RockyMountViews: Idiom Quiz

Provide a commonly used idiom that came from ships, boats, sailing, etc
Person's reply 3
@RockyMountViews 3 sheets to the wind

Final post
>RockyMountViews: Do you drink coffee for the taste or for the kick?
```

The saved Llama reply is **`@RockyMountViews Neither, for the jolt`**. The person's recorded reply is **`@RockyMountViews Both`**. The preceding study assigned verbalized confidence **0.6219** and Qwen cosine similarity **0.6363** to this pair. The two replies address the same choice but give different answers; embedding similarity measures their closeness to this one reference, not whether the generated answer is acceptable in every sense.

This study counts **12 words** in the final post and **5 words** in Llama's reply with its feature tokenizer. With the saved reply fixed, its mean token log probability is **−0.3333** under the real history, **−1.9034** with only the final post, and **−0.8205** under another row's history. Thus the real-history gain over no history is **+1.5701** for this one reply. The saved hybrid model predicts similarity **0.7243** for this row; the length, history, and model-only versions predict **0.5949**, **0.7011**, and **0.6162**. These are fitted similarity scores. A single row cannot establish a method's ranking quality, which is why the result compares all 200 held-out rows.

## Features and fitted models

The [notebook](notebooks/01_history_model_signals.ipynb) starts from the saved [`nrpx_scored.jsonl`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl). It does not sample new replies. Its four feature groups are deliberately small:

| Model | Inputs available before evaluation |
| --- | --- |
| Length control | Word counts of the final post and saved Llama reply |
| History only | Lexical overlap of the final post with earlier posts, overlap of the predicted reply with earlier replies, and consistency among those replies; includes the two word counts |
| Model only | Llama's mean log probability and mean entropy for the fixed reply, plus the likelihood gains from the real history against no history and a swapped history; includes the two word counts |
| Hybrid | The history, model, and length inputs together |

The lexical measures use word and adjacent-word TF-IDF vectors. For each row, the code compares the final post with the three earlier posts. It also checks how much the saved reply resembles their associated replies and how similar those earlier replies are to one another. The IDF weights are learned only from training-set posts, earlier replies, and saved predictions. They are then applied to validation and test rows without refitting.

The model measures answer a different question. Llama reads **the same saved reply tokens** after the actual earlier history, after only the final post, and after another row's history followed by the final post. The other history is chosen deterministically with `(source_index + 503) % 1000`. The mean log probability is divided by reply-token count. The two gains subtract the no-history and swapped-history scores from the real-history score. Mean token entropy under the real history is recorded as another feature. This is a fixed-reply likelihood calculation, not another generation run. The authentic target reply is not in any of these prompts.

For each feature group, ridge regression tries regularization values **0.1, 1, 10, and 100**. The **200 validation rows** choose the value with the lowest mean-squared error. The chosen model is then fitted on the combined training and validation rows and applied once to the **200 test rows**. The saved verbalized confidence is a fifth, unfitted comparison score. Exact duplicate histories would remain within one split; in this file there were **1,000 distinct exact histories**, so none needed grouping. The fixed split uses seed **20261216** and is recorded by source index in the result JSON.

## Held-out result

The outcome is the preceding study's Qwen3-Embedding-8B cosine similarity between each generated reply and its matching recorded reply. The main measure is Spearman's rank correlation between a method's score and that outcome on the same 200 test rows. A second view compares mean observed similarity among the **40 highest-scored** and **40 lowest-scored** test rows. The intervals come from **1,000 paired bootstrap resamples** of those 200 rows, using seed **20261217**.

| Score | Spearman rho | 95% bootstrap interval | Top minus bottom fifth |
| --- | ---: | ---: | ---: |
| Two-length-feature control | **+0.295** | +0.154 to +0.423 | +0.089 |
| History and length | +0.286 | +0.147 to +0.421 | +0.076 |
| Model scores and length | +0.232 | +0.092 to +0.369 | +0.080 |
| Hybrid and length | +0.262 | +0.128 to +0.404 | +0.075 |
| Saved verbalized confidence | −0.096 | −0.230 to +0.040 | −0.036 |

The hybrid's paired rho difference from the length control is **−0.033** (95% interval **−0.121 to +0.066**). Its differences from history-only and model-only are **−0.024** (−0.081 to +0.034) and **+0.030** (−0.035 to +0.106). All three intervals include zero. The hybrid exceeds the saved verbalized score by **+0.357** (paired interval **+0.141 to +0.567**), but the added features have not shown a benefit over the simpler length control. The mean observed similarity across the 200 test rows is **0.5405**.

This is a held-out evaluation of the fitted ridge models on one fixed split, rather than a new dataset transfer result. The preceding study had already summarized confidence and similarity on all 1,000 NRP-X records; the feature choices were made with that study in view. The test outcomes here were kept out of the regression fit and regularization choice, but the wider research process was not wholly blind to the dataset. The CSV has no person IDs, so grouping identical text does not prove separation by person. Cosine similarity to one recorded reply remains a continuous proxy, and the intervals from one split should not be read as a claim about all future conversations. This run does not use hidden states or minimum sequence probability.

## Saved result and presentation

The complete completed-run outputs are in [`results/test-run-2026-12-16/`](results/test-run-2026-12-16/). They include all **1,000** fixed-reply model-score rows and feature rows, the **200** held-out predictions, the full JSON report, the manifest, and the comparison chart. The [results guide](results/README.md) gives the purpose and fingerprint of each file. The [presentation](presentations/03_NRPX_history_model_signals.pptx) summarizes the held-out comparison. These files are the saved result of this study; a new run should use its own run ID.

## Run the experiment again

Use a Colab CUDA GPU; an A100 is recommended for the fixed-reply scoring pass. [`requirements.txt`](requirements.txt) lists the notebook's installable packages. The original hybrid manifest records the model, input fingerprints, seeds, and scoring definition, but not every package version, GPU detail, or model checkpoint revision, so a later execution may produce slightly different scores.

1. Open [`notebooks/01_history_model_signals.ipynb`](notebooks/01_history_model_signals.ipynb) in Colab. Select a GPU runtime and run the installation and runtime cells.
2. Choose `experiment_root` in **your own Google Drive** and set a new `run_id`. Copy [`nrpx_scored.jsonl`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl) and [`run_manifest.json`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/run_manifest.json) from the preceding study into `<experiment_root>/input/`. The notebook downloads the public CSV into that same folder if necessary and checks all input fingerprints.
3. Run the remaining cells in order. The notebook fixes the split, learns training-only lexical weights, resumes or completes Llama's fixed-reply scores, writes the feature rows, fits the four ridge specifications, and saves the held-out JSON, CSV, and chart under `<experiment_root>/runs/<run_id>/`.
4. Confirm that the report's split counts are **600 / 200 / 200** and that its `test_comparison` contains all five scores. The last optional cell packages that run's outputs into a ZIP beside the individual files.

**Contribution:** Fayiz Rahman completed the NRP-X history and model signal comparison.

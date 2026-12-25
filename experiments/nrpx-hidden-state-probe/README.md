# Hidden-state probe for NRP-X reply similarity

**Status:** Completed, exploratory

**Owner:** Akshay

**Last verified:** 25 December 2026

The [history and model signal study](../nrpx-history-model-signals/README.md) and the [retrieval study](../nrpx-retrieval-agreement/README.md) found no score that clearly improved on a two-word-count length control. Neither used hidden states. This study trains a small regression on the hidden states of an open-weight model reading each saved Llama reply.

On rows from users not seen in training, the probe reached Spearman's **rho = +0.499** with the saved Qwen similarity outcome, and the length control reached **+0.331**. The 95% interval for the difference is **+0.117 to +0.223**. A plain text embedding of the reply reached **+0.430**, so much of the signal can be read from the reply text itself.

A reply-only version trained on NRP-X also transferred to the 650 saved English replies, with **rho = +0.483** against **+0.341** for the length control. With handles removed from the outcome, its rho fell to **+0.135** and no advantage over the simple controls was established. See [Transfer to English](#transfer-to-english).

Two later additions, both in [Adding the person's history](#adding-the-persons-history):

- **A person-aware model** combines the probe with this person's own writing habits. It reaches +0.508 on Qwen similarity and +0.328 without handles, against +0.430 and +0.289 for the project's earlier signals combined. The lead is established for Qwen similarity only.
- **A test of Llama's own hidden states.** Once a reply is written, Llama's states rank it no better than those of Qwen2.5 7B, which did not write it.

## Merits and demerits

| Merits | Demerits |
| --- | --- |
| **Better ranking on Qwen similarity:** +0.508, against +0.331 for the length control and +0.430 for the earlier signals combined | **Moderate, not strong:** useful for sorting replies, not reliable for judging a single one |
| **Fairer test:** all 1,000 rows, with inferred users kept apart | **Exploratory:** the same data was examined many times, and the person-aware model was added after the first results |
| **The person's history helps** when handles are removed | **Its benefit is not established** on Qwen similarity or user match |
| **The reply-only probe transfers to English** (+0.483) | **Most of its advantage disappears** there without handles, and the person-aware model was not tested on English |
| **Runs on a laptop:** larger 7B and 8B models ranked finished replies no better | **More complex** than counting words: it needs a language model, training data, and the person's earlier replies |
| **Reproducible:** a run from a fresh copy gave identical numbers (the optional GPU part was not repeated) | **Tied to one outcome:** trained on Qwen similarity, it does not rank the handle-free score (+0.002) |

The main open question is which similarity score best represents "matches this person". No human ratings were used.

## Project structure

```text
nrpx-hidden-state-probe/
├── README.md                          This file: question, method, results, limits
├── requirements.txt                   Pinned Python packages
├── notebooks/
│   └── 01_writer_and_outsider_states.ipynb   Optional GPU step: states of Llama 8B and Qwen 7B
├── scripts/
│   ├── extract_features.py            Step 1: check inputs, extract hidden states and embeddings
│   ├── evaluate_probe.py              Step 2: build splits, train the probe and controls, score them
│   ├── evaluate_english_transfer.py   Step 3: apply a reply-only probe to the saved English replies
│   └── evaluate_person_aware.py       Step 4: add the person's history and the earlier signals
├── data/                              Created by step 1, ignored by Git
│   ├── dataset.english.csv            NRP-X data, downloaded if missing
│   ├── features.npz                   Hidden states and embeddings
│   ├── reply_only_features.npz        Created by step 3
│   ├── history_features.npz           Created by step 4
│   ├── writer_states.npz, outsider_states.npz   Optional, from the notebook
│   └── extraction_manifest.json       Input fingerprints, model revisions, software versions
└── results/
    ├── README.md                      Guide to the saved files and their fingerprints
    ├── english-transfer-2026-12-23/   The English transfer run
    │   ├── english_transfer_results.json     All scores and intervals
    │   └── english_transfer_predictions.csv  Every method's score, one line per English row
    ├── person-aware-2026-12-25/       The person-aware run
    │   ├── person_aware_results.json      All scores and intervals
    │   ├── extraction_manifest.json       Copy of the manifest from step 1
    │   └── person_aware_predictions.csv   Held-out predictions, one line per row and outcome
    └── test-run-2026-12-22/           The NRP-X run
        ├── evaluation_results.json    All scores and intervals
        ├── extraction_manifest.json   Copy of the manifest from step 1
        └── out_of_fold_predictions.csv  Held-out predictions, one line per row
```

The files are used in this order:

1. `extract_features.py` reads the NRP-X CSV and the Llama replies saved by the [verbalized-confidence study](../nrpx-verbalized-confidence/README.md), and writes `data/`.
2. `evaluate_probe.py` reads `data/`, the same saved replies, and the 200 comparison rows from the [retrieval study](../nrpx-retrieval-agreement/README.md). It writes a new folder in `results/`.
3. `evaluate_english_transfer.py` reads `data/`, the replies saved by the [English verbalized-confidence study](../english-verbalized-confidence/README.md), and the scores saved by the [English transfer study](../english-retrieval-transfer/README.md).
4. `evaluate_person_aware.py` reads `data/`, the saved Llama replies, and the signals saved for all 1,000 rows by the retrieval study. It uses the notebook's two files if they are present.

These neighbouring study folders must therefore be present. The commands are under [Reproduction](#reproduction).

## Question

Do hidden states help rank how close a generated reply is to the person's recorded reply, beyond text length and a plain text embedding? The estimate is made after the reply is generated and before the recorded reply is revealed.

## Data and split

- **Source:** the [NRP-X English CSV](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) at a pinned revision, and the Llama replies and Qwen similarities saved by the [verbalized-confidence study](../nrpx-verbalized-confidence/README.md). The scripts check both SHA-256 fingerprints.
- **Unit of analysis:** one row and its one final-post prediction. All **1,000** rows are used; none are excluded.
- **Inferred users:** the CSV has no user ID. Rows that share a person's reply of more than 40 characters are treated as one user. This gives **255** groups, the largest with 18 rows. It can miss links between rows, so it reduces user overlap without proving that none remains.
- **Split:** five folds with each inferred user in one fold only, repeated for seeds 0 to 4. A second analysis keeps identical final posts together instead. Doing both at once chains 723 rows into one group, so they are tested separately.

The inferred users also bear on the earlier fixed split: **181 of its 200 comparison rows** come from an inferred user who also appears in the other 800 rows.

## Prediction-time inputs

The scores use the earlier posts and replies, the final post, and the saved Llama reply. The recorded reply is used for the outcomes and to infer users for the split. It is never a model input.

## Method and baselines

`Qwen/Qwen2.5-1.5B-Instruct` reads the prompt followed by the saved Llama reply. The hidden states after layer 16 are averaged over the **reply tokens**. Within each training fold, PCA reduces them to 64 dimensions and a Bayesian ridge regression predicts the outcome. The dataset's generic system message is included in this prompt, although the Llama generation run omitted it.

| Method | Inputs |
| --- | --- |
| Length control | Word counts of the final post and the reply, refitted on the same folds |
| 10 surface features | The two word counts, reply characters, handle characters and share, and counts of @, links, ?, ! and symbols |
| MiniLM reply embedding | `all-MiniLM-L6-v2` embedding of the reply |
| Probe, prompt tokens | Same model and layer, averaged over the prompt instead of the reply |
| **Probe, reply tokens** | **Main method** |

All methods use the same folds and regression. PCA applies only to inputs with more than 64 dimensions.

## Outcome and evaluation

- **Saved Qwen similarity:** the Qwen3-Embedding-8B cosine similarity used by the earlier studies.
- **User-match score:** for each row, the share of 20 replies by *other* inferred users that are further from the prediction than the recorded reply. These replies come from the same fold and answer similar posts. Similarity uses MiniLM after removing leading @handles. A value of 0.5 means the prediction is no closer to this person than to others.

Ranking is measured with Spearman's rho and the prediction-rejection ratio (PRR: 1 for an oracle ranking, about 0 for a random one), averaged over five seeds. Intervals come from 2,000 paired bootstrap resamples of inferred users, using the seed-0 predictions. They do not include the variation from refitting the models.

## Results

Unseen inferred users, all 1,000 rows:

| Method | rho, Qwen similarity | PRR | Probe minus method, 95% interval | rho, user match | Probe minus method, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Length control | +0.331 | +0.388 | +0.117 to +0.223 | +0.063 | +0.103 to +0.257 |
| 10 surface features | +0.383 | +0.461 | +0.071 to +0.153 | +0.134 | +0.025 to +0.167 |
| MiniLM reply embedding | +0.430 | +0.484 | +0.032 to +0.109 | +0.173 | −0.018 to +0.094 |
| Probe, prompt tokens | +0.152 | +0.198 | +0.290 to +0.427 | +0.059 | +0.099 to +0.251 |
| **Probe, reply tokens** | **+0.499** | **+0.576** | | **+0.222** | |

With unseen final posts instead of unseen users, the probe reached +0.495 and the length control +0.334.

On the 200 comparison rows from the earlier studies, with intervals from resampling rows:

| Method | rho | Probe minus method, 95% interval |
| --- | ---: | ---: |
| **Probe, trained on the other 800 rows** | **+0.485** | |
| Saved history retrieval | +0.310 | +0.059 to +0.289 |
| Saved length control | +0.295 | +0.072 to +0.311 |
| Saved verbalized confidence | −0.096 | +0.391 to +0.764 |
| Saved sample agreement | −0.124 | +0.415 to +0.793 |

Removing linked users from the training rows leaves 317 and gives the probe +0.448. The saved length control was fitted on all 800 rows.

**Handles and length.** Most replies begin with an @handle that can be copied from the post. With MiniLM similarity as the outcome, the length control reached rho = +0.381. After removing leading handles from both replies it reached +0.121. This suggests that copied handles explain much of the length control's strength. It has not been repeated with the Qwen embedding model.

## Transfer to English

The English prompts are supplied by the project maintainers and were not available for this run, so the full probe could not be tested. Instead, Qwen reads one fixed instruction ("Write a reply to a social media post.") and the generated reply, without the history or the final post. On NRP-X this reply-only probe reaches +0.488, against +0.499 for the full probe; the 95% interval for the difference is −0.005 to +0.028.

All fitted methods are trained on the 1,000 NRP-X rows and applied unchanged to the 650 English rows. Word counts follow the definition used by the saved English study. Intervals resample English rows.

| Method | rho, Qwen similarity | Probe minus method, 95% interval | rho, MiniLM without handles | Probe minus method, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Saved verbalized confidence | +0.106 | +0.275 to +0.476 | +0.035 | −0.002 to +0.203 |
| Length control | +0.341 | +0.082 to +0.205 | +0.077 | −0.023 to +0.137 |
| Saved history retrieval | +0.363 | +0.051 to +0.183 | +0.051 | −0.022 to +0.189 |
| 10 surface features | +0.393 | +0.041 to +0.140 | +0.180 | −0.125 to +0.028 |
| MiniLM reply embedding | +0.433 | +0.004 to +0.095 | +0.070 | −0.005 to +0.132 |
| **Reply-only probe** | **+0.483** | | **+0.135** | |

- **The ranking transfers for the group's main outcome.** The probe is ahead of every other method, although its lead over MiniLM is small.
- **It mostly disappears without handles.** When leading handles are removed and MiniLM measures similarity, every method is weak and the probe is not clearly better than any of them. Much of what transfers may therefore concern copied handles and reply form, not how well the reply matches the person. This column changes both the handles and the embedding model, so repeating it with Qwen3-Embedding-8B is needed to separate the two.
- **Some people are in both datasets.** Eleven recorded English replies also appear in NRP-X. Removing those rows and the 46 NRP-X rows of the linked users leaves the probe at +0.485 and the length control at +0.346. Other shared people cannot be ruled out.

## Adding the person's history

This step asks three questions: does the person's own history add to the probe, how do the project's earlier signals do on all 1,000 rows, and does the model that wrote a reply know more about it than an outside model? All methods use the same user-separated folds and regression, and are refitted for each outcome.

- **Person signals** are 24 numbers from the three earlier replies: usual habits (length, handles, emoji, links, punctuation, capitals), how far the generated reply departs from them, and its closeness to the earlier replies in wording and topic.
- **Person-aware model:** the reply-token probe, the 10 surface features, and the person signals.
- **Wrong person:** the same model with a random stranger's history, drawn again in each of the five repeats. It shows what the right history adds.
- **Earlier signals:** history retrieval, sample agreement, and verbalized confidence, fitted together with the two word counts.

| Method | rho, Qwen similarity | rho, MiniLM without handles | rho, user match |
| --- | ---: | ---: | ---: |
| Length control | +0.331 | +0.121 | +0.063 |
| Length + earlier signals | +0.430 | +0.289 | +0.150 |
| Probe, reply tokens | +0.499 | +0.247 | +0.222 |
| Person-aware model, wrong person | +0.497 | +0.248 | +0.224 |
| **Person-aware model** | **+0.508** | **+0.328** | **+0.246** |
| Person-aware + earlier signals | +0.513 | +0.341 | +0.253 |

| Person-aware minus | Qwen similarity | MiniLM without handles | User match |
| --- | ---: | ---: | ---: |
| Length control | +0.127 to +0.230 | +0.132 to +0.287 | +0.117 to +0.253 |
| Length + earlier signals | +0.038 to +0.118 | −0.012 to +0.092 | +0.035 to +0.157 |
| Probe, reply tokens | −0.007 to +0.024 | +0.040 to +0.124 | −0.003 to +0.051 |
| Wrong person | −0.004 to +0.026 | +0.041 to +0.121 | −0.005 to +0.051 |

Intervals are 95%, from resampling inferred users, on rho averaged over the five repeats.

- **The person's history helps where handles are removed.** The right person's history beats a stranger's there. On Qwen similarity and user match this is not established.
- **The earlier signals are stronger than the 200-row comparisons suggested.** Combined and tested on all 1,000 rows, they beat the length control on every outcome: +0.053 to +0.150, +0.092 to +0.244, and +0.023 to +0.156.
- **The two similarity scores reward different things.** They correlate at only +0.390. A person-aware model trained on Qwen similarity does not rank the handle-free score at all (+0.002, interval −0.063 to +0.072), and the length control even reverses (−0.135). Agreeing on which outcome represents "matches this person" therefore matters more than further tuning. The handle-free score also uses a different embedding model, so part of the difference may come from that.

### Does the writer know?

Llama 3.1 8B wrote the replies; Qwen2.5 7B is an outsider of similar size. Both read the same history, post, and reply. The middle layer of each was chosen beforehand. The notebook first reproduced the saved Llama log-probabilities (mean difference 0.0037 on 40 replies).

| Stage | Outcome | Writer rho | Outsider rho | Writer minus outsider, 95% interval |
| --- | --- | ---: | ---: | ---: |
| Reading the reply (planned) | Qwen similarity | +0.501 | +0.497 | −0.011 to +0.020 |
| | MiniLM without handles | +0.234 | +0.232 | −0.029 to +0.032 |
| | User match | +0.216 | +0.212 | −0.021 to +0.030 |
| Before replying (exploratory) | Qwen similarity | +0.335 | +0.252 | **+0.036 to +0.128** |
| | MiniLM without handles | +0.241 | +0.198 | −0.003 to +0.091 |
| | User match | +0.204 | +0.155 | **+0.004 to +0.094** |

The writer has no lead once the reply exists. Its lead before replying does not show that Llama judges its own quality: its state shapes the reply that follows, so some lead is expected.

## Limitations

- **The probe model did not write the replies.** Qwen acts as an outside judge of Llama's reply. Llama's own states were tested separately and gave no lead once the reply was written.
- **Much of the signal is in the text.** The gain over the MiniLM embedding is modest for Qwen similarity, and its interval includes zero for the user-match score.
- **The analysis is exploratory.** These outcomes were examined in earlier studies. Layer 16, 64 components, and reply pooling were not tuned here, but they were chosen with earlier project work on this dataset in view.
- **The person-aware model was added after the first results were seen.** It and the comparison before replying need confirmation on new data.
- **No calibration claim is made.** Always predicting the training mean also gives a low calibration error here, so only ranking is reported.
- **The full probe and the person-aware model have been tested on one dataset only.** The English test covers the reply-only version.
- **There is one recorded reply per post.** Similarity to that reply is a proxy, not human-rated correctness.

## Reproduction

1. **Runtime:** Python 3.14.7 with [`requirements.txt`](requirements.txt). The saved run used an Apple Silicon GPU (`mps`) with 16 GB of memory; CUDA and CPU are also supported but were not tested. Model revisions are pinned in the extraction script. The first run downloads about 3.2 GB.
2. **Commands,** run from this folder:

   ```sh
   python -m pip install -r requirements.txt
   python scripts/extract_features.py
   python scripts/evaluate_probe.py --run-id my-run
   python scripts/evaluate_english_transfer.py --run-id my-english-run
   python scripts/evaluate_person_aware.py --run-id my-person-run
   ```

   Extraction took about five minutes, the NRP-X evaluation under one minute, the English transfer about three minutes, and the person-aware step under one minute. A script stops if its `--run-id` already exists, so saved runs are never replaced. Extracted features go into `data/`, which Git ignores.
3. **Optional GPU step:** the Llama comparison needs [the notebook](notebooks/01_writer_and_outsider_states.ipynb), which took about 42 minutes per model on a Colab T4. Its two files (79 MB) are not in Git. Without them, step 4 leaves out those rows and everything else is unchanged.
4. **Seeds:** folds use seeds 0 to 4 and the bootstraps use 20261222 (NRP-X), 20261223 (English) and 20261225 (person-aware). Repeated evaluations of the same features gave identical files. Extraction may differ slightly between devices.
5. **Check:** the printed output should report the rho values above. The [results guide](results/README.md) lists the saved files.

**Contribution:** Akshay completed the hidden-state probe study.

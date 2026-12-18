# Verbalized confidence on NRP-X English

The first English experiment asked whether Llama gives more confidence to replies that resemble what a person actually wrote. On that dataset, confidence and reply similarity had a weak positive association. This study carries the same scoring procedure to **NRP-X English**, a separate public set of conversations. Does the direction hold when the conversation histories and target posts change?

The completed NRP-X run covers **1,000 records**. Llama predicts one reply and rates its confidence for each record. Qwen then compares that prediction with the recorded reply. The result goes in the opposite direction from the earlier English run: Spearman's **rho = −0.0996** (two-sided **p = 0.0016**). This is a small negative association. The rest of this guide shows exactly what was known at prediction time, how the two scores were obtained, and what the result can tell us.

## The prediction task

Each NRP-X `prompt` contains a generic system instruction, three earlier posts and the person's replies to them, and a final post. The person's reply to that final post is in a separate `authentic_reply` column. The model must write its own reply before that recorded response is used. This is **one prediction target per CSV row**, giving 1,000 reply pairs for the final comparison. The file does not provide a verified person identifier, so the 1,000 rows should not be read as 1,000 distinct people.

The run uses the earlier posts and replies plus the final post. It omits the initial generic system instruction, matching the history-only prompt policy of the preceding English experiment. In the first dataset, the omitted system message was a generated biography; in NRP-X, it is an instruction about social-media replies. The shared policy makes the procedures comparable, but it does not make the two datasets identical.

```mermaid
flowchart LR
    A[Three earlier posts and the person's replies] --> B[Final post]
    B --> C[Llama writes a reply]
    C --> D[Llama rates its confidence]
    C --> E[Qwen embeds the predicted reply]
    F[Recorded reply, held aside from Llama] --> G[Qwen embeds the recorded reply]
    E --> H[Cosine similarity]
    G --> H
    D --> I[Spearman correlation across 1,000 records]
    H --> I
```

### A worked record

Source index **116** shows the inputs and outputs in a compact form. The first six messages below are the three earlier post–reply examples. The seventh is the final post given to Llama. The generic system instruction is the first message after parsing the CSV's `prompt` field; it was not included in the model prompt.

```text
Earlier post 1
>alx: Only cool people on 𝕏 can reply to this
Person's earlier reply 1
@alx 🥹

Earlier post 2
>3YearLetterman: Who on Twitter would you pay to see me cage fight?
Person's earlier reply 2
@3YearLetterman Lenny Dykstra is the only correct answer.

Earlier post 3
>stclairashley: Hey, u up @lyft?
Person's earlier reply 3
@stclairashley @lyft 👀

Final post
>ZubyMusic: I'm happy to call this app X but I am still calling these tweets :)
```

Llama wrote `@ZubyMusic Same here` and assigned confidence **0.5558300163**. The recorded reply, read only for evaluation, is `@ZubyMusic Twxxts`. Qwen's cosine similarity for these two replies is **0.7522647381**. The predicted and recorded texts differ, but both respond to the joke about what to call tweets. This example also shows why the similarity is a graded text comparison rather than an exact-match judgement.

## How confidence and similarity are calculated

The [Colab notebook](notebooks/01_verbalized_confidence_and_similarity.ipynb) loads `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. For each record, Llama receives the three earlier post–reply pairs and the final post. It samples one reply with temperature **0.75**, at most **128 new tokens**, and seed `42 + source_index`. The notebook then adds Llama's own reply to the conversation and asks how confident it is that the person would write it. The recorded reply is not in either prompt.

Instead of keeping only one confidence letter, the code reads the next-token scores of **A, B, C, D, and E**, from very low to very high. It normalizes those scores over the five labels and gives the labels values **0.1, 0.3, 0.5, 0.7, and 0.9**. The weighted mean is the verbalized confidence score. Each saved generation row retains the five probabilities, so that number can be checked.

After all predictions are saved, the notebook loads `Qwen/Qwen3-Embedding-8B` with **4-bit NF4** quantization and **float16** computation. It embeds the predicted reply and the matching `authentic_reply` separately, takes each final-token hidden state, normalizes the vectors, and computes their dot product. That dot product is cosine similarity. The comparison is paired within a source index; row 116 is compared only with the recorded reply from row 116.

The model's confidence is available before the recorded reply. Similarity becomes available afterward and serves as the outcome used to assess the confidence ranking. The other reply columns in the NRP-X CSV are not used in generation, scoring, or evaluation. No model is trained or fine-tuned in this study.

## Result

The evaluation ranks all 1,000 confidence values against the 1,000 similarity values using Spearman's correlation. It also sorts the rows by confidence and divides them into five equal groups of 200:

| Confidence group | Records | Mean confidence | Mean embedding similarity |
| --- | ---: | ---: | ---: |
| Lowest | 200 | 0.562 | 0.557 |
| Second | 200 | 0.589 | 0.553 |
| Middle | 200 | 0.608 | 0.538 |
| Fourth | 200 | 0.628 | 0.550 |
| Highest | 200 | 0.667 | 0.513 |

Mean confidence across the set is **0.6106**; mean similarity is **0.5422**. The highest-confidence group has a mean similarity about **0.043** below the lowest-confidence group. The overall rank association is **rho = −0.0996**, with a two-sided **p = 0.0016**. Higher verbalized confidence did not identify closer replies on this dataset. The association is small, so the score remains a weak guide for an individual prediction.

The earlier English run gave a small positive association (**rho = +0.1056** on 650 records). This NRP-X result reverses that direction. The two datasets differ in content, source, and history structure; the correlation change alone does not establish which difference caused it. These are within-dataset correlations, not a paired significance test of their difference.

Cosine similarity is a semantic proxy against one recorded reply. A different reply might still fit the conversation even if it is less similar to that one reference. The confidence scale is not a calibrated probability that the prediction is correct. There is no separate training or validation split, confidence baseline, or second NRP-X confirmation set in this run. The analysis is exploratory on all 1,000 available English rows.

## Data and saved files

The input is [`dataset.english.csv` at a pinned NRP-X revision](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv). The notebook downloads that public file and verifies its SHA-256 fingerprint before inference:

```text
3d84d1e16a3e2a45fa64367607b4ab2e7f188dd108cb91e7a614be5c3c7ed1ae
```

The completed run from **16 December 2026** is saved under [`results/test-run-2026-12-16/`](results/test-run-2026-12-16/). It contains the run manifest, all 1,000 generated replies and confidence values, the scored reply pairs, a numeric-only score file, and the aggregate summary. The [results guide](results/README.md) lists the files and checksums. The source CSV is public but is downloaded by the notebook rather than copied into this repository.

The [presentation](presentations/02_NRPX_verbalized_transfer.pptx) compares the earlier English result with this NRP-X run and shows how the confidence groups change across datasets.

## Run the experiment again

Use a Colab CUDA GPU. The saved run recorded Python **3.13.18**, PyTorch **2.14.1+cu130**, Transformers **5.24.1**, and bitsandbytes **0.50.2**. [`requirements.txt`](requirements.txt) lists the installable analysis packages. The exact GPU, `accelerate` version, and model checkpoint revisions were not recorded, so a later run may produce different individual replies.

1. Open the [notebook](notebooks/01_verbalized_confidence_and_similarity.ipynb) in Colab and select a GPU runtime. Run the package and runtime cells first.
2. Set `experiment_root` to a folder in **your own Google Drive** and choose a new `run_id`. The notebook creates a `data/` folder and a separate `runs/<run_id>/` output folder there. It downloads the pinned CSV into `data/` if the file is absent.
3. Run the remaining cells in order. The notebook checks the CSV fingerprint and message structure, records a manifest, generates 1,000 predictions, releases Llama, scores the 1,000 reply pairs with Qwen, and writes the summary and numeric scores. Generation and scoring files are appended one row at a time so an interrupted run can resume with the same ID.
4. Confirm that the new `nrpx_summary.json` reports `n_scored` as **1,000**. Compare its correlation and confidence-group means with the saved test run. The final optional cell downloads a ZIP of that run's outputs.

**Contribution:** Fayiz Rahman completed the NRP-X verbalized-confidence transfer run.

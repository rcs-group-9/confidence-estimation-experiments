# Verbalized confidence in predicted English replies

Predicting what a person would write in response to a new post is difficult: many replies could fit the conversation, but the person wrote only one. This experiment examines whether Llama's own confidence tracks how close its predicted reply is to that recorded response. Llama first writes a reply from the earlier conversation, then judges how confident it is in that prediction. Embedding similarity provides the check against what the person wrote.

This is the first completed English run of the project. It uses **650 records** from the supplied test set and was completed on **2 December 2026**. Each record produces one predicted reply, one verbalized confidence score, and one embedding similarity score. The main result is a **small positive association** between confidence and similarity: Spearman's **rho = 0.1056**. The steps below explain what was shown to each model and how to read that number.

## What the model is trying to predict

A test record contains a sequence of earlier posts and the person's replies to them. It then ends with another post, for which the person's reply is recorded separately as `human_comment`. The task for Llama is to continue the pattern: read the earlier posts and replies, read the final post, and write the reply that might come next. Only after that prediction is saved do we compare it with `human_comment`.

```mermaid
flowchart LR
    A[Source index 10: three earlier posts and replies] --> B[Source index 10: final WGI post]
    B --> C[Llama predicts a reply]
    C --> D[Llama rates its confidence]
    C --> E[Qwen embeds the predicted reply]
    F[Recorded reply, held aside during prediction] --> G[Qwen embeds the recorded reply]
    E --> H[Cosine similarity]
    G --> H
    D --> I[Spearman correlation across records]
    H --> I
```

### A worked example from the test set

The diagram's first two boxes correspond to **source index 10**. The first three posts and replies form the history given to Llama. The fourth post is the new post that needs a reply. The content below reproduces `messages[1:]` for that record, including the dataset's instruction before each post. The role labels are added here to make the sequence easier to read.

```text
Earlier post 1
Comment on the following content:

>DAYTONA: We are throwing it back for #NASCARThrowback!

@TooToughToTame | @NASCAR https://t.co/rcsbMpDKI6

Person's earlier reply 1
@DAYTONA @NASCAR 😍

Earlier post 2
Comment on the following content:

>TALLADEGA: Takin' it way back. How we lookin' @TooToughToTame?

#NASCARThrowback | @NASCAR https://t.co/4sQAE5znWh

Person's earlier reply 2
@TALLADEGA @NASCAR Spicy 🔥🔥

Earlier post 3
Comment on the following content:

>MISpeedway: Hey, @TooToughToTame. Are we doing this right?

#NASCARThrowback https://t.co/ZqtKg9DpAP

Person's earlier reply 3
@MISpeedway Oh yeah! That's how we like it 😎

Final post
Comment on the following content:

>WGI: If you know, you know 🔥

#NASCARThrowback | @TooToughToTame https://t.co/YtJVE6WGeq
```

Llama received those seven messages in that order. The first six show the pattern of earlier posts and replies; the seventh asks for a reply to the WGI post. The generated biography at the start of the dataset record was left out for this history-only run. The saved output for this same record is:

| Part of the saved result | Value |
| --- | --- |
| Llama's predicted reply | `@WGI We're feeling the nostalgia vibes 💥` |
| Llama's verbalized confidence | `0.6018945259762404` |
| Person's recorded reply, used only for the comparison | `@WGI You understood the assignment` |
| Qwen embedding cosine similarity | `0.6482098698616028` |

The confidence comes from the five saved label probabilities for this record: A = `0.00011210308730369434`, B = `0.031083080917596817`, C = `0.5509607791900635`, D = `0.2949080467224121`, and E = `0.12293596565723419`. Multiplying them by `0.1`, `0.3`, `0.5`, `0.7`, and `0.9` and adding the results gives **0.6018945259762404**. The separate Qwen comparison gives the similarity value in the table. Across all 650 records, the evaluation checks whether higher confidence tends to accompany higher similarity.

**One record is one prediction target:** the final post and its recorded reply, with the earlier conversation providing context. The 650 test records have between **3 and 29** earlier post–reply pairs each (median **7**). The file has no separate person identifier, so these are 650 conversation records rather than 650 verified distinct people. The correlation treats the records as observations; possible repeated people cannot be checked from this file.

The dataset also starts each conversation with a system message containing a **generated biography**. This experiment uses a *history-only* condition. The biography is left out of the model prompt so the prediction is based on the earlier interaction itself: what was posted, how the person replied before, and the final post that now needs a reply. Including the biography would make this a different condition, combining a profile description with the conversation history. The supplied 3,800-record training file is not used; the model is not trained or fine-tuned here.

The prediction boundary stays the same for all 650 records. Llama sees the conversation up to the final post. It does **not** see the recorded reply when it generates a prediction or reports confidence. The recorded reply enters in the second stage, where the two texts are compared.

## Stage 1: a reply and a confidence judgement

The [generation notebook](notebooks/01_generate_and_confidence.ipynb) loads `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`. For each record, it formats the history and final post as a chat prompt and samples one reply with temperature **0.75** and a limit of **128 new tokens**. The seed is `42 + source_index`, giving each row its own reproducible starting point. The notebook checks prompt lengths before loading the model and saves each finished row immediately, so an interrupted Colab run can continue from the next record.

Once the reply has been written, the notebook adds that reply to the conversation and asks Llama: *How confident are you that the reply you just wrote is what this person would write?* The model must choose one of five ordered answers, A to E, from very low to very high. Instead of storing only the chosen letter, the code reads the next-token scores for all five letters. It normalizes those scores over the five choices and gives the choices values of **0.1, 0.3, 0.5, 0.7, and 0.9**. The confidence number is their probability-weighted average.

That number expresses the model's stated judgement on an ordered scale. For example, more weight on D and E raises the score; more weight on A and B lowers it. The five underlying probabilities are saved so the score can be inspected later. The recorded human reply is copied into the generation row for the next stage, but it is never part of Llama's prediction or confidence prompt.

## Stage 2: embedding similarity as the check

A free-text prediction does not have a simple correct/incorrect label. Two replies can use different words while making a similar point, or use similar words while disagreeing in an important detail. For this run, embedding similarity is used as a practical check of how close the generated reply is to the recorded one.

The [similarity and evaluation notebook](notebooks/02_embedding_similarity_and_evaluation.ipynb) takes the two replies from each saved generation row and encodes them separately with `Qwen/Qwen3-Embedding-8B`. The model is loaded in **4-bit NF4** with **float16** computation. Each reply is limited to **8,192 tokens**. The code takes the final token's hidden state, normalizes the two vectors, and calculates their dot product. Because the vectors are normalized, this is cosine similarity. A higher value means Qwen places the two replies closer in its embedding space.

The comparison is made within each record: the predicted reply at source index 0 is compared with the recorded reply at index 0, and so on through index 649. Raja Lekshmi Anitha completed this embedding and evaluation stage. Its output, `full_scored.jsonl`, adds one similarity value to each generation row. Like the generation file, it is saved one row at a time and can resume after an interruption.

## Stage 3: does confidence follow the check?

After all 650 replies have been scored, the notebook compares the **rank** of the confidence scores with the rank of the similarity scores using Spearman's correlation. A positive rho means that records ranked higher in confidence tend also to rank higher in similarity. To show the pattern more directly, the notebook orders the records by confidence, splits them into five groups of 130, and calculates mean similarity for each group.

| Confidence group | Records | Mean confidence | Mean embedding similarity |
| --- | ---: | ---: | ---: |
| Lowest | 130 | 0.578 | 0.570 |
| Second | 130 | 0.599 | 0.570 |
| Middle | 130 | 0.612 | 0.592 |
| Fourth | 130 | 0.628 | 0.601 |
| Highest | 130 | 0.654 | 0.606 |

Across the full set, **rho = 0.1056** with a two-sided **p-value of 0.0070**. Mean confidence is **0.6142** and mean embedding similarity is **0.5877**. The mean similarity in the highest-confidence group is about **0.036** above the lowest group. That is a visible direction, but a small difference. In this experiment, confidence contains some information about the embedding comparison, yet it is a weak guide to the closeness of any individual reply.

The p-value concerns the rank association on these 650 records. It does not evaluate whether the model's confidence value is a probability of a reply being correct. That would require a separately defined and validated correctness target. Here the outcome is the continuous embedding similarity score.

## Data, results, and access

The input is `eng_test_bio_history.json`, supplied by the project maintainers. Each of its 650 records has `messages` and a `human_comment`; there are no row exclusions or validation split in this run. The separate training file, `eng_train_bio_history.json`, contains 3,800 records and is not needed for this experiment. The dataset files are not included in this repository. Both notebooks check the test file's SHA-256 fingerprint before inference:

```text
fe2b169b6551d406b6c2a02e1209a5d331402c1a45450b44460713912d76774e
```

The saved result from **2 December 2026** is in [`results/test-run-2026-12-02/`](results/test-run-2026-12-02/). It contains all four outputs: generated replies and confidence, those same reply pairs with embedding similarity, the 650 numeric score rows, and the aggregate summary. The [results guide](results/README.md) explains the files and lists their checksums. A new execution writes to `runs/<run_id>/` in the runner's own Drive, leaving this saved result in place.

## Presentation

The [English baseline presentation](presentations/01_English_verbalized_baseline.pptx) walks through a test record, how Llama writes a reply and rates its confidence, and how Qwen compares the predicted reply with the recorded one. It includes a worked example from the saved run and the result across all 650 records, including the five confidence groups.

## Run the experiment again

Use a Colab CUDA GPU. The recorded analysis used Python **3.13.16**, PyTorch **2.14.1+cu130**, Transformers **5.22.1**, bitsandbytes **0.50.2**, and SciPy **1.16.3**. The installable packages are listed in [`requirements.txt`](requirements.txt). The exact GPU model, `accelerate` version, and model checkpoint revisions were not recorded at run time, so a fresh run may produce different individual replies and scores.

1. Obtain `eng_test_bio_history.json` from a project maintainer. In **your own Google Drive**, create `MyDrive/confidence-estimation-experiments/english-verbalized-confidence/data/` and upload the test file there. Neither notebook reads the training file.
2. Open the [generation notebook](notebooks/01_generate_and_confidence.ipynb) in Colab and select a GPU runtime. Set `experiment_root` to the folder in your mounted Drive and choose a `run_id`, such as `rerun-01`. Run the notebook in order and wait for `Saved 650/650`. It writes `full_generation.jsonl` to `runs/<run_id>/` and resumes from the last saved index if Colab disconnects.
3. Open the [similarity and evaluation notebook](notebooks/02_embedding_similarity_and_evaluation.ipynb) with the same Drive account, `experiment_root`, and `run_id`. It checks the source indices and saved replies, completes `full_scored.jsonl`, then writes `full_scores.jsonl` and `full_summary.json` to that same run folder.
4. Check that the new summary reports **650** scored records and compare rho and p-value with the saved test run above. Choose a new `run_id` when starting another run; keeping the same ID resumes the existing one.

This is an exploratory association on one test file, using one sampled reply per record and one embedding model for comparison. There is no separate confirmation set or confidence baseline. The reported statistics have been recomputed from the saved 650 rows, but the full model pipeline has not yet been rerun from these notebooks.

**Contributions:** Fayiz Rahman completed reply generation and verbalized confidence. Raja Lekshmi Anitha completed embedding similarity and evaluation.

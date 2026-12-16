# English transfer of history retrieval

The NRP-X follow-up found that a reply's resemblance to earlier replies for related posts could help rank its similarity to what the person wrote. Its advantage over a two-word-count control was uncertain. This study carries the **same retrieval rule** to the professor-supplied English set. The question is whether a score built from the conversation history adds useful ranking information when the conversations change.

The completed **16 December 2026** run scores **650 saved English replies**. History retrieval reached Spearman's **rho = +0.3629** with the saved Qwen similarity outcome. The NRP-X-trained length control reached **+0.3441**. The paired difference, **+0.0188**, has a 95% bootstrap interval from **−0.0601 to +0.0932**. The observed advantage is small and uncertain; the top-ranked fifth by retrieval had slightly *lower* mean Qwen similarity than the top fifth by length. The English outcomes had already been examined in the first experiment, so this is an exploratory transfer check.

## The prediction target

Each English record contains earlier posts and the person's replies, followed by one final post. The person's response to the final post is stored separately as `human_comment`. The first English experiment had Llama write one reply to that final post, then saved its verbalized confidence and Qwen embedding similarity to the person's recorded response. This study starts with those saved Llama replies. It does not generate a new response or change what Llama saw during the first run.

**One record is one final-post prediction target.** There are **650** test records with **3 to 29** earlier post–reply pairs each (median **7**). The file has no verified person identifier, so the results cannot be interpreted as performance on 650 distinct people. The system message in each record contains a generated biography. The original Llama run used the earlier interaction and final post without that biography; the new retrieval score follows the same history-only boundary.

At scoring time, the saved Llama reply, final post, and earlier posts and replies are available. The first English run used the person's recorded response to calculate the saved Qwen similarity outcome. This follow-up checks row alignment against that response, then calculates retrieval from the predictor texts alone.

```mermaid
flowchart LR
    A[Latest three earlier posts and replies] --> R[History retrieval]
    B[Final post] --> R
    C[Saved Llama reply] --> R
    B --> L[Two word counts]
    C --> L
    D[NRP-X development rows] --> M[Length model]
    L --> M
    C --> Q[Saved Qwen similarity]
    H[Person's recorded reply] --> Q
    R --> E[Compare 650 rankings]
    M --> E
    Q --> E
```

### One actual record

Source index **27** has **five** earlier post–reply pairs. The original Llama prediction used all five and the final post. The retrieval rule below uses only pairs **3–5**, the latest three. Here is the content of that record, apart from its generated-biography system message:

```text
Earlier post 1 (outside the latest-three window)
Comment on the following content:

>3YearLetterman: I am deeply honored that so many of you immediately thought of me and tagged me https://t.co/ljMIvk42sO
Person's earlier reply 1
@3YearLetterman ❤️

Earlier post 2 (outside the latest-three window)
Comment on the following content:

>Liz_Wheeler: Your dreams are coming true, X. Post your questions below for @stclairashley, who is joining me on the show this week!
Person's earlier reply 2
@Liz_Wheeler @stclairashley i would like to know how much russia is paying her to model their bots after

Earlier post 3 (used by retrieval)
Comment on the following content:

>3YearLetterman: Have you barked at anyone this morning?
Person's earlier reply 3
@3YearLetterman 5

Earlier post 4 (used by retrieval)
Comment on the following content:

>SophieDelquie: Yes yes yes a million times yes.

I can’t wait to spend the rest of my life with you! https://t.co/nlKIzh0tvB
Person's earlier reply 4
@SophieDelquie @wsmartin218 congratulations!!

Earlier post 5 (used by retrieval)
Comment on the following content:

>TheBabylonBee: Biden Announces By 2025 All Wildfires Must Be Electric
https://t.co/lmgbfpIzO7 https://t.co/nvmv9gGLgR
Person's earlier reply 5
@TheBabylonBee oof

Final post
Comment on the following content:

>destiny4christ: If I get 200 likes @dandillondev will give me $200 😂
```

Llama's saved reply to the final post was **`@destiny4christ @dandillondev I'm in!`**. The person's recorded reply was **`@destiny4christ @dandillondev i want a RT commission`**. For this row, retrieval scored the saved reply **0.4861**. The NRP-X length model gave **0.5948** from **16 words** in the final post and **5 words** in Llama's reply. Qwen's saved cosine similarity to the recorded response was **0.7579**. The two replies both engage with the offer but make different requests; this is one reason the study compares rankings over all 650 records instead of treating one cosine value as a judgement of correctness.

## The fixed retrieval rule

The [notebook](notebooks/01_english_retrieval_transfer.ipynb) uses `sentence-transformers/all-MiniLM-L6-v2`, as in the NRP-X retrieval study. For each English row, it encodes the final post, the latest three earlier posts, their three associated replies, and Llama's saved reply. Each vector is normalized. Cosine similarity between the final post and an earlier post gives that example's relevance. A softmax with temperature **0.1** turns the three relevance values into weights. The retrieval score is the weighted mean of the three cosine similarities between the saved Llama reply and those earlier human replies.

The rule, encoder ID, and temperature are carried over from NRP-X. English histories can be longer than the NRP-X histories, which all have three pairs, so this transfer uses the **latest three** English pairs. No English Qwen outcome was used to fit the retrieval score. The encoder is pretrained; the retrieval formula is **unfitted on these outcomes**.

The control is the earlier NRP-X ridge model based on final-post and saved-reply word counts. The notebook reconstructs it with the original selected regularization value on the **800 NRP-X development rows** (600 training plus 200 validation). Before using it on English, the code checks its predictions on the previously saved 200 NRP-X comparison rows to make sure the reconstruction matches. It then applies the same model to the two word counts from each English record. The original English verbalized-confidence score provides a third reference.

## Comparison and result

All three scores are compared with the same saved Qwen3-Embedding-8B cosine similarity between each Llama reply and the person's recorded reply. Spearman's rho measures how well each score orders the **650** records by that outcome. The final column compares mean Qwen similarity among the **130** highest-scored records with the **130** lowest-scored records.

| Score | Spearman rho | Mean similarity in top fifth | Top minus bottom fifth |
| --- | ---: | ---: | ---: |
| Original verbalized confidence | +0.1056 | 0.6061 | +0.0363 |
| Transferred NRP-X length control | +0.3441 | **0.6804** | **+0.1296** |
| History retrieval | **+0.3629** | 0.6691 | +0.1288 |

A **3,000-resample paired bootstrap** (seed **20261219**) gives retrieval minus length **+0.0188** in rho, with a 95% interval **−0.0601 to +0.0932**. The interval crosses zero, and the length control selects a slightly stronger top fifth. This run therefore does not establish added value over the two word counts.

This is an exploratory transfer of the scoring procedure across datasets: the English outcomes had already been viewed in the original verbalized-confidence study. Qwen cosine similarity to one recorded reply is a continuous proxy for closeness. It does not establish human-rated correctness or the probability of one uniquely correct reply. Person-level separation cannot be checked without IDs, and model checkpoint revisions were not recorded at run time.

## Files and presentation

The [completed run](results/test-run-2026-12-16/) includes the manifest, retrieval features for all **650** rows, the complete JSON analysis, a row-level CSV with all scores and outcomes, and the figure. The [results guide](results/README.md) lists each file and its checksum. The [presentation](presentations/05_English_retrieval_transfer.pptx) shows the comparison and its paired interval. A new execution writes into a separate run folder.

## Run the experiment again

A Colab CPU runtime can run this analysis; a GPU may encode the text faster. No Llama generation or Qwen model loading is needed. The saved run did not record every package version or model checkpoint revision, so a fresh encoding may not reproduce every row score exactly. The installable packages are listed in [`requirements.txt`](requirements.txt).

1. Obtain `eng_test_bio_history.json` from a project maintainer. In **your own Google Drive**, choose a folder for this experiment and set it as `experiment_root` in the notebook. Place that JSON and the first English study's [`full_scored.jsonl`](../english-verbalized-confidence/results/test-run-2026-12-02/full_scored.jsonl) in `input/english/`.
2. Place the first NRP-X study's [`nrpx_scored.jsonl`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl) in `input/nrpx/`. The notebook downloads the public [NRP-X English CSV](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) into that folder if absent.
3. Place [`signals_results.json`](../nrpx-history-model-signals/results/test-run-2026-12-16/signals_results.json) and that study's [`heldout_predictions.csv`](../nrpx-history-model-signals/results/test-run-2026-12-16/heldout_predictions.csv) in `input/signals/`. The notebook checks the fingerprints and the reconstructed length-control predictions before scoring English rows.
4. Choose a new `run_id` and run the [notebook](notebooks/01_english_retrieval_transfer.ipynb) from top to bottom. Confirm that its report says `n = 650` and that the paired retrieval-minus-length interval is calculated. The five individual outputs appear in `runs/<run_id>/`; the optional last cell packages them into a ZIP.

**Contribution:** Fayiz Rahman completed the English retrieval-transfer study.

# Semantic entropy of repeated NRP-X replies

**Status: NLI preflight prepared.** The `pilot-02` predictor-only protocol has been run and its preparation manifest saved. The model preflight code is ready for review and execution. No study-wide NLI judgments, semantic entropy scores, or findings have been produced yet.

The [retrieval and sample-agreement study](../nrpx-retrieval-agreement/README.md) asked whether Llama gives similar replies when it answers the same final post more than once. Its agreement score compared reply embeddings, so two replies could count as similar even when they made different claims. Here the question is narrower: **do the three replies express the same meaning, and does consistency of meaning help rank how close the saved reply is to what the person actually wrote?** The three texts are the original saved Llama reply and the two additional replies already generated in that study. This pilot does not generate another reply.

The planned score is a **three-sample, discrete semantic entropy** measure. It groups replies judged to have the same meaning, counts how many replies fall in each group, and calculates entropy from those group sizes. This adapts the discrete variant described by [Farquhar and colleagues](https://www.nature.com/articles/s41586-024-07421-0), following the earlier [semantic uncertainty work](https://arxiv.org/abs/2302.09664). Those papers primarily study factual answers and confabulations. The outcome here is different: similarity to **one person's recorded social-media reply**. Whether semantic entropy is useful for that outcome is the experiment, not an assumption carried over from the papers.

## The record being scored

One row of the [NRP-X English dataset](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) contains three earlier posts and the person's replies, followed by a final post and its recorded reply. The earlier NRP-X run made one Llama prediction for each of **1,000** rows. The retrieval study saved two further Llama samples for every row. **One row is one prediction target**, not necessarily one distinct person; the file has no verified person identifier.

The semantic score may use the final post and the three Llama replies. It must not use the person's reply to the final post or the saved Qwen similarity outcome. Those are read later, when the frozen scores are evaluated. The two newer replies were generated with the same earlier conversation and final post as the original prediction; the initial generic system instruction was omitted under the existing NRP-X prompt policy.

```mermaid
flowchart LR
    A[Earlier posts, replies, and final post] --> B[Saved Llama reply]
    A --> C[Two further Llama replies]
    B --> D[Meaning groups from NLI, with final post as context]
    C --> D
    D --> E[Discrete semantic entropy]
    F[Recorded reply, held aside] --> G[Saved Qwen similarity]
    B --> G
    E --> H[Compare scores on reused rows]
    G --> H
```

Source index **617** shows why meaning matters. Its final post asks, **“Do you drink coffee for the taste or for the kick?”** The original saved Llama reply was **`@RockyMountViews Neither, for the jolt`**. The two further samples were **`@RockyMountViews Neither, I drink it for the jolt.`** and **`@RockyMountViews Neither, it's for the jolt`**. Their wording differs, but all three appear to say “neither” and mention a jolt. The clustering model will make its own pairwise judgments; this example is not a manually assigned score. The recorded reply was **`@RockyMountViews Both`**, which was not available to the predictor. Consistency among model replies can therefore coexist with a mismatch against the one recorded response.

## Proposed score

For each pair of the three generated replies, an NLI model will estimate entailment in **both directions**. Each side uses the same final post, followed by one reply, in the fixed format `Final post:\n{final_post}\nReply:\n{reply}`. This makes the immediate context visible when the replies are short. A pair counts as equivalent only if both entailment probabilities meet the fixed **0.5** threshold. Replies are considered in saved-first order and added to an existing group only if they are equivalent to **every** member of that group. The planned NLI model is [`microsoft/deberta-large-mnli` at commit `7296194b9009373def4f7c5dad292651e4b5cf4e`](https://huggingface.co/microsoft/deberta-large-mnli/commit/7296194b9009373def4f7c5dad292651e4b5cf4e). Its runtime versions are recorded by the preflight. A **0.8** threshold will be reported as a sensitivity check, not selected after looking at the Qwen outcomes. A blinded audit of actual reply pairs will check whether the NLI judgments make sense for brief, slang-heavy social replies. This fixed complete-link rule is our adaptation; it is not an exact reproduction of the published clustering algorithm.

If the resulting group shares are `p₁, p₂, …`, the entropy in nats is `H = −Σ pᵢ log(pᵢ)`. For comparison with the earlier confidence-like scores, the pilot will report **`1 − H / log(3)`**: higher means that the three samples are more concentrated in one meaning group. With only three replies, that normalized score can take only **1**, **0.4206**, or **0**. It is a coarse consistency measure, not a calibrated probability that the saved reply matches the person. The size of the saved reply's meaning group will be retained as a diagnostic because the entropy alone does not say whether the original prediction belongs to the largest group.

## Comparison fixed before scoring

The pilot will calculate an entropy score for all **1,000** saved NRP-X rows, then compare the same **200 source indices** used in the preceding study. The primary comparison is against its already fitted **two-word-count length control**. Saved **sample agreement** and **verbalized confidence** are further references. All scores will be compared with the same saved Qwen cosine similarity between the original Llama reply and the person's recorded reply. No Qwen outcome will be used to set the NLI threshold or change the clustering rule.

The primary summary will be Spearman's rank correlation with Qwen similarity and the **paired difference in rho** from the length control, with a 95% interval from **2,000 paired bootstrap resamples** (seed `20261220`). Because the semantic score has only three values, splitting it into exact fifths would break ties arbitrarily. The report will instead show the number of records and mean outcome at each score value, plus the blinded NLI audit. A positive point estimate alone will not count as evidence of added value if the paired interval crosses zero or the clustering audit exposes substantial meaning errors.

The 200 outcomes have already been examined in earlier NRP-X work. This is consequently an **exploratory pilot**, even though an earlier file calls them a test set. A fresh, prospectively reserved comparison would be needed for a confirmatory claim. Three samples are much fewer than the ten generations used in a principal evaluation of the published method, and discrete clustering discards token likelihoods. NLI can misunderstand short replies, and semantic consistency can describe a repeatedly wrong answer. Qwen cosine similarity to a single recorded reply is not a human judgment of correctness.

## Inputs and run order

The [experiment notebook](notebooks/01_semantic_entropy.ipynb) validates the inputs, recovers the final posts, writes a predictor-only snapshot, checks the three-reply entropy calculation, and then offers the NLI model preflight. It still stops **before classifying the study records and before evaluation**. The preparation cells use only Python's standard library. The preflight uses [Transformers 5.24.1](https://pypi.org/project/transformers/5.24.1/), specified in [requirements.txt](requirements.txt), and a compatible PyTorch build (provided by Colab's runtime or installed separately for local Jupyter). Open the notebook in Colab or local Jupyter. It creates `runs/<run_id>/input/` and looks for the three saved files below in your mounted Drive or local working directory. It copies only files whose SHA-256 fingerprints match the committed results. Set `NRPX_SEMANTIC_ENTROPY_SOURCE_ROOT` if the earlier outputs are under a different directory:

| File copied into the new run's `input/` folder | Committed source | Purpose |
| --- | --- | --- |
| `nrpx_scored.jsonl` | [Original NRP-X scored replies](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl) | The saved Llama prediction for each source index. Its recorded reply and Qwen outcome are reserved for later evaluation. |
| `additional_samples.jsonl` | [Two extra replies per row](../nrpx-retrieval-agreement/results/test-run-2026-12-16/additional_samples.jsonl) | The two further generations under the same prediction context. |
| `heldout_predictions.csv` | [Earlier 200-row comparison](../nrpx-retrieval-agreement/results/test-run-2026-12-16/heldout_predictions.csv) | The fixed comparison indices and earlier control scores; the outcome column is reserved for later evaluation. |

The notebook also downloads the [pinned public NRP-X English CSV](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) into `data/` and verifies its SHA-256 fingerprint before extracting the final post from each prompt. The CSV's recorded reply is not copied into the predictor-only output.

Set `experiment_root` and a fresh `run_id` in the first code cell, then run the notebook in order. The context-aware protocol uses `pilot-02`; the earlier `pilot-01` folder remains intact. In local Jupyter, the default root is `./data/nrpx-semantic-entropy`, which Git ignores. If an earlier result is absent from both the new run and the source directory, the notebook stops and names the missing file; it cannot recreate a previous model generation by making an empty file. The preparation cells write `runs/<run_id>/predictor_only.jsonl` with exactly `source_index`, `final_post`, and `replies`, followed by `preparation_manifest.json` with input fingerprints and the fixed protocol.

Run the preflight cells after preparation. They check the predictor-only fingerprint, load the pinned tokenizer and model, verify its contradiction/neutral/entailment labels, and test two **synthetic** directions. They also tokenize the 6,000 planned pair directions to count inputs that exceed the model's limit, without classifying those study pairs. The preflight writes `runs/pilot-02/preflights/<preflight_id>/nli_preflight.json` with model and runtime versions, label mapping, length counts, and `ready_for_full_scoring`. It contains no post or reply text or evaluation outcome. If any pair is too long, full scoring waits for a reviewed length policy. An existing preflight record with different content is never overwritten; choose a new `preflight_id` for a changed setup. The later scoring checkpoint will save six directional judgments per row. Meaning-group construction, the blinded audit, evaluation, findings, and a presentation remain separate later checkpoints.

**Contribution:** Fayiz Rahman is preparing this pilot.

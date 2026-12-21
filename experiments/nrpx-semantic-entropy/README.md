# Semantic entropy of repeated NRP-X replies

**Status: exploratory outcome comparison complete.** The `pilot-02` predictor-only protocol, revised NLI preflight, all 6,000 directional probabilities, and 1,000 semantic entropy scores are saved in the Colab run's Drive folder. The grouping completion record reports 34 one-group, 168 two-group, and 798 three-group rows at the frozen 0.5 threshold. The earlier 60-pair audit selection was prepared, but the human audit was withdrawn before annotation or outcome comparison. The frozen scores have now been compared with the previously used 200-row Qwen outcome set; the results are below.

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

## Frozen score

For each pair of the three generated replies, an NLI model estimates entailment in **both directions**. Each side uses the same final post, followed by one reply, in the fixed format `Final post:\n{final_post}\nReply:\n{reply}`. This makes the immediate context visible when the replies are short. A pair counts as equivalent only if both entailment probabilities meet the fixed **0.5** threshold. Replies are considered in saved-first order and added to an existing group only if they are equivalent to **every** member of that group. The NLI model is [`microsoft/deberta-large-mnli` at commit `7296194b9009373def4f7c5dad292651e4b5cf4e`](https://huggingface.co/microsoft/deberta-large-mnli/commit/7296194b9009373def4f7c5dad292651e4b5cf4e). Its runtime versions are recorded by the preflight. A **0.8** threshold is a sensitivity check fixed before looking at Qwen outcomes. With the human audit removed, these groups are DeBERTa's operational judgments, not independently validated meaning labels. This fixed complete-link rule is our adaptation; it is not an exact reproduction of the published clustering algorithm.

The first preflight found **6 of 6,000** directions over the model's **512-token** limit, all from **one** source row; the longest had **556** tokens. The reviewed `shared-final-post-suffix-v1` rule keeps each generated reply verbatim. For a row with any overlong direction, it removes whole leading words from the final post until **all six** directions fit, using the same shortened post in every direction for that row. It keeps at least the post's last word; if the full replies still cannot fit, the notebook stops. The revised preflight shortened source index **842** from 24 to 19 final-post words, bringing its longest direction to exactly 512 tokens. All 6,000 directions now fit. Removing context may alter the NLI judgment, so the final report must flag this row.

If the resulting group shares are `p₁, p₂, …`, the entropy in nats is `H = −Σ pᵢ log(pᵢ)`. For comparison with the earlier confidence-like scores, the pilot reports **`1 − H / log(3)`**: higher means that the three samples are more concentrated in one meaning group. With only three replies, that normalized score can take only **1**, **0.4206**, or **0**. It is a coarse consistency measure, not a calibrated probability that the saved reply matches the person. The size of the saved reply's meaning group is retained as a diagnostic because the entropy alone does not say whether the original prediction belongs to the largest group.

## Comparison fixed before scoring

The pilot calculated an entropy score for all **1,000** saved NRP-X rows, then compared the same **200 source indices** used in the preceding study. The primary comparison is against its already fitted **two-word-count length control**. Saved **sample agreement** and **verbalized confidence** are further references. All scores were compared with the same saved Qwen cosine similarity between the original Llama reply and the person's recorded reply. No Qwen outcome was used to set the NLI threshold or change the clustering rule.

The primary summary is Spearman's rank correlation with Qwen similarity and the **paired difference in rho** from the length control, with a 95% interval from **2,000 paired bootstrap resamples** (seed `20261220`). Because the semantic score has only three values, splitting it into exact fifths would break ties arbitrarily. The report instead shows the number of records and mean outcome at each score value. Without independent pair labels, the report cannot estimate NLI grouping accuracy.

## Exploratory outcome result

The [evaluation notebook](notebooks/02_evaluate_semantic_entropy.ipynb) rechecked the frozen score and input hashes, independently reconstructed all 1,000 groupings, and joined the saved scores to the fixed 200 comparison rows. The [machine-readable result](results/pilot-02/evaluation_results.json) contains the complete correlations, bootstrap intervals, score-level means, and artifact fingerprints.

| Predictor signal | Spearman rho with Qwen similarity | 95% paired-bootstrap interval |
| --- | ---: | ---: |
| Semantic confidence, 0.5 entailment threshold | **−0.002** | −0.156 to +0.153 |
| Previously fitted length control | **+0.295** | +0.153 to +0.426 |
| Sample agreement | −0.124 | −0.268 to +0.023 |
| Verbalized confidence | −0.096 | −0.235 to +0.042 |
| Semantic confidence, 0.8 sensitivity threshold | +0.015 | −0.153 to +0.187 |

The paired difference **semantic minus length** is **−0.297 in rho**, with a 95% bootstrap interval of **−0.496 to −0.083**. On these 200 reused rows, the semantic score did not rank the recorded-reply similarity and performed worse than the length control. This is exploratory evidence for this particular task and scoring protocol, not a general verdict on semantic entropy.

| Semantic confidence | Comparison rows | Mean Qwen similarity |
| ---: | ---: | ---: |
| 0 | 168 | 0.5407 |
| 0.4206 | 27 | 0.5148 |
| 1 | 5 | 0.6718 |

The highest score level contains only five comparison rows; its higher mean does not create an overall monotonic ranking. Source **617**, the coffee example above, has semantic confidence **1** because all three Llama samples give the same answer, while the recorded person answered “Both.” Its saved Qwen similarity is **0.6363**. Source **842**, whose final-post context was shortened for NLI, is **not** in the 200-row comparison, though the shortened context remains a limitation of the 1,000 saved scores. Without the withdrawn audit, the DeBERTa equivalence judgments have no independent accuracy estimate. Qwen similarity to one recorded reply remains a proxy outcome, not human-rated correctness.

The 200 outcomes have already been examined in earlier NRP-X work. This is consequently an **exploratory pilot**, even though an earlier file calls them a test set. A fresh, prospectively reserved comparison would be needed for a confirmatory claim. Three samples are much fewer than the ten generations used in a principal evaluation of the published method, and discrete clustering discards token likelihoods. NLI can misunderstand short replies, and semantic consistency can describe a repeatedly wrong answer. Without an audit, such NLI errors cannot be measured here. Qwen cosine similarity to a single recorded reply is not a human judgment of correctness.

## Inputs and run order

The [scoring notebook](notebooks/01_semantic_entropy.ipynb) validates the inputs, recovers the final posts, writes a predictor-only snapshot, checks the three-reply entropy calculation, runs the NLI preflight and directional scorer, and forms outcome-blind meaning groups. It stops **before outcome evaluation**. The separate [evaluation notebook](notebooks/02_evaluate_semantic_entropy.ipynb) reads the saved scores and the fixed comparison CSV; it needs only Python's standard library and does not reload DeBERTa. Preparation and grouping also need only Python's standard library. The NLI cells use [Transformers 5.24.1](https://pypi.org/project/transformers/5.24.1/), specified in [requirements.txt](requirements.txt), and a compatible PyTorch build (provided by Colab's runtime or installed separately for local Jupyter). Open the scoring notebook in Colab or local Jupyter. It creates `runs/<run_id>/input/` and looks for the three saved files below in your mounted Drive or local working directory. It copies only files whose SHA-256 fingerprints match the committed results. Set `NRPX_SEMANTIC_ENTROPY_SOURCE_ROOT` if the earlier outputs are under a different directory:

| File copied into the new run's `input/` folder | Committed source | Purpose |
| --- | --- | --- |
| `nrpx_scored.jsonl` | [Original NRP-X scored replies](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl) | The saved Llama prediction for each source index. Its recorded reply and Qwen outcome are excluded from grouping and used only during evaluation. |
| `additional_samples.jsonl` | [Two extra replies per row](../nrpx-retrieval-agreement/results/test-run-2026-12-16/additional_samples.jsonl) | The two further generations under the same prediction context. |
| `heldout_predictions.csv` | [Earlier 200-row comparison](../nrpx-retrieval-agreement/results/test-run-2026-12-16/heldout_predictions.csv) | The fixed comparison indices and earlier control scores; the outcome column is used only in the separate evaluation notebook. |

The notebook also downloads the [pinned public NRP-X English CSV](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) into `data/` and verifies its SHA-256 fingerprint before extracting the final post from each prompt. The CSV's recorded reply is not copied into the predictor-only output.

Set `experiment_root` and a fresh `run_id` in the first code cell, then run the notebook in order. The context-aware protocol uses `pilot-02`; the earlier `pilot-01` folder remains intact. In local Jupyter, the default root is `./data/nrpx-semantic-entropy`, which Git ignores. If an earlier result is absent from both the new run and the source directory, the notebook stops and names the missing file; it cannot recreate a previous model generation by making an empty file. The preparation cells write `runs/<run_id>/predictor_only.jsonl` with exactly `source_index`, `final_post`, and `replies`, followed by `preparation_manifest.json` with input fingerprints and the fixed protocol.

Run the preflight cells after preparation. They check the predictor-only fingerprint, load the pinned tokenizer and model, verify its contradiction/neutral/entailment labels, and test two **synthetic** directions. They tokenize the 6,000 original pair directions, apply the reviewed length rule, and tokenize all prepared directions again, without classifying study pairs. The notebook uses `preflight_id = "deberta-large-suffix-01"`; it leaves the earlier `deberta-large-01` record intact. The saved `runs/pilot-02/preflights/<preflight_id>/nli_preflight.json` records both length audits, affected row counts, a fingerprint of all prepared NLI texts, model and runtime versions, and `ready_for_full_scoring = true`. It contains no post or reply text or evaluation outcome. An existing preflight record with different content is never overwritten.

**Directional scoring is complete in the saved `pilot-02` run.** Sections 8.1–8.4 verify the preflight, classify the six directions per row, and save 25-row JSONL chunks under `runs/pilot-02/scorings/deberta-large-suffix-01/chunks/`. A rerun verifies and skips completed chunks. The assembled `nli_probabilities.jsonl` and `scoring_completion.json` contain all 1,000 rows and 6,000 directions; the latter records SHA-256 fingerprints for the result and all 40 chunks. Each direction has full three-class probabilities and a token count, without post text, reply text, recorded human reply, or Qwen outcome. A changed setup or malformed existing file stops the run instead of silently overwriting it.

**Meaning grouping is complete in the saved `pilot-02` run.** Sections 9.1–9.4 verify scoring fingerprints and the frozen `0.5` primary and `0.8` sensitivity thresholds, then apply saved-first complete-link grouping. They wrote `runs/pilot-02/groupings/complete-link-01/semantic_entropy_scores.jsonl`, `grouping_config.json`, and `grouping_completion.json`. The primary group counts are 34/168/798 for one/two/three groups; 141 rows change grouping at the sensitivity threshold. These files use only prediction-time signals and never open the recorded reply or Qwen outcome.

**Protocol amendment after scoring:** The frozen preparation manifest records a planned 60-pair human audit, and the earlier run generated its unlabeled selection files. The audit was withdrawn after semantic scores were saved and before the 200-row outcome evaluation. This decision followed discussion of the already known outcome for source 617, so it is not an outcome-blind protocol change. The manifest and existing selection files remain as historical records; no audit labels or conclusions will be used. This change does not alter the saved NLI probabilities, thresholds, groups, or scores.

**Outcome evaluation is complete.** The evaluation notebook verifies the saved hashes, joins the frozen semantic scores to the previously used 200 comparison indices, calculates the planned correlations and paired bootstrap interval, and reports score-level outcome summaries and the shortened-context limitation. It does not re-fit the NLI threshold or grouping rule from outcomes. The scoring notebook releases its Colab runtime after the final grouping cell verifies and flushes its saved files. The evaluation notebook also releases its runtime after saving and verifying the result. If a cell stops early, use **Runtime → Disconnect and delete runtime**; closing the tab alone does not release the runtime.


**Contribution:** Fayiz Rahman is preparing this pilot.

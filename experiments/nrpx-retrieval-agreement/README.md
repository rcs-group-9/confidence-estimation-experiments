# Retrieval and sample agreement on NRP-X

The [first NRP-X run](../nrpx-verbalized-confidence/README.md) saved one Llama reply, a verbalized-confidence score, and the reply's embedding similarity to what the person wrote for each of 1,000 conversation records. A later [signal comparison](../nrpx-history-model-signals/README.md) found that adding history and model scores to a fitted predictor did not clearly improve on a two-length-feature control. This study asks whether two simpler signals are useful: does the saved reply resemble earlier replies to similar posts, and does Llama produce similar replies when asked two more times?

The completed **16 December 2026** run calculates both signals for all **1,000** NRP-X English records and evaluates them on the **same 200 records** used in the preceding comparison. History retrieval had Spearman's **rho = +0.310** with the saved Qwen similarity outcome; the prior length control had **+0.295**. Their paired difference, **+0.015**, has a 95% bootstrap interval from **−0.135 to +0.170**, so this run does not establish added value over length. Sample agreement had **rho = −0.124**. The previously examined comparison set makes these exploratory results.

## The prediction task and data unit

One row of the public [NRP-X English CSV](https://github.com/cl-trier/TWON-NRP-X-Dataset/blob/85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv) contains three earlier posts with the person's replies, followed by a final post. The person's response to that final post is stored separately as `authentic_reply`. The earlier NRP-X study used Llama 3.1 8B Instruct to write one reply to the final post. Here that original prediction stays fixed, and two more replies are sampled under the same earlier conversation and final post. The initial generic system instruction is omitted, following the original NRP-X prompt policy.

**One CSV row is one prediction target.** The 1,000 rows are not verified to be 1,000 different people: the file provides no person ID. The predictor scores can use the earlier posts and replies, final post, saved Llama reply, and two new Llama samples. The recorded target reply is kept aside until evaluation. Its only role is in the already saved Qwen cosine similarity used as the outcome.

```mermaid
flowchart LR
    A[Earlier post and reply pairs] --> C[History retrieval]
    B[Final post] --> C
    D[Saved Llama reply] --> C
    A --> E[Two new Llama replies]
    B --> E
    D --> F[Sample agreement]
    E --> F
    C --> G[Compare rankings]
    F --> G
    H[Recorded reply, held aside] --> I[Saved Qwen similarity]
    D --> I
    I --> G
```

### A worked record

Source index **617** is in the reused 200-row comparison set. These are the earlier post–reply examples and final post from its CSV row:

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

The original saved Llama reply was **`@RockyMountViews Neither, for the jolt`**. With the same history and final post, the two additional samples were **`@RockyMountViews Neither, I drink it for the jolt.`** and **`@RockyMountViews Neither, it's for the jolt`**. The saved reply is close to those two samples, giving sample agreement **0.8518**. Its retrieval score from the three earlier post–reply examples is **0.5305**. The prior length model predicted **0.5949**, using **12 words** in the final post and **5 words** in the saved reply.

The person's recorded reply was **`@RockyMountViews Both`**. Qwen's saved cosine similarity between that reply and Llama's original prediction is **0.6363**. The new samples repeat the original choice of “Neither”; the recorded response makes the opposite choice. Agreement among Llama outputs can therefore be high even when they miss an important part of the one recorded response. The aggregate comparison tests whether each score ranks all 200 outcomes, rather than judging a method from this single example.

## How the two signals are calculated

The [Colab notebook](notebooks/01_retrieval_and_agreement.ipynb) reuses the saved Llama reply from the first NRP-X run. It generates **two** additional replies per record with temperature **0.75**, at most **128** new tokens, and seeds `100000 + source_index * 2` and `100001 + source_index * 2`. The 2,000 new texts are saved in full. No recorded target reply is shown to Llama during this step.

For each row, `sentence-transformers/all-MiniLM-L6-v2` embeds ten available texts: the final post, three earlier posts, their three replies, the saved prediction, and two new predictions. The vectors are normalized before cosine comparisons. MiniLM is used to construct the two predictor signals; the outcome remains the prior Qwen3-Embedding-8B cosine similarity between the saved prediction and the recorded response. The two embedding models have different jobs.

**History retrieval** stays inside one conversation row. It compares the final post with each of the three earlier posts. A softmax with fixed temperature **0.1** gives closer posts more weight. It then compares the saved Llama reply with each earlier human reply and takes the weighted mean of those three reply similarities. This is retrieval from the given history, not a search over an external corpus. The temperature was fixed in the run and was not fitted to the outcome.

**Sample agreement** is the mean of two cosine similarities: saved reply versus new sample 1, and saved reply versus new sample 2. The feature file also records the mean of all three pairwise similarities among these generated replies as a diagnostic, but the evaluated agreement score uses the saved-to-new pairs. This measures how consistently Llama answers under repeated sampling, not whether the answer matches the person. Neither signal is trained on NRP-X outcome labels in this follow-up; the MiniLM encoder itself is pretrained.

## Comparison and result

The study takes the **same 200 source indices** recorded in the previous NRP-X signal comparison. It also reuses that study's fitted length-control predictions, which depend on final-post and saved-reply word counts and were fitted on its 800 development rows. The saved verbalized score is included as another reference. Both new signals are evaluated without fitting to the Qwen outcomes. The main measure is Spearman's rank correlation between each score and Qwen similarity. A second measure subtracts the mean outcome among the 40 lowest-scored rows from that among the 40 highest-scored rows.

| Score | Spearman rho | 95% bootstrap interval | Top minus bottom fifth |
| --- | ---: | ---: | ---: |
| History retrieval | **+0.310** | +0.179 to +0.433 | +0.088 |
| Prior length control | +0.295 | +0.157 to +0.424 | +0.089 |
| Sample agreement | −0.124 | −0.271 to +0.031 | −0.024 |
| Saved verbalized confidence | −0.096 | −0.230 to +0.043 | −0.036 |

All four methods are compared on the same 200 rows. With **2,000 paired bootstrap resamples** (seed **20261218**), retrieval minus the length control is **+0.015** in rho, with a 95% interval **−0.135 to +0.170**. Its point estimate is slightly higher, but the interval does not establish an improvement. Sample agreement minus length is **−0.419** (interval **−0.625 to −0.197**). The mean Qwen similarity across the 200 rows is **0.5405**.

As a diagnostic, the notebook fits linear adjustments for the two word counts on the prior **800 development rows**, then correlates adjusted signal and outcome values on the 200 comparison rows. The adjusted association is **+0.234** for retrieval and **−0.054** for sample agreement. These are not new fitted confidence estimators or independent confirmation of transfer.

The same 200 outcomes had already been examined in the preceding NRP-X analysis. The follow-up is therefore exploratory despite reusing the word “test” in saved file names. A high sample-agreement score can reflect a repeated generic or wrong answer. Qwen similarity to one recorded reply is a continuous proxy, not human-rated correctness or a probability of an exact answer. The CSV has no verified person identifiers, and the saved run did not record model checkpoint revisions. A separate dataset or a new prospectively reserved split is needed to assess transfer.

## Saved files and presentation

The [completed result](results/test-run-2026-12-16/) contains the manifest, all **2,000 new reply texts**, both scores and diagnostics for **1,000** source rows, the complete JSON analysis, the **200** reused comparison rows, and the chart. The [results guide](results/README.md) lists the files and their fingerprints. The [presentation](presentations/04_NRPX_retrieval_agreement.pptx) summarizes the methods and observed comparison. New reruns should write to a separate run folder.

## Run the experiment again

Use a Colab CUDA GPU; an A100 is recommended for sampling. [`requirements.txt`](requirements.txt) lists the installable packages. The original manifest identifies the dataset and saved result fingerprints, model IDs, generation settings, seeds, and evaluation rule. It does not record every installed package version, GPU detail, or model checkpoint revision, so generated text and individual embedding scores may differ on a later run.

1. Open the [notebook](notebooks/01_retrieval_and_agreement.ipynb) in Colab, select a GPU runtime, and run the installation and runtime cells.
2. Set `experiment_root` to a folder in **your own Google Drive** and choose a new `run_id`. Copy [`nrpx_scored.jsonl`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl) and [`run_manifest.json`](../nrpx-verbalized-confidence/results/test-run-2026-12-16/run_manifest.json) into `<experiment_root>/input/verbalized/`. Copy [`signals_results.json`](../nrpx-history-model-signals/results/test-run-2026-12-16/signals_results.json) and that run's [`heldout_predictions.csv`](../nrpx-history-model-signals/results/test-run-2026-12-16/heldout_predictions.csv) into `<experiment_root>/input/signals/`. The notebook downloads the public CSV into `input/data/` and verifies all fingerprints.
3. Run the remaining cells in order. The notebook resumes or completes Llama's two samples per row, uses MiniLM to compute the two scores, evaluates the same 200 indices, and writes six output files into `<experiment_root>/runs/<run_id>/`.
4. Confirm that the result JSON reports `n` as **1,000**, `n_new_samples` as **2,000**, and `comparison_set.n` as **200**. The optional final cell packages the six outputs into a ZIP beside the individual files.

**Contribution:** Fayiz Rahman completed the NRP-X retrieval and sample-agreement study.

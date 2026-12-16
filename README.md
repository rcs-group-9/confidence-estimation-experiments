# Confidence Estimation Experiments

Research Case Studies, Group 9 · Universität Trier · WS 2026/27

## Research question

Can a score assigned to an LLM-generated reply tell us how closely that reply will resemble the reply a person actually wrote? We estimate the score **after the model has written its reply and before the authentic reply is revealed**. The authentic reply is used later to evaluate the estimate. A person's earlier posts or replies may be available at prediction time, depending on the dataset.

We study different ways to estimate this uncertainty: a model's stated confidence, features of its generated reply, information retrieved from the person's earlier replies, and agreement across multiple generated replies. The outcome is a specified similarity measure between the generated and authentic replies. Similarity under an embedding model is not a probability of correctness or an exact match to the human reply.

## What this repository maintains

This repository collects the code, method descriptions, and reproducible result summaries for **independent experiments** on that question. An experiment may have its own dataset, model, notebook, dependencies, and evaluation procedure. There is no shared application or required common pipeline. Comparisons should identify the prediction-time information, the outcome definition, and the records used for evaluation.

Each study lives in `experiments/<experiment-name>/` and documents its data, method, baseline, split, evaluation, results, limitations, and run instructions. The [experiment guide](experiments/README.md) defines the minimum record. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to add a study or improve an existing one.

## Current scope

The work includes English and NRP-X reply datasets and several candidate confidence signals. Studies are added here only after their inputs, code, and reported outputs have been checked. An unrun or incomplete experiment must be marked as such in its own folder. This overview makes no claim that any method improves on a baseline.

## Reproducing a result

Start with the README in the relevant experiment folder. Set up that experiment's environment, obtain its data through the documented access route, and run its notebooks or scripts in the stated order. Data and model weights may be restricted or too large to keep in Git. Any comparison should use the same evaluation records and outcome definition, and the held-out authentic replies must remain unavailable to the estimator at prediction time.

## Contributing

Use a branch for one coherent change and open a pull request into `main`. The repository is designed for experiments with separate codebases, so contributors need only run the checks relevant to the folder they change. See [CONTRIBUTING.md](CONTRIBUTING.md) for cloning, sparse checkout, branch names, commits, and review.

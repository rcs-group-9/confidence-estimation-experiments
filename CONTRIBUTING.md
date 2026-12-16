# Contributing

This repository contains independent confidence estimation experiments. Keep each experiment's code, dependencies, and result record in its own folder under `experiments/`. Changes to a common evaluation convention should be discussed in a pull request before they are applied across studies.

## Get the repository

Ask a maintainer for access. For a new experiment, a normal clone is simplest:

```sh
git clone https://github.com/rcs-group-9/confidence-estimation-experiments.git
cd confidence-estimation-experiments
git switch -c experiment-name/short-task
```

Git cannot clone only one directory. To work on **one existing experiment** without checking out all the others, use a partial clone with sparse checkout. Replace the folder and branch names below:

```sh
git clone --filter=blob:none --sparse https://github.com/rcs-group-9/confidence-estimation-experiments.git
cd confidence-estimation-experiments
git sparse-checkout set experiments/existing-experiment-name
git switch -c experiment-name/short-task
```

This still creates a Git clone of the repository. Root-level files remain visible; most other file contents are fetched only if needed. Run `git status` before committing. If forking is enabled for the repository, contributors without write access can fork it and open a pull request from their fork. A fork also contains the repository history, not just one experiment directory. If forking is disabled, ask a maintainer for repository access and work on a branch.

## Branches and pull requests

Start from an up-to-date `main` and make one branch per task. When a Jira issue exists, use its key followed by a short description, such as `RCS-123/add-evaluation`. Until Jira is in use, use `experiment-name/short-task`. The issue key identifies a task more precisely than the board name. Link the Jira issue in the pull request. Do not push directly to `main`. Keep unrelated experiments in separate pull requests.

```sh
git switch main
git pull --ff-only
git switch -c experiment-name/short-task
# Make and check your changes.
git push -u origin HEAD
```

Open a pull request into `main` and request at least one review before merging. Address review comments on the same branch. The pull request template asks for the changed experiment, evidence, reproducibility steps, and limitations. A draft pull request is useful for work that still needs a run or review.

## Commits and checks

Make each commit a coherent, reviewable change. Use a short imperative subject that says what changed, such as `docs: describe data selection` or `feat: add evaluation script`. Commit messages should describe the change; the pull request should explain why it was needed. Avoid combining a new method with unrelated cleanup.

Before opening a pull request:

1. Run `git status` and review `git diff` and `git diff --cached`.
2. Run the notebook or checks documented by the experiment you changed. Report any unavailable GPU, dataset, or model rather than implying the run succeeded.
3. Check notebook outputs for credentials, personal data, machine-specific paths, and large embedded results.
4. Confirm that the experiment README and result summary match the code and saved outputs.

No common test suite is required across independent experiments. Add focused tests when they protect a substantive calculation or data split.

## Experiment record

Follow the [experiment guide](experiments/README.md) and [reproducibility guide](docs/reproducibility.md). Every submitted study should state the question, status, data provenance and access, prediction-time inputs, method, baseline, split, metric, results, limitations, environment, and run order. Record model and dataset versions, random seeds, sample selection, and exclusions. Distinguish exploratory analysis from held-out evaluation. Include null and inconclusive results.

Information reserved for evaluation must not enter the estimate or the tuning of a method on a held-out test set. When comparing scores, use the same records and outcome definition or explain why that was impossible.

## Data and generated files

Do not commit private or licensed datasets, credentials, personal information, model weights, checkpoints, virtual environments, caches, or large generated outputs. Link to an approved data source or explain the access procedure. Small tables and plots are welcome when they substantiate a reported finding and their producing code is included.

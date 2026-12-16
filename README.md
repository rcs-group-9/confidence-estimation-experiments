# Confidence Estimation Experiments

Research Case Studies, Group 9 · Universität Trier · WS 2026/27

## Research question

The project studies how to estimate confidence in LLM-generated responses. One central question is whether a score assigned after a response is generated can anticipate how well it agrees with a reference response that is revealed later. Each experiment defines what information is available when the score is assigned, what outcome is being predicted, and how the estimate is evaluated.

## What this repository maintains

This repository collects code, method descriptions, and results from the project's experiments. Each experiment can use its own dataset, models, notebooks, dependencies, and evaluation procedure. Contributors do not need to fit their work into a common codebase. The documentation for each experiment should make its setup and findings understandable on their own.

Each study lives in `experiments/<experiment-name>/` and documents its data, method, baseline, split, evaluation, results, limitations, and run instructions. The [experiment guide](experiments/README.md) defines the minimum record. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to add a study or improve an existing one.

The repository overview does not list methods or results. Those belong in the relevant experiment folders, alongside the code and evidence that produced them. An experiment that has not been run should be marked as planned or in progress.

## Reproducing a result

Start with the README in the relevant experiment folder. Set up its environment, obtain the data through the documented access route, and run the notebooks or scripts in the stated order. Data and model weights may be restricted or too large to keep in Git. The [reproducibility guide](docs/reproducibility.md) lists what each experiment should record so its results can be checked.

## Contributing

Use a branch for one coherent change and open a pull request into `main`. The repository is designed for experiments with separate codebases, so contributors need only run the checks relevant to the folder they change. See [CONTRIBUTING.md](CONTRIBUTING.md) for cloning, sparse checkout, branch names, commits, and review.

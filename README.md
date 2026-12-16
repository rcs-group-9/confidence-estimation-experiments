# Confidence Estimation Experiments

Research Case Studies, Group 9 · Universität Trier · WS 2026/27

An LLM can write a convincing response. At that point, the response we want to compare it with may still be unknown. Can the model, or a method built around it, estimate how well its response will hold up once that reference is available?

This repository brings together the project's experiments on confidence estimation for LLM-generated responses. The question is shared; the datasets, methods, and code can differ. Each experiment records what information was available when its estimate was made, what it tried to predict, and how the estimate was evaluated.

## The research setup

In a typical experiment, the model produces a response, a confidence estimate is assigned, and the reference response is revealed afterward for evaluation. The estimate must be based on information available at the time it is made. Each experiment defines its own outcome and metric, so a confidence score should be read in the context of that experiment.

## Finding your way around

| Location | What it contains |
| --- | --- |
| [`experiments/`](experiments/README.md) | Where independent studies and their code, environments, and results belong. |
| [Experiment README template](docs/experiment-readme-template.md) | The information to record when adding a study. |
| [Reproducibility guide](docs/reproducibility.md) | How to document data, splits, versions, run order, and reported outputs. |
| [Contributing guide](CONTRIBUTING.md) | Repository access, branches, pull requests, and working on one experiment folder. |

As studies are added, each folder should have a README covering its question, data, method, baseline, evaluation, findings, and limitations. Its run instructions should take you from the required inputs to the reported result. Planned and incomplete work should be marked in its folder.

## Working in this repository

Experiments can use different codebases and dependencies. Keep the files needed to understand and rerun a study in its own folder. When adding a result, include the code that produced it and enough detail to identify the evaluated records and environment.

Contributions go through a branch and pull request. Once Jira is in use, branches can carry the issue key; the [contributing guide](CONTRIBUTING.md) gives the current naming and review workflow.

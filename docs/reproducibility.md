# Reproducing an experiment

Each experiment must give another contributor enough information to rerun its analysis and check the reported result. The steps belong in that experiment's README, because datasets and codebases differ. This page lists the information that should be recorded across the repository.

## Record the inputs

Give the dataset source and version, access instructions, selection rules, exclusions, and number of records at each stage. If data cannot be committed, provide a stable identifier or a checksum where permitted. Record the model name and exact revision or checkpoint used. Identify the fields available when the estimate was made and the fields reserved for evaluation.

Describe how train, validation, and test records were chosen. Save the split IDs or the code and seed that reconstruct them, subject to data permissions. State whether records from the same person, conversation, or source can appear in more than one split. A result cannot be checked if the evaluated rows are unknown.

## Record the environment and run order

Include a dependency file in the experiment folder and note the Python or other runtime version. Record hardware only when it affects the run, such as a GPU type or memory limit. A Colab notebook should state its runtime requirements and use configurable data paths rather than one person's Drive location.

List the notebooks or commands in execution order, starting from a fresh environment or kernel. State which steps download data, train a model, produce scores, and calculate the final metrics. Record random seeds. If a library or GPU operation remains nondeterministic, say so and report the variation that matters to the conclusion.

## Connect results to code

For every reported table or figure, identify the notebook cell or command that produces it and the expected output path. Record the sample size, metric definition, and baseline used for comparison. Keep a small result file or figure when it helps a reviewer check the claim. Report failed and incomplete runs as such.

Before a result is marked completed, rerun the documented steps or state exactly which steps could not be rerun and why. A previous notebook output is evidence of a past run, but it does not replace instructions for producing it again.

Use the [experiment README template](experiment-readme-template.md) to record these details. Do not commit restricted data, personal information, credentials, or large model artifacts to make a run appear self-contained.

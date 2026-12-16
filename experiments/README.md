# Experiments

Each folder here is a separate study. It may have its own codebase, environment, data access method, and notebook layout. Name folders for the experiment rather than the contributor. Use a short name that will still make sense if the method or dataset changes.

An experiment folder should normally contain a `README.md`, the notebooks or scripts that produced the result, a dependency specification such as `requirements.txt` or `environment.yml`, and small result tables or figures where useful. Do not copy restricted datasets or model weights into Git.

## Experiment README checklist

1. **Question and status:** hypothesis; planned, running, completed, or superseded.
2. **Data:** source and version, unit of analysis, inclusion and exclusion rules, record count, access route, and any person- or conversation-level grouping.
3. **Prediction point:** exactly what was known when the estimate was made, and what information was only revealed for evaluation.
4. **Method:** score definitions or trained model, input features, training labels, parameters, versions, seeds, and how the score was applied to held-out rows.
5. **Outcome and controls:** target measure, evaluation metric, relevant baselines, and the exact records compared.
6. **Evaluation:** split, sample size, ranking or calibration metrics as appropriate, uncertainty estimates, and paired comparisons. Say whether analysis was exploratory or held out.
7. **Results and limitations:** exact numbers linked to producing code or saved output, null results, failed runs, possible leakage, and limits of generalization.
8. **Run instructions:** environment setup, data placement, notebook or command order, hardware needs, and output locations without machine-specific absolute paths.

An experiment is not ready for handover if its data split, prediction-time inputs, or producing notebook cannot be identified. Copy [the README template](../docs/experiment-readme-template.md) to start a new folder, and use the [reproducibility guide](../docs/reproducibility.md) to check what must be recorded.

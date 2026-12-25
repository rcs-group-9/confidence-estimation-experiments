"""Combine the probe with this person's own history, and compare it with the project's earlier signals.

Every method is refitted on the same user-separated folds, once per outcome. The recorded reply is used
only for the outcomes and to infer users.
"""

import argparse
import csv
import json
import shutil

import numpy as np

from evaluate_probe import (
    COMPONENTS, FOLDS, RESAMPLES, SEEDS, bayesian_ridge, infer_users, make_folds, prr, spearman,
    surface_features, user_match,
)
from extract_features import DATA, SCORED_SHA256, STUDY, check, default_device, embed, load_rows, strip_handles

SIGNALS = STUDY.parent / "nrpx-retrieval-agreement/results/test-run-2026-12-16/retrieval_agreement_features.jsonl"
SIGNALS_SHA256 = "8b8ace0207f8804f2f1529431016534df2def3a98853705ab01895f240a25797"
STATES = {name: DATA / f"{name}_states.npz" for name in ("writer", "outsider")}
DEPTH = 0.5  # Share of each large model's layers, fixed before its results were seen.
BOOTSTRAP_SEED = 20261225
MAIN, CLEAN, MATCH = "Qwen similarity", "MiniLM similarity without handles", "User match"
OURS, WRONG = "Person-aware model", "Person-aware model, wrong person"
EARLIER = "Length + earlier signals"
METHODS = {
    "Length control": ("length",),
    EARLIER: ("length", "earlier"),
    "Probe, reply tokens": ("state",),
    "Length + person signals": ("length", "person"),
    WRONG: ("state", "surface", "wrong_person"),
    OURS: ("state", "surface", "person"),
    "Person-aware + earlier signals": ("state", "surface", "person", "earlier"),
}
LARGE = {
    "Writer (Llama 8B), reading the reply": ("writer_reply",),
    "Outsider (Qwen 7B), reading the reply": ("outsider_reply",),
    "Writer (Llama 8B), before replying": ("writer_before",),
    "Outsider (Qwen 7B), before replying": ("outsider_before",),
}


def style(text):
    """Nine habits visible in one reply. Leading handles are counted, then ignored."""
    body = strip_handles(text)
    letters = [c for c in body if c.isalpha()]
    return np.array([
        np.log1p(len(body.split())), text[: len(text) - len(body)].count("@"),
        any(ord(c) >= 0x2600 for c in body), "http" in body, "?" in body, "!" in body,
        body[-1:] in ".!?…", bool(letters) and letters[0].islower(),
        sum(c.isupper() for c in letters) / max(len(letters), 1),
    ], dtype=float)


def person_signals(reply, reply_vector, post_vector, past_replies, past_reply_vectors, past_post_vectors):
    """24 features: usual habits, departure from them, and closeness in wording and topic."""
    habits = np.stack([style(text) for text in past_replies])
    wording, topic = past_reply_vectors @ reply_vector, past_post_vectors @ post_vector
    weight = np.exp((topic - topic.max()) / 0.1)
    pairs = (past_reply_vectors @ past_reply_vectors.T)[np.triu_indices(len(past_replies), 1)]
    return np.concatenate([
        habits.mean(0), abs(style(reply) - habits.mean(0)),
        [habits[:, 0].std(), wording.max(), wording.mean(), (weight * wording).sum() / weight.sum(),
         topic.max(), pairs.mean() if len(pairs) else 0.0],
    ])


def history_vectors(rows, device):
    """Embeddings of the earlier posts and replies, cached in data/."""
    posts = [[m["content"] for m in r["messages"][:-1] if m["role"] == "user"] for r in rows]
    replies = [[m["content"] for m in r["messages"] if m["role"] == "assistant"] for r in rows]
    path = DATA / "history_features.npz"
    if not path.exists():
        np.savez_compressed(
            path, posts=embed([t for texts in posts for t in texts], device),
            replies=embed([strip_handles(t) for texts in replies for t in texts], device))
    split = lambda values, texts: np.split(values, np.cumsum([len(t) for t in texts])[:-1])
    with np.load(path) as saved:
        return replies, split(saved["replies"], replies), split(saved["posts"], posts)


def large_model_states(n):
    """Optional states from notebooks/01_writer_and_outsider_states.ipynb, which needs a GPU."""
    if not all(path.exists() for path in STATES.values()):
        return {}
    blocks = {}
    for name, path in STATES.items():
        with np.load(path) as saved:
            if str(saved["replies_sha256"]) != SCORED_SHA256:
                raise ValueError(f"{path.name} was made from other replies")
            depth = saved["depths"].tolist().index(DEPTH)
            for part in ("reply", "before"):
                values = saved[part][:, depth].astype(np.float32)
                if len(values) != n or not np.isfinite(values).all():
                    raise ValueError(f"{path.name} must hold valid states for all {n} replies")
                blocks[f"{name}_{part}"] = values
    return blocks


def project(train, test):
    """Standardise a narrow block, or reduce a wide one with PCA and give it one shared scale."""
    train, test = np.asarray(train, float), np.asarray(test, float)
    mean = train.mean(0)
    a, b = train - mean, test - mean
    if a.shape[1] <= COMPONENTS:
        scale = a.std(0)
        scale[scale < 1e-9] = np.inf
        return a / scale, b / scale
    values, vectors = np.linalg.eigh(a @ a.T)
    keep = np.argsort(values)[::-1][:COMPONENTS]
    axes = a.T @ vectors[:, keep] / np.sqrt(values[keep]) / np.sqrt(values[keep].mean() / len(a))
    return a @ axes, b @ axes


def out_of_fold(blocks, methods, outcomes, folds):
    """Held-out predictions of every method, trained separately for every outcome."""
    result = {name: {method: np.empty(len(folds)) for method in methods} for name in outcomes}
    for fold in range(FOLDS):
        train, test = folds != fold, folds == fold
        ready = {part: project(blocks[part][train], blocks[part][test])
                 for part in {p for parts in methods.values() for p in parts}}
        for method, parts in methods.items():
            a, b = (np.hstack([ready[p][side] for p in parts]) for side in (0, 1))
            for name, outcome in outcomes.items():
                result[name][method][test] = bayesian_ridge(a, outcome[train], b)
    return result


def weighted_spearman(a, b, counts):
    """Spearman's rho for many resamples at once. counts[r, i] says how often row i is in resample r."""
    def ranks(values):
        _, inverse = np.unique(values, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(inverse[order]) > 0])
        per_value = np.add.reduceat(counts[:, order], starts, axis=1)
        return (np.cumsum(per_value, axis=1) - (per_value - 1) / 2)[:, inverse]

    total = counts.sum(1, keepdims=True)
    x, y = ranks(a), ranks(b)
    x -= (counts * x).sum(1, keepdims=True) / total
    y -= (counts * y).sum(1, keepdims=True) / total
    return (counts * x * y).sum(1) / np.sqrt((counts * x * x).sum(1) * (counts * y * y).sum(1))


def interval(values):
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Name of a new folder under results/")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    output = STUDY / "results" / args.run_id
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose another --run-id; saved runs are never replaced.")

    rows, features = load_rows(), dict(np.load(DATA / "features.npz"))
    check(SIGNALS, SIGNALS_SHA256)
    with SIGNALS.open(encoding="utf-8") as file:
        earlier = {item["source_index"]: item for item in map(json.loads, file)}
    n, users, replies = len(rows), infer_users(rows), [r["reply"] for r in rows]
    past, past_vectors, past_posts = history_vectors(rows, args.device)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    signals = lambda source: np.stack([
        person_signals(replies[i], features["reply_clean"][i], features["post"][i],
                       past[j], past_vectors[j], past_posts[j]) for i, j in enumerate(source)])
    surface = surface_features([len(r["messages"][-1]["content"].split()) for r in rows], replies)
    blocks = {
        "length": surface[:, :2], "surface": surface, "state": features["reply_state"],
        "person": signals(range(n)),
        "earlier": np.array([[earlier[i]["retrieval"], earlier[i]["sample_agreement"], r["confidence"]]
                             for i, r in enumerate(rows)]),
    } | large_model_states(n)
    methods = METHODS | (LARGE if "writer_reply" in blocks else {})

    fixed = {MAIN: np.array([r["similarity"] for r in rows]),
             CLEAN: (features["reply_clean"] * features["recorded_clean"]).sum(1)}
    lengths = np.log1p([len(r["authentic_reply"]) for r in rows])
    runs = []
    for seed in range(SEEDS):
        folds = make_folds(users, seed)
        # A new stranger per row in every repeat, so the control does not hang on one lucky or unlucky draw.
        blocks["wrong_person"] = signals([rng.choice(np.flatnonzero(users != user)) for user in users])
        outcomes = fixed | {MATCH: user_match(features, users, folds, lengths)}
        runs.append((out_of_fold(blocks, methods, outcomes, folds), outcomes, folds))

    groups = users.max() + 1
    counts = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        groups, np.full(groups, 1 / groups), size=RESAMPLES)[:, users].astype(float)

    def draws(method, trained_on, scored_on):
        return np.mean([weighted_spearman(p[trained_on][method], y[scored_on], counts) for p, y, _ in runs], axis=0)

    def mean(metric, method, trained_on, scored_on):
        return float(np.mean([metric(p[trained_on][method], y[scored_on]) for p, y, _ in runs]))

    results = {"n": n, "inferred_users": int(groups), "folds": FOLDS, "seeds": SEEDS,
               "pca_components": COMPONENTS, "bootstrap_resamples": RESAMPLES,
               "bootstrap_seed": BOOTSTRAP_SEED, "large_model_depth": DEPTH if len(methods) > len(METHODS) else None,
               "outcomes": {}}
    for name in runs[0][1]:
        resampled = {method: draws(method, name, name) for method in methods}
        results["outcomes"][name] = {method: {
            "spearman": mean(spearman, method, name, name), "prr": mean(prr, method, name, name),
            "rho_ci95": interval(values), "person_aware_minus_method_ci95": interval(resampled[OURS] - values),
        } for method, values in resampled.items()}
        print(f"\n{name}")
        for method, r in results["outcomes"][name].items():
            low, high = r["person_aware_minus_method_ci95"]
            print(f"  {method:40} rho {r['spearman']:+.3f}  PRR {r['prr']:+.3f}"
                  f"  person-aware minus this [{low:+.3f}, {high:+.3f}]")
        gains = {f"{EARLIER} minus length control": resampled[EARLIER] - resampled["Length control"]}
        if len(methods) > len(METHODS):
            gains |= {f"Writer minus outsider, {stage}":
                      resampled[f"Writer (Llama 8B), {stage}"] - resampled[f"Outsider (Qwen 7B), {stage}"]
                      for stage in ("reading the reply", "before replying")}
        results.setdefault("other_differences_ci95", {})[name] = {k: interval(v) for k, v in gains.items()}
        for label, (low, high) in results["other_differences_ci95"][name].items():
            print(f"  {label}: [{low:+.3f}, {high:+.3f}]")

    # A model trained for one similarity score need not rank the other.
    results["trained_on_one_scored_on_the_other"] = {
        f"{method}: trained on {a}, scored on {b}": {
            "spearman": mean(spearman, method, a, b), "rho_ci95": interval(draws(method, a, b))}
        for method in ("Length control", OURS) for a, b in ((MAIN, CLEAN), (CLEAN, MAIN))}
    results["rho_between_the_two_similarity_scores"] = spearman(fixed[MAIN], fixed[CLEAN])
    print("\nTrained on one score, scored on the other")
    for label, r in results["trained_on_one_scored_on_the_other"].items():
        print(f"  {label}: rho {r['spearman']:+.3f} [{r['rho_ci95'][0]:+.3f}, {r['rho_ci95'][1]:+.3f}]")

    output.mkdir(parents=True)
    (output / "person_aware_results.json").write_text(json.dumps(results, indent=2) + "\n")
    shutil.copy(DATA / "extraction_manifest.json", output / "extraction_manifest.json")
    predictions, outcomes, folds = runs[0]
    with (output / "person_aware_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["source_index", "inferred_user", "fold", "trained_on", "observed", *methods])
        for name in outcomes:
            for i in range(n):
                writer.writerow([i, users[i], folds[i], name, f"{outcomes[name][i]:.6f}",
                                 *(f"{predictions[name][m][i]:.6f}" for m in methods)])
    print("Saved", output)


if __name__ == "__main__":
    main()

"""Evaluate the hidden-state probe against text controls on NRP-X, with inferred users kept apart."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from extract_features import DATA, STUDY, load_rows, strip_handles

FOLDS, SEEDS, COMPONENTS, DISTRACTORS, RESAMPLES = 5, 5, 64, 20, 2000
PROBE, LENGTH = "Hidden-state probe, reply tokens", "Length control, 2 word counts"
COMPARISON = STUDY.parent / "nrpx-retrieval-agreement/results/test-run-2026-12-16/heldout_predictions.csv"


def infer_users(rows):
    """Link rows that share a person's reply of over 40 characters. NRP-X has no user ID."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        own = {m["content"] for m in row["messages"] if m["role"] == "assistant"}
        for text in own | {row["authentic_reply"]}:
            if len(text) > 40:
                parent[find(i)] = find(first.setdefault(text, i))
    # Number users by first appearance, so the splits do not depend on set ordering.
    number = {}
    return np.array([number.setdefault(find(i), len(number)) for i in range(len(rows))])


def make_folds(groups, seed):
    """Assign whole groups, in random order, to the currently smallest fold."""
    sizes, fold_of = np.zeros(FOLDS), {}
    for group in np.random.default_rng(seed).permutation(groups.max() + 1):
        fold_of[group] = int(sizes.argmin())
        sizes[fold_of[group]] += (groups == group).sum()
    return np.array([fold_of[group] for group in groups])


def bayesian_ridge(x, y, x_new):
    """Linear regression with noise and weight precision set by evidence maximisation."""
    mean, offset = x.mean(0), y.mean()
    u, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    target, projected, eigen = y - offset, u.T @ (y - offset), s**2
    alpha, lam = 1 / max(target.var(), 1e-12), 1.0
    for _ in range(300):
        coef = s * projected / (eigen + lam / alpha)
        gamma = (alpha * eigen / (lam + alpha * eigen)).sum()
        residual = ((target - u @ (s * coef)) ** 2).sum()
        previous = alpha, lam
        alpha = (len(y) - gamma + 1e-6) / (residual + 1e-6)
        lam = (gamma + 1e-6) / ((coef**2).sum() + 1e-6)
        if abs(alpha - previous[0]) < 1e-6 * alpha and abs(lam - previous[1]) < 1e-6 * lam:
            break
    coef = s * projected / (eigen + lam / alpha)
    return (x_new - mean) @ (vt.T @ coef) + offset


def fit_predict(x, y, train, test):
    """Fit scaling or PCA, then the regression, on training rows only."""
    a, b, mean = x[train], x[test], x[train].mean(0)
    if x.shape[1] > COMPONENTS:
        axes = np.linalg.svd(a - mean, full_matrices=False)[2][:COMPONENTS]
        return bayesian_ridge((a - mean) @ axes.T, y[train], (b - mean) @ axes.T)
    scale = a.std(0) + 1e-9
    return bayesian_ridge((a - mean) / scale, y[train], (b - mean) / scale)


def out_of_fold(x, y, folds):
    prediction = np.empty(len(folds))
    for fold in range(FOLDS):
        prediction[folds == fold] = fit_predict(x, y, folds != fold, folds == fold)
    return prediction


def spearman(a, b):
    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def prr(score, outcome):
    """Prediction-rejection ratio: 1 for an oracle ranking, about 0 for a random one."""
    def area(order):
        return (np.cumsum(outcome[order]) / np.arange(1, len(outcome) + 1)).mean()
    base, oracle = outcome.mean(), area(np.argsort(-outcome, kind="stable"))
    return float((area(np.argsort(-score, kind="stable")) - base) / (oracle - base))


def user_match(features, users, folds, lengths):
    """Share of 20 same-fold replies by other users that are further from the prediction."""
    posts, scores = features["post"] @ features["post"].T, np.empty(len(users))
    for i in range(len(users)):
        pool = np.flatnonzero((folds == folds[i]) & (users != users[i]))
        near = pool[np.argsort(-posts[i, pool], kind="stable")[: 2 * DISTRACTORS]]
        chosen = near[np.argsort(abs(lengths[near] - lengths[i]), kind="stable")[:DISTRACTORS]]
        own = features["reply_clean"][i] @ features["recorded_clean"][i]
        others = features["recorded_clean"][chosen] @ features["reply_clean"][i]
        scores[i] = ((own > others) + 0.5 * (own == others)).mean()
    return scores


def bootstrap(predictions, outcome, groups, reference):
    """Percentile intervals for each rho and for reference minus each method, resampling groups."""
    rng, draws = np.random.default_rng(20261222), []
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    for _ in range(RESAMPLES):
        pick = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        draws.append([spearman(p[pick], outcome[pick]) for p in predictions.values()])
    draws = np.array(draws)
    gaps = draws[:, [list(predictions).index(reference)]] - draws
    interval = lambda values: [float(v) for v in np.percentile(values, [2.5, 97.5])]
    return {
        name: {"rho_ci95": interval(draws[:, j]), "probe_minus_method_ci95": interval(gaps[:, j])}
        for j, name in enumerate(predictions)
    }


def compare(title, inputs, outcome_for, split_groups):
    scores, first = {name: [] for name in inputs}, None
    for seed in range(SEEDS):
        folds = make_folds(split_groups, seed)
        outcome = outcome_for(folds)
        predictions = {name: out_of_fold(x, outcome, folds) for name, x in inputs.items()}
        for name, prediction in predictions.items():
            scores[name].append((spearman(prediction, outcome), prr(prediction, outcome)))
        first = first or (predictions, outcome, folds)
    intervals = bootstrap(first[0], first[1], split_groups, PROBE)
    result = {
        name: {"spearman": float(np.mean(v, 0)[0]), "prr": float(np.mean(v, 0)[1]), **intervals[name]}
        for name, v in scores.items()
    }
    print(f"\n{title}")
    for name, r in result.items():
        low, high = r["probe_minus_method_ci95"]
        print(f"  {name:36} rho {r['spearman']:+.3f}  PRR {r['prr']:+.3f}  probe minus this [{low:+.3f}, {high:+.3f}]")
    return result, first


def surface_features(post_words, replies):
    """Return 10 text features; the first two columns are the length control."""
    characters = np.array([len(text) for text in replies])
    handles = np.array([len(text) - len(strip_handles(text)) for text in replies])
    return np.column_stack([
        np.log1p(post_words), np.log1p([len(text.split()) for text in replies]),
        np.log1p(characters), handles, handles / characters,
        [t.count("@") for t in replies], ["http" in t for t in replies],
        [t.count("?") for t in replies], [t.count("!") for t in replies],
        [sum(ord(c) > 0x2000 for c in t) for t in replies],
    ]).astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Name of a new folder under results/")
    output = STUDY / "results" / parser.parse_args().run_id
    output.mkdir(parents=True)

    rows, features = load_rows(), dict(np.load(DATA / "features.npz"))
    users = infer_users(rows)
    posts = [row["messages"][-1]["content"] for row in rows]
    replies = [row["reply"] for row in rows]
    quality = np.array([row["similarity"] for row in rows])
    surface = surface_features([len(post.split()) for post in posts], replies)
    inputs = {
        LENGTH: surface[:, :2],
        "10 surface features": surface,
        "MiniLM reply embedding": features["reply"],
        "Hidden-state probe, prompt tokens": features["prompt_state"],
        PROBE: features["reply_state"],
    }
    lengths = np.log1p([len(row["authentic_reply"]) for row in rows])
    post_groups = np.unique(posts, return_inverse=True)[1]
    results = {
        "n": len(rows), "inferred_users": int(users.max() + 1), "folds": FOLDS, "seeds": SEEDS,
        "pca_components": COMPONENTS, "bootstrap_resamples": RESAMPLES,
    }
    results["qwen_similarity_unseen_users"], (predictions, _, folds) = compare(
        "Saved Qwen similarity, unseen users", inputs, lambda _: quality, users)
    results["qwen_similarity_unseen_posts"], _ = compare(
        "Saved Qwen similarity, unseen posts", inputs, lambda _: quality, post_groups)
    results["user_match_unseen_users"], _ = compare(
        "User-match score, unseen users", inputs,
        lambda f: user_match(features, users, f, lengths), users)

    # Does the length control depend on copied handles?
    handle_check = {}
    for name, outcome in {
        "MiniLM similarity": (features["reply"] * features["recorded"]).sum(1),
        "MiniLM similarity, handles removed": (features["reply_clean"] * features["recorded_clean"]).sum(1),
    }.items():
        rho = [spearman(out_of_fold(surface[:, :2], outcome, make_folds(users, s)), outcome)
               for s in range(SEEDS)]
        handle_check[name] = {"mean": float(outcome.mean()), "length_control_spearman": float(np.mean(rho))}
    results["handle_check"] = handle_check
    print("\nHandle check", json.dumps(handle_check, indent=2))

    # The 200 rows used by the earlier NRP-X studies.
    with COMPARISON.open(encoding="utf-8") as file:
        saved = list(csv.DictReader(file))
    index = np.array([int(row["source_index"]) for row in saved])
    test = np.isin(np.arange(len(rows)), index)
    linked = np.isin(users, users[test]) & ~test
    results["shared_200_rows"] = {
        "test_rows_with_user_in_other_800": int(np.isin(users[test], users[~test]).sum())}
    for label, train in {"other 800 rows": ~test, "other rows without linked users": ~test & ~linked}.items():
        fitted = np.empty(len(rows))
        fitted[test] = fit_predict(features["reply_state"], quality, train, test)
        methods = {PROBE: fitted[index]} | {
            key: np.array([float(row[key]) for row in saved])
            for key in ("length_control", "retrieval", "verbalized", "sample_agreement")}
        intervals = bootstrap(methods, quality[index], np.arange(len(index)), PROBE)
        results["shared_200_rows"][f"trained on {label}"] = {
            "n_train": int(train.sum()),
            **{m: {"spearman": spearman(v, quality[index]), **intervals[m]} for m, v in methods.items()}}
    print("\nShared 200 rows", json.dumps(results["shared_200_rows"], indent=2))

    (output / "evaluation_results.json").write_text(json.dumps(results, indent=2) + "\n")
    shutil.copy(DATA / "extraction_manifest.json", output / "extraction_manifest.json")
    with (output / "out_of_fold_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["source_index", "inferred_user", "fold", "observed_similarity",
                         "length_control", "surface_features", "minilm_reply", "probe_prompt", "probe_reply"])
        for i in range(len(rows)):
            writer.writerow([i, users[i], folds[i], quality[i], *(f"{p[i]:.6f}" for p in predictions.values())])
    print("Saved", output)


if __name__ == "__main__":
    main()

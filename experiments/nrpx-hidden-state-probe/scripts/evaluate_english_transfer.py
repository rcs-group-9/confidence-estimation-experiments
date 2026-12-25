"""Transfer a reply-only probe from NRP-X to the saved English replies.

The English prompts are not public, so Qwen sees a fixed instruction and the generated reply only.
Everything is fitted on NRP-X. English outcomes are used once, for evaluation.
"""

import argparse
import csv
import json
import re

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate_probe import (
    LENGTH, RESAMPLES, compare, fit_predict, infer_users, prr, spearman,
    surface_features,
)
from extract_features import DATA, LAYER, PROBE_MODEL, PROBE_REVISION, STUDY, check, embed, load_rows, strip_handles

ENGLISH = STUDY.parent / "english-verbalized-confidence/results/test-run-2026-12-02/full_scored.jsonl"
ENGLISH_SHA256 = "c8dbe7b64c5b442b8be1a76421899c4114bc2950ed43b7bd6a897878916b88f8"
SAVED = STUDY.parent / "english-retrieval-transfer/results/test-run-2026-12-16/english_retrieval_predictions.csv"
INSTRUCTION = "Write a reply to a social media post."
PROBE = "Reply-only probe"


def word_count(text):
    """The word definition used by the saved English comparison, applied to both datasets."""
    return len(re.findall(r"@\w+|#\w+|\w+", text))


def reply_only_states(replies, device):
    """Mean layer-16 state over the reply tokens, after one fixed instruction."""
    tokenizer = AutoTokenizer.from_pretrained(PROBE_MODEL, revision=PROBE_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        PROBE_MODEL, revision=PROBE_REVISION, dtype=torch.float32).to(device).eval()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION}], tokenize=False, add_generation_prompt=True)
    encode = lambda t: tokenizer(t, return_tensors="pt", add_special_tokens=False)["input_ids"]
    prompt, states = encode(text), []
    with torch.inference_mode():
        for reply in replies:
            tokens = torch.cat([prompt, encode(reply)], dim=1).to(device)
            layer = model.model(tokens, output_hidden_states=True, use_cache=False).hidden_states[LAYER][0]
            states.append(layer[prompt.shape[1]:].mean(0).cpu().numpy())
    return np.stack(states)


def load_english():
    check(ENGLISH, ENGLISH_SHA256)
    with ENGLISH.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    with SAVED.open(encoding="utf-8") as file:
        saved = list(csv.DictReader(file))
    for row, other in zip(rows, saved, strict=True):
        if row["source_index"] != int(other["source_index"]) or \
                word_count(row["predicted"]) != int(other["saved_reply_words"]):
            raise ValueError(f"English row {row['source_index']} does not match the saved comparison")
    return rows, saved


def transfer(inputs, train_outcome, english_outcome, saved_scores):
    """Fit each method on all NRP-X rows and score it on English with a paired row bootstrap."""
    n = len(train_outcome)
    train = np.arange(n + len(english_outcome)) < n
    outcome = np.concatenate([train_outcome, english_outcome])
    scores = {name: fit_predict(np.concatenate(pair), outcome, train, ~train) for name, pair in inputs.items()}
    scores |= saved_scores
    rng = np.random.default_rng(20261223)
    draws = []
    for _ in range(RESAMPLES):
        pick = rng.integers(0, len(english_outcome), len(english_outcome))
        draws.append([spearman(s[pick], english_outcome[pick]) for s in scores.values()])
    draws = np.array(draws)
    gaps = draws[:, [list(scores).index(PROBE)]] - draws
    interval = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    result = {name: {"spearman": spearman(s, english_outcome), "prr": prr(s, english_outcome),
                     "rho_ci95": interval(draws[:, j]), "probe_minus_method_ci95": interval(gaps[:, j])}
              for j, (name, s) in enumerate(scores.items())}
    return result, scores


def report(title, result):
    print(f"\n{title}")
    for name, r in result.items():
        low, high = r["probe_minus_method_ci95"]
        print(f"  {name:32} rho {r['spearman']:+.3f}  PRR {r['prr']:+.3f}  probe minus this [{low:+.3f}, {high:+.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Name of a new folder under results/")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available()
                        else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output = STUDY / "results" / args.run_id
    if output.exists():
        raise FileExistsError(output)
    rows, features = load_rows(), np.load(DATA / "features.npz")
    english, saved = load_english()
    replies, english_replies = [r["reply"] for r in rows], [r["predicted"] for r in english]

    cache = DATA / "reply_only_features.npz"
    if not cache.exists():
        recorded = [r["actual"] for r in english]
        np.savez_compressed(
            cache, nrpx_state=reply_only_states(replies, args.device),
            english_state=reply_only_states(english_replies, args.device),
            english_reply=embed(english_replies, args.device),
            english_reply_clean=embed([strip_handles(t) for t in english_replies], args.device),
            english_recorded_clean=embed([strip_handles(t) for t in recorded], args.device))
    new = np.load(cache)

    surface = surface_features([word_count(r["messages"][-1]["content"]) for r in rows], replies)
    english_surface = surface_features([int(r["target_words"]) for r in saved], english_replies)
    surface[:, 1] = np.log1p([word_count(t) for t in replies])
    english_surface[:, 1] = np.log1p([word_count(t) for t in english_replies])
    inputs = {
        LENGTH: (surface[:, :2], english_surface[:, :2]),
        "10 surface features": (surface, english_surface),
        "MiniLM reply embedding": (features["reply"], new["english_reply"]),
        PROBE: (new["nrpx_state"], new["english_state"]),
    }
    quality = np.array([r["similarity"] for r in rows])
    english_quality = np.array([r["similarity"] for r in english])
    column = lambda name: np.array([float(r[name]) for r in saved])
    saved_scores = {"Saved history retrieval": column("history_retrieval"),
                    "Saved verbalized confidence": column("verbalized")}
    # A recorded English reply that also appears in NRP-X shows that the person is in both datasets.
    own = [{r["authentic_reply"], *(m["content"] for m in r["messages"] if m["role"] == "assistant")} for r in rows]
    recorded = {r["actual"] for r in english if len(r["actual"]) > 40}
    users = infer_users(rows)
    linked = np.isin(users, users[[bool(texts & recorded) for texts in own]])
    seen = set().union(*own)
    found = np.array([len(r["actual"]) > 40 and r["actual"] in seen for r in english])
    results = {
        "n_train_nrpx": len(rows), "n_english": len(english), "bootstrap_resamples": RESAMPLES,
        "instruction": INSTRUCTION, "probe_model": PROBE_MODEL, "probe_revision": PROBE_REVISION,
        "hidden_layer": LAYER, "english_sha256": ENGLISH_SHA256,
        "english_recorded_replies_found_in_nrpx": int(found.sum()),
        "nrpx_rows_of_linked_users": int(linked.sum()),
        "english_generated_replies_found_in_nrpx": len(set(english_replies) & set(replies)),
    }
    results["english_qwen_similarity"], scores = transfer(inputs, quality, english_quality, saved_scores)
    report("English, saved Qwen similarity (all methods fitted on NRP-X)", results["english_qwen_similarity"])
    results["english_qwen_similarity_without_linked_users"], _ = transfer(
        {name: (a[~linked], b[~found]) for name, (a, b) in inputs.items()}, quality[~linked],
        english_quality[~found], {name: s[~found] for name, s in saved_scores.items()})
    report("Same, without the linked users found in both datasets",
           results["english_qwen_similarity_without_linked_users"])
    clean = (features["reply_clean"] * features["recorded_clean"]).sum(1)
    english_clean = (new["english_reply_clean"] * new["english_recorded_clean"]).sum(1)
    results["english_minilm_without_handles"], _ = transfer(inputs, clean, english_clean, saved_scores)
    report("English, MiniLM similarity without handles", results["english_minilm_without_handles"])

    # What leaving out the context costs on NRP-X, with the study's own user folds.
    import evaluate_probe
    both = {"Reply-only probe": new["nrpx_state"], evaluate_probe.PROBE: features["reply_state"]}
    results["nrpx_unseen_users"], _ = compare(
        "NRP-X, unseen users: reply-only against full probe", both, lambda _: quality, users)

    output.mkdir(parents=True)
    (output / "english_transfer_results.json").write_text(json.dumps(results, indent=2) + "\n")
    with (output / "english_transfer_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["source_index", "observed_similarity", "length_control", "surface_features",
                         "minilm_reply", "reply_only_probe", "history_retrieval", "verbalized"])
        for i, row in enumerate(english):
            writer.writerow([row["source_index"], english_quality[i], *(f"{s[i]:.6f}" for s in scores.values())])
    print("\nLeak check:", {k: v for k, v in results.items() if "found_in" in k or "linked_users" in k and isinstance(v, int)})
    print("Saved", output)


if __name__ == "__main__":
    main()

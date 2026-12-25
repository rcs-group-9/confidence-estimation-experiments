"""Extract Qwen hidden states and MiniLM embeddings for the saved NRP-X Llama replies.

The recorded reply is embedded only to build evaluation outcomes. It never enters a probe input.
"""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import ssl
import time
import urllib.request

import numpy as np
import torch
import transformers
import truststore
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

STUDY = Path(__file__).resolve().parent.parent
DATA = STUDY / "data"  # Ignored by Git.
CSV_URL = (
    "https://raw.githubusercontent.com/cl-trier/TWON-NRP-X-Dataset/"
    "85f6928fc130cae49323d31cc429061bcf86c139/data/dataset.english.csv"
)
CSV_SHA256 = "3d84d1e16a3e2a45fa64367607b4ab2e7f188dd108cb91e7a614be5c3c7ed1ae"
SCORED = STUDY.parent / "nrpx-verbalized-confidence/results/test-run-2026-12-16/nrpx_scored.jsonl"
SCORED_SHA256 = "0c762f888819709171e2feedbdb7e07a198d7816ddb7bc0fbfd90468b31a0842"
PROBE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROBE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
LAYER = 16


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def check(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name} has SHA-256 {actual}, expected {expected}")


def load_rows():
    """Return the 1,000 CSV rows joined with the saved Llama reply and Qwen similarity."""
    path = DATA / "dataset.english.csv"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        # The system's certificates are used, because some Python installations ship without any.
        context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with urllib.request.urlopen(CSV_URL, context=context) as source:
            content = source.read()
        if hashlib.sha256(content).hexdigest() != CSV_SHA256:
            raise ValueError("The downloaded NRP-X file is not the expected version")
        path.write_bytes(content)
    check(path, CSV_SHA256)
    check(SCORED, SCORED_SHA256)
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with SCORED.open(encoding="utf-8") as file:
        saved = {item["source_index"]: item for item in map(json.loads, file)}
    for index, row in enumerate(rows):
        if saved[index]["actual"].strip() != row["authentic_reply"].strip():
            raise ValueError(f"Row {index} does not match the saved Llama result")
        row["messages"] = ast.literal_eval(row["prompt"])
        row["reply"] = saved[index]["predicted"]
        row["similarity"] = saved[index]["similarity"]
        row["confidence"] = saved[index]["confidence"]
    return rows


def strip_handles(text):
    """Remove leading @handles, which are copied from the post rather than predicted."""
    return re.sub(r"^\s*(@\w+\s*)+", "", text).strip() or text


def embed(texts, device):
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION)
    model = AutoModel.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION, dtype=torch.float32)
    model.to(device).eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(texts), 64):
            batch = tokenizer(
                texts[start : start + 64], padding=True, truncation=True, max_length=256,
                return_tensors="pt",
            ).to(device)
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
            output.append(torch.nn.functional.normalize(mean, dim=-1).cpu().numpy())
    return np.concatenate(output)


def hidden_states(rows, device):
    """Mean layer-16 state over the prompt tokens and over the reply tokens."""
    tokenizer = AutoTokenizer.from_pretrained(PROBE_MODEL, revision=PROBE_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        PROBE_MODEL, revision=PROBE_REVISION, dtype=torch.float32
    ).to(device).eval()
    prompt_states, reply_states, started = [], [], time.time()
    with torch.inference_mode():
        for index, row in enumerate(rows):
            # The dataset's generic system message is kept, unlike in the Llama generation run.
            text = tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=True
            )
            prompt = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
            reply = tokenizer(row["reply"], return_tensors="pt", add_special_tokens=False)["input_ids"]
            tokens = torch.cat([prompt, reply], dim=1).to(device)
            layer = model.model(tokens, output_hidden_states=True, use_cache=False).hidden_states[LAYER][0]
            split = prompt.shape[1]
            prompt_states.append(layer[:split].mean(0).cpu().numpy())
            reply_states.append(layer[split:].mean(0).cpu().numpy())
            if index % 100 == 0:
                print(f"{index} rows, {time.time() - started:.0f}s", flush=True)
    return np.stack(prompt_states), np.stack(reply_states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=default_device())
    device = parser.parse_args().device
    rows = load_rows()
    replies, recorded = [r["reply"] for r in rows], [r["authentic_reply"] for r in rows]
    features = {
        "post": embed([r["messages"][-1]["content"] for r in rows], device),
        "reply": embed(replies, device),
        "reply_clean": embed([strip_handles(t) for t in replies], device),
        "recorded": embed(recorded, device),
        "recorded_clean": embed([strip_handles(t) for t in recorded], device),
    }
    features["prompt_state"], features["reply_state"] = hidden_states(rows, device)
    if not all(np.isfinite(values).all() for values in features.values()):
        raise ValueError("Extracted features contain non-finite values")
    np.savez_compressed(DATA / "features.npz", **features)
    manifest = {
        "dataset_url": CSV_URL, "dataset_sha256": CSV_SHA256, "scored_sha256": SCORED_SHA256,
        "n": len(rows), "probe_model": PROBE_MODEL, "probe_revision": PROBE_REVISION,
        "hidden_layer": LAYER, "pooling": "mean over reply tokens; mean over prompt tokens",
        "embedder": EMBEDDER, "embedder_revision": EMBEDDER_REVISION, "dtype": "float32",
        "device": device, "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "numpy": np.__version__,
    }
    (DATA / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Saved", DATA / "features.npz")


if __name__ == "__main__":
    main()

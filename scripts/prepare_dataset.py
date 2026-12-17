import gc
import json
import math
import hashlib
from pathlib import Path
from collections import Counter

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

SEED = 42
MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512

sources = json.loads(
    Path("results/source_inspection.json").read_text()
)

model = sources["model"]
dataset = sources["dataset"]

tokenizer = Tokenizer.from_file(
    hf_hub_download(
        repo_id=model["id"],
        revision=model["revision"],
        filename="tokenizer.json",
    )
)

output = Path("data/prepared")
output.mkdir(parents=True, exist_ok=True)

seen_prompts = set()
seen_ids = set()
statistics = {}


def normalize(text):
    return " ".join(text.casefold().split())


def token_count(text):
    return len(tokenizer.encode(
        text, add_special_tokens=False
    ).ids)


def extract_pair(row):
    prompt = row["prompt"].strip()
    chosen = row["chosen"]
    rejected = row["rejected"]

    if not prompt:
        return None, "empty_prompt"

    scores = [
        row["score_chosen"],
        row["score_rejected"]
    ]

    if not all(
        isinstance(s, (int, float)) and math.isfinite(s)
        for s in scores
    ):
        return None, "invalid_scores"

    if scores[0] <= scores[1]:
        return None, "non_strict_preference"

    for messages in (chosen, rejected):
        if [m["role"] for m in messages] != [
            "user", "assistant"
        ]:
            return None, "unsupported_conversation"

        if normalize(messages[0]["content"]) != normalize(prompt):
            return None, "prompt_mismatch"

    good = chosen[-1]["content"].strip()
    bad = rejected[-1]["content"].strip()

    if not good or not bad:
        return None, "empty_response"

    if normalize(good) == normalize(bad):
        return None, "identical_responses"

    formatted = f"User: {prompt}\nAssistant:"

    if token_count(formatted) > MAX_PROMPT_LENGTH:
        return None, "long_prompt"

    lengths = [
        token_count(formatted + " " + answer) + 1
        for answer in (good, bad)
    ]

    if max(lengths) > MAX_LENGTH:
        return None, "long_sequence"

    return {
        "prompt_id": row["prompt_id"],
        "raw_prompt": prompt,
        "prompt": formatted,
        "chosen": " " + good,
        "rejected": " " + bad,
        "score_chosen": scores[0],
        "score_rejected": scores[1],
        "chosen_tokens": lengths[0],
        "rejected_tokens": lengths[1],
    }, None


def collect(split, target, name):
    stream = load_dataset(
        dataset["id"],
        revision=dataset["revision"],
        split=split,
        streaming=False,
        keep_in_memory=False,
    ).to_iterable_dataset(
        num_shards=1
    ).shuffle(seed=SEED, buffer_size=1000)

    selected = []
    counts = Counter()

    iterator = iter(stream)
    try:
        for row in iterator:
            counts["inspected"] += 1
            pair, reason = extract_pair(row)

            if reason:
                counts[reason] += 1
                continue

            key = normalize(pair["raw_prompt"])
            prompt_id = pair["prompt_id"]

            if key in seen_prompts or prompt_id in seen_ids:
                counts["duplicate_prompt"] += 1
                continue

            seen_prompts.add(key)
            seen_ids.add(prompt_id)
            selected.append(pair)

            if len(selected) == target:
                break
    finally:
        iterator.close()
        del iterator, stream
        gc.collect()

    assert len(selected) == target, (
        f"Insufficient valid records for {name}"
    )

    statistics[name] = dict(counts)
    statistics[name]["selected"] = len(selected)

    return selected


held_out = collect("test_prefs", 20, "held_out")
validation = collect("test_prefs", 50, "validation")
training = collect("train_prefs", 300, "train")

partitions = {
    "train": training,
    "validation": validation,
    "held_out": [
        {
            "prompt_id": row["prompt_id"],
            "raw_prompt": row["raw_prompt"],
            "prompt": row["prompt"],
        }
        for row in held_out
    ],
}

assert len(seen_prompts) == 370
assert len(seen_ids) == 370

manifest = {
    "model": model,
    "dataset": dataset,
    "seed": SEED,
    "shuffle_buffer": 1000,
    "loading_mode": "local_disk_backed",
    "max_sequence_tokens": MAX_LENGTH,
    "max_prompt_tokens": MAX_PROMPT_LENGTH,
    "statistics": statistics,
    "files": {},
}

for name, records in partitions.items():
    path = output / f"{name}.jsonl"

    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in records
        ),
        encoding="utf-8",
    )

    manifest["files"][name] = {
        "path": str(path),
        "records": len(records),
        "sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    }

Path("results/dataset_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)

print(json.dumps(manifest, indent=2))
print("Dataset preparation: PASS")

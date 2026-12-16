import json
from pathlib import Path
from collections import Counter

from datasets import load_dataset
from huggingface_hub import HfApi

MODEL = "Qwen/Qwen2.5-1.5B"
DATASET = "HuggingFaceH4/ultrafeedback_binarized"

api = HfApi()

model = api.model_info(MODEL)
dataset = api.dataset_info(DATASET)

assert model.sha and dataset.sha

report = {
    "model": {
        "id": MODEL,
        "revision": model.sha,
    },
    "dataset": {
        "id": DATASET,
        "revision": dataset.sha,
    },
    "inspection": {},
}

required = {
    "prompt",
    "chosen",
    "rejected",
    "score_chosen",
    "score_rejected",
}

for split in ("train_prefs", "test_prefs"):
    rows = list(load_dataset(
        DATASET,
        revision=dataset.sha,
        split=split,
        streaming=True,
    ).take(20))

    assert len(rows) == 20

    scores = Counter()

    for row in rows:
        assert required.issubset(row)
        assert isinstance(row["prompt"], str)
        assert isinstance(row["chosen"], list)
        assert isinstance(row["rejected"], list)

        if row["score_chosen"] > row["score_rejected"]:
            scores["strict_preference"] += 1
        elif row["score_chosen"] == row["score_rejected"]:
            scores["tied_preference"] += 1
        else:
            scores["reversed_preference"] += 1

    report["inspection"][split] = {
        "sampled_rows": len(rows),
        "columns": sorted(rows[0].keys()),
        "preference_scores": dict(scores),
        "chosen_roles": [
            m["role"] for m in rows[0]["chosen"]
        ],
        "rejected_roles": [
            m["role"] for m in rows[0]["rejected"]
        ],
    }

output = Path("results/source_inspection.json")
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(report, indent=2) + "\n")

print(json.dumps(report, indent=2))
print("Source inspection: PASS")

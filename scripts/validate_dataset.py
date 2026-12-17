import json
import math
import hashlib
from pathlib import Path

manifest = json.loads(
    Path("results/dataset_manifest.json").read_text()
)

expected = {"train": 300, "validation": 50, "held_out": 20}

prompts = set()
prompt_ids = set()

for name, count in expected.items():
    metadata = manifest["files"][name]
    path = Path(metadata["path"])

    rows = [
        json.loads(line)
        for line in path.read_text().splitlines()
    ]

    assert len(rows) == count == metadata["records"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["sha256"]

    for row in rows:
        prompt = " ".join(row["raw_prompt"].casefold().split())
        assert prompt
        assert prompt not in prompts
        assert row["prompt_id"] not in prompt_ids

        prompts.add(prompt)
        prompt_ids.add(row["prompt_id"])

        if name != "held_out":
            assert math.isfinite(row["score_chosen"])
            assert math.isfinite(row["score_rejected"])
            assert row["score_chosen"] > row["score_rejected"]
            assert row["chosen"].strip()
            assert row["rejected"].strip()
            assert row["chosen"].strip() != row["rejected"].strip()
            assert 0 < row["chosen_tokens"] <= 1024
            assert 0 < row["rejected_tokens"] <= 1024
        else:
            assert "chosen" not in row
            assert "rejected" not in row

    print(f"{name}: PASS ({len(rows)} records)")

assert len(prompts) == 370
assert len(prompt_ids) == 370

print("Dataset checksums: PASS")
print("Strict preference ordering: PASS")
print("Recorded token length limits: PASS")
print("Duplicate normalized prompts: 0")
print("Duplicate prompt IDs: 0")
print("Held-out response isolation: PASS")
print("Dataset integrity validation: PASS")

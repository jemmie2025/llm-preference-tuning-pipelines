import json
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("results/evaluation")


def load_json(name):
    return json.loads((ROOT / name).read_text())


def load_jsonl(name):
    return [
        json.loads(line)
        for line in (ROOT / name).read_text().splitlines()
    ]


responses = load_jsonl("held_out_responses.jsonl")
judgments = load_jsonl("judge_records.jsonl")
outcomes = load_json("judge_outcomes.json")
summary = load_json("judge_summary.json")
generation = load_json("generation_summary.json")
restoration = load_json("dpo_checkpoint_restoration.json")

held_out = [
    json.loads(line)
    for line in Path(
        "data/prepared/held_out.jsonl"
    ).read_text().splitlines()
]

assert len(responses) == len(held_out) == 20
assert len(judgments) == 40
assert len(outcomes) == 20

assert summary["held_out_prompts"] == 20
assert summary["valid_judgments"] == 40
assert summary["judge"] == "openai/gpt-oss-120b"
assert summary["temperature"] == 0

response_hash = hashlib.sha256(
    (ROOT / "held_out_responses.jsonl").read_bytes()
).hexdigest()

assert response_hash == generation["response_file_sha256"]
assert response_hash == summary["input_sha256"]

print("Response file integrity: PASS")

response_map = {
    row["prompt_id"]: row for row in responses
}

assert len(response_map) == 20

for original in held_out:
    row = response_map[original["prompt_id"]]

    assert row["raw_prompt"] == original["raw_prompt"]

    assert row["formatted_prompt_sha256"] == hashlib.sha256(
        original["prompt"].encode()
    ).hexdigest()

    for model in ("sft", "dpo"):
        assert row[model]["response"].strip()
        assert 0 < row[model]["generated_tokens"] <= 256

    assert (
        row["sft"]["prompt_tokens"]
        == row["dpo"]["prompt_tokens"]
    )

print("Held-out prompt alignment: PASS")
print("Non-empty model responses: PASS (40/40)")

for model in ("sft", "dpo"):
    limited = sum(
        row[model]["generated_tokens"] == 256
        and not row[model]["ended_with_eos"]
        for row in responses
    )

    assert limited == generation[f"{model}_token_limit_reached"]

    print(f"{model.upper()} token-limit count: {limited}/20")

assert restoration["exact_logit_match"]
assert restoration["numerical_consistency"]
assert restoration["logit_values_compared"] == 759680
assert restoration["next_token_matches"] == 5

print("Recorded checkpoint restoration: PASS")

grouped = defaultdict(dict)

for entry in judgments:
    prompt_id = entry["prompt_id"]

    assert prompt_id in response_map
    assert entry["protocol_sha256"] == summary["protocol_sha256"]

    a = entry["response_a"]
    b = entry["response_b"]

    assert {a, b} == {"sft", "dpo"}
    assert entry["order"] == f"{a}_first"
    assert entry["order"] not in grouped[prompt_id]

    assert entry["verdict"] in {"A", "B", "TIE"}

    winner = {
        "A": a,
        "B": b,
        "TIE": "tie"
    }[entry["verdict"]]

    assert winner == entry["winner"]

    grouped[prompt_id][entry["order"]] = winner

assert len(grouped) == 20

print("Judgment coverage: PASS (40/40)")
print("Blinded verdict mapping: PASS")

outcome_map = {
    row["prompt_id"]: row for row in outcomes
}

assert set(outcome_map) == set(response_map)

counts = Counter()
agreement = 0
identical_count = 0

for prompt_id, decisions in grouped.items():
    assert set(decisions) == {"sft_first", "dpo_first"}

    first = decisions["sft_first"]
    second = decisions["dpo_first"]

    row = response_map[prompt_id]

    identical = (
        row["sft"]["response"] == row["dpo"]["response"]
    )

    if first == second:
        agreement += 1

    if identical:
        result = "tie"
        identical_count += 1
    elif first == second:
        result = first
    else:
        result = "disagreement"

    recorded = outcome_map[prompt_id]

    assert recorded["outcome"] == result
    assert recorded["identical_responses"] == identical
    assert Counter(recorded["judgments"]) == Counter(
        [first, second]
    )

    counts[result] += 1

assert sum(counts.values()) == 20

assert counts["sft"] == summary["sft_wins"]
assert counts["dpo"] == summary["dpo_wins"]
assert counts["tie"] == summary["ties"]
assert counts["disagreement"] == summary["order_disagreements"]

assert identical_count == summary["identical_response_pairs"]
assert identical_count == generation["identical_responses"]

metrics = {
    "sft_win_rate_percent": counts["sft"],
    "dpo_win_rate_percent": counts["dpo"],
    "tie_rate_percent": counts["tie"],
    "disagreement_rate_percent": counts["disagreement"],
    "raw_order_agreement_percent": agreement
}

for metric, count in metrics.items():
    assert math.isclose(
        summary[metric],
        count / 20 * 100,
        abs_tol=1e-9
    )

print("Reversed response ordering: PASS")
print("Per-prompt outcome reconstruction: PASS")
print("Identical response handling: PASS")
print("Win-rate calculations: PASS")
print("Order agreement calculation: PASS")

print("\n=== VERIFIED RESULTS ===")
print("SFT wins:", counts["sft"])
print("DPO wins:", counts["dpo"])
print("Ties:", counts["tie"])
print("Disagreements:", counts["disagreement"])
print("SFT win rate:", counts["sft"] * 5, "%")
print("DPO win rate:", counts["dpo"] * 5, "%")
print("Order agreement:", agreement * 5, "%")
print("Preference evaluation evidence validation: PASS")

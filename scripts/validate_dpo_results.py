import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def load(filename):
    return json.loads((ROOT / filename).read_text())


policy = load("dpo_policy_initialization.json")
preferences = load("dpo_preference_validation.json")
initial = load("dpo_initial_loss.json")
smoke = load("dpo_smoke_test.json")
manifest = load("dataset_manifest.json")

assert policy["model"] == manifest["model"]["id"]
assert policy["revision"] == manifest["model"]["revision"]
assert smoke["model"] == policy["model"]
assert smoke["revision"] == policy["revision"]

assert policy["trainable_policy_parameters"] == 18464768
assert policy["trainable_reference_parameters"] == 0
assert policy["adapter_tensors_per_model"] == 392

assert (
    policy["policy_adapter_sha256"]
    == policy["reference_adapter_sha256"]
)

print("Policy and reference metadata: PASS")

for split, count in [("train", 300), ("validation", 50)]:
    record = preferences[split]

    assert record["pairs"] == count
    assert record["pairs"] == manifest["files"][split]["records"]
    assert record["max_prompt_tokens"] <= 512
    assert record["max_chosen_sequence"] <= 1024
    assert record["max_rejected_sequence"] <= 1024
    assert record["strict_preferences"] is True
    assert record["prompt_prefix_consistency"] is True
    assert record["distinct_response_tokens"] is True

print("Preference dataset metadata: PASS")

assert initial["pairs_checked"] == 5
assert len(initial["checks"]) == 5
assert initial["optimizer_updates"] == 0
assert initial["beta"] == smoke["beta"] == 0.1

losses = []

for index, check in enumerate(initial["checks"]):
    assert check["training_index"] == index
    assert abs(check["loss"] - math.log(2)) < 1e-4
    assert abs(check["reward_margin"]) < 1e-4
    assert 0 <= check["chosen_logp_difference"] < 1e-4
    assert 0 <= check["rejected_logp_difference"] < 1e-4

    losses.append(check["loss"])

assert math.isclose(
    sum(losses) / len(losses),
    initial["mean_initial_loss"],
    abs_tol=1e-7
)

print("Initial DPO loss consistency: PASS")

steps = smoke["steps"]

assert smoke["method"] == "DPO"
assert smoke["optimizer_updates"] == len(steps) == 3
assert smoke["preference_pairs"] == 24
assert smoke["gradient_accumulation"] == 8
assert smoke["learning_rate"] == 5e-6
assert sum(s["pairs"] for s in steps) == 24

clipped_steps = 0

for index, step in enumerate(steps, 1):
    assert step["step"] == index
    assert step["pairs"] == 8

    for key in [
        "loss",
        "mean_reward_margin",
        "strict_reward_accuracy",
        "gradient_norm_before_clipping",
        "gradient_scale",
        "duration_seconds"
    ]:
        assert math.isfinite(step[key])

    assert step["loss"] >= 0
    assert 0 <= step["strict_reward_accuracy"] <= 1
    assert step["gradient_norm_before_clipping"] > 0
    assert step["gradient_scale"] == 128.0
    assert step["duration_seconds"] > 0

    if step["gradient_norm_before_clipping"] > 1.0:
        clipped_steps += 1

assert smoke["finite_gradients"] is True

print("Optimizer update records: PASS")
print("Recorded gradient metrics: PASS")
print(f"Gradient norms above 1.0: {clipped_steps}/{len(steps)}")

assert 0 < smoke["peak_allocated_vram_gib"] < 14.56
assert math.isfinite(smoke["duration_seconds"])

step_duration = sum(s["duration_seconds"] for s in steps)

assert step_duration <= smoke["duration_seconds"] + 0.01

print("Timing and memory consistency: PASS")

for key in [
    "initial_policy_sha256",
    "updated_policy_sha256",
    "initial_reference_sha256",
    "final_reference_sha256",
    "restored_policy_sha256"
]:
    assert re.fullmatch(r"[a-f0-9]{64}", smoke[key])

assert (
    smoke["initial_policy_sha256"]
    == policy["policy_adapter_sha256"]
    == smoke["initial_reference_sha256"]
    == smoke["final_reference_sha256"]
    == smoke["restored_policy_sha256"]
)

assert (
    smoke["updated_policy_sha256"]
    != smoke["initial_policy_sha256"]
)

assert smoke["policy_weights_changed"] is True
assert smoke["reference_adapter_unchanged"] is True
assert smoke["initial_policy_restored"] is True

print("Recorded policy weight change: PASS")
print("Recorded reference adapter integrity: PASS")
print("Recorded policy restoration: PASS")
print("DPO smoke test evidence validation: PASS")

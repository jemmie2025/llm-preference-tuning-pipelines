import json
import math
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/dpo_training"


def load(filename):
    return json.loads((RESULTS / filename).read_text())


def close(actual, expected):
    assert math.isclose(
        actual, expected, rel_tol=1e-6, abs_tol=1e-6
    ), (actual, expected)


summary = load("dpo_training_summary.json")
config = load("dpo_training_config.json")
logs = load("dpo_training_logs.json")
pairs = load("dpo_pair_metrics.json")
order = load("dpo_training_order.json")
validation = load("dpo_validation_summary.json")
records = load("dpo_validation_records.json")
policy = load("dpo_policy_initialization.json")
initial = load("dpo_initial_loss.json")
manifest = load("dataset_manifest.json")
probes = load("dpo_reference_probes.json")
checkpoint = load("dpo_checkpoint_manifest.json")

assert summary["run_id"] == validation["run_id"]
assert summary["run_id"] == probes["run_id"]

for report in [summary, config, validation, policy, probes]:
    assert report["model"] == manifest["model"]["id"]
    assert report["revision"] == manifest["model"]["revision"]

assert config["method"] == "DPO"
assert config["epochs"] == 1
assert config["beta"] == 0.1
assert config["learning_rate"] == 5e-6
assert config["gradient_accumulation"] == 8
assert config["training_pairs"] == 300
assert config["validation_pairs"] == 50

print("Model identity and configuration: PASS")

assert initial["optimizer_updates"] == 0
assert initial["pairs_checked"] == 5

close(initial["mean_initial_loss"], math.log(2))

print("Initial DPO loss: PASS")

expected_order = list(range(300))
random.Random(config["seed"]).shuffle(expected_order)

assert len(order) == 38
assert len(order[-1]) == 4
assert all(len(group) == 8 for group in order[:-1])
assert sum(order, []) == expected_order

assert len(pairs) == summary["training_pairs"] == 300
assert len(logs) == summary["optimizer_updates"] == 38

assert [
    row["training_index"] for row in pairs
] == expected_order

print("Training order and complete pair coverage: PASS")

for row in pairs:
    margin = row["chosen_reward"] - row["rejected_reward"]

    close(row["reward_margin"], margin)
    close(row["loss"], float(np.logaddexp(0, -margin)))

print("Per-pair DPO loss and reward margins: PASS")

close(
    summary["mean_training_loss"],
    np.mean([r["loss"] for r in pairs])
)

close(
    summary["mean_reward_margin"],
    np.mean([r["reward_margin"] for r in pairs])
)

close(
    summary["strict_training_reward_accuracy"],
    np.mean([r["reward_margin"] > 0 for r in pairs])
)

print("Aggregate training metrics: PASS")

threshold = config["max_gradient_norm"]

for step, log in enumerate(logs, 1):
    group = [r for r in pairs if r["step"] == step]

    assert log["step"] == step
    assert len(group) == log["pairs"]
    assert [r["training_index"] for r in group] == order[step - 1]

    close(log["loss"], np.mean([r["loss"] for r in group]))

    close(
        log["mean_reward_margin"],
        np.mean([r["reward_margin"] for r in group])
    )

    close(
        log["strict_reward_accuracy"],
        np.mean([r["reward_margin"] > 0 for r in group])
    )

    norm = log["gradient_norm_before_clipping"]

    assert math.isfinite(norm) and norm > 0
    assert log["gradient_clipped"] == (norm > threshold)
    assert math.isfinite(log["duration_seconds"])
    assert log["duration_seconds"] > 0
    assert log["gradient_scale"] > 0

clipped = sum(
    r["gradient_norm_before_clipping"] > threshold
    for r in logs
)

assert clipped == summary["gradient_clipping"]["clipped_updates"]

close(
    max(r["gradient_norm_before_clipping"] for r in logs),
    summary["gradient_clipping"]["maximum_pre_clipping_norm"]
)

print("Optimizer step metrics: PASS")
print(f"Gradient clipping consistency: PASS ({clipped}/38)")

timings = [
    r["duration_seconds"] for r in logs[1:]
    if r["pairs"] == 8
]

timing = summary["step_timing"]

assert len(timings) == timing["observations"] == 36

close(timing["p50_seconds"], np.percentile(timings, 50))
close(timing["p95_seconds"], np.percentile(timings, 95))
close(timing["mean_seconds"], np.mean(timings))
close(timing["std_seconds"], np.std(timings))

duration = summary["training_duration_seconds"]

assert duration >= sum(r["duration_seconds"] for r in logs)

close(
    summary["training_pairs_per_second"],
    len(pairs) / duration
)

print("Step timing variability and throughput: PASS")

assert len(records) == validation["validation_pairs"] == 50
assert len({r["prompt_id"] for r in records}) == 50
assert validation["beta"] == config["beta"]

beta = config["beta"]

for index, row in enumerate(records):
    assert row["validation_index"] == index

    chosen = beta * (
        row["policy_chosen_logp"]
        - row["reference_chosen_logp"]
    )

    rejected = beta * (
        row["policy_rejected_logp"]
        - row["reference_rejected_logp"]
    )

    margin = chosen - rejected

    close(row["chosen_reward"], chosen)
    close(row["rejected_reward"], rejected)
    close(row["reward_margin"], margin)
    close(row["loss"], float(np.logaddexp(0, -margin)))

positive = sum(r["reward_margin"] > 0 for r in records)
negative = sum(r["reward_margin"] < 0 for r in records)
ties = sum(r["reward_margin"] == 0 for r in records)

assert positive == validation["positive_margins"]
assert negative == validation["negative_margins"]
assert ties == validation["tied_margins"]

close(validation["strict_reward_accuracy"], positive / 50)

for key, field in [
    ("mean_validation_loss", "loss"),
    ("mean_reward_margin", "reward_margin"),
    ("mean_chosen_reward", "chosen_reward"),
    ("mean_rejected_reward", "rejected_reward")
]:
    close(validation[key], np.mean([r[field] for r in records]))

print("Validation loss and implicit rewards: PASS")
print(f"Validation reward accuracy: {positive / 50:.2%}")
print(f"Positive: {positive}, negative: {negative}, ties: {ties}")

assert (
    summary["initial_policy_sha256"]
    == summary["initial_reference_sha256"]
    == summary["final_reference_sha256"]
    == policy["policy_adapter_sha256"]
    == policy["reference_adapter_sha256"]
)

assert (
    summary["final_policy_sha256"]
    != summary["initial_policy_sha256"]
)

assert policy["trainable_reference_parameters"] == 0
assert summary["finite_gradients"] is True
assert summary["policy_weights_changed"] is True
assert summary["reference_adapter_unchanged"] is True

print("Recorded adapter fingerprint consistency: PASS")

assert len(checkpoint) == 6

for metadata in checkpoint.values():
    assert metadata["size_bytes"] > 0
    assert re.fullmatch(r"[a-f0-9]{64}", metadata["sha256"])

assert probes["probe_count"] == 5
assert probes["logits_shape"] == [5, 151936]
assert probes["finite_logits"] is True

print("Checkpoint manifest metadata: PASS")
print("Reference probe metadata: PASS")
print("Full DPO evidence validation: PASS")

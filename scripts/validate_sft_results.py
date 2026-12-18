import json
import math
import numpy as np
from pathlib import Path

ROOT = Path("results")


def load(name):
    return json.loads((ROOT / name).read_text())


logs = load("sft_training_logs.json")
summary = load("sft_training_summary.json")
validation = load("sft_validation.json")
restoration = load("sft_checkpoint_restoration.json")
probes = load("sft_reference_probes.json")
failure = load("sft_failure_diagnostics.json")
checkpoint = load("sft_checkpoint_manifest.json")

assert len(logs) == summary["optimizer_updates"] == 38
assert [r["step"] for r in logs] == list(range(1, 39))
assert sum(r["examples"] for r in logs) == 300

tokens = sum(r["supervised_tokens"] for r in logs)
assert tokens == summary["supervised_tokens"] == 84315

for row in logs:
    assert math.isfinite(row["loss"])
    assert math.isfinite(row["gradient_norm"])
    assert row["step_seconds"] > 0

weighted_loss = sum(
    r["loss"] * r["supervised_tokens"]
    for r in logs
) / tokens

assert abs(weighted_loss - summary["training_loss"]) < 2e-6

durations = [
    r["step_seconds"] for r in logs
    if r["examples"] == 8 and r["step"] > 1
]

assert len(durations) == 36

timing = summary["step_timing"]

for key, value in {
    "p50_seconds": np.percentile(durations, 50),
    "p95_seconds": np.percentile(durations, 95),
    "mean_seconds": np.mean(durations),
    "std_seconds": np.std(durations, ddof=1)
}.items():
    assert abs(float(value) - timing[key]) < 0.0001

assert validation["validation_examples"] == 50
assert validation["supervised_tokens"] == 12725
assert math.isfinite(validation["validation_loss"])

assert abs(
    math.exp(validation["validation_loss"])
    - validation["perplexity"]
) < 0.00001

assert failure["completed_optimizer_updates"] == 0
assert failure["non_finite_parameter_tensors"] == 0

assert len(checkpoint) == 6
assert probes["probe_count"] == 5
assert restoration["validation_probes"] == 5
assert restoration["next_token_matches"] == 5
assert restoration["exact_logit_match"] is True
assert restoration["maximum_absolute_difference"] == 0
assert restoration["logit_values_compared"] == 759680

print("Training record counts: PASS")
print("Token-weighted training loss: PASS")
print("Step timing statistics: PASS")
print("Gradient finiteness: PASS")
print("Validation loss and perplexity: PASS")
print("Failure diagnostics consistency: PASS")
print("Checkpoint metadata consistency: PASS")
print("Recorded restoration results: PASS")
print("SFT evidence validation: PASS")

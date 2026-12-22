"""Offline validation of DPO infrastructure cost estimates."""

import json
import hashlib
import math
import statistics
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
D = Decimal


def load(path):
    return json.loads(path.read_text())


def check(actual, expected, tolerance=1e-6):
    if abs(float(actual) - float(expected)) > tolerance:
        raise ValueError(f"Expected {expected}, received {actual}")


report = load(RESULTS / "dpo_cost_estimate.json")
summary = load(RESULTS / "dpo_training/dpo_training_summary.json")
manifest = load(RESULTS / "dataset_manifest.json")

dataset = ROOT / "data/prepared/train.jsonl"

records = [
    json.loads(line)
    for line in dataset.read_text().splitlines()
]

baseline = report["measured_baseline"]
target = report["target_workload"]
published = report["published_reference"]

digest = hashlib.sha256(dataset.read_bytes()).hexdigest()

assert digest == manifest["files"]["train"]["sha256"]
assert digest == baseline["dataset_sha256"]
assert len(records) == baseline["training_pairs"] == 300
assert baseline["run_id"] == summary["run_id"]
assert baseline["revision"] == summary["revision"]
assert baseline["model"] == "Qwen/Qwen2.5-1.5B"

check(
    baseline["training_seconds"],
    summary["training_duration_seconds"]
)

print("Measured baseline consistency: PASS")

tokens = [
    row["chosen_tokens"] + row["rejected_tokens"]
    for row in records
]

assert sum(tokens) == baseline["recorded_sequence_tokens"]

check(baseline["mean_combined_tokens"], statistics.mean(tokens))
check(baseline["median_combined_tokens"], statistics.median(tokens))
check(baseline["combined_token_std"], statistics.pstdev(tokens))

print("Dataset token statistics: PASS")

assert target["model_parameters_billions"] == 7
assert target["preference_pairs"] == 10000
assert target["epochs"] == 1
assert target["method"] == "DPO"
assert target["fine_tuning"] == "NF4 QLoRA"
assert target["gradient_accumulation"] == 8
assert target["expected_optimizer_updates"] == math.ceil(10000 / 8)

expected_tokens = round(sum(tokens) * 10000 / len(records))

assert target["estimated_combined_sequence_tokens"] == expected_tokens

print("Target workload calculations: PASS")

assert published["training_pairs"] == 61135
assert published["gpu_count"] == 8
assert published["effective_batch_size"] == 64
assert published["revision"] == (
    "b991e934e478e9b406d07840940e9a785a62f0ba"
)

assert published["metrics_sha256"] == (
    "16e24f2ec80979c6fb0e16786475d3b69bba0a70e6cf3160c16066218a8c3765"
)

check(published["training_seconds"], 6210.8046)

external_hours = D("6210.8046") * 8 / 3600
normalized_hours = external_hours * 10000 / 61135

check(published["observed_aggregate_gpu_hours"], external_hours)
check(published["normalized_10000_pair_gpu_hours"], normalized_hours)
check(published["recalculated_pairs_per_second"], 61135 / 6210.8046)

print("Published benchmark metadata: PASS")
print("GPU-hour normalization: PASS")

rates = {
    "NVIDIA A100 PCIe": D("1.99"),
    "NVIDIA H100 PCIe": D("3.79"),
    "NVIDIA H100 SXM": D("4.89")
}

recorded_rates = {
    gpu["name"]: D(str(gpu["hourly_usd"]))
    for gpu in report["pricing"]["gpus"]
}

assert recorded_rates == rates
assert report["pricing"]["provider"] == "Lambda"
assert report["pricing"]["currency"] == "USD"

print("Recorded GPU pricing consistency: PASS")

hours = (
    D(str(summary["training_duration_seconds"]))
    / 300 * 10000 * 7 / D("1.5") / 3600
)

verified = 0

for factor in (1, 2, 4):
    scenario = report["scenarios"][f"{factor}x"]
    projected_hours = hours / factor

    check(scenario["estimated_gpu_hours"], projected_hours)

    check(
        scenario["estimated_pairs_per_second"],
        D("10000") / (projected_hours * 3600)
    )

    for gpu, rate in rates.items():
        expected = round(projected_hours * rate, 2)

        actual = D(str(
            scenario["estimated_compute_cost_usd"][gpu]
        ))

        assert actual == expected, f"Cost mismatch: {gpu}"
        verified += 1

assert verified == 9

print("Duration and throughput projections: PASS")
print("GPU cost calculations: PASS (9/9)")

comparisons = report["break_even_analysis"]

assert len(comparisons) == 3

for entry in comparisons:
    ratio = (
        rates[entry["alternative"]]
        / rates[entry["baseline"]]
    )

    check(entry["equal_cost_throughput_ratio"], ratio)

    check(
        entry["required_throughput_increase_percent"],
        (ratio - 1) * 100,
        tolerance=0.005
    )

print("Break-even calculations: PASS (3/3)")

for field in ("assumptions", "limitations", "excluded_costs"):
    assert isinstance(report[field], list)
    assert report[field]

print("Assumption and limitation fields: PASS")
print("Offline cost calculation validation: PASS")

"""Estimate 7B DPO compute costs using measured and published data."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TRAINING = RESULTS / "dpo_training"
OUTPUT = RESULTS / "dpo_cost_estimate.json"

TARGET_PAIRS = 10_000
TARGET_MODEL_B = 7.0
BASELINE_MODEL_B = 1.5
EPOCHS = 1

PUBLISHED = {
    "repository": "alignment-handbook/zephyr-7b-dpo-qlora",
    "revision": "b991e934e478e9b406d07840940e9a785a62f0ba",
    "metrics_sha256": (
        "16e24f2ec80979c6fb0e16786475d3b69bba0a70e6cf3160c16066218a8c3765"
    ),
    "training_pairs": 61135,
    "training_seconds": 6210.8046,
    "reported_pairs_per_second": 9.843,
    "gpu_count": 8,
    "effective_batch_size": 64,
    "epochs": 1,
    "gpu_model": "Unconfirmed"
}

PRICING = {
    "provider": "Lambda",
    "source": "https://lambda.com/pricing",
    "checked_on": "2026-12-22",
    "currency": "USD",
    "instance_type": "Single GPU",
    "gpus": [
        {
            "name": "NVIDIA A100 PCIe",
            "vram_gb": 40,
            "hourly_usd": 1.99
        },
        {
            "name": "NVIDIA H100 PCIe",
            "vram_gb": 80,
            "hourly_usd": 3.79
        },
        {
            "name": "NVIDIA H100 SXM",
            "vram_gb": 80,
            "hourly_usd": 4.89
        }
    ]
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    summary = load_json(
        TRAINING / "dpo_training_summary.json"
    )

    config = load_json(
        TRAINING / "dpo_training_config.json"
    )

    manifest = load_json(
        RESULTS / "dataset_manifest.json"
    )

    dataset = ROOT / "data/prepared/train.jsonl"

    digest = hashlib.sha256(
        dataset.read_bytes()
    ).hexdigest()

    if digest != manifest["files"]["train"]["sha256"]:
        raise ValueError("Dataset checksum mismatch")

    records = [
        json.loads(line)
        for line in dataset.read_text().splitlines()
    ]

    if len(records) != summary["training_pairs"]:
        raise ValueError("Training pair count mismatch")

    if summary["model"] != "Qwen/Qwen2.5-1.5B":
        raise ValueError("Unexpected baseline model")

    if summary["method"] != "DPO":
        raise ValueError("Unexpected training method")

    if summary["epochs"] != 1:
        raise ValueError("Unexpected baseline epoch count")

    if config["quantisation"] != "NF4":
        raise ValueError("Unexpected quantisation")

    combined = [
        row["chosen_tokens"] + row["rejected_tokens"]
        for row in records
    ]

    measured_pairs = len(records)
    measured_tokens = sum(combined)
    measured_seconds = summary["training_duration_seconds"]

    mean_tokens = statistics.mean(combined)

    target_tokens = (
        mean_tokens * TARGET_PAIRS * EPOCHS
    )

    parameter_ratio = TARGET_MODEL_B / BASELINE_MODEL_B

    workload_ratio = target_tokens / measured_tokens

    reference_hours = (
        measured_seconds
        * workload_ratio
        * parameter_ratio
        / 3600
    )

    accumulation = config["gradient_accumulation"]

    target_updates = (
        math.ceil(TARGET_PAIRS / accumulation) * EPOCHS
    )

    published_rate = (
        PUBLISHED["training_pairs"]
        / PUBLISHED["training_seconds"]
    )

    if not math.isclose(
        published_rate,
        PUBLISHED["reported_pairs_per_second"],
        abs_tol=0.001
    ):
        raise ValueError("Published throughput mismatch")

    published_gpu_hours = (
        PUBLISHED["training_seconds"]
        * PUBLISHED["gpu_count"]
        / 3600
    )

    normalized_gpu_hours = (
        published_gpu_hours
        * TARGET_PAIRS
        * EPOCHS
        / PUBLISHED["training_pairs"]
    )

    scenarios = {}

    for speedup in (1, 2, 4):
        hours = reference_hours / speedup

        costs = {
            gpu["name"]: round(
                hours * gpu["hourly_usd"], 2
            )
            for gpu in PRICING["gpus"]
        }

        scenarios[f"{speedup}x"] = {
            "assumed_effective_speedup": speedup,
            "estimated_gpu_hours": round(hours, 6),
            "estimated_pairs_per_second": round(
                TARGET_PAIRS * EPOCHS / (hours * 3600), 6
            ),
            "estimated_compute_cost_usd": costs
        }

    break_even = []

    for baseline, alternative in [
        (PRICING["gpus"][0], PRICING["gpus"][1]),
        (PRICING["gpus"][0], PRICING["gpus"][2]),
        (PRICING["gpus"][1], PRICING["gpus"][2])
    ]:
        ratio = (
            alternative["hourly_usd"]
            / baseline["hourly_usd"]
        )

        break_even.append({
            "baseline": baseline["name"],
            "alternative": alternative["name"],
            "equal_cost_throughput_ratio": round(ratio, 6),
            "required_throughput_increase_percent": round(
                (ratio - 1) * 100, 2
            )
        })

    report = {
        "estimate_type": "Scenario-based compute projection",
        "measured_baseline": {
            "model": summary["model"],
            "revision": summary["revision"],
            "run_id": summary["run_id"],
            "gpu": summary["gpu"],
            "training_pairs": measured_pairs,
            "training_seconds": measured_seconds,
            "training_pairs_per_second": (
                summary["training_pairs_per_second"]
            ),
            "recorded_sequence_tokens": measured_tokens,
            "mean_combined_tokens": round(mean_tokens, 6),
            "median_combined_tokens": statistics.median(
                combined
            ),
            "combined_token_std": round(
                statistics.pstdev(combined), 6
            ),
            "step_timing": summary["step_timing"],
            "dataset_sha256": digest
        },
        "target_workload": {
            "model_parameters_billions": TARGET_MODEL_B,
            "preference_pairs": TARGET_PAIRS,
            "epochs": EPOCHS,
            "method": "DPO",
            "fine_tuning": "NF4 QLoRA",
            "reference_policy": "Frozen",
            "microbatch_pairs": 1,
            "gradient_accumulation": accumulation,
            "expected_optimizer_updates": target_updates,
            "estimated_combined_sequence_tokens": round(
                target_tokens
            ),
            "nominal_parameter_ratio": round(
                parameter_ratio, 6
            ),
            "workload_ratio": round(workload_ratio, 6)
        },
        "published_reference": {
            **PUBLISHED,
            "source": (
                "https://huggingface.co/"
                + PUBLISHED["repository"]
                + "/blob/"
                + PUBLISHED["revision"]
                + "/all_results.json"
            ),
            "recalculated_pairs_per_second": round(
                published_rate, 6
            ),
            "observed_aggregate_gpu_hours": round(
                published_gpu_hours, 6
            ),
            "normalized_10000_pair_gpu_hours": round(
                normalized_gpu_hours, 6
            ),
            "interpretation": (
                "External multi-GPU workload reference. "
                "Single-GPU throughput remains unverified."
            )
        },
        "pricing": PRICING,
        "scenarios": scenarios,
        "break_even_analysis": break_even,
        "assumptions": [
            "One DPO epoch using a single GPU.",
            "Average sequence lengths match the measured dataset.",
            "Compute time scales linearly with nominal model size.",
            "Speedup multipliers are hypothetical sensitivity inputs.",
            "The target policy and reference fit GPU memory.",
            "The baseline includes intermediate checkpoint overhead."
        ],
        "limitations": [
            "No 7B training run was executed for this project.",
            "Target GPU throughput and memory fit are unverified.",
            "Published hardware model was not confirmed.",
            "Published batch size and distributed execution differ.",
            "Quantisation and nonlinear scaling may affect runtime.",
            "Scenario results are not statistical confidence bounds."
        ],
        "excluded_costs": [
            "SFT baseline training",
            "Model downloads and instance provisioning",
            "Separate evaluation and judge API usage",
            "Persistent storage and data transfer charges",
            "Idle time and failed runs",
            "Applicable taxes"
        ]
    }

    OUTPUT.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8"
    )

    print("=== MEASURED BASELINE ===")
    print("Training pairs:", measured_pairs)
    print("Recorded sequence tokens:", measured_tokens)
    print("Mean combined tokens:", round(mean_tokens, 3))

    print("\n=== TARGET WORKLOAD ===")
    print("Target model: 7B")
    print("Preference pairs:", TARGET_PAIRS)
    print("Estimated sequence tokens:", round(target_tokens))
    print("Expected optimizer updates:", target_updates)

    print("\n=== EXTERNAL BENCHMARK ===")
    print("Published GPU count:", PUBLISHED["gpu_count"])
    print("Published GPU model:", PUBLISHED["gpu_model"])
    print("Aggregate GPU hours:", round(published_gpu_hours, 4))
    print("Normalized GPU hours:", round(normalized_gpu_hours, 4))

    print("\n=== PROJECTED COMPUTE COSTS ===")

    for name, scenario in scenarios.items():
        print(f"\nAssumed speedup: {name}")
        print("GPU hours:", scenario["estimated_gpu_hours"])

        for gpu, cost in scenario[
            "estimated_compute_cost_usd"
        ].items():
            print(f"{gpu}: ${cost:.2f}")

    print("\n=== BREAK-EVEN ANALYSIS ===")

    for item in break_even:
        print(
            f"{item['alternative']} vs {item['baseline']}: "
            f"{item['equal_cost_throughput_ratio']:.3f}x"
        )

    print("\nOutput:", OUTPUT.relative_to(ROOT))
    print("Cost estimation execution: PASS")


if __name__ == "__main__":
    main()

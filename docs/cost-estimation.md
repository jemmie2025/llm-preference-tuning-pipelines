# 7B DPO Cost Estimation

## Workload

Estimate single-GPU training compute costs for one DPO
epoch on a 7B model using 10,000 preference pairs,
NF4 QLoRA and a frozen reference policy.

| Parameter | Measured baseline | Target |
|---|---:|---:|
| Model size | 1.5B | 7B |
| Preference pairs | 300 | 10,000 |
| Combined sequence tokens | 215,165 | 7,172,167 |
| Gradient accumulation | 8 | 8 |
| Optimizer updates | 38 | 1,250 |
| Epochs | 1 | 1 |

The Tesla T4 baseline completed training in 524.545 seconds.
Combined chosen and rejected sequences averaged 717.217
tokens per pair, with a standard deviation of 421.511.

[Training evidence](../results/dpo_training/dpo_training_summary.json)

## Estimation Method

The projection assumes comparable sequence lengths and
linear scaling with nominal model size and pair count.

    Reference GPU-hours =
        (524.545 / 3600) × (10000 / 300) × (7 / 1.5)
        = 22.666

    Scenario GPU-hours = Reference GPU-hours / assumed speedup

    Compute cost = Scenario GPU-hours × hourly GPU rate

The 1×, 2× and 4× multipliers represent hypothetical
throughput scenarios. Actual 7B performance remains
unmeasured.

## Projected Compute Costs

Lambda single-GPU instance pricing, checked 22 December 2026.
All monetary values are in USD, excluding applicable taxes.

| GPU | VRAM | USD/hour | 1× | 2× | 4× |
|---|---:|---:|---:|---:|---:|
| A100 PCIe | 40 GB | 1.99 | 45.10 | 22.55 | 11.28 |
| H100 PCIe | 80 GB | 3.79 | 85.90 | 42.95 | 21.48 |
| H100 SXM | 80 GB | 4.89 | 110.83 | 55.42 | 27.71 |

Estimated training durations are 22.666, 11.333 and
5.666 GPU-hours respectively. Each scenario applies
the same assumed throughput across GPU options.

[Lambda GPU pricing](https://lambda.com/pricing)

## External Benchmark

Hugging Face's Zephyr-7B DPO QLoRA experiment processed
61,135 UltraFeedback pairs across eight GPUs in
6,210.805 seconds.

Normalizing aggregate GPU-hours by pair count gives:

    (6210.8046 × 8 / 3600) × (10000 / 61135)
    = 2.258 GPU-hours

The GPU model was unconfirmed. Differences in distributed
execution, effective batch size and potentially sequence
lengths limit comparability.

The normalized result provides an external reference
and is excluded from GPU-specific cost calculations.

[Published configuration](https://huggingface.co/alignment-handbook/zephyr-7b-dpo-qlora/blob/b991e934e478e9b406d07840940e9a785a62f0ba/README.md) ·
[Execution metrics](https://huggingface.co/alignment-handbook/zephyr-7b-dpo-qlora/blob/b991e934e478e9b406d07840940e9a785a62f0ba/all_results.json)

## GPU Selection

For a fixed workload, the break-even throughput ratio
equals the ratio of hourly GPU prices.

| Alternative | Baseline | Break-even throughput |
|---|---|---:|
| H100 PCIe | A100 PCIe | 1.905× |
| H100 SXM | A100 PCIe | 2.457× |
| H100 SXM | H100 PCIe | 1.290× |

Evaluate the A100 PCIe first for cost-sensitive workloads,
subject to memory feasibility. Consider H100 configurations
when measured throughput exceeds the relevant break-even
threshold or additional memory is required.

## Limitations

- Target GPU throughput and memory fit remain unverified.
- Linear scaling excludes nonlinear computational effects.
- The scenarios do not represent statistical confidence bounds.
- Pricing and instance availability may change.

Costs exclude SFT, provisioning, model downloads, evaluation,
storage, data transfer, idle time and failed runs.

## Reproduction and Validation

Run from the repository root after dataset preparation.

    python scripts/estimate_dpo_cost.py
    python scripts/validate_cost_estimate.py

Offline validation recalculated workload statistics,
GPU-hour normalization, nine cost projections and three
break-even ratios. Regeneration produced a byte-identical
JSON file using the same inputs.

[Cost estimator](../scripts/estimate_dpo_cost.py) ·
[Validator](../scripts/validate_cost_estimate.py) ·
[Generated estimates](../results/dpo_cost_estimate.json)

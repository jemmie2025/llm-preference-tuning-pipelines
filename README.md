# LLM Preference Tuning Pipelines

Comparative study of SFT, classical RLHF/PPO, DPO, ORPO
and KTO, with an implemented DPO pipeline, held-out
preference evaluation and infrastructure cost estimation.

[Technical report](REPORT.md) ·
[Decision matrix](REPORT.md#5-decision-matrix) ·
[Cost estimation](docs/cost-estimation.md)

## Experimental Configuration

| Component | Configuration |
|---|---|
| Base model | Qwen2.5-1.5B |
| Fine-tuning | 4-bit NF4 QLoRA |
| Preference method | DPO |
| Reference policy | Frozen SFT checkpoint |
| GPU | NVIDIA Tesla T4 |
| Dataset | UltraFeedback Binarized |
| Training pairs | 300 |
| Validation pairs | 50 |
| Held-out prompts | 20 |
| LLM judge | GPT-OSS 120B via Groq |

## Training Results

| Metric | SFT | DPO |
|---|---:|---:|
| Epochs | 1 | 1 |
| Optimiser updates | 38 | 38 |
| Training loss | 1.095446 | 0.665503 |
| Validation loss | 1.200286 | 0.672236 |
| Training duration | 237.803 s | 524.545 s |
| Peak allocated VRAM | 4.505 GiB | 6.579 GiB |
| Step duration p50 | 5.694 s | 13.424 s |
| Step duration p95 | 9.640 s | 17.985 s |

SFT and DPO use different loss objectives. Their loss
values are not directly comparable.

Timing percentiles cover 36 full optimiser steps per run,
excluding the first step and final partial step.
Run-to-run variability was not measured.

DPO recorded positive implicit reward margins on
32 of 50 validation pairs (64%). All 38 DPO updates
required gradient clipping.

[SFT results](results/sft_training_summary.json) ·
[DPO results](results/dpo_training/dpo_training_summary.json) ·
[DPO validation](results/dpo_training/dpo_validation_summary.json)

## Held-Out Preference Evaluation

Generated 40 responses across 20 held-out prompts using
identical decoding settings. A blinded LLM judge evaluated
each pair in both response orders.

| Outcome | Prompts | Rate |
|---|---:|---:|
| SFT wins | 2 | 10% |
| DPO wins | 3 | 15% |
| Ties | 8 | 40% |
| Ordering disagreements | 7 | 35% |

DPO recorded one additional win. The small sample,
response-order sensitivity and 256-token limit reached
by 13 responses per model restrict conclusions about
preference improvement.

[Generation results](results/evaluation/generation_summary.json) ·
[Judge results](results/evaluation/judge_summary.json) ·
[Scoring implementation](scripts/evaluate_preferences.py)

## Method Selection

DPO was selected because paired preferences and a
supervised reference checkpoint were available.

Retain SFT when independent evaluation confirms that
demonstrations achieve the required behaviour. Consider
DPO when reliable paired feedback is available and
further preference optimisation is justified.

RLHF/PPO, ORPO and KTO were evaluated through technical
research. Only SFT and DPO were trained.

## Infrastructure Cost Estimate

Projected single-GPU compute costs for one DPO epoch
on a 7B model with 10,000 preference pairs.

| GPU | Estimated compute cost |
|---|---:|
| A100 PCIe 40 GB | $11.28–$45.10 |
| H100 PCIe 80 GB | $21.48–$85.90 |
| H100 SXM 80 GB | $27.71–$110.83 |

These ranges reflect three hypothetical throughput
scenarios. Actual 7B throughput, memory feasibility
and expenditure remain unmeasured.

Evaluate the A100 PCIe first for cost-sensitive workloads,
subject to memory requirements.

[Pricing and assumptions](docs/cost-estimation.md) ·
[Generated estimates](results/dpo_cost_estimate.json)

## Validation

- Verified dataset checksums and prompt separation.
- Checked tokenisation, loss masking and padding exclusion.
- Verified checkpoint files and adapter fingerprints.
- Reproduced DPO reference logits exactly across five probes.
- Recalculated training metrics and held-out judge outcomes.
- Verified nine cost projections and three break-even ratios.

## Reproduction

### Dataset preparation

Use Python 3.10 with network access for dataset retrieval.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-data.txt
    python scripts/prepare_dataset.py
    python scripts/validate_dataset.py

### Offline evidence validation

After preparing the dataset, validate the recorded results.

    python scripts/validate_sft_results.py
    python scripts/validate_dpo_results.py
    python scripts/validate_dpo_training.py
    python scripts/validate_preference_evaluation.py

### Cost estimation

    python scripts/estimate_dpo_cost.py
    python scripts/validate_cost_estimate.py

### GPU experiments

| Stage | Notebook |
|---|---|
| Supervised fine-tuning | [SFT baseline](notebooks/sft-baseline.ipynb) |
| DPO feasibility | [Smoke test](notebooks/dpo-smoke-test.ipynb) |
| Preference training | [DPO training](notebooks/dpo-training.ipynb) |
| Response generation | [Held-out evaluation](notebooks/dpo-held-out-evaluation.ipynb) |

GPU execution requires the relevant training dependencies,
prepared inputs and checkpoint artifacts. Live judging
requires a Groq API key supplied through the environment.

The consolidated notebooks passed static checks.
Independent end-to-end notebook reproduction has not
been performed.

## Documentation

- [Technical report](REPORT.md)
- [Acceptance criteria](docs/requirements.md)
- [Implementation plan](docs/implementation-plan.md)
- [Technical research](docs/technical-research.md)
- [Training dependencies](requirements-training.txt)
- [Cost estimation methodology](docs/cost-estimation.md)

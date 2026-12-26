# LLM Preference Tuning Pipelines

Comparative study of SFT, classical RLHF/PPO, DPO, ORPO and KTO,
with an implemented DPO pipeline, held-out preference evaluation
and infrastructure cost estimation.

[Technical report](REPORT.md) · [Decision matrix](REPORT.md#5-decision-matrix) · [Cost estimation](docs/cost-estimation.md)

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

SFT and DPO use different loss objectives. Their loss values
are not directly comparable.

Timing percentiles cover 36 full optimiser steps per run,
excluding the first step and final partial step.
Run-to-run variability was not measured.

DPO recorded positive implicit reward margins on 32 of 50
validation pairs (64%). All 38 DPO updates required gradient
clipping.

[SFT results](results/sft_training_summary.json) ·
[DPO results](results/dpo_training/dpo_training_summary.json) ·
[DPO validation](results/dpo_training/dpo_validation_summary.json)

### DPO Training Evidence

Verified training coverage, gradient clipping across all 38
optimiser updates and 64% reward accuracy on 50 validation pairs.

![DPO training evidence validation](evidence/dpo-training-validation.png)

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
response-order sensitivity and 256-token generation limit
reached by 13 responses per model restrict conclusions
about preference improvement.

[Generation results](results/evaluation/generation_summary.json) ·
[Judge results](results/evaluation/judge_summary.json) ·
[Scoring implementation](scripts/evaluate_preferences.py)

### Held-Out Evaluation Evidence

Verified 40 blinded judgments across 20 prompts, including
win rates, ties and response-order disagreements.

![Held-out preference evaluation](evidence/held-out-evaluation.png)

## Method Selection

| Method | When to choose | Main limitation |
|---|---|---|
| SFT | Demonstrations achieve the required quality | No explicit preference ranking |
| RLHF/PPO | Online optimisation against a validated reward model is justified | Rollout costs and training complexity |
| DPO | Reliable preference pairs and a reference policy are available | Depends on preference quality |
| ORPO | Joint supervised and preference optimisation without a separate reference model is desirable | Requires balancing both objectives |
| KTO | Individual desirable or undesirable labels are available | Sensitive to feedback imbalance |

DPO was selected because UltraFeedback supplied paired
preferences and the SFT checkpoint provided a frozen
reference policy.

Only SFT and DPO were trained. RLHF/PPO, ORPO and KTO
were covered through comparative research.

[Reward-model training](REPORT.md#3-reward-model-training) ·
[Preference data quality](REPORT.md#4-preference-data-collection-and-quality) ·
[Detailed decision matrix](REPORT.md#5-decision-matrix)

## Infrastructure Cost Estimate

Projected single-GPU compute costs for one DPO epoch
on a 7B model with 10,000 preference pairs.

| GPU | Estimated compute cost |
|---|---:|
| A100 PCIe 40 GB | $11.28–$45.10 |
| H100 PCIe 80 GB | $21.48–$85.90 |
| H100 SXM 80 GB | $27.71–$110.83 |

These ranges reflect three hypothetical throughput scenarios.
Actual 7B throughput, memory feasibility and expenditure
remain unmeasured.

Evaluate the A100 PCIe first for cost-sensitive workloads,
subject to memory requirements.

[Pricing and assumptions](docs/cost-estimation.md) ·
[Generated estimates](results/dpo_cost_estimate.json)

### Infrastructure Cost Evidence

Validated nine compute cost projections and three break-even
calculations for a 7B model using 10,000 preference pairs.

![7B infrastructure cost estimation](evidence/infrastructure-cost-estimation.png)

## Validation

- Verified dataset SHA-256 checksums and prompt separation.
- Checked tokenisation, loss masking and padding exclusion.
- Verified checkpoint files and adapter fingerprints.
- Reproduced DPO reference logits exactly across five probes.
- Recalculated training metrics and held-out judge outcomes.
- Verified nine cost projections and three break-even ratios.

## Reproduction

See the [reproduction guide](docs/reproduction.md) for
environment setup, dataset preparation, GPU training,
checkpoint restoration and LLM-judge evaluation.

The consolidated notebooks passed static checks.
Independent end-to-end reproduction remains unverified.

## Documentation

- [Technical report](REPORT.md)
- [Acceptance criteria](docs/requirements.md)
- [Technical research](docs/technical-research.md)
- [Cost methodology](docs/cost-estimation.md)

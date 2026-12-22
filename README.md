# LLM Preference Tuning Pipelines

Comparative analysis of SFT, RLHF, DPO, ORPO and KTO,
with preference tuning, LLM-as-judge evaluation and
infrastructure cost estimation.

## Experimental Configuration

| Component | Configuration |
|---|---|
| Base model | Qwen2.5-1.5B |
| Preference method | DPO |
| Fine-tuning | 4-bit NF4 QLoRA |
| GPU | NVIDIA Tesla T4 |
| Dataset | UltraFeedback Binarized |
| Training pairs | 300 |
| Validation pairs | 50 |
| Held-out prompts | 20 |
| LLM judge | GPT-OSS 120B via Groq |

## SFT Baseline Results

| Metric | Result |
|---|---:|
| Training loss | 1.095446 |
| Validation loss | 1.200286 |
| Validation perplexity | 3.321065 |
| Training duration | 237.803 s |
| Supervised throughput | 354.559 tokens/s |
| Peak allocated VRAM | 4.505 GiB |
| Step duration p50 | 5.694 s |
| Step duration p95 | 9.640 s |

Timing percentiles cover 36 full accumulation steps,
excluding the initial step and final partial step.
Run-to-run variability remains unmeasured.

## DPO Smoke Test

Executed three optimizer updates on 24 UltraFeedback
preference pairs using the SFT checkpoint.

- Initial DPO loss matched ln(2) within tolerance.
- Gradients remained finite across all updates.
- The reference adapter remained unchanged.
- The original policy adapter was restored.
- Peak allocated VRAM was 6.487 GiB.

## Full DPO Training

Trained Qwen2.5-1.5B using 300 UltraFeedback preference
pairs, NF4 QLoRA and a frozen SFT reference.

| Metric | Result |
|---|---:|
| Optimizer updates | 38 |
| Mean training loss | 0.665503 |
| Mean validation loss | 0.672236 |
| Validation reward accuracy | 64% (32/50) |
| Training duration | 524.545 s |
| Peak allocated VRAM | 6.579 GiB |
| Step duration p50 | 13.424 s |
| Step duration p95 | 17.985 s |
| Step duration standard deviation | 2.336 s |

Timing statistics cover 36 full optimizer steps,
excluding the first and final partial steps.

Validation reward accuracy measures positive implicit
reward margins. Held-out LLM-judge evaluation is separate.

[Training notebook](notebooks/dpo-training.ipynb) ·
[Training results](results/dpo_training/dpo_training_summary.json) ·
[Validation results](results/dpo_training/dpo_validation_summary.json)

## Held-Out Preference Evaluation

Compared SFT and DPO responses on 20 held-out prompts
using GPT-OSS 120B via Groq. Each response pair was
judged in both orders with model identities concealed.

| Outcome | Count | Rate |
|---|---:|---:|
| SFT wins | 2 | 10% |
| DPO wins | 3 | 15% |
| Ties | 8 | 40% |
| Ordering disagreements | 7 | 35% |

DPO recorded one additional win. The small sample,
ordering disagreements and 256-token generation limit
restrict conclusions about preference improvement.

[Generation notebook](notebooks/dpo-held-out-evaluation.ipynb) ·
[Judge implementation](scripts/evaluate_preferences.py) ·
[Evaluation results](results/evaluation/judge_summary.json)

## Infrastructure Cost Estimate

Estimated single-GPU DPO compute costs for a 7B model
and 10,000 preference pairs across three throughput
scenarios.

| GPU | Projected compute cost |
|---|---:|
| A100 PCIe 40 GB | $11.28–$45.10 |
| H100 PCIe 80 GB | $21.48–$85.90 |
| H100 SXM 80 GB | $27.71–$110.83 |

Evaluate the A100 PCIe first for cost-sensitive workloads,
subject to memory feasibility. Actual 7B throughput and
expenditure remain unmeasured.

[Cost methodology](docs/cost-estimation.md) ·
[Generated estimates](results/dpo_cost_estimate.json)

## Validation

- Dataset SHA-256 checksums and prompt uniqueness.
- Tokenisation, loss masking and padding exclusion.
- File size and checksum verification for six checkpoint artifacts.
- Exact next-token logit restoration across five validation probes.

## Reproduction

Prepare and validate the dataset using Python 3.10.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-data.txt
    python scripts/prepare_dataset.py
    python scripts/validate_dataset.py

Validate the recorded SFT and DPO evidence.

    python scripts/validate_sft_results.py
    python scripts/validate_dpo_results.py
    python scripts/validate_dpo_training.py
    python scripts/validate_preference_evaluation.py

Generate and validate the infrastructure cost estimate.

    python scripts/estimate_dpo_cost.py
    python scripts/validate_cost_estimate.py

All four notebooks passed static checks. Independent
end-to-end reproduction remains pending.

## Documentation and Evidence

- [Technical report](REPORT.md)
- [Requirements](docs/requirements.md)
- [Implementation plan](docs/implementation-plan.md)
- [Technical research](docs/technical-research.md)
- [SFT notebook](notebooks/sft-baseline.ipynb)
- [Training dependencies](requirements-training.txt)
- [Training summary](results/sft_training_summary.json)
- [Validation results](results/sft_validation.json)
- [Checkpoint restoration](results/sft_checkpoint_restoration.json)

- [DPO smoke test notebook](notebooks/dpo-smoke-test.ipynb)
- [DPO smoke test results](results/dpo_smoke_test.json)
- [DPO evidence validator](scripts/validate_dpo_results.py)

## Status

Completed SFT and DPO training, checkpoint restoration,
validation on 50 preference pairs and LLM-judge evaluation
on 20 held-out prompts.

Completed 7B infrastructure cost estimation for 10,000
preference pairs. Technical report consolidation remains
in progress.

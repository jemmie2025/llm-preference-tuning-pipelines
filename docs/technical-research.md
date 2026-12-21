# Preference Tuning: Method Comparison

## Methods

| Method | Objective | Data |
|---|---|---|
| SFT | Supervised next-token prediction | Demonstrations |
| RLHF/PPO | Policy optimisation using learned rewards | Ranked responses |
| DPO | Reference-relative preference optimisation | Preference pairs |
| ORPO | Supervised loss with odds-ratio preference loss | Preference pairs |
| KTO | Prospect-theoretic alignment | Binary feedback |

## Decision Matrix

| Method | Reference policy | Reward model | Selection rationale |
|---|---|---|---|
| SFT | No | No | Demonstrations adequately define desired behaviour |
| RLHF/PPO | Typically yes | Yes | Online optimisation using learned rewards |
| DPO | Yes | No | Offline optimisation with paired preferences |
| ORPO | No | No | Joint supervised and preference optimisation |
| KTO | Yes | No | Unpaired desirable and undesirable feedback |

## Method Selection

DPO is selected because UltraFeedback provides paired
preferences and DPO supports controlled evaluation
against a preserved baseline.

QLoRA is proposed to reduce model-weight memory
and trainable parameter requirements.

## Data Quality

UltraFeedback uses AI-generated preference annotations.
Potential risks include label noise, evaluator bias,
ambiguous preferences, duplicates and data leakage.

## References

- RLHF: https://arxiv.org/abs/2203.02155
- DPO: https://arxiv.org/abs/2305.18290
- ORPO: https://arxiv.org/abs/2403.07691
- KTO: https://arxiv.org/abs/2402.01306
- UltraFeedback: https://arxiv.org/abs/2310.01377
- QLoRA: https://arxiv.org/abs/2305.14314

## Initial Dataset Inspection

Inspected 20 records from each preference split.

| Split | Records | Strict | Tied |
|---|---:|---:|---:|
| train_prefs | 20 | 16 | 4 |
| test_prefs | 20 | 17 | 3 |

Seven of the 40 inspected pairs had equal preference
scores. Tied-score pairs will be excluded from DPO
training.

These results describe the inspected records only.

Evidence: [source inspection](../results/source_inspection.json).

## GPU Feasibility

Validated Qwen2.5-1.5B on a Tesla T4 using NF4
quantisation and FP16 computation.

| Metric | Result |
|---|---:|
| Quantised linear layers | 196 |
| Model loading time | 42.018 s |
| Allocated VRAM | 1.093 GiB |
| Peak allocated VRAM | 1.115 GiB |
| Model forward pass | PASS |

Evidence was reconstructed from the original Colab
output after temporary runtime storage was lost.

Results establish model-loading feasibility,
not training performance.

Evidence: [GPU validation](../results/gpu_validation.json).

## LLM Judge Feasibility

Validated GPT-OSS 120B via the Groq API.
The smoke test returned HTTP 200 and the expected
pairwise preference verdict.

Evidence: [Judge validation](../results/judge_validation.json).

## Dataset Preparation

Prepared and validated 300 training pairs, 50 validation
pairs and 20 held-out prompts from pinned UltraFeedback sources.

| Filtering metric | Count |
|---|---:|
| Inspection events | 489 |
| Non-strict preferences | 63 |
| Long prompts | 27 |
| Long sequences | 8 |
| Duplicate exclusions | 20 |
| Identical responses | 1 |

Disk-backed loading resolved the streaming-related
shutdown failure. Repeated execution preserved all
dataset checksums.

Evidence: [Dataset manifest](../results/dataset_manifest.json).

## SFT Baseline and Training Stability

The initial FP16 training attempt produced non-finite
gradients across 392 trainable tensors before the first
optimizer update.

Reducing the initial gradient scale from 65,536 to 128
and normalizing loss before backpropagation enabled
completion of all 38 optimizer updates.

### Performance Variability

| Metric | Result |
|---|---:|
| Step duration p50 | 5.6938 s |
| Step duration p95 | 9.6402 s |
| Standard deviation | 1.6044 s |

Measurements cover 36 full accumulation steps,
excluding the first and final partial steps.

### Checkpoint Validation

Offline validation verified ZIP integrity, file sizes
and SHA-256 checksums for six checkpoint artifacts.

Independent restoration reproduced 759,680 next-token
logits exactly across five validation probes.

- [Failure diagnostics](../results/sft_failure_diagnostics.json)
- [Training logs](../results/sft_training_logs.json)
- [Restoration results](../results/sft_checkpoint_restoration.json)

## DPO Training Smoke Test

Initialized independent policy and frozen reference models
from the same SFT checkpoint.

| Metric | Result |
|---|---:|
| Preference pairs | 24 |
| Optimizer updates | 3 |
| Learning rate | 5e-6 |
| DPO beta | 0.1 |
| Initial loss | 0.693147 |
| Execution time | 71.218 s |
| Peak allocated VRAM | 6.487 GiB |
| Step duration range | 20.29–27.61 s |

All three pre-clipping gradient norms exceeded 1.0.
Gradients remained finite throughout the test.

Adapter fingerprints confirmed policy weight changes,
an unchanged reference adapter and successful restoration
of the initial policy.

Offline checks verified recorded losses, optimizer counts,
gradient metrics, timing and adapter fingerprint relationships.

The smoke test establishes optimization feasibility.
Preference improvement requires held-out evaluation.

[Execution evidence](../results/dpo_smoke_test.json)

## Full DPO Training

Executed one epoch on 300 preference pairs using
a single Tesla T4, NF4 QLoRA and FP16 computation.

### Performance and Stability

| Metric | Result |
|---|---:|
| Training throughput | 0.572 pairs/s |
| Median step duration | 13.424 s |
| p95 step duration | 17.985 s |
| Step duration standard deviation | 2.336 s |
| Clipped optimizer updates | 38/38 |
| Maximum pre-clipping gradient norm | 11.6441 |
| Validation duration | 38.913 s |

Timing statistics describe within-run variability across
36 full steps, excluding the first and final partial steps.
Run-to-run variability remains unmeasured.

### Offline Verification

Recalculated pair-level losses, aggregate reward metrics,
training order, gradient clipping frequency, throughput
and step timing statistics from exported records.

Verified both archive checksums and the sizes and
SHA-256 checksums of six checkpoint files.

The recorded reference adapter fingerprint remained
unchanged. Subsequent inference restoration checks are
documented below.

[Evidence validator](../scripts/validate_dpo_training.py)
and [execution environment](../results/dpo_training/dpo_environment.json).

## Held-Out Evaluation Verification

### Checkpoint Restoration

Verified 16 evaluation input checksums and restored
independent frozen SFT and DPO models.

Both adapter fingerprints matched their recorded values,
covering 392 LoRA tensors per model.

Compared restored DPO inference against five saved
validation probes.

| Verification metric | Result |
|---|---:|
| Logit values compared | 759,680 |
| Next-token matches | 5/5 |
| Maximum absolute difference | 0.0 |
| Mean absolute difference | 0.0 |

The restored DPO checkpoint reproduced all recorded
logits exactly across these five probes.

### Response Generation

| Metric | Result |
|---|---:|
| Held-out prompts | 20 |
| Generated responses | 40 |
| Empty responses | 0 |
| Identical response pairs | 3 |
| Generation duration | 846.975 s |
| Peak allocated VRAM | 3.624 GiB |

Each model reached the 256-token generation limit on
65% of prompts, potentially affecting completeness.

### Offline Evaluation Checks

Verified response checksums, original prompt alignment,
judgment coverage and reversed response ordering.

Reconstructed all 20 outcomes from 40 recorded judgments
and recalculated model win rates, tie rates and order
agreement without additional judge API calls.

Offline validation confirmed the recorded calculations.
Judge repeatability across independent runs was not measured.

[Checkpoint restoration](../results/evaluation/dpo_checkpoint_restoration.json) ·
[Judge records](../results/evaluation/judge_records.jsonl) ·
[Evidence validator](../scripts/validate_preference_evaluation.py)

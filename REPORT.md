# RLHF, DPO, ORPO: Preference Tuning Pipelines End-to-End

## 1. Executive Summary

## 2. Preference Tuning Methods

## 3. Reward-Model Training

## 4. Preference Data Collection and Quality

## 5. Decision Matrix

## 6. Experimental Methodology

### Dataset

Prepared 300 training pairs, 50 validation pairs and
20 held-out prompts from pinned UltraFeedback sources
using deterministic sampling with seed 42.

### Supervised Baseline

Fine-tuned Qwen2.5-1.5B on preferred responses using
4-bit NF4 QLoRA and an NVIDIA Tesla T4.

| Parameter | Value |
|---|---:|
| Epochs | 1 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Learning rate | 0.0001 |
| Gradient accumulation | 8 |
| Maximum sequence length | 1,024 |
| Trainable parameters | 18,464,768 |

Prompt and padding tokens were excluded from loss
computation while preserving response and EOS supervision.

### Baseline Results

| Metric | Result |
|---|---:|
| Optimizer updates | 38 |
| Supervised tokens | 84,315 |
| Training loss | 1.095446 |
| Validation loss | 1.200286 |
| Validation perplexity | 3.321065 |
| Peak allocated VRAM | 4.505 GiB |

The verified SFT checkpoint establishes the baseline
for subsequent DPO training and preference evaluation.

[Training evidence](results/sft_training_summary.json)
and [stability analysis](docs/technical-research.md).

## 7. DPO Training Results and Stability

### DPO Smoke Test

Initialized the trainable policy and frozen reference
from the same SFT checkpoint.

| Metric | Result |
|---|---:|
| Preference pairs | 24 |
| Optimizer updates | 3 |
| DPO beta | 0.1 |
| Learning rate | 5e-6 |
| Expected initial loss | 0.693147 |
| Observed initial loss | 0.693147 |
| Execution time | 71.218 s |
| Peak allocated VRAM | 6.487 GiB |
| Step duration range | 20.29–27.61 s |

Gradients remained finite. All three updates required
gradient clipping at a maximum norm of 1.0.

Adapter fingerprints confirmed policy weight changes,
an unchanged reference adapter and restoration of
the original SFT policy.

These results demonstrate successful DPO optimization
on a small training subset. Preference improvement
has not yet been measured.

[Smoke test evidence](results/dpo_smoke_test.json)
and [initial loss validation](results/dpo_initial_loss.json).

### Full DPO Training

Trained the SFT-initialized policy for one epoch on
300 preference pairs using a single NVIDIA Tesla T4.

The frozen reference retained the original SFT adapter.
Training used a custom PyTorch DPO loop, AdamW,
a learning rate of 5e-6 and beta of 0.1.

| Metric | Training | Validation |
|---|---:|---:|
| Preference pairs | 300 | 50 |
| Mean DPO loss | 0.665503 | 0.672236 |
| Mean reward margin | 0.059351 | 0.049856 |
| Strict reward accuracy | 73.67% | 64.00% |

The policy completed 38 optimizer updates in 524.545 seconds
with peak allocated GPU memory of 6.579 GiB.

All updates required gradient clipping at a maximum norm
of 1.0. The largest recorded pre-clipping norm was 11.6441.
Gradients remained finite throughout the run.

The validation set produced 32 positive and 18 negative
reward margins, with no ties.

Training metrics were collected during optimization.
Validation metrics were calculated using the final policy.
These results do not establish generated response quality.

[Training evidence](results/dpo_training/dpo_training_summary.json)
and [validation evidence](results/dpo_training/dpo_validation_summary.json).

## 8. Before-and-After LLM Judge Evaluation

## 9. Infrastructure Cost Estimation

## 10. Recommendations and Limitations

## 11. Conclusion

## References

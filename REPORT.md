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

## 8. Before-and-After LLM Judge Evaluation

## 9. Infrastructure Cost Estimation

## 10. Recommendations and Limitations

## 11. Conclusion

## References

# LLM Preference Tuning Pipelines

Comparative analysis of RLHF, DPO, ORPO and KTO, with
GPU-based DPO training, preference dataset preparation,
LLM-as-judge evaluation and infrastructure cost estimation.

## Objective

Evaluate preference-based tuning methods beyond supervised
fine-tuning (SFT), implement a reproducible DPO training
pipeline and assess model behaviour before and after
preference optimisation.

## Scope

- Classical RLHF, PPO and reward-model training.
- DPO, ORPO and KTO training objectives.
- Preference data collection and annotation quality.
- Training stability and evaluation methodology.
- Method selection and comparative decision matrix.
- DPO training on a 1-3B base model.
- Training with 100-500 preference pairs.
- LLM-as-judge evaluation on 20 held-out prompts.
- Cost estimation for a 7B model and 10,000 pairs.

## Proposed Experimental Configuration

| Component | Selection |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B |
| Parameters | 1.54B |
| Method | Direct Preference Optimisation |
| Fine-tuning | 4-bit QLoRA |
| Framework | Hugging Face TRL |
| Dataset | UltraFeedback Binarized |
| Training pairs | 300 |
| Validation pairs | 50 |
| Held-out prompts | 20 |
| Target GPU | NVIDIA Tesla T4 |
| Development | WSL2 Ubuntu |
| GPU runtime | Google Colab |

## Experimental Methodology

1. Prepare and validate preference data.
2. Establish a supervised fine-tuning baseline.
3. Preserve the pre-DPO reference checkpoint.
4. Execute DPO training with QLoRA.
5. Capture training metrics and GPU telemetry.
6. Generate baseline and tuned-model responses.
7. Conduct blind pairwise LLM-judge evaluation.
8. Estimate infrastructure costs for 7B scaling.

## Documentation

- [Acceptance criteria](docs/requirements.md)
- [Implementation plan](docs/implementation-plan.md)
- [Technical report](REPORT.md)

## Project Status

The experimental configuration is proposed.

GPU availability, dependency compatibility, dataset
preprocessing, training execution, model evaluation
and cost estimates remain to be validated.

No experimental results are claimed at this stage.

## References

- [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B)
- [UltraFeedback Binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)
- [TRL DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)

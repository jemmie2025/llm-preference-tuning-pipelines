cat > README.md <<'EOF'
# LLM Preference Tuning Pipelines

Comparative analysis of RLHF, DPO, ORPO and KTO,
with DPO training, LLM-as-judge evaluation and
infrastructure cost estimation.

## Scope

- Preference tuning methods and decision matrix.
- DPO training on a 1–3B base model.
- Training with 100–500 preference pairs.
- Before-and-after evaluation on 20 held-out prompts.
- Cost estimation for a 7B model and 10,000 pairs.

## Proposed Configuration

| Component | Selection |
|---|---|
| Model | Qwen2.5-1.5B |
| Method | DPO |
| Fine-tuning | QLoRA |
| Framework | Hugging Face TRL |
| Dataset | UltraFeedback Binarized |
| Training pairs | 300 |
| Validation pairs | 50 |
| Evaluation prompts | 20 |
| Target GPU | NVIDIA Tesla T4 |

## Documentation

- [Requirements](docs/requirements.md)
- [Implementation plan](docs/implementation-plan.md)
- [Technical research](docs/technical-research.md)
- [Technical report](REPORT.md)

## Status

Experimental configuration established.
Training and evaluation results are pending.
EOF
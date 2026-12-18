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
| Planned LLM judge | GPT-OSS 120B via Groq |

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

The consolidated training notebook has passed static
checks. Independent end-to-end reproduction remains pending.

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

## Status

SFT baseline training and checkpoint validation are complete.
DPO training, held-out preference evaluation and 7B cost
estimation for 10,000 preference pairs remain pending.

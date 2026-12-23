# Implementation Plan

## 1. Data Preparation

- Pin dataset revision and random seed.
- Prepare 300 training and 50 validation pairs.
- Reserve 20 independent evaluation prompts.
- Validate records, duplicates and token lengths.
- Check partition overlap and truncation.

## 2. Training

- Validate GPU and dependency compatibility.
- Load Qwen2.5-1.5B with 4-bit quantisation.
- Establish an SFT baseline.
- Preserve the SFT-adapted reference policy.
- Configure QLoRA and execute DPO smoke testing.
- Run preference training and validate checkpoint restoration.

## 3. Observability

Record training loss, validation loss, reward accuracy,
reward margin, gradient norm, runtime, throughput
and peak allocated GPU memory.

## 4. Evaluation

Generate baseline and tuned responses on the same
20 held-out prompts using identical generation settings.

Conduct blind pairwise evaluation with an independent
LLM judge. Assess positional bias and report wins,
losses, ties and response-order disagreements.

## 5. Cost Estimation

Model 7B training costs for 10,000 preference pairs
across A100 PCIe, H100 PCIe and H100 SXM GPUs, using
documented throughput and pricing assumptions.

## 6. Reproducibility

Record dependency versions, model and dataset revisions,
configurations, random seeds and experimental evidence.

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

## Method Selection

DPO was selected because paired preferences and a supervised
reference checkpoint were available.

Retain SFT when independent evaluation confirms that
demonstrations achieve the required behaviour. Consider DPO
when reliable paired feedback is available and further
preference optimisation is justified.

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

These ranges reflect three hypothetical throughput scenarios.
Actual 7B throughput, memory feasibility and expenditure
remain unmeasured.

Evaluate the A100 PCIe first for cost-sensitive workloads,
subject to memory requirements.

[Pricing and assumptions](docs/cost-estimation.md) ·
[Generated estimates](results/dpo_cost_estimate.json)

## Validation

- Verified dataset SHA-256 checksums and prompt separation.
- Checked tokenisation, loss masking and padding exclusion.
- Verified checkpoint files and adapter fingerprints.
- Reproduced DPO reference logits exactly across five probes.
- Recalculated training metrics and held-out judge outcomes.
- Verified nine cost projections and three break-even ratios.

## Reproduction

### 1. Environment and Dataset Preparation

Run from the repository root using Python 3.10 and Bash.
Network access is required for dataset retrieval.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
python scripts/prepare_dataset.py
```

The preparation pipeline produces 300 training pairs,
50 validation pairs and 20 held-out prompts.

### 2. Offline Evidence Validation

After dataset preparation, run all six validation scripts.

```bash
python scripts/validate_dataset.py &&
python scripts/validate_sft_results.py &&
python scripts/validate_dpo_results.py &&
python scripts/validate_dpo_training.py &&
python scripts/validate_preference_evaluation.py &&
python scripts/validate_cost_estimate.py
```

These checks verify prepared data, recorded training metrics,
adapter fingerprint relationships, judgment coverage,
win-rate calculations and cost projections.

Offline validation requires neither GPU inference nor
live API requests.

### 3. Cost Estimation

Regenerate and validate the infrastructure cost projections.

```bash
python scripts/estimate_dpo_cost.py &&
python scripts/validate_cost_estimate.py
```

The estimator uses the measured training baseline,
documented scaling assumptions and recorded GPU pricing.

### 4. GPU Experiments

| Stage | Notebook |
|---|---|
| Supervised fine-tuning | [SFT baseline](notebooks/sft-baseline.ipynb) |
| DPO feasibility | [Smoke test](notebooks/dpo-smoke-test.ipynb) |
| Preference training | [DPO training](notebooks/dpo-training.ipynb) |
| Response generation | [Held-out evaluation](notebooks/dpo-held-out-evaluation.ipynb) |

The original experiments used an NVIDIA Tesla T4.

[SFT dependencies](requirements-training.txt) ·
[DPO execution environment](results/dpo_training/dpo_environment.json)

Model checkpoints and ZIP archives are excluded from
version control.

#### Dataset Archive Preparation

Create the dataset archive from the repository root
after preparing and validating the dataset.

```bash
python3 - <<'PY'
from zipfile import ZipFile, ZIP_DEFLATED

with ZipFile("dpo-dataset.zip", "x", ZIP_DEFLATED) as archive:
    for split in ("train", "validation", "held_out"):
        archive.write(f"data/prepared/{split}.jsonl")

    archive.write("results/dataset_manifest.json")

print("Dataset archive created.")
PY
```

#### SFT and DPO Training

1. Upload `dpo-dataset.zip` to `/content/` in the SFT runtime.
2. Execute the SFT notebook sequentially.
3. Preserve the following checkpoint directory and manifests
   under a common parent directory.

```text
checkpoints/sft-baseline/
results/sft_checkpoint_manifest.json
results/dataset_manifest.json
```

4. Attach the preserved directory and one copy of each
   prepared JSONL split to the DPO training runtime.
5. Update both `baseline` path assignments in the DPO
   notebook to match the attached checkpoint directory.
6. Execute the DPO training notebook sequentially.

The optional smoke-test notebook checks the original SFT
archive checksum and performs three optimiser updates
before restoring the initial policy.

#### Checkpoint Restoration and Response Generation

Replaying the original evaluation requires the following
experiment archives.

```text
day3-sft-baseline.zip
day5-dpo-training.zip
day5-dpo-validation.zip
```

Place the archives in a common directory and run:

```bash
python scripts/prepare_evaluation.py /path/to/archives
```

The preparation script verifies six SFT checkpoint files
against the recorded manifest and checks the original DPO
archive hashes.

New training runs may produce different artifact hashes.

Attach the generated `evaluation-inputs.zip` to the
evaluation runtime and update the notebook's `root` path
to the extracted directory containing `eval_inputs.json`.

Execute the held-out evaluation notebook to restore the
checkpoints, compare reference logits and generate responses.

### 5. Optional Live LLM-Judge Evaluation

The judge uses `openai/gpt-oss-120b` through Groq.
Each response pair is evaluated in both presentation orders.

The evaluation script resumes existing judgments.
To request fresh judgments without overwriting the
published results, use an isolated working directory.

Run from the repository root with the virtual environment
activated and the dataset prepared.

```bash
(
    set -e

    repo="$PWD"
    run=$(mktemp -d)

    echo "Evaluation directory: $run"

    mkdir -p "$run/results/evaluation"

    cp results/evaluation/held_out_responses.jsonl \
       results/evaluation/generation_summary.json \
       "$run/results/evaluation/"

    ln -s "$repo/data" "$run/data"

    cd "$run"

    read -rsp "Groq API key: " GROQ_API_KEY
    echo
    export GROQ_API_KEY

    python -u "$repo/scripts/evaluate_preferences.py"
)
```

Live evaluation sends prompts and responses to Groq.
API access and sufficient rate-limit capacity are required.
Fresh judgments may differ from the recorded outcomes.

### Reproducibility Limitations

The consolidated notebooks passed static checks.
Independent end-to-end notebook reproduction has not
been performed.

Checkpoint restoration was verified against recorded
inference outputs. Training variability across independent
runs and actual 7B hardware performance remain unmeasured.

## Documentation

- [Technical report](REPORT.md)
- [Acceptance criteria](docs/requirements.md)
- [Implementation plan](docs/implementation-plan.md)
- [Technical research](docs/technical-research.md)
- [Training dependencies](requirements-training.txt)
- [Cost estimation methodology](docs/cost-estimation.md)

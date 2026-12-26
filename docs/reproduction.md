# Reproduction Guide

## 1. Environment and Dataset Preparation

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

## 2. Offline Evidence Validation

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

## 3. Cost Estimation

Regenerate and validate the infrastructure cost projections.

```bash
python scripts/estimate_dpo_cost.py &&
python scripts/validate_cost_estimate.py
```

The estimator uses the measured training baseline,
documented scaling assumptions and recorded GPU pricing.

## 4. GPU Experiments

| Stage | Notebook |
|---|---|
| Supervised fine-tuning | [SFT baseline](../notebooks/sft-baseline.ipynb) |
| DPO feasibility | [Smoke test](../notebooks/dpo-smoke-test.ipynb) |
| Preference training | [DPO training](../notebooks/dpo-training.ipynb) |
| Response generation | [Held-out evaluation](../notebooks/dpo-held-out-evaluation.ipynb) |

The original experiments used an NVIDIA Tesla T4.

[SFT dependencies](../requirements-training.txt) ·
[DPO execution environment](../results/dpo_training/dpo_environment.json)

Model checkpoints and ZIP archives are excluded from
version control.

### Dataset Archive Preparation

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

### SFT and DPO Training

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

### Checkpoint Restoration and Response Generation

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

## 5. Optional Live LLM-Judge Evaluation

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

## Reproducibility Limitations

The consolidated notebooks passed static checks.
Independent end-to-end notebook reproduction has not
been performed.

Checkpoint restoration was verified against recorded
inference outputs. Training variability across independent
runs and actual 7B hardware performance remain unmeasured.

# Implementation Plan

## 1. Experimental Objective

Implement Direct Preference Optimisation (DPO) on a
1.54-billion-parameter base language model and evaluate
whether preference tuning improves responses on a
small held-out prompt set.

## 2. Method Selection

DPO is selected because it directly optimises paired
preferences without requiring a separately trained
reward model or an online PPO training loop.

ORPO, KTO and classical RLHF will be evaluated through
technical research and comparative analysis.

DPO is selected for this experiment, not claimed to
be universally superior to alternative methods.

## 3. Proposed Configuration

| Component | Configuration |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B |
| Dataset | HuggingFaceH4/ultrafeedback_binarized |
| Training method | DPO |
| Parameter-efficient tuning | QLoRA |
| Quantisation | 4-bit NF4 |
| Target GPU | NVIDIA Tesla T4 |
| GPU environment | Google Colab |
| Training pairs | 300 |
| Validation pairs | 50 |
| Held-out prompts | 20 |
| Random seed | 42 |

Hyperparameters and dependency versions will be
finalised following runtime compatibility checks
and GPU smoke testing.

## 4. Dataset Preparation

- Record the dataset revision and source splits.
- Sample preference pairs deterministically.
- Validate prompt, chosen and rejected fields.
- Remove invalid and duplicate preference records.
- Check token lengths and potential truncation.
- Prevent prompt overlap between dataset partitions.
- Reserve 20 prompts exclusively for final evaluation.
- Record filtering decisions and dataset statistics.

UltraFeedback uses AI-generated preference annotations.
These labels are not equivalent to independently
collected human preferences.

## 5. Baseline Preparation

Start from the specified pretrained base model.

Perform a small supervised fine-tuning warm-up using
chosen responses from the training partition.

Preserve the resulting checkpoint as the pre-DPO
baseline and fixed reference policy.

Ensure the DPO reference includes the SFT adaptation
rather than silently reverting to the original
pretrained model.

## 6. DPO Training

- Validate GPU availability and CUDA compatibility.
- Verify model loading and 4-bit quantisation.
- Configure trainable LoRA adapters.
- Verify the reference-policy configuration.
- Execute a short GPU smoke test.
- Execute the full preference training run.
- Record training and validation metrics.
- Save and restore the resulting adapter.

## 7. Training Observability

Capture available metrics including:

- Training and validation loss.
- Preference reward accuracy.
- Implicit reward margin.
- Gradient norm.
- Learning rate.
- Training duration and throughput.
- Peak GPU memory allocation.
- GPU memory usage and utilisation.

Missing metrics will be identified rather than
estimated and presented as measurements.

## 8. Evaluation

Generate responses from the pre-DPO baseline and
DPO-tuned model on the same 20 held-out prompts.

Use identical generation settings and an independent
LLM judge with model identities concealed.

Evaluate correctness, relevance, instruction following,
clarity and helpfulness.

Reverse response ordering to assess positional bias.

Report wins, losses, ties, inconsistent judgments
and failed evaluations.

Record the judge model, prompts and configuration.

The evaluation is limited to the selected prompts
and does not establish general model superiority.

## 9. Infrastructure Cost Estimation

Estimate the cost of training a 7B base model on
10,000 preference pairs using common cloud GPUs.

Account for:

- Prompt and response token lengths.
- Chosen and rejected sequence processing.
- Reference-policy computation.
- Training epochs and effective batch size.
- GPU throughput assumptions.
- Training overhead and GPU hourly pricing.

Compare RTX 4090, L40S, A100 and H100 scenarios
where documented pricing is available.

Clearly distinguish projected costs from measured
training costs.

## 10. Reproducibility

Record model and dataset revisions, dependency
versions, configurations, random seeds, training
logs and evaluation outputs.

Provide instructions for reproducing the experiment.

## 11. Current Limitations

GPU availability, dependency compatibility,
dataset integrity, training performance and LLM
judge access have not yet been validated.

All experimental results remain pending.

## 12. References

- https://arxiv.org/abs/2305.18290
- https://arxiv.org/abs/2403.07691
- https://huggingface.co/Qwen/Qwen2.5-1.5B
- https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized
- https://huggingface.co/docs/trl/dpo_trainer

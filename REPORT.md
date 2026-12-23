# RLHF, DPO, ORPO: Preference Tuning Pipelines End-to-End

## 1. Executive Summary

This study compares SFT, classical RLHF/PPO, DPO,
ORPO and KTO, with a practical DPO implementation
using Qwen2.5-1.5B and 300 UltraFeedback preference pairs.

DPO achieved 64% implicit reward accuracy across 50
validation pairs. On 20 held-out prompts, blinded
LLM judgments recorded 10% SFT wins, 15% DPO wins,
40% ties and 35% response-order disagreements.

The observed difference provides insufficient evidence
of consistent preference improvement.

Projected training compute costs for a 7B model and
10,000 preference pairs ranged from $11.28 to $110.83
under the evaluated throughput scenarios.

## 2. Preference Tuning Methods

### Supervised Fine-Tuning

SFT trains a language model to reproduce demonstration
responses by minimising token-level cross-entropy.
It establishes an instruction-following baseline but
does not explicitly compare alternative responses.

### Classical RLHF with PPO

Classical RLHF typically starts with supervised
fine-tuning, followed by reward-model training on
ranked responses.

Proximal Policy Optimisation (PPO) updates the policy
using responses generated during training. A KL-divergence
penalty constrains deviation from a reference policy.

Key stability risks include reward exploitation,
excessive policy divergence and unstable value estimates.

### Direct Preference Optimisation

DPO optimises the relative likelihood of preferred
and rejected responses against a frozen reference policy.

Its objective minimises the negative log-sigmoid of
the reference-relative preference margin, scaled by beta.

The experiment used beta 0.1 and the SFT checkpoint
as the reference. Training required neither a separate
reward model nor online response generation.

### Odds Ratio Preference Optimisation

ORPO combines supervised learning on preferred responses
with an odds-ratio penalty that discourages rejected
responses.

The method removes the separate reference model.
The preference-loss weight controls the balance between
supervised learning and preference optimisation.

### Kahneman-Tversky Optimisation

KTO uses individual desirable and undesirable feedback
labels. Its prospect-theoretic objective evaluates
reference-relative gains and losses.

Class weighting and feedback quality influence training,
particularly when desirable and undesirable examples
are unevenly distributed.

Only SFT and DPO were executed in this study.

## 3. Reward-Model Training

A reward model assigns a scalar score to a prompt
and candidate response. Classical RLHF uses these scores
to guide subsequent policy optimisation.

### Pairwise Training Objective

For a prompt x, preferred response y+ and rejected
response y-, the Bradley-Terry formulation models
preference probability as

    P(y+ preferred to y-) = sigmoid(r(x,y+) - r(x,y-))

Training minimises the negative log-likelihood of the
observed preferences. The objective encourages higher
scores for preferred responses.

### Validation and Stability

Split examples by prompt before training to prevent
overlap between training and validation data.

Evaluate held-out ranking accuracy, pairwise loss and
reward margins. Inspect performance across prompt
categories and response lengths to identify systematic
bias.

During PPO, monitor reward trends, policy divergence,
value loss and gradient norms. Rising predicted rewards
alongside declining independent response quality can
indicate reward exploitation.

This study used DPO's implicit reward margins.
No separate reward model or PPO policy was trained.

## 4. Preference Data Collection and Quality

### Human Annotation and Disagreement

Collect multiple candidate responses for each prompt
and rank them using a shared rubric covering correctness,
relevance, completeness and safety.

Use independent annotations and measure agreement.
Retain disagreement information, adjudicate ambiguous
examples and avoid forcing uncertain comparisons into
strict preference labels.

### Synthetic Preferences

Synthetic pipelines generate candidate responses and
assign preferences using model-generated feedback,
automated criteria or both.

This approach supports larger datasets but can propagate
generator errors and evaluator biases. Human review of
a representative sample provides an additional quality
control.

### LLM-Assisted Preference Labelling

An LLM judge can compare anonymised candidate responses
using a consistent rubric. Reversing response order
helps identify position-sensitive judgments.

Additional controls include auditing verbosity bias,
recording judge configuration and comparing a sample
of judgments against human preferences.

### Experimental Data Controls

This experiment used existing UltraFeedback Binarized
preferences. No new human annotations were collected.

The preparation pipeline excluded non-strict preferences,
identical training responses and sequences exceeding the
configured token limits.

Prompt identifiers and normalised prompts were checked
for duplication. Held-out records contained prompts
without preferred or rejected responses.

The LLM judge evaluated generated responses separately
from training-label preparation.

[Dataset evidence](results/dataset_manifest.json)

## 5. Decision Matrix

| Method | Required feedback | When to choose | Main limitation |
|---|---|---|---|
| SFT | Demonstrations | Representative examples achieve the required behaviour and quality targets | No explicit preference-ranking signal |
| RLHF/PPO | Ranked responses and rollout prompts | Online optimisation against a validated reward model justifies the additional compute | Reward-model errors, rollout costs and training complexity |
| DPO | Chosen and rejected response pairs | Reliable offline preferences and a suitable reference policy are available | Depends on pair quality and reference coverage |
| ORPO | Paired preferences | Joint supervised and preference optimisation without a separate reference model is desirable | Requires balancing supervised and preference objectives |
| KTO | Individual desirable or undesirable labels | Feedback is available without paired comparisons | Sensitive to label imbalance and feedback quality |

### Training Dependencies

| Method | Reference policy | Separate reward model | Online rollouts |
|---|---|---|---|
| SFT | No | No | No |
| Classical RLHF/PPO | Typically | Yes | Yes |
| Standard DPO | Yes | No | No |
| ORPO | No | No | No |
| Standard KTO | Yes | No | No |

### When SFT Is Sufficient

SFT is sufficient when demonstrations capture the desired
behaviour and independent evaluation confirms that quality
requirements are met. Preference tuning becomes useful when
the model must distinguish between competing responses.

### Experimental Selection

DPO was selected because UltraFeedback provides paired
preferences and the trained SFT checkpoint provides a
reference policy. This supported offline optimisation
without training a separate reward model or generating
online rollouts.

The experiment used QLoRA on a single NVIDIA Tesla T4.
RLHF/PPO, ORPO and KTO were reviewed through research.
No comparative training benchmarks were conducted for
these three methods.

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
| Optimiser updates | 38 |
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
| Optimiser updates | 3 |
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

These results demonstrate successful DPO optimisation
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

The policy completed 38 optimiser updates in 524.545 seconds
with peak allocated GPU memory of 6.579 GiB.

All updates required gradient clipping at a maximum norm
of 1.0. The largest recorded pre-clipping norm was 11.6441.
Gradients remained finite throughout the run.

The validation set produced 32 positive and 18 negative
reward margins, with no ties.

Training metrics were collected during optimisation.
Validation metrics were calculated using the final policy.
These results do not establish generated response quality.

[Training evidence](results/dpo_training/dpo_training_summary.json)
and [validation evidence](results/dpo_training/dpo_validation_summary.json).

## 8. Before-and-After LLM Judge Evaluation

### Evaluation Protocol

Evaluated the SFT baseline and DPO-tuned model on the
same 20 held-out UltraFeedback prompts.

Both models used greedy decoding with a maximum of
256 new tokens. All 40 generated responses were non-empty.

GPT-OSS 120B via Groq evaluated correctness, relevance,
instruction following, completeness, clarity and safety
at temperature zero.

Model identities were concealed. Each pair was evaluated
in both response orders, producing 40 valid judgments.

### Scoring Method

A model received a win when both judgments selected
the same model after reversing response order.

Identical responses and consistent tie judgments were
classified as ties. Other inconsistent judgments were
recorded separately.

Win rates use all 20 held-out prompts as the denominator.

### Measured Results

| Outcome | Prompts | Rate |
|---|---:|---:|
| SFT baseline wins | 2 | 10% |
| DPO wins | 3 | 15% |
| Ties | 8 | 40% |
| Ordering disagreements | 7 | 35% |

The observed difference was five percentage points,
equivalent to one additional DPO win.

### Limitations

- Response-order agreement was 65%.
- Three response pairs were identical.
- Both models reached the generation limit on 13 of 20 prompts.
- The evaluation used one judge and a small prompt sample.
- Each prompt represents five percentage points.

These results provide insufficient evidence to establish
a reliable improvement in response quality.

The 64% validation reward accuracy reported separately
measures positive implicit reward margins on 50 pairs.

[Generation summary](results/evaluation/generation_summary.json) ·
[Judge summary](results/evaluation/judge_summary.json) ·
[Prompt outcomes](results/evaluation/judge_outcomes.json)

## 9. Infrastructure Cost Estimation

### Estimated Training Costs

Scaling the measured 1.5B DPO workload to a 7B model
and 10,000 preference pairs produced a reference estimate
of 22.666 GPU-hours under linear scaling assumptions.

Hypothetical throughput improvements of 2× and 4× reduced
projected duration to 11.333 and 5.666 GPU-hours,
respectively.

Across the evaluated Lambda GPU configurations, projected
training compute costs ranged from $11.28 to $110.83.
These values represent conditional scenarios.

### Interpretation

The published Zephyr-7B QLoRA benchmark yielded 2.258
aggregate GPU-hours when normalised to 10,000 pairs.
Differences in training configuration and unconfirmed
hardware identity limit direct comparison.

The H100 PCIe requires approximately 1.905× the A100 PCIe
throughput to achieve equal compute cost. Hardware selection
should account for measured throughput, memory requirements
and completion-time constraints.

No 7B training run was performed for this study.

[Methodology and pricing sources](docs/cost-estimation.md) ·
[Calculation results](results/dpo_cost_estimate.json)

## 10. Recommendations and Limitations

### Method Selection

Retain SFT when demonstrations satisfy independently
evaluated quality requirements. Select DPO when reliable
paired preferences and a suitable reference checkpoint
are available.

### Training Stability

All 38 DPO optimiser updates required gradient clipping.
Monitor gradient norms, reward margins and validation
loss when adjusting the learning rate or beta.

### Evaluation Reliability

The small evaluation sample, response-order sensitivity
and generation limits restrict generalisation. Further
evaluation should include additional independent prompts,
human review of disagreements and sensitivity to generation
length.

### Infrastructure Selection

Evaluate the A100 PCIe first for cost-sensitive workloads.
Confirm memory requirements and sustained throughput
before selecting hardware for a 7B training run.

## 11. Conclusion

The experiment demonstrated that QLoRA-based DPO
could be executed on a single Tesla T4 at the tested
model size. DPO recorded one additional held-out win
over SFT. The evaluation does not establish consistent
superiority, and the 7B cost projections require
hardware-specific validation.

## References

1. Ouyang et al. (2022). [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155).
2. Rafailov et al. (2023). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
3. Hong et al. (2024). [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691).
4. Ethayarajh et al. (2024). [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306).
5. Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
6. Cui et al. (2023). [UltraFeedback: Boosting Language Models with Scaled AI Feedback](https://arxiv.org/abs/2310.01377).
7. Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
8. Qwen Team. [Qwen2.5-1.5B model revision](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323).
9. Hugging Face. [UltraFeedback Binarized dataset revision](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85).
10. Hugging Face. [Zephyr-7B DPO QLoRA training metrics](https://huggingface.co/alignment-handbook/zephyr-7b-dpo-qlora/blob/b991e934e478e9b406d07840940e9a785a62f0ba/all_results.json).
11. Lambda. [GPU instance pricing](https://lambda.com/pricing), accessed 22 December 2026.

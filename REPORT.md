# RLHF, DPO, ORPO: Preference Tuning Pipelines End-to-End

## 1. Executive Summary

## 2. Supervised Fine-Tuning

## 3. Classical RLHF

### 3.1 Preference Data Collection

### 3.2 Reward-Model Training

### 3.3 Proximal Policy Optimisation

### 3.4 Training Stability and Limitations

## 4. Direct Preference Optimisation

### 4.1 Training Objective

### 4.2 Reference Policy

### 4.3 Stability and Computational Requirements

## 5. Odds Ratio Preference Optimisation

## 6. Kahneman-Tversky Optimisation

## 7. Preference Dataset Engineering

### 7.1 Human Annotation and Disagreement

### 7.2 Synthetic Preferences

### 7.3 LLM-Generated Preference Labels

### 7.4 Dataset Validation and Leakage Prevention

## 8. Method Selection and Decision Matrix

## 9. DPO Experimental Implementation

### 9.1 Model and Dataset Selection

### 9.2 Hardware and Software Environment

### 9.3 Supervised Fine-Tuning Baseline

### 9.4 DPO Training Configuration

## 10. Training Results and Stability Analysis

## 11. Before-and-After LLM Judge Evaluation

### 11.1 Evaluation Methodology

### 11.2 Win-Rate Results

### 11.3 Judge Bias and Evaluation Limitations

## 12. Infrastructure Cost Estimation

### 12.1 Scaling to a 7B Model and 10,000 Pairs

### 12.2 Cloud GPU Comparison

### 12.3 Assumptions and Sensitivity Analysis

## 13. Recommendations

## 14. Limitations

## 15. Conclusion

## References

- Ouyang et al. (2022). Training language models to
  follow instructions with human feedback.
  https://arxiv.org/abs/2203.02155

- Rafailov et al. (2023). Direct Preference Optimization:
  Your Language Model is Secretly a Reward Model.
  https://arxiv.org/abs/2305.18290

- Hong et al. (2024). ORPO: Monolithic Preference
  Optimization without Reference Model.
  https://arxiv.org/abs/2403.07691

- Ethayarajh et al. (2024). KTO: Model Alignment as
  Prospect Theoretic Optimization.
  https://arxiv.org/abs/2402.01306

- Cui et al. (2023). UltraFeedback: Boosting Language
  Models with Scaled AI Feedback.
  https://arxiv.org/abs/2310.01377

- Zheng et al. (2023). Judging LLM-as-a-Judge with
  MT-Bench and Chatbot Arena.
  https://arxiv.org/abs/2306.05685

- Dettmers et al. (2023). QLoRA: Efficient Finetuning
  of Quantized LLMs.
  https://arxiv.org/abs/2305.14314

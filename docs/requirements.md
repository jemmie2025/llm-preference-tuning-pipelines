cat > docs/requirements.md <<'EOF'
# Acceptance Criteria

| ID | Requirement |
|---|---|
| R01 | Classical RLHF, PPO and reward-model training |
| R02 | DPO, ORPO and KTO analysis |
| R03 | Decision matrix, including SFT suitability |
| R04 | Preference data collection |
| R05 | Annotator disagreement |
| R06 | Synthetic preferences and LLM-generated labels |
| R07 | Training stability and evaluation |
| R08 | Working DPO training pipeline |
| R09 | 1–3B base model |
| R10 | 100–500 preference pairs |
| R11 | 20 held-out evaluation prompts |
| R12 | Before-and-after LLM-judge win-rate |
| R13 | 7B scaling cost estimate for 10,000 pairs |
| R14 | Markdown technical report |

## Scope

DPO is the practical implementation. Other methods
are research components. Full-scale 7B training
and production deployment are excluded.

## Timeline

- Enrollment: 2026-12-16
- Submission target: 2026-12-30
- Daily check-ins: verified technical progress.
EOF
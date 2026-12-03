# Evidence-Stance Human Evaluation Report

**Status:** `NOT RUN — AWAITING HUMAN ANNOTATIONS`
**Checked Timestamp:** `2026-12-03 08:04:25 UTC`

## Preparation Completed
- **Total prepared items:** `100` real airline feedback items (`annotation_template.csv`).
- **Completed annotator_1 labels:** `0`
- **Completed annotator_2 labels:** `0`
- **Completed adjudicated labels:** `0`

## Scientific Integrity Disclosure
- Human accuracy, precision, recall, Macro-F1, and Cohen's kappa are intentionally **NOT RUN** because no human reviewers have labeled `annotation_template.csv` yet.
- Model-predicted labels are stored separately in `annotation_sample.csv` and stripped from `annotation_template.csv` to eliminate anchoring bias during review.
- Once two human reviewers populate `annotator_1_label`, `annotator_2_label`, and `adjudicated_label`, re-run `python experiments/enhanced_validation/evidence_stance/stance_evaluation.py` to generate empirical evaluation metrics and `stance_confusion_matrix.png`.

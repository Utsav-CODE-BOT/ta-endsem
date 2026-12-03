"""
Automated Unit and Regression Tests for Phase 6 Evidence-Stance Annotation Preparation
and Human-Labeled Evaluation Integrity.
"""

import os
import pandas as pd
import pytest

from experiments.enhanced_validation.evidence_stance.stance_evaluation import (
    VALID_STANCE_LABELS,
    sentiment_only_baseline_stance,
    evaluate_completed_annotations,
)


EVIDENCE_DIR = os.path.join("experiments", "enhanced_validation", "evidence_stance")
TEMPLATE_CSV = os.path.join(EVIDENCE_DIR, "annotation_template.csv")
SAMPLE_CSV = os.path.join(EVIDENCE_DIR, "annotation_sample.csv")


def test_prepared_annotation_dataset_structure_and_blind_protocol():
    if not (os.path.exists(TEMPLATE_CSV) and os.path.exists(SAMPLE_CSV)):
        pytest.skip("Prepared evidence annotation CSVs missing")

    tmpl = pd.read_csv(TEMPLATE_CSV, keep_default_na=False)
    sample = pd.read_csv(SAMPLE_CSV, keep_default_na=False)

    assert len(tmpl) == len(sample) == 100
    assert tmpl["example_id"].is_unique
    assert sample["example_id"].is_unique
    assert tmpl["example_id"].tolist() == sample["example_id"].tolist()

    # Predictions MUST remain hidden from the human annotation template
    for hidden_col in ["model_predicted_stance", "sentiment_label", "similarity", "factor_verified"]:
        assert hidden_col not in tmpl.columns

    # Human label columns MUST be completely blank until genuine human reviewers annotate
    for human_col in ["annotator_1_label", "annotator_2_label", "adjudicated_label"]:
        assert human_col in tmpl.columns
        assert all(str(v).strip() == "" for v in tmpl[human_col].tolist())

    # Every example has valid candidate factor & redacted evidence text
    assert all(str(v).strip() != "" for v in tmpl["candidate_factor"].tolist())
    assert all(str(v).strip() != "" for v in tmpl["evidence_text"].tolist())


def test_pending_evaluation_does_not_fabricate_scores(tmp_path):
    sample_df = pd.DataFrame([
        {"example_id": "E1", "issue_name": "Late", "candidate_factor": "delay", "evidence_text": "delay text", "model_predicted_stance": "SUPPORTING", "sentiment_label": "negative"},
        {"example_id": "E2", "issue_name": "Bags", "candidate_factor": "bag", "evidence_text": "no bag problem", "model_predicted_stance": "CONTRADICTING", "sentiment_label": "positive"},
    ])
    tmpl_df = pd.DataFrame([
        {"example_id": "E1", "issue_name": "Late", "candidate_factor": "delay", "evidence_text": "delay text", "annotator_1_label": "", "annotator_2_label": "", "adjudicated_label": ""},
        {"example_id": "E2", "issue_name": "Bags", "candidate_factor": "bag", "evidence_text": "no bag problem", "annotator_1_label": "", "annotator_2_label": "", "adjudicated_label": ""},
    ])
    s_path = str(tmp_path / "sample.csv")
    t_path = str(tmp_path / "template.csv")
    sample_df.to_csv(s_path, index=False)
    tmpl_df.to_csv(t_path, index=False)

    res = evaluate_completed_annotations(s_path, t_path, results_json_out=None, report_md_out=None, cm_png_out=None)
    assert res["status"] == "NOT RUN — AWAITING HUMAN ANNOTATIONS"
    assert res["fabricated_scores"] is False
    assert res["completed_adjudicated_count"] == 0
    assert "accuracy" not in res
    assert "macro_f1" not in res


def test_completed_annotation_agreement_cm_and_invalid_label_rejection(tmp_path):
    # Synthetic fixture testing ONLY the software evaluator (NOT saved or claimed as human ground truth)
    sample_df = pd.DataFrame([
        {"example_id": "E1", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t1", "model_predicted_stance": "SUPPORTING", "sentiment_label": "negative"},
        {"example_id": "E2", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t2", "model_predicted_stance": "CONTRADICTING", "sentiment_label": "positive"},
        {"example_id": "E3", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t3", "model_predicted_stance": "NEUTRAL", "sentiment_label": "neutral"},
        {"example_id": "E4", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t4", "model_predicted_stance": "UNCERTAIN", "sentiment_label": "negative"},
        {"example_id": "E5", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t5", "model_predicted_stance": "SUPPORTING", "sentiment_label": "negative"},
    ])
    # 4/5 agreement between annotator_1 & annotator_2
    tmpl_df = pd.DataFrame([
        {"example_id": "E1", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t1", "annotator_1_label": "SUPPORTING", "annotator_2_label": "SUPPORTING", "adjudicated_label": "SUPPORTING"},
        {"example_id": "E2", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t2", "annotator_1_label": "CONTRADICTING", "annotator_2_label": "CONTRADICTING", "adjudicated_label": "CONTRADICTING"},
        {"example_id": "E3", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t3", "annotator_1_label": "NEUTRAL", "annotator_2_label": "NEUTRAL", "adjudicated_label": "NEUTRAL"},
        {"example_id": "E4", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t4", "annotator_1_label": "UNCERTAIN", "annotator_2_label": "SUPPORTING", "adjudicated_label": "UNCERTAIN"},
        {"example_id": "E5", "issue_name": "A", "candidate_factor": "delay", "evidence_text": "t5", "annotator_1_label": "UNCERTAIN", "annotator_2_label": "UNCERTAIN", "adjudicated_label": "UNCERTAIN"},
    ])
    s_path = str(tmp_path / "sample.csv")
    t_path = str(tmp_path / "template.csv")
    sample_df.to_csv(s_path, index=False)
    tmpl_df.to_csv(t_path, index=False)

    res = evaluate_completed_annotations(s_path, t_path, results_json_out=None, report_md_out=None, cm_png_out=None)
    assert res["status"] == "EVALUATED_WITH_HUMAN_ANNOTATIONS"
    assert res["inter_annotator_agreement"]["raw_agreement"] == 0.8
    assert res["inter_annotator_agreement"]["cohens_kappa"] is not None
    assert res["factor_aware_stance_classifier"]["evaluated_count"] == 5
    cm = res["factor_aware_stance_classifier"]["confusion_matrix"]
    cm_sum = sum(cm[r][c] for r in VALID_STANCE_LABELS for c in VALID_STANCE_LABELS)
    assert cm_sum == 5
    # Verify simple sentiment baseline differs from factor-aware model on E4
    assert sentiment_only_baseline_stance("negative") == "SUPPORTING"
    assert res["sentiment_only_baseline"]["accuracy"] == 0.6
    assert res["factor_aware_stance_classifier"]["accuracy"] == 0.8

    # Reject invalid labels strictly
    bad_df = tmpl_df.copy()
    bad_df.loc[0, "adjudicated_label"] = "INVALID_STANCE"
    bad_df.to_csv(t_path, index=False)
    with pytest.raises(ValueError):
        evaluate_completed_annotations(s_path, t_path, results_json_out=None, report_md_out=None, cm_png_out=None)

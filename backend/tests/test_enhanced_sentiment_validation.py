"""
Automated Unit and Regression Tests for Phase 3 Full Sentiment Evaluation:
Stratified split integrity, zero train/test leakage, TF-IDF fit isolation,
failed-inference exclusion (never replacing errors with neutral), zero-prediction safety,
and deterministic reproducibility.
"""

import os
import pandas as pd
import pytest

from ml.evaluation.sentiment_baseline_comparison import (
    SENTIMENT_CLASSES,
    prepare_sentiment_dataset,
    train_and_tune_logreg_baseline,
    evaluate_roberta_with_cache,
    compute_classification_metrics,
)


def _write_synthetic_sentiment_csv(path: str) -> None:
    rows = []
    samples = [
        ("negative", "delayed flight missed connection terrible service"),
        ("neutral", "boarding gate changed for flight today"),
        ("positive", "thank you great crew smooth flight"),
    ]
    idx = 0
    for rep in range(30):
        for sent, base_txt in samples:
            rows.append({
                "tweet_id": 50000 + idx,
                "text": f"{base_txt} record{idx}",
                "airline_sentiment": sent,
            })
            idx += 1
    # Add deliberate duplicate tweet_id & invalid short text to test filtering
    rows.append({"tweet_id": 50000, "text": "delayed flight duplicate id", "airline_sentiment": "negative"})
    rows.append({"tweet_id": 99999, "text": "ok", "airline_sentiment": "neutral"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_stratified_split_reproducibility_and_zero_overlap(tmp_path):
    csv_file = str(tmp_path / "synth.csv")
    _write_synthetic_sentiment_csv(csv_file)

    b1 = prepare_sentiment_dataset(csv_path=csv_file, min_word_count=3, test_size=0.20, random_seed=42)
    b2 = prepare_sentiment_dataset(csv_path=csv_file, min_word_count=3, test_size=0.20, random_seed=42)

    assert b1["manifest"]["train_record_ids"] == b2["manifest"]["train_record_ids"]
    assert b1["manifest"]["test_record_ids"] == b2["manifest"]["test_record_ids"]
    assert set(b1["train_df"]["tweet_id"]).isdisjoint(set(b1["test_df"]["tweet_id"]))
    assert set(b1["train_df"]["normalized_text"]).isdisjoint(set(b1["test_df"]["normalized_text"]))
    for cls_name in SENTIMENT_CLASSES:
        assert b1["manifest"]["class_distribution_train"][cls_name] > 0
        assert b1["manifest"]["class_distribution_test"][cls_name] > 0


def test_tfidf_fitted_strictly_on_training_data_only():
    train_texts = [
        "delayed baggage lost airport awful",
        "great smooth flight pleasant staff",
        "gate update check departure time",
    ] * 6
    train_labels = ["negative", "positive", "neutral"] * 6
    test_only_token = "xylophoneuniquetesttoken987"
    test_texts = [f"delayed baggage {test_only_token}"]

    bundle = train_and_tune_logreg_baseline(train_texts, train_labels, random_seed=42, cv_folds=3, min_df=1)
    vocab = bundle["pipeline"].named_steps["tfidf"].vocabulary_
    assert test_only_token not in vocab
    pred = bundle["pipeline"].predict(test_texts)
    assert pred[0] in SENTIMENT_CLASSES


def test_inference_failures_tracked_separately_not_converted_to_neutral():
    y_true = ["negative", "neutral", "positive", "negative", "positive"]
    y_pred = ["negative", "unknown", "positive", "negative", "unknown"]
    statuses = ["SUCCESS", "INFERENCE_ERROR", "SUCCESS", "SUCCESS", "EMPTY_INPUT"]

    metrics = compute_classification_metrics(y_true, y_pred, statuses=statuses, n_bootstrap=50, random_seed=42)
    assert metrics["attempted_inferences"] == 5
    assert metrics["successful_inferences"] == 3
    assert metrics["failed_inferences"] == 2
    assert metrics["inference_success_rate"] == 0.6
    assert metrics["valid_indices"] == [0, 2, 3]
    # Confusion matrix sum equals successful_inferences (not 5!)
    cm_sum = sum(metrics["confusion_matrix"][r][c] for r in SENTIMENT_CLASSES for c in SENTIMENT_CLASSES)
    assert cm_sum == 3
    assert metrics["correct_predictions"] + metrics["incorrect_predictions"] == 3


def test_metrics_valid_when_a_class_has_zero_predicted_samples():
    y_true = ["negative", "neutral", "positive", "negative"]
    y_pred = ["negative", "negative", "negative", "negative"]  # neutral & positive never predicted
    metrics = compute_classification_metrics(y_true, y_pred, n_bootstrap=30, random_seed=42)
    assert metrics["class_metrics"]["neutral"]["precision"] == 0.0
    assert metrics["class_metrics"]["neutral"]["f1_score"] == 0.0
    assert metrics["accuracy"] == 0.5


def test_roberta_cache_and_identical_population_alignment(tmp_path):
    class MockAnalyzer:
        def analyze_batch(self, texts, batch_size=64):
            return [
                {"label": "unknown", "score": 0.0, "status": "INFERENCE_ERROR"} if "fail" in t
                else {"label": "negative", "score": 0.9, "status": "SUCCESS"}
                for t in texts
            ]

    cache_file = str(tmp_path / "rb_cache.json")
    texts = ["bad flight delay", "this item will fail", "terrible support wait"]
    ids = [101, 102, 103]
    run1 = evaluate_roberta_with_cache(MockAnalyzer(), texts, ids, cache_path=cache_file, batch_size=2)
    assert run1["newly_inferred_count"] == 3
    run2 = evaluate_roberta_with_cache(MockAnalyzer(), texts, ids, cache_path=cache_file, batch_size=2)
    assert run2["used_cache_count"] == 3

    preds = [p["label"] for p in run2["predictions"]]
    statuses = [p["status"] for p in run2["predictions"]]
    m = compute_classification_metrics(["negative", "neutral", "negative"], preds, statuses=statuses, n_bootstrap=20)
    assert m["successful_inferences"] == 2
    assert m["failed_inferences"] == 1
    assert m["valid_indices"] == [0, 2]

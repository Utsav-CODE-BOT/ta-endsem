"""
Automated Unit and Regression Tests for Phase 4 (EmergingScore Weight Sensitivity)
and Phase 5 (Controlled Temporal & Surge Validation).
"""

import numpy as np
import pandas as pd
import pytest

from ml.emerging.emerging_scorer import EmergingScorer
from ml.temporal.temporal_analyzer import TemporalAnalyzer
from ml.evaluation.emerging_score_validation import (
    WEIGHT_SCENARIOS,
    validate_and_normalize_weights,
    rank_issues_with_weights,
    compute_ranking_comparison,
    run_weight_sensitivity_study,
    _generate_scenario_daily_counts,
    _score_methods_on_scenarios,
    run_controlled_surge_benchmark,
)


def _sample_issues():
    return [
        {"cluster_id": 0, "issue_name": "Issue A", "total_volume": 120, "dataset_total_volume": 500, "growth_rate": 210.0, "recent_volume": 65, "negative_sentiment_ratio": 0.90, "cluster_coherence": 0.80},
        {"cluster_id": 1, "issue_name": "Issue B", "total_volume": 200, "dataset_total_volume": 500, "growth_rate": 5.0, "recent_volume": 35, "negative_sentiment_ratio": 0.70, "cluster_coherence": 0.75},
        {"cluster_id": 2, "issue_name": "Issue C", "total_volume": 50, "dataset_total_volume": 500, "growth_rate": 120.0, "recent_volume": 28, "negative_sentiment_ratio": 0.85, "cluster_coherence": 0.78},
        {"cluster_id": 3, "issue_name": "Issue D", "total_volume": 80, "dataset_total_volume": 500, "growth_rate": -35.0, "recent_volume": 10, "negative_sentiment_ratio": 0.60, "cluster_coherence": 0.72},
    ]


def test_default_weights_unchanged_and_zero_growth_sigmoid_baseline():
    assert EmergingScorer.DEFAULT_WEIGHTS == {
        "growth": 0.30,
        "volume": 0.20,
        "recentness": 0.20,
        "negative_sentiment": 0.20,
        "cluster_coherence": 0.10,
    }
    scorer = EmergingScorer()
    res = scorer.score_issue(0, "Zero Growth Check", 100, 500, growth_rate=0.0, recent_volume=20, negative_sentiment_ratio=0.50, cluster_coherence=0.50)
    assert res["component_breakdown"]["norm_growth"] == pytest.approx(0.5, abs=1e-4)
    # 0.30 * 0.50 = 0.15 floor contribution from zero growth
    study = run_weight_sensitivity_study(_sample_issues(), n_perturbations=20, random_seed=42)
    assert study["zero_growth_sigmoid_baseline"] == 0.5
    assert study["zero_growth_score_floor_contribution"] == 0.15


def test_alternative_weights_normalization_and_invalid_rejection():
    norm = validate_and_normalize_weights({
        "growth": 3.0,
        "volume": 2.0,
        "recentness": 2.0,
        "negative_sentiment": 2.0,
        "cluster_coherence": 1.0,
    })
    assert abs(sum(norm.values()) - 1.0) < 1e-9
    assert norm["growth"] == pytest.approx(0.30)

    for bad_weights in [
        {"growth": -0.1, "volume": 0.3, "recentness": 0.3, "negative_sentiment": 0.3, "cluster_coherence": 0.2},
        {"growth": float("nan"), "volume": 0.3, "recentness": 0.3, "negative_sentiment": 0.3, "cluster_coherence": 0.2},
        {"growth": 0.0, "volume": 0.0, "recentness": 0.0, "negative_sentiment": 0.0, "cluster_coherence": 0.0},
        {"growth": 0.5, "volume": 0.5},  # missing keys
    ]:
        with pytest.raises(ValueError):
            validate_and_normalize_weights(bad_weights)


def test_deterministic_ranking_and_exact_displacement_metrics():
    issues = _sample_issues()
    r1 = rank_issues_with_weights(issues, WEIGHT_SCENARIOS["Default"])
    r2 = rank_issues_with_weights(issues, WEIGHT_SCENARIOS["Default"])
    assert r1 == r2

    # Invert ranks explicitly: [id0:1, id1:2, id2:3, id3:4] vs [id3:1, id2:2, id1:3, id0:4]
    base = [{"cluster_id": i, "issue_name": f"I{i}", "rank": i + 1} for i in range(4)]
    rev = [{"cluster_id": 3 - i, "issue_name": f"I{3-i}", "rank": i + 1} for i in range(4)]
    comp = compute_ranking_comparison(base, rev)
    assert comp["spearman_rho"] == pytest.approx(-1.0, abs=1e-4)
    assert comp["kendall_tau"] == pytest.approx(-1.0, abs=1e-4)
    assert comp["max_rank_displacement"] == 3
    assert comp["mean_abs_rank_displacement"] == pytest.approx(2.0)


def test_controlled_surge_labels_do_not_leak_into_features():
    s_a = _generate_scenario_daily_counts(random_seed=42)
    s_b = _generate_scenario_daily_counts(random_seed=42)
    # Flip ground-truth surge labels in s_b; predicted EmergingScores & temporal features must be identical!
    for row in s_b:
        row["is_emerging_ground_truth"] = not row["is_emerging_ground_truth"]

    out_a = _score_methods_on_scenarios(s_a, random_seed=42)["scenarios"]
    out_b = _score_methods_on_scenarios(s_b, random_seed=42)["scenarios"]
    for ra, rb in zip(out_a, out_b):
        assert ra["scores"] == rb["scores"]
        assert ra["growth_rate_pct"] == rb["growth_rate_pct"]
        assert ra["cusum_change_detected"] == rb["cusum_change_detected"]
        assert ra["surge_probability"] == rb["surge_probability"]


def test_temporal_no_future_leakage_and_scenario_behaviors():
    ta = TemporalAnalyzer(recent_window_days=2, baseline_window_days=5, z_score_threshold=2.0, min_support_for_alarm=3, random_seed=42)
    dates = pd.date_range("2026-01-01", periods=10, freq="D", tz="UTC")

    def _run_counts(cnts):
        df = pd.DataFrame({
            "period": dates,
            "cluster": [0] * 10,
            "total_count": cnts,
            "negative_count": cnts,
            "negative_ratio": [0.8] * 10,
        })
        return ta.analyze_cluster_trend(df, cluster_id=0)

    # Prior-only check: modifying days 8-9 must NOT alter Z-score or count history for days 0..7
    base_res = _run_counts([5, 5, 5, 5, 5, 5, 5, 5, 5, 5])
    future_surge_res = _run_counts([5, 5, 5, 5, 5, 5, 5, 5, 45, 50])
    assert base_res["history"][:8] == future_surge_res["history"][:8]
    assert base_res["cusum_change_detected"] is False
    assert future_surge_res["cusum_change_detected"] is True
    assert future_surge_res["cusum_change_date"] == "2026-01-09"

    # Full benchmark guardrails & detection delay check
    bench = run_controlled_surge_benchmark(random_seed=42)
    assert bench["guardrails"]["missing_timestamps_unavailable"] is True
    assert bench["guardrails"]["sparse_timestamps_guarded"] is True
    assert bench["guardrails"]["high_volume_stable_no_false_alarm"] is True

    by_id = {r["scenario_id"]: r for r in bench["scenarios"]}
    # Sudden surge (onset index 11) must detect with zero or small non-negative delay
    assert by_id[2]["cusum_change_detected"] is True
    assert by_id[2]["detection_delay_periods"] is not None and by_id[2]["detection_delay_periods"] >= 0
    # Isolated mid-window spike & declining issue remain clearly defined
    assert by_id[4]["growth_rate_pct"] < 20.0
    assert by_id[7]["growth_rate_pct"] < 0.0

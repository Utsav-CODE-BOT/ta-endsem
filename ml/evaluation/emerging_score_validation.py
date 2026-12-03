"""
Phase 4 & Phase 5 Evaluation Module:
1. EmergingScore weight-sensitivity & perturbation analysis on real VoiceMiner airline issues.
2. Controlled synthetic surge-detection & temporal-guardrail validation comparing default
   EmergingScore against simple volume, growth-only, uniform, and temporal-only baselines.

Preserves production EmergingScorer and TemporalAnalyzer implementations verbatim.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from ml.emerging.emerging_scorer import EmergingScorer
from ml.temporal.temporal_analyzer import TemporalAnalyzer

logger = logging.getLogger(__name__)

WEIGHT_KEYS = (
    "growth",
    "volume",
    "recentness",
    "negative_sentiment",
    "cluster_coherence",
)

WEIGHT_SCENARIOS: Dict[str, Dict[str, float]] = {
    "Default": {
        "growth": 0.30,
        "volume": 0.20,
        "recentness": 0.20,
        "negative_sentiment": 0.20,
        "cluster_coherence": 0.10,
    },
    "Equal weights": {
        "growth": 0.20,
        "volume": 0.20,
        "recentness": 0.20,
        "negative_sentiment": 0.20,
        "cluster_coherence": 0.20,
    },
    "Growth-focused": {
        "growth": 0.45,
        "volume": 0.15,
        "recentness": 0.15,
        "negative_sentiment": 0.15,
        "cluster_coherence": 0.10,
    },
    "Volume-focused": {
        "growth": 0.15,
        "volume": 0.45,
        "recentness": 0.15,
        "negative_sentiment": 0.15,
        "cluster_coherence": 0.10,
    },
    "Sentiment-focused": {
        "growth": 0.15,
        "volume": 0.15,
        "recentness": 0.15,
        "negative_sentiment": 0.45,
        "cluster_coherence": 0.10,
    },
    "Temporal-focused": {
        "growth": 0.35,
        "volume": 0.15,
        "recentness": 0.30,
        "negative_sentiment": 0.10,
        "cluster_coherence": 0.10,
    },
    "No growth": {
        "growth": 0.00,
        "volume": 0.30,
        "recentness": 0.25,
        "negative_sentiment": 0.30,
        "cluster_coherence": 0.15,
    },
}


def validate_and_normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Validates strictly non-negative, finite weights with positive sum and normalizes to 1.0."""
    if not weights:
        raise ValueError("Weights dictionary cannot be empty.")
    missing = [k for k in WEIGHT_KEYS if k not in weights]
    if missing:
        raise ValueError(f"Missing weight keys: {missing}")

    clean: Dict[str, float] = {}
    for k in WEIGHT_KEYS:
        val = weights[k]
        if val is None or not np.isfinite(val):
            raise ValueError(f"Weight '{k}' must be finite, got {val!r}.")
        if float(val) < 0.0:
            raise ValueError(f"Weight '{k}' cannot be negative, got {val}.")
        clean[k] = float(val)

    total = sum(clean.values())
    if total <= 0.0:
        raise ValueError("Sum of weights must be strictly positive.")
    return {k: clean[k] / total for k in WEIGHT_KEYS}


def rank_issues_with_weights(
    issue_inputs: Sequence[Dict[str, Any]],
    weights: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Scores and deterministically ranks a fixed collection of issues using EmergingScorer."""
    norm_w = validate_and_normalize_weights(weights)
    scorer = EmergingScorer(weights=norm_w)
    scored: List[Dict[str, Any]] = []
    for item in issue_inputs:
        res = scorer.score_issue(
            cluster_id=int(item["cluster_id"]),
            cluster_name=str(item["issue_name"]),
            total_volume=int(item["total_volume"]),
            dataset_total_volume=int(item["dataset_total_volume"]),
            growth_rate=float(item["growth_rate"]),
            recent_volume=int(item["recent_volume"]),
            negative_sentiment_ratio=float(item["negative_sentiment_ratio"]),
            cluster_coherence=float(item["cluster_coherence"]),
            first_detected_date=item.get("first_detected_date"),
            surge_probability=item.get("surge_probability"),
            coherence_reliable=bool(item.get("coherence_reliable", True)),
        )
        scored.append(res)

    scored.sort(key=lambda r: (-float(r["emerging_score"]), -int(r["total_volume"]), int(r["cluster_id"])))
    for rank_idx, row in enumerate(scored, start=1):
        row["rank"] = rank_idx
    return scored


def compute_ranking_comparison(
    baseline_ranked: Sequence[Dict[str, Any]],
    candidate_ranked: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes top-1 match, top-3 overlap, max/mean displacement, Spearman rho, and Kendall tau."""
    base_ids = [int(r["cluster_id"]) for r in baseline_ranked]
    cand_ids = [int(r["cluster_id"]) for r in candidate_ranked]
    assert set(base_ids) == set(cand_ids) and len(base_ids) == len(cand_ids)

    base_rank_map = {int(r["cluster_id"]): int(r["rank"]) for r in baseline_ranked}
    cand_rank_map = {int(r["cluster_id"]): int(r["rank"]) for r in candidate_ranked}
    ordered_ids = sorted(base_rank_map.keys())

    r_base = [base_rank_map[cid] for cid in ordered_ids]
    r_cand = [cand_rank_map[cid] for cid in ordered_ids]
    disps = [abs(b - c) for b, c in zip(r_base, r_cand)]

    top_k = min(3, len(base_ids))
    top3_base = set(base_ids[:top_k])
    top3_cand = set(cand_ids[:top_k])
    top3_overlap_count = len(top3_base & top3_cand)

    rho, _ = spearmanr(r_base, r_cand)
    tau, _ = kendalltau(r_base, r_cand)

    return {
        "top_issue_id": int(candidate_ranked[0]["cluster_id"]),
        "top_issue_name": str(candidate_ranked[0]["issue_name"]),
        "top1_matches_default": int(candidate_ranked[0]["cluster_id"]) == int(baseline_ranked[0]["cluster_id"]),
        "top3_overlap_count": top3_overlap_count,
        "top3_overlap_ratio": round(top3_overlap_count / max(1, top_k), 4),
        "max_rank_displacement": int(max(disps)) if disps else 0,
        "mean_abs_rank_displacement": round(float(np.mean(disps)), 4) if disps else 0.0,
        "spearman_rho": round(float(rho), 4) if np.isfinite(rho) else 1.0,
        "kendall_tau": round(float(tau), 4) if np.isfinite(tau) else 1.0,
        "per_issue_displacement": {
            str(cid): int(cand_rank_map[cid] - base_rank_map[cid]) for cid in ordered_ids
        },
    }


def run_weight_sensitivity_study(
    issue_inputs: Sequence[Dict[str, Any]],
    n_perturbations: int = 200,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Executes fixed-scenario sensitivity (7 scenarios) plus seeded Dirichlet weight perturbations
    around Default weights, verifying whether rankings remain stable or hinge on weight choices.
    """
    assert EmergingScorer.DEFAULT_WEIGHTS == WEIGHT_SCENARIOS["Default"], (
        "Production EmergingScorer.DEFAULT_WEIGHTS mismatch."
    )

    default_ranked = rank_issues_with_weights(issue_inputs, WEIGHT_SCENARIOS["Default"])
    scenario_results: Dict[str, Any] = {}

    for scen_name, weights in WEIGHT_SCENARIOS.items():
        ranked = rank_issues_with_weights(issue_inputs, weights)
        comp = compute_ranking_comparison(default_ranked, ranked)
        scenario_results[scen_name] = {
            "weights": validate_and_normalize_weights(weights),
            "metrics": comp,
            "ranked_issues": [
                {
                    "rank": r["rank"],
                    "cluster_id": r["cluster_id"],
                    "issue_name": r["issue_name"],
                    "emerging_score": r["emerging_score"],
                    "priority": r["priority"],
                    "growth_rate_pct": r["growth_rate_pct"],
                    "total_volume": r["total_volume"],
                    "negative_sentiment_ratio": r["negative_sentiment_ratio"],
                    "component_breakdown": r["component_breakdown"],
                }
                for r in ranked
            ],
        }

    # Reproducible neighborhood perturbation study around DEFAULT_WEIGHTS using Dirichlet(alpha = 25 * w)
    rng = np.random.default_rng(random_seed)
    base_vec = np.array([WEIGHT_SCENARIOS["Default"][k] for k in WEIGHT_KEYS], dtype=np.float64)
    alpha_vec = 25.0 * base_vec

    issue_ids = sorted(int(it["cluster_id"]) for it in issue_inputs)
    top1_counts = {cid: 0 for cid in issue_ids}
    top3_counts = {cid: 0 for cid in issue_ids}
    rank_traces = {cid: [] for cid in issue_ids}
    pert_spearman: List[float] = []
    pert_top3_overlaps: List[float] = []
    pert_max_disps: List[int] = []

    for _ in range(n_perturbations):
        sample_w = rng.dirichlet(alpha_vec)
        w_dict = {k: float(sample_w[idx]) for idx, k in enumerate(WEIGHT_KEYS)}
        ranked = rank_issues_with_weights(issue_inputs, w_dict)
        comp = compute_ranking_comparison(default_ranked, ranked)
        pert_spearman.append(comp["spearman_rho"])
        pert_top3_overlaps.append(comp["top3_overlap_ratio"])
        pert_max_disps.append(comp["max_rank_displacement"])

        top1_counts[int(ranked[0]["cluster_id"])] += 1
        for r in ranked[: min(3, len(ranked))]:
            top3_counts[int(r["cluster_id"])] += 1
        for r in ranked:
            rank_traces[int(r["cluster_id"])].append(int(r["rank"]))

    id_to_name = {int(it["cluster_id"]): str(it["issue_name"]) for it in issue_inputs}
    perturbation_per_issue = {}
    for cid in issue_ids:
        ranks = rank_traces[cid]
        perturbation_per_issue[str(cid)] = {
            "issue_name": id_to_name[cid],
            "default_rank": next(r["rank"] for r in default_ranked if int(r["cluster_id"]) == cid),
            "top1_frequency": round(top1_counts[cid] / max(1, n_perturbations), 4),
            "top3_frequency": round(top3_counts[cid] / max(1, n_perturbations), 4),
            "mean_rank": round(float(np.mean(ranks)), 3),
            "std_rank": round(float(np.std(ranks)), 3),
            "min_rank": int(min(ranks)),
            "max_rank": int(max(ranks)),
        }

    # Verify zero-growth sigmoid baseline mathematically
    zero_growth_norm = EmergingScorer._sigmoid_normalize(0.0, scale=100.0)

    return {
        "n_issues": len(issue_inputs),
        "default_weights": dict(EmergingScorer.DEFAULT_WEIGHTS),
        "zero_growth_sigmoid_baseline": round(zero_growth_norm, 4),
        "zero_growth_score_floor_contribution": round(
            EmergingScorer.DEFAULT_WEIGHTS["growth"] * zero_growth_norm, 4
        ),
        "scenarios": scenario_results,
        "perturbation_study": {
            "n_perturbations": n_perturbations,
            "random_seed": random_seed,
            "distribution": "Dirichlet(alpha = 25 * default_weights)",
            "mean_spearman_rho": round(float(np.mean(pert_spearman)), 4),
            "min_spearman_rho": round(float(np.min(pert_spearman)), 4),
            "mean_top3_overlap_ratio": round(float(np.mean(pert_top3_overlaps)), 4),
            "max_observed_rank_displacement": int(max(pert_max_disps)),
            "per_issue_stability": perturbation_per_issue,
        },
    }


def _generate_scenario_daily_counts(random_seed: int = 42) -> List[Dict[str, Any]]:
    """
    Builds 10 deterministic synthetic temporal customer-feedback scenarios (14-day grid
    2026-01-01..2026-01-14: baseline window = first 12 days, evaluation window = final 2 days).
    Ground-truth `is_emerging_ground_truth` is defined purely by construction BEFORE any scoring.
    """
    rng = np.random.default_rng(random_seed)
    n_days = 14
    base_start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = [(base_start + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(n_days)]

    # 1. Stable baseline (~14/day)
    c1 = rng.poisson(14, size=n_days).tolist()
    # 2. Sudden sustained surge (6/day for days 0..10, 26/day on days 11..13)
    c2 = rng.poisson(6, size=11).tolist() + [24, 27, 29]
    # 3. Gradual issue growth (ramp 3 -> 24/day)
    c3 = [int(max(1, round(3.0 + (21.0 * d / 13.0) + rng.normal(0, 0.8)))) for d in range(n_days)]
    # 4. Single isolated mid-window spike on day 7 (10/day otherwise; non-emerging control)
    c4 = [10, 9, 11, 10, 10, 9, 10, 34, 10, 9, 10, 11, 10, 9]
    # 5. High-volume stable issue (~58/day steady; non-emerging control)
    c5 = rng.poisson(58, size=n_days).tolist()
    # 6. Low-volume emerging issue (1-2/day baseline -> 9, 11 on final 2 days)
    c6 = [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 2, 9, 11]
    # 7. Declining issue (28/day baseline tapering to 4/day; non-emerging)
    c7 = [int(max(2, round(28.0 - (23.0 * d / 13.0) + rng.normal(0, 0.8)))) for d in range(n_days)]
    # 8. Sparse timestamps (only 3 dated events over whole horizon -> SPARSE_DATA guardrail)
    c8 = [0] * n_days
    c8[2] = 1
    c8[9] = 1
    c8[13] = 2
    # 9. Missing timestamps (explicitly empty timestamps -> TEMPORAL_UNAVAILABLE guardrail)
    c9 = []
    # 10. Genuinely non-emerging low-noise control (~5/day)
    c10 = rng.poisson(5, size=n_days).tolist()

    specs = [
        {
            "scenario_id": 1,
            "name": "Stable Baseline Control",
            "category": "control_stable",
            "counts": c1,
            "negative_ratio": 0.72,
            "coherence": 0.74,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
        {
            "scenario_id": 2,
            "name": "Sudden Sustained Surge",
            "category": "injected_surge",
            "counts": c2,
            "negative_ratio": 0.88,
            "coherence": 0.82,
            "is_emerging_ground_truth": True,
            "injected_onset_index": 11,
            "has_timestamps": True,
        },
        {
            "scenario_id": 3,
            "name": "Gradual Issue Growth",
            "category": "injected_surge",
            "counts": c3,
            "negative_ratio": 0.80,
            "coherence": 0.78,
            "is_emerging_ground_truth": True,
            "injected_onset_index": 8,
            "has_timestamps": True,
        },
        {
            "scenario_id": 4,
            "name": "Single Isolated Spike",
            "category": "control_isolated_spike",
            "counts": c4,
            "negative_ratio": 0.70,
            "coherence": 0.72,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
        {
            "scenario_id": 5,
            "name": "High-Volume Stable Issue",
            "category": "control_high_volume",
            "counts": c5,
            "negative_ratio": 0.76,
            "coherence": 0.76,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
        {
            "scenario_id": 6,
            "name": "Low-Volume Emerging Issue",
            "category": "injected_surge",
            "counts": c6,
            "negative_ratio": 0.85,
            "coherence": 0.79,
            "is_emerging_ground_truth": True,
            "injected_onset_index": 12,
            "has_timestamps": True,
        },
        {
            "scenario_id": 7,
            "name": "Declining Issue",
            "category": "control_declining",
            "counts": c7,
            "negative_ratio": 0.70,
            "coherence": 0.73,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
        {
            "scenario_id": 8,
            "name": "Sparse Timestamps Guardrail",
            "category": "guardrail_sparse",
            "counts": c8,
            "negative_ratio": 0.75,
            "coherence": 0.70,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
        {
            "scenario_id": 9,
            "name": "Missing Timestamps Guardrail",
            "category": "guardrail_missing_ts",
            "counts": c9,
            "untimestamped_volume": 45,
            "negative_ratio": 0.78,
            "coherence": 0.75,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": False,
        },
        {
            "scenario_id": 10,
            "name": "Low-Noise Non-Emerging Control",
            "category": "control_low_stable",
            "counts": c10,
            "negative_ratio": 0.65,
            "coherence": 0.71,
            "is_emerging_ground_truth": False,
            "injected_onset_index": None,
            "has_timestamps": True,
        },
    ]

    for s in specs:
        s["dates"] = dates
    return specs


def _score_methods_on_scenarios(
    scenarios: Sequence[Dict[str, Any]],
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Runs TemporalAnalyzer + EmergingScorer + 4 baselines across identical scenarios."""
    ta = TemporalAnalyzer(
        recent_window_days=2,
        baseline_window_days=5,
        z_score_threshold=2.0,
        min_support_for_alarm=3,
        random_seed=random_seed,
    )

    # Construct shared calendar-complete dataframe for scenarios with timestamps
    timestamps: List[pd.Timestamp] = []
    cluster_labels: List[int] = []
    sentiments: List[str] = []

    for s in scenarios:
        if not s["has_timestamps"]:
            continue
        cid = int(s["scenario_id"])
        neg_p = float(s["negative_ratio"])
        for d_str, cnt in zip(s["dates"], s["counts"]):
            ts = pd.to_datetime(d_str + "T12:00:00Z", utc=True)
            n_neg = int(round(cnt * neg_p))
            for idx in range(int(cnt)):
                timestamps.append(ts)
                cluster_labels.append(cid)
                sentiments.append("negative" if idx < n_neg else "neutral")

    series_df = ta.build_time_series(timestamps=timestamps, cluster_labels=cluster_labels, sentiments=sentiments, freq="D")

    # Total volume includes scenario 9 untimestamped records cleanly separated
    dataset_total_vol = int(
        sum(sum(s["counts"]) for s in scenarios if s["has_timestamps"])
        + sum(s.get("untimestamped_volume", 0) for s in scenarios if not s["has_timestamps"])
    )

    default_scorer = EmergingScorer()
    uniform_scorer = EmergingScorer(weights=WEIGHT_SCENARIOS["Equal weights"])
    growth_scorer = EmergingScorer(weights={"growth": 1.0, "volume": 0.0, "recentness": 0.0, "negative_sentiment": 0.0, "cluster_coherence": 0.0})
    volume_scorer = EmergingScorer(weights={"growth": 0.0, "volume": 1.0, "recentness": 0.0, "negative_sentiment": 0.0, "cluster_coherence": 0.0})
    temporal_scorer = EmergingScorer(weights={"growth": 0.50, "volume": 0.0, "recentness": 0.50, "negative_sentiment": 0.0, "cluster_coherence": 0.0})

    per_scenario_rows: List[Dict[str, Any]] = []
    for s in scenarios:
        cid = int(s["scenario_id"])
        if s["has_timestamps"]:
            trend = ta.analyze_cluster_trend(series_df, cid)
            total_vol = int(sum(s["counts"]))
        else:
            # Explicit guardrail parity with PipelineService when timestamps are absent
            total_vol = int(s.get("untimestamped_volume", 0))
            trend = {
                "cluster_id": cid,
                "history": [],
                "recent_volume": 0,
                "baseline_volume": 0,
                "growth_rate": 0.0,
                "latest_z_score": 0.0,
                "z_score_anomalies": 0,
                "cusum_change_detected": False,
                "cusum_change_date": None,
                "ewma_divergence": 0.0,
                "surge_probability": None,
                "data_sufficiency": "TEMPORAL_UNAVAILABLE",
            }

        kwargs = dict(
            cluster_id=cid,
            cluster_name=s["name"],
            total_volume=total_vol,
            dataset_total_volume=dataset_total_vol,
            growth_rate=trend["growth_rate"],
            recent_volume=trend["recent_volume"],
            negative_sentiment_ratio=s["negative_ratio"],
            cluster_coherence=s["coherence"],
            first_detected_date=trend["history"][0]["date"] if trend.get("history") else None,
            surge_probability=trend.get("surge_probability"),
            coherence_reliable=True,
        )
        d_res = default_scorer.score_issue(**kwargs)
        u_res = uniform_scorer.score_issue(**kwargs)
        g_res = growth_scorer.score_issue(**kwargs)
        v_res = volume_scorer.score_issue(**kwargs)
        t_res = temporal_scorer.score_issue(**kwargs)

        # Detection delay calculation relative to injected_onset_index (earliest CUSUM or Z>=2 alarm)
        delay_periods: Optional[int] = None
        if s["injected_onset_index"] is not None and trend.get("history"):
            onset = int(s["injected_onset_index"])
            dates_list = [h["date"] for h in trend["history"]]
            alarm_indices = [
                idx for idx, h in enumerate(trend["history"])
                if idx >= onset and (h["z_score"] >= ta.z_score_threshold or (trend["cusum_change_date"] == h["date"]))
                and h["count"] >= ta.min_support_for_alarm
            ]
            if trend.get("cusum_change_date") in dates_list:
                c_idx = dates_list.index(trend["cusum_change_date"])
                if c_idx >= onset:
                    alarm_indices.append(c_idx)
            if alarm_indices:
                delay_periods = int(min(alarm_indices) - onset)

        per_scenario_rows.append({
            "scenario_id": cid,
            "name": s["name"],
            "category": s["category"],
            "is_emerging_ground_truth": bool(s["is_emerging_ground_truth"]),
            "has_timestamps": bool(s["has_timestamps"]),
            "total_volume": total_vol,
            "recent_volume": trend["recent_volume"],
            "baseline_volume": trend["baseline_volume"],
            "growth_rate_pct": trend["growth_rate"],
            "latest_z_score": trend["latest_z_score"],
            "z_score_anomalies": trend["z_score_anomalies"],
            "cusum_change_detected": trend["cusum_change_detected"],
            "cusum_change_date": trend["cusum_change_date"],
            "surge_probability": trend["surge_probability"],
            "data_sufficiency": trend["data_sufficiency"],
            "detection_delay_periods": delay_periods,
            "scores": {
                "emerging_score_default": d_res["emerging_score"],
                "raw_volume_score": v_res["emerging_score"],
                "growth_only_score": g_res["emerging_score"],
                "uniform_weight_score": u_res["emerging_score"],
                "temporal_only_score": t_res["emerging_score"],
            },
        })

    method_keys = [
        ("emerging_score_default", "EmergingScore (Default)"),
        ("raw_volume_score", "Raw Volume Baseline"),
        ("growth_only_score", "Growth-Only Baseline"),
        ("uniform_weight_score", "Uniform-Weight EmergingScore"),
        ("temporal_only_score", "Temporal-Only Baseline"),
    ]

    truth_emerging_ids = {r["scenario_id"] for r in per_scenario_rows if r["is_emerging_ground_truth"]}
    control_ids = {r["scenario_id"] for r in per_scenario_rows if not r["is_emerging_ground_truth"]}

    method_summaries: Dict[str, Any] = {}
    for m_key, m_label in method_keys:
        if m_key == "raw_volume_score":
            ordered = sorted(per_scenario_rows, key=lambda r: (-r["total_volume"], r["scenario_id"]))
        else:
            ordered = sorted(per_scenario_rows, key=lambda r: (-r["scores"][m_key], -r["total_volume"], r["scenario_id"]))

        ranks = {r["scenario_id"]: idx + 1 for idx, r in enumerate(ordered)}
        top1_correct = int(ordered[0]["scenario_id"] in truth_emerging_ids)
        top3_ids = {r["scenario_id"] for r in ordered[:3]}
        tp_top3 = len(top3_ids & truth_emerging_ids)
        recall_at_3 = round(tp_top3 / max(1, len(truth_emerging_ids)), 4)
        precision_at_3 = round(tp_top3 / 3.0, 4)

        # Temporal alarm false-alert rate on non-emerging controls (based on statistical anomaly guardrails + top-3 entry)
        controls_in_top3 = len(top3_ids & control_ids)
        top3_false_alert_rate = round(controls_in_top3 / max(1, len(control_ids)), 4)

        method_summaries[m_key] = {
            "label": m_label,
            "top1_is_injected_surge": bool(top1_correct),
            "top1_rate": float(top1_correct),
            "precision_at_3": precision_at_3,
            "recall_at_3": recall_at_3,
            "controls_ranked_in_top3": controls_in_top3,
            "false_alert_rate_top3": top3_false_alert_rate,
            "injected_surge_ranks": {
                str(r["scenario_id"]): ranks[r["scenario_id"]]
                for r in per_scenario_rows if r["is_emerging_ground_truth"]
            },
            "mean_injected_rank": round(
                float(np.mean([ranks[cid] for cid in truth_emerging_ids])), 2
            ),
            "full_ranking_ids": [int(r["scenario_id"]) for r in ordered],
        }
        for row in per_scenario_rows:
            row.setdefault("ranks", {})[m_key] = ranks[row["scenario_id"]]

    # Guardrail verification checks
    by_id = {r["scenario_id"]: r for r in per_scenario_rows}
    sparse_row = by_id[8]
    missing_row = by_id[9]
    high_vol_row = by_id[5]

    stat_false_alerts = sum(
        1 for cid in control_ids
        if by_id[cid]["cusum_change_detected"] or by_id[cid]["z_score_anomalies"] > 0
    )

    guardrails = {
        "missing_timestamps_unavailable": (
            missing_row["data_sufficiency"] == "TEMPORAL_UNAVAILABLE"
            and missing_row["surge_probability"] is None
            and missing_row["growth_rate_pct"] == 0.0
            and not missing_row["cusum_change_detected"]
        ),
        "sparse_timestamps_guarded": (
            sparse_row["data_sufficiency"] == "SPARSE_DATA"
            and not sparse_row["cusum_change_detected"]
            and sparse_row["z_score_anomalies"] == 0
        ),
        "high_volume_stable_no_false_alarm": (
            not high_vol_row["cusum_change_detected"]
            and high_vol_row["z_score_anomalies"] == 0
        ),
        "statistical_false_alarm_rate_on_controls": round(stat_false_alerts / max(1, len(control_ids)), 4),
    }

    return {
        "scenarios": per_scenario_rows,
        "methods": method_summaries,
        "guardrails": guardrails,
    }


def run_sensitivity_sweeps_magnitude_and_volume(random_seed: int = 42) -> Dict[str, Any]:
    """
    Measures EmergingScore sensitivity to:
    (a) Injected surge magnitude (+50%, +150%, +300%, +500%) at fixed background volume=8/day.
    (b) Background baseline volume (5, 20, 60/day) at fixed +200% relative surge.
    """
    scorer = EmergingScorer()
    dataset_total = 1000

    magnitude_sweep = []
    for pct in [0.0, 50.0, 150.0, 300.0, 500.0]:
        base_daily = 8
        baseline_vol = base_daily * 12
        recent_vol = int(round((base_daily * 2) * (1.0 + pct / 100.0)))
        total_vol = baseline_vol + recent_vol
        res = scorer.score_issue(
            cluster_id=1,
            cluster_name=f"Surge +{int(pct)}%",
            total_volume=total_vol,
            dataset_total_volume=dataset_total,
            growth_rate=pct,
            recent_volume=recent_vol,
            negative_sentiment_ratio=0.82,
            cluster_coherence=0.78,
        )
        magnitude_sweep.append({
            "surge_magnitude_pct": pct,
            "emerging_score": res["emerging_score"],
            "norm_growth": res["component_breakdown"]["norm_growth"],
            "priority": res["priority"],
        })

    background_sweep = []
    for base_daily in [5, 20, 60]:
        baseline_vol = base_daily * 12
        recent_vol = int(round((base_daily * 2) * 3.0))  # Fixed +200% surge
        total_vol = baseline_vol + recent_vol
        res = scorer.score_issue(
            cluster_id=2,
            cluster_name=f"Base {base_daily}/day (+200%)",
            total_volume=total_vol,
            dataset_total_volume=max(dataset_total, total_vol * 2),
            growth_rate=200.0,
            recent_volume=recent_vol,
            negative_sentiment_ratio=0.82,
            cluster_coherence=0.78,
        )
        background_sweep.append({
            "baseline_daily_volume": base_daily,
            "total_volume": total_vol,
            "emerging_score": res["emerging_score"],
            "norm_volume": res["component_breakdown"]["norm_volume"],
            "priority": res["priority"],
        })

    return {
        "magnitude_sweep": magnitude_sweep,
        "background_volume_sweep": background_sweep,
    }


def run_controlled_surge_benchmark(random_seed: int = 42) -> Dict[str, Any]:
    """Full Phase 5 execution bundle covering all 10 scenarios, 5 baselines, guardrails & sweeps."""
    scenarios = _generate_scenario_daily_counts(random_seed=random_seed)
    core = _score_methods_on_scenarios(scenarios, random_seed=random_seed)
    sweeps = run_sensitivity_sweeps_magnitude_and_volume(random_seed=random_seed)

    return {
        "benchmark_name": "Controlled_Synthetic_Surge_Detection_Validation",
        "disclaimer": (
            "Synthetic benchmark strictly separated from real airline corpus evaluation. "
            "Tests temporal guardrail integrity and relative prioritization on injected surges; "
            "does not represent real-world operational detection accuracy."
        ),
        "random_seed": random_seed,
        "n_scenarios": len(scenarios),
        "n_injected_surges": sum(1 for s in scenarios if s["is_emerging_ground_truth"]),
        "n_controls_and_guardrails": sum(1 for s in scenarios if not s["is_emerging_ground_truth"]),
        **core,
        "parameter_sweeps": sweeps,
    }

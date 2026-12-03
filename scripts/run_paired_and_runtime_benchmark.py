"""
Executes Phase 2 (Paired Statistical Significance Tests: 5000-iteration Paired Bootstrap
+ Exact/Continuity-Corrected McNemar's Test) and Phase 4 (Fresh Uncached Runtime Benchmark
separating cold model loading, feature transform/tokenization, and warm inference on identical
2,827 held-out test records).

Outputs:
    experiments/enhanced_validation/sentiment/paired_model_comparison.json
    experiments/enhanced_validation/sentiment/paired_model_comparison.md
    experiments/enhanced_validation/sentiment/inference_runtime_benchmark.json
"""

import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from ml.sentiment.sentiment_analyzer import SentimentAnalyzer
from ml.evaluation.sentiment_baseline_comparison import (
    SENTIMENT_CLASSES,
    prepare_sentiment_dataset,
    train_and_tune_logreg_baseline,
    compute_classification_metrics,
    compute_paired_model_comparison,
)

RAW_CSV = os.path.join(ROOT, "data", "raw", "airline_customer_feedback.csv")
SENT_DIR = os.path.join(ROOT, "experiments", "enhanced_validation", "sentiment")
COMP_JSON = os.path.join(SENT_DIR, "sentiment_comparison_results.json")
CACHE_PATH = os.path.join(ROOT, "data", "cache", "roberta_test_predictions_80_20.json")


def _assert_matches_committed_cm(y_true, preds, expected_cm_dict, model_label):
    cm_arr = confusion_matrix(y_true, preds, labels=SENTIMENT_CLASSES)
    for i, true_l in enumerate(SENTIMENT_CLASSES):
        for j, pred_l in enumerate(SENTIMENT_CLASSES):
            actual = int(cm_arr[i, j])
            expected = int(expected_cm_dict[true_l][pred_l])
            if actual != expected:
                raise AssertionError(
                    f"{model_label} confusion matrix mismatch at ({true_l}, {pred_l}): "
                    f"got {actual}, committed {expected}."
                )


def run_paired_significance(bundle, lr_bundle, committed_comp):
    test_df = bundle["test_df"]
    test_texts = test_df["clean_text"].tolist()
    test_labels = test_df["sentiment_clean"].tolist()
    test_ids = [str(tid) for tid in test_df["tweet_id"].tolist()]

    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"Expected RoBERTa per-record cache missing: {CACHE_PATH}")
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        rb_cache = json.load(f)

    rb_preds = []
    rb_statuses = []
    for tid in test_ids:
        entry = rb_cache[tid]
        rb_preds.append(str(entry["label"]).lower())
        rb_statuses.append(str(entry["status"]))

    lr_preds = lr_bundle["pipeline"].predict(test_texts).tolist()

    # Reproduce and verify committed confusion matrices strictly before computing paired tests
    _assert_matches_committed_cm(
        test_labels,
        lr_preds,
        committed_comp["models"]["tfidf_logistic_regression"]["confusion_matrix"],
        "tfidf_logistic_regression",
    )
    _assert_matches_committed_cm(
        test_labels,
        rb_preds,
        committed_comp["models"]["twitter_roberta_pretrained"]["confusion_matrix"],
        "twitter_roberta_pretrained",
    )
    if any(s != "SUCCESS" for s in rb_statuses):
        raise RuntimeError("Unexpected non-SUCCESS status in RoBERTa paired test population.")

    paired = compute_paired_model_comparison(
        y_true=test_labels,
        preds_model_a=rb_preds,
        preds_model_b=lr_preds,
        model_a_name="twitter_roberta_pretrained",
        model_b_name="tfidf_logistic_regression",
        labels=SENTIMENT_CLASSES,
        n_bootstrap=5000,
        random_seed=42,
        alpha=0.05,
    )
    paired["execution_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    paired["logreg_cv_folds_verified"] = lr_bundle["cv_folds"]
    paired["reproduction_verified_against_committed_confusion_matrices"] = True
    paired["population_alignment"] = {
        "train_count": bundle["manifest"]["train_count"],
        "test_count": len(test_labels),
        "test_split_seed": bundle["manifest"]["random_seed"],
    }

    out_json = os.path.join(SENT_DIR, "paired_model_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(paired, f, indent=2)

    pb = paired["paired_bootstrap"]
    mc = paired["mcnemar_test"]
    c2 = mc["contingency_2x2"]

    md_lines = [
        "# Paired Statistical Model Comparison (Held-Out Test N = {:,})".format(paired["n_evaluated"]),
        "",
        "**Models Compared on Identical Records:**",
        "- **Model A (Zero-Shot Pretrained):** `cardiffnlp/twitter-roberta-base-sentiment-latest`",
        "- **Model B (In-Domain Supervised Baseline, {}-Fold CV):** `TF-IDF + LogisticRegression`".format(lr_bundle["cv_folds"]),
        "",
        "**Verification:** Both classifiers' per-record predictions were aligned by exact `tweet_id` on the deterministic `seed=42` held-out test split (`N = {:,}`) and reproduced both committed 3x3 confusion matrices cell-for-cell.".format(paired["n_evaluated"]),
        "",
        "## 1. Paired Bootstrap Confidence Intervals (N_BOOTSTRAP = {:,}, RANDOM_SEED = {})".format(paired["n_bootstrap"], paired["random_seed"]),
        "",
        "| Metric | RoBERTa | LogReg | Observed Delta (A - B) | Paired 95% Bootstrap CI | Includes Zero? | Significant (alpha = 0.05)? |",
        "|---|---:|---:|---:|---:|---|---|",
        "| **Accuracy** | {:.4f} | {:.4f} | {:+.4f} ({:+.2f} pp) | [{:+.4f}, {:+.4f}] | {} | {} |".format(
            paired["point_estimates"]["accuracy_model_a"],
            paired["point_estimates"]["accuracy_model_b"],
            pb["delta_accuracy"]["observed_diff"],
            pb["delta_accuracy"]["observed_diff"] * 100.0,
            pb["delta_accuracy"]["ci_95"][0],
            pb["delta_accuracy"]["ci_95"][1],
            "Yes" if pb["delta_accuracy"]["includes_zero"] else "No",
            "Yes" if pb["delta_accuracy"]["statistically_significant_at_alpha"] else "No",
        ),
        "| **Macro-F1** | {:.4f} | {:.4f} | {:+.4f} | [{:+.4f}, {:+.4f}] | {} | {} |".format(
            paired["point_estimates"]["macro_f1_model_a"],
            paired["point_estimates"]["macro_f1_model_b"],
            pb["delta_macro_f1"]["observed_diff"],
            pb["delta_macro_f1"]["ci_95"][0],
            pb["delta_macro_f1"]["ci_95"][1],
            "Yes" if pb["delta_macro_f1"]["includes_zero"] else "No",
            "Yes" if pb["delta_macro_f1"]["statistically_significant_at_alpha"] else "No",
        ),
        "",
        "## 2. McNemar's Paired Correctness Test (alpha = 0.05)",
        "",
        "| Paired Category | Count |",
        "|---|---:|",
        "| Both models correct | {:,} |".format(c2["both_correct"]),
        "| LogReg correct, RoBERTa wrong | {:,} |".format(c2["model_b_only_correct_logreg_only"]),
        "| LogReg wrong, RoBERTa correct | {:,} |".format(c2["model_a_only_correct_roberta_only"]),
        "| Both models wrong | {:,} |".format(c2["both_wrong"]),
        "| **Total held-out tweets** | **{:,}** |".format(c2["total"]),
        "",
        "- **Discordant pairs:** `{}` (`{} RoBERTa-only correct` vs `{} LogReg-only correct`; net `{:+d}` in favor of RoBERTa)".format(
            mc["discordant_pairs"],
            c2["model_a_only_correct_roberta_only"],
            c2["model_b_only_correct_logreg_only"],
            mc["net_correct_gain_a_over_b"],
        ),
        "- **Exact binomial two-sided p-value:** `{}` ({})".format(
            mc["exact_binomial_p_value_formatted"],
            "significant at alpha=0.05" if mc["significant_at_alpha"] else "not significant at alpha=0.05",
        ),
        "- **Continuity-corrected McNemar chi-square:** `{:.4f}` (`p = {}`)".format(
            mc["continuity_corrected_chi2"],
            mc["continuity_corrected_p_value_formatted"],
        ),
        "",
        "### Methodological Note",
        "Statistical significance is evaluated exclusively through the paired bootstrap CIs on the shared tweet indices and McNemar's discordant-pair test above—not by comparing separate per-model bootstrap interval overlap.",
        "",
    ]

    out_md = os.path.join(SENT_DIR, "paired_model_comparison.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return paired, rb_preds


def run_runtime_benchmark(bundle, lr_bundle, expected_rb_preds):
    test_texts = bundle["test_df"]["clean_text"].tolist()
    n_records = len(test_texts)
    batch_size = 64

    # A. Logistic Regression (5 repeated warm inference timings separated cleanly by stage)
    vec = lr_bundle["pipeline"].named_steps["tfidf"]
    clf = lr_bundle["pipeline"].named_steps["clf"]

    # Warmup call so NumPy/SciPy buffers are initialized
    _ = lr_bundle["pipeline"].predict(test_texts[:16])

    tf_runs = []
    clf_runs = []
    e2e_runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        X_mat = vec.transform(test_texts)
        t1 = time.perf_counter()
        _ = clf.predict(X_mat)
        t2 = time.perf_counter()
        tf_runs.append(round(t1 - t0, 5))
        clf_runs.append(round(t2 - t1, 5))

        t3 = time.perf_counter()
        _ = lr_bundle["pipeline"].predict(test_texts)
        t4 = time.perf_counter()
        e2e_runs.append(round(t4 - t3, 5))

    lr_e2e_med = float(statistics.median(e2e_runs))
    lr_e2e_std = float(statistics.pstdev(e2e_runs))

    # B. Pretrained Twitter-RoBERTa (Fresh uncached inference, cold model load separated)
    t_load0 = time.perf_counter()
    analyzer = SentimentAnalyzer("cardiffnlp/twitter-roberta-base-sentiment-latest")
    pipe_obj = analyzer.pipe
    roberta_load_sec = round(time.perf_counter() - t_load0, 3)

    # Tiny warmup so PyTorch CPU inference allocator settles before timing full batch inference
    _ = analyzer.analyze_batch(test_texts[:16], batch_size=16)

    # Measure batch tokenization separately (same batch_size=64, max_length=256)
    t_tok0 = time.perf_counter()
    for start in range(0, n_records, batch_size):
        chunk = [t[:512] for t in test_texts[start : start + batch_size]]
        _ = pipe_obj.tokenizer(chunk, truncation=True, max_length=256, padding=True)
    roberta_tok_sec = round(time.perf_counter() - t_tok0, 3)

    # Full fresh uncached inference pass on all 2,827 held-out tweets (no cache read/write)
    t_inf0 = time.perf_counter()
    fresh_res = analyzer.analyze_batch(test_texts, batch_size=batch_size)
    roberta_inf_sec = round(time.perf_counter() - t_inf0, 3)

    fresh_preds = [str(r["label"]).lower() for r in fresh_res]
    fresh_statuses = [str(r["status"]) for r in fresh_res]
    n_failed = sum(1 for s in fresh_statuses if s != "SUCCESS")
    matches_cache = (fresh_preds == expected_rb_preds)

    cold_total_roberta = round(roberta_load_sec + roberta_inf_sec, 3)

    benchmark = {
        "benchmark_name": "Fresh_Uncached_Inference_Runtime_Benchmark",
        "execution_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "hardware_and_environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "evaluation_population": {
            "split": "held_out_test_80_20",
            "records_processed": n_records,
            "random_seed": 42,
        },
        "tfidf_logistic_regression": {
            "model_loading_note": "Fitted in-memory scikit-learn Pipeline already instantiated prior to inference benchmark; fit+3-fold CV time recorded separately.",
            "train_and_3fold_cv_fit_seconds": lr_bundle["train_tune_runtime_seconds"],
            "n_repetitions": 5,
            "measurement_type": "warm_repeated_5_runs",
            "tfidf_transform_runs_seconds": tf_runs,
            "tfidf_transform_median_seconds": round(float(statistics.median(tf_runs)), 5),
            "classifier_predict_runs_seconds": clf_runs,
            "classifier_predict_median_seconds": round(float(statistics.median(clf_runs)), 5),
            "end_to_end_runs_seconds": e2e_runs,
            "end_to_end_median_seconds": round(lr_e2e_med, 5),
            "end_to_end_std_seconds": round(lr_e2e_std, 5),
            "records_per_second_median": round(n_records / max(1e-9, lr_e2e_med), 1),
        },
        "twitter_roberta_pretrained": {
            "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "batch_size": batch_size,
            "device": "cpu",
            "measurement_type": "single_run_fresh_uncached_after_16_item_warmup",
            "cold_model_load_seconds": roberta_load_sec,
            "standalone_tokenization_seconds": roberta_tok_sec,
            "fresh_uncached_inference_seconds": roberta_inf_sec,
            "cold_load_plus_inference_seconds": cold_total_roberta,
            "records_processed": n_records,
            "cache_hits": 0,
            "cache_misses": n_records,
            "failed_inferences": n_failed,
            "warm_inference_records_per_second": round(n_records / max(1e-9, roberta_inf_sec), 2),
            "cold_total_records_per_second": round(n_records / max(1e-9, cold_total_roberta), 2),
            "predictions_match_cached_manifest": bool(matches_cache),
        },
        "speedup_comparison": {
            "warm_inference_speedup_logreg_over_roberta": round(roberta_inf_sec / max(1e-9, lr_e2e_med), 1),
            "cold_roberta_vs_warm_logreg_ratio": round(cold_total_roberta / max(1e-9, lr_e2e_med), 1),
            "disclosure": (
                "Logistic Regression timings are median of 5 warm CPU runs in memory; "
                "Twitter-RoBERTa is a single full-corpus CPU pass (batch_size=64) executed without cache, "
                "after measuring cold Hugging Face pipeline loading separately."
            ),
        },
    }

    out_json = os.path.join(SENT_DIR, "inference_runtime_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    return benchmark


def main():
    print("===========================================================")
    print("VOICEMINER PAIRED SIGNIFICANCE (PHASE 2) & RUNTIME BENCHMARK (PHASE 4)")
    print("===========================================================")

    with open(COMP_JSON, "r", encoding="utf-8") as f:
        committed_comp = json.load(f)

    bundle = prepare_sentiment_dataset(csv_path=RAW_CSV, min_word_count=3, test_size=0.20, random_seed=42)
    train_texts = bundle["train_df"]["clean_text"].tolist()
    train_labels = bundle["train_df"]["sentiment_clean"].tolist()

    lr_bundle = train_and_tune_logreg_baseline(train_texts, train_labels, random_seed=42, cv_folds=3)
    print(f"Trained deterministic LogReg baseline (cv_folds={lr_bundle['cv_folds']}, best_cv_macro_f1={lr_bundle['best_cv_macro_f1']}).")

    paired, rb_preds = run_paired_significance(bundle, lr_bundle, committed_comp)
    pb = paired["paired_bootstrap"]
    mc = paired["mcnemar_test"]
    print(
        f"[Paired Bootstrap N=5000] Delta Acc={pb['delta_accuracy']['observed_diff']:+.4f} "
        f"CI={pb['delta_accuracy']['ci_95']} (incl_zero={pb['delta_accuracy']['includes_zero']})"
    )
    print(
        f"[Paired Bootstrap N=5000] Delta Macro-F1={pb['delta_macro_f1']['observed_diff']:+.4f} "
        f"CI={pb['delta_macro_f1']['ci_95']} (incl_zero={pb['delta_macro_f1']['includes_zero']})"
    )
    print(
        f"[McNemar 2x2] {mc['contingency_2x2']}, exact_p={mc['exact_binomial_p_value_formatted']}, "
        f"chi2_cc={mc['continuity_corrected_chi2']}, significant={mc['significant_at_alpha']}"
    )

    rt = run_runtime_benchmark(bundle, lr_bundle, rb_preds)
    print(
        f"[Runtime LogReg] median={rt['tfidf_logistic_regression']['end_to_end_median_seconds']}s "
        f"({rt['tfidf_logistic_regression']['records_per_second_median']} rec/s)"
    )
    print(
        f"[Runtime RoBERTa Fresh] load={rt['twitter_roberta_pretrained']['cold_model_load_seconds']}s, "
        f"tok={rt['twitter_roberta_pretrained']['standalone_tokenization_seconds']}s, "
        f"infer={rt['twitter_roberta_pretrained']['fresh_uncached_inference_seconds']}s "
        f"(cache_hits=0, matches_cache={rt['twitter_roberta_pretrained']['predictions_match_cached_manifest']})"
    )
    print(
        f"[Speedup] warm={rt['speedup_comparison']['warm_inference_speedup_logreg_over_roberta']}x | "
        f"cold={rt['speedup_comparison']['cold_roberta_vs_warm_logreg_ratio']}x"
    )


if __name__ == "__main__":
    main()

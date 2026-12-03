"""
Runs VoiceMiner Full Sentiment Benchmark (Phase 3):
Trained TF-IDF + Logistic Regression vs Pretrained CardiffNLP Twitter-RoBERTa
on a reproducible stratified 80/20 split of the cleaned full airline dataset.

Outputs under:
    experiments/enhanced_validation/sentiment/
    experiments/enhanced_validation/figures/
"""

import os
import sys
import json
import time
import platform
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.sentiment.sentiment_analyzer import SentimentAnalyzer
from ml.evaluation.sentiment_baseline_comparison import (
    SENTIMENT_CLASSES,
    prepare_sentiment_dataset,
    train_and_tune_logreg_baseline,
    evaluate_roberta_with_cache,
    compute_classification_metrics,
    extract_representative_errors,
)


RAW_CSV = os.path.join(ROOT, "data", "raw", "airline_customer_feedback.csv")
SENT_DIR = os.path.join(ROOT, "experiments", "enhanced_validation", "sentiment")
FIG_DIR = os.path.join(ROOT, "experiments", "enhanced_validation", "figures")
CACHE_PATH = os.path.join(ROOT, "data", "cache", "roberta_test_predictions_80_20.json")

os.makedirs(SENT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def _plot_confusion_matrix(cm_dict: dict, title: str, out_name: str) -> None:
    labels = ["Negative", "Neutral", "Positive"]
    mat = np.array([[cm_dict[r][c] for c in SENTIMENT_CLASSES] for r in SENTIMENT_CLASSES], dtype=int)

    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    im = ax.imshow(mat, cmap="Greys", aspect="equal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9.3)
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels, fontsize=9.3)
    ax.set_xlabel("Predicted label", fontsize=9.6, labelpad=6)
    ax.set_ylabel("Reference label", fontsize=9.6, labelpad=6)
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=9)

    thresh = mat.max() * 0.55
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10.5, fontweight="bold", color="#FFFFFF" if v >= thresh else "#111827")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.05)
    cbar.ax.tick_params(labelsize=8.2)
    fig.savefig(os.path.join(FIG_DIR, out_name), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_baseline_comparison(lr_metrics: dict, rb_metrics: dict) -> None:
    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    metric_labels = ["Accuracy", "Macro Prec.", "Macro Rec.", "Macro-F1", "Weighted-F1"]
    lr_vals = [lr_metrics[k] for k in metric_keys]
    rb_vals = [rb_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    b1 = ax.bar(x - w / 2, lr_vals, width=w, color="#6B7280", label="TF-IDF + LogReg (In-Domain Train)", zorder=3)
    b2 = ax.bar(x + w / 2, rb_vals, width=w, color="#1F2937", label="Twitter-RoBERTa (Zero-Shot Pretrained)", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, color="#111827")

    n_eval = rb_metrics["successful_inferences"]
    ax.set_title(f"Held-Out Sentiment Comparison (Test N={n_eval})", fontsize=10.6, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.2)
    ax.set_ylabel("Score", fontsize=9.5)
    ax.set_ylim(0, 1.00)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.4, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)

    fig.savefig(os.path.join(FIG_DIR, "sentiment_baseline_comparison.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_per_class_f1(lr_metrics: dict, rb_metrics: dict) -> None:
    cls_labels = ["Negative", "Neutral", "Positive"]
    lr_f1 = [lr_metrics["class_metrics"][c]["f1_score"] for c in SENTIMENT_CLASSES]
    rb_f1 = [rb_metrics["class_metrics"][c]["f1_score"] for c in SENTIMENT_CLASSES]

    x = np.arange(len(SENTIMENT_CLASSES))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    b1 = ax.bar(x - w / 2, lr_f1, width=w, color="#6B7280", label="TF-IDF + LogReg", zorder=3)
    b2 = ax.bar(x + w / 2, rb_f1, width=w, color="#1F2937", label="Twitter-RoBERTa", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color="#111827")

    ax.set_title("Per-Class F1 Comparison on Identical Held-Out Test Split", fontsize=10.3, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(cls_labels, fontsize=9.3)
    ax.set_ylabel("F1 score", fontsize=9.5)
    ax.set_ylim(0, 1.02)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.6, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)

    fig.savefig(os.path.join(FIG_DIR, "sentiment_per_class_f1.png"), dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    print("=======================================================")
    print("VOICEMINER FULL SENTIMENT EVALUATION (PHASE 3)")
    print("=======================================================")

    bundle = prepare_sentiment_dataset(
        csv_path=RAW_CSV,
        min_word_count=3,
        test_size=0.20,
        random_seed=42,
    )
    train_df = bundle["train_df"]
    test_df = bundle["test_df"]
    manifest = bundle["manifest"]
    manifest["execution_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    print(f"Validated deduplicated records: {manifest['valid_deduplicated_total']} "
          f"(Train={manifest['train_count']}, Test={manifest['test_count']}).")
    print(f"Full class distribution: {manifest['class_distribution_full']}")

    with open(os.path.join(SENT_DIR, "test_split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    train_texts = train_df["clean_text"].tolist()
    train_labels = train_df["sentiment_clean"].tolist()
    test_texts = test_df["clean_text"].tolist()
    test_labels = test_df["sentiment_clean"].tolist()
    test_ids = test_df["tweet_id"].tolist()

    # Step 3.3: Train & CV-tune TF-IDF + Logistic Regression strictly on training fold
    print("\n--- Step 3.3: Tuning & Training TF-IDF + Logistic Regression (Train Only) ---")
    lr_bundle = train_and_tune_logreg_baseline(train_texts, train_labels, random_seed=42)
    t_lr0 = time.perf_counter()
    lr_preds = lr_bundle["pipeline"].predict(test_texts).tolist()
    lr_infer_sec = round(time.perf_counter() - t_lr0, 4)
    print(f"  Best LogReg CV Macro-F1={lr_bundle['best_cv_macro_f1']:.4f}, params={lr_bundle['best_params']}, "
          f"vocab={lr_bundle['vocab_size']}, test infer={lr_infer_sec}s.")

    # Step 3.4: Evaluate Pretrained CardiffNLP Twitter-RoBERTa on exact same held-out test set
    print("\n--- Step 3.4: Evaluating Pretrained Twitter-RoBERTa on Same Held-Out Split ---")
    analyzer = SentimentAnalyzer("cardiffnlp/twitter-roberta-base-sentiment-latest")
    rb_run = evaluate_roberta_with_cache(
        analyzer=analyzer,
        test_texts=test_texts,
        test_ids=test_ids,
        cache_path=CACHE_PATH,
        batch_size=64,
    )
    rb_preds = [r["label"] for r in rb_run["predictions"]]
    rb_statuses = [r["status"] for r in rb_run["predictions"]]

    # Evaluate both models on identical successful inference subset (zero silent neutral replacement)
    rb_metrics = compute_classification_metrics(test_labels, rb_preds, statuses=rb_statuses, random_seed=42)
    valid_mask_idx = rb_metrics["valid_indices"]

    # Align Logistic Regression onto identical evaluated indices
    y_true_aligned = [test_labels[i] for i in valid_mask_idx]
    lr_preds_aligned = [lr_preds[i] for i in valid_mask_idx]
    lr_metrics = compute_classification_metrics(y_true_aligned, lr_preds_aligned, statuses=None, random_seed=42)
    lr_metrics["inference_runtime_seconds"] = lr_infer_sec
    lr_metrics["train_tune_runtime_seconds"] = lr_bundle["train_tune_runtime_seconds"]
    lr_metrics["cv_folds"] = lr_bundle["cv_folds"]
    lr_metrics["best_params"] = lr_bundle["best_params"]
    lr_metrics["best_cv_macro_f1"] = lr_bundle["best_cv_macro_f1"]
    lr_metrics["vocab_size"] = lr_bundle["vocab_size"]

    rb_metrics["inference_runtime_seconds"] = rb_run["inference_runtime_seconds"]
    rb_metrics["cache_replay_runtime_seconds"] = rb_run["cache_replay_runtime_seconds"]
    rb_metrics["fresh_inference_measured"] = rb_run["fresh_inference_measured"]
    rb_metrics["is_cached_replay"] = rb_run["is_cached_replay"]
    rb_metrics["cache_status"] = rb_run["cache_status"]
    rb_metrics["newly_inferred_count"] = rb_run["newly_inferred_count"]
    rb_metrics["used_cache_count"] = rb_run["used_cache_count"]

    print(f"\n  [LogReg]  Acc={lr_metrics['accuracy']:.4f} {lr_metrics['accuracy_95_ci']}, "
          f"Macro-F1={lr_metrics['macro_f1']:.4f} {lr_metrics['macro_f1_95_ci']}")
    print(f"  [RoBERTa] Acc={rb_metrics['accuracy']:.4f} {rb_metrics['accuracy_95_ci']}, "
          f"Macro-F1={rb_metrics['macro_f1']:.4f} {rb_metrics['macro_f1_95_ci']} "
          f"(failed={rb_metrics['failed_inferences']}/{rb_metrics['attempted_inferences']})")

    comparison = {
        "experiment_name": "Enhanced_Full_Sentiment_Baseline_Comparison",
        "execution_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
        "training_distinction_note": (
            "TF-IDF + Logistic Regression was trained and tuned on the in-domain airline training split "
            f"(N={manifest['train_count']}), whereas CardiffNLP Twitter-RoBERTa was evaluated zero-shot "
            "without airline fine-tuning. Both models were scored on the identical held-out test records."
        ),
        "split_summary": {
            "raw_records": manifest["raw_records_total"],
            "valid_deduplicated_total": manifest["valid_deduplicated_total"],
            "train_count": manifest["train_count"],
            "test_count": manifest["test_count"],
            "evaluated_identical_test_count": rb_metrics["successful_inferences"],
            "random_seed": 42,
        },
        "models": {
            "tfidf_logistic_regression": {k: v for k, v in lr_metrics.items() if k != "valid_indices"},
            "twitter_roberta_pretrained": {k: v for k, v in rb_metrics.items() if k != "valid_indices"},
        },
    }

    with open(os.path.join(SENT_DIR, "sentiment_comparison_results.json"), "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    reports = {
        "tfidf_logistic_regression": {
            "cv_folds": lr_bundle["cv_folds"],
            "best_params": lr_bundle["best_params"],
            "cv_trials": lr_bundle["cv_trials"],
            "class_metrics": lr_metrics["class_metrics"],
            "confusion_matrix": lr_metrics["confusion_matrix"],
        },
        "twitter_roberta_pretrained": {
            "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "class_metrics": rb_metrics["class_metrics"],
            "confusion_matrix": rb_metrics["confusion_matrix"],
        },
    }
    with open(os.path.join(SENT_DIR, "classification_reports.json"), "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)

    # Step 3.6: Real representative error analysis CSV
    err_df = extract_representative_errors(test_df, lr_preds, rb_preds, max_examples=12)
    err_df.to_csv(os.path.join(SENT_DIR, "error_analysis.csv"), index=False, encoding="utf-8")
    print(f"\nSaved {len(err_df)} representative real errors to error_analysis.csv.")

    # Step 3.7: Generate all 4 sentiment figures
    _plot_baseline_comparison(lr_metrics, rb_metrics)
    _plot_confusion_matrix(
        rb_metrics["confusion_matrix"],
        f"Twitter-RoBERTa Confusion Matrix (N={rb_metrics['successful_inferences']})",
        "sentiment_roberta_confusion_matrix.png",
    )
    _plot_confusion_matrix(
        lr_metrics["confusion_matrix"],
        f"TF-IDF + Logistic Regression CM (N={lr_metrics['successful_inferences']})",
        "sentiment_logreg_confusion_matrix.png",
    )
    _plot_per_class_f1(lr_metrics, rb_metrics)
    print("All sentiment evaluation outputs and 4 figures saved successfully!")


if __name__ == "__main__":
    main()

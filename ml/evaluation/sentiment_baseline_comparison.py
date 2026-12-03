"""
Enhanced Sentiment Evaluation: Reproducible Stratified 80/20 Benchmark Comparing
Trained TF-IDF + Logistic Regression vs Pretrained CardiffNLP Twitter-RoBERTa.

Guarantees:
1. Strict train/test deduplication and zero tweet_id or normalized-text leakage.
2. Hyperparameter search (CV on training fold only; zero test leakage).
3. Batch-cached RoBERTa inference with explicit failure tracking (never substitutes neutral).
4. Identical held-out evaluated sample, full metrics, 95% bootstrap CIs, and real error analysis.
"""

import os
import re
import json
import time
import logging
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    f1_score,
    confusion_matrix,
)

from ml.preprocessing.text_cleaner import TextPreprocessor

logger = logging.getLogger(__name__)

SENTIMENT_CLASSES = ["negative", "neutral", "positive"]


def prepare_sentiment_dataset(
    csv_path: str = "data/raw/airline_customer_feedback.csv",
    min_word_count: int = 3,
    test_size: float = 0.20,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Loads the full airline dataset, validates text and 3 sentiment classes, removes
    duplicate IDs and normalized texts before splitting, and builds a stratified 80/20 split.
    """
    raw_df = pd.read_csv(csv_path)
    n_raw = int(len(raw_df))

    # 1. Missing values inspection on required columns
    req_cols = ["tweet_id", "text", "airline_sentiment"]
    missing_summary = {c: int(raw_df[c].isna().sum()) for c in req_cols}

    # Drop missing required values
    df_nonnull = raw_df.dropna(subset=req_cols).copy()
    removed_missing = n_raw - int(len(df_nonnull))

    # 2. Label validation
    df_nonnull["sentiment_clean"] = df_nonnull["airline_sentiment"].astype(str).str.lower().str.strip()
    valid_label_mask = df_nonnull["sentiment_clean"].isin(SENTIMENT_CLASSES)
    df_valid_label = df_nonnull[valid_label_mask].copy()
    removed_invalid_label = int(len(df_nonnull)) - int(len(df_valid_label))

    # 3. Duplicate tweet_id removal
    df_id = df_valid_label.drop_duplicates(subset=["tweet_id"], keep="first").copy()
    removed_dup_id = int(len(df_valid_label)) - int(len(df_id))

    # 4. Preprocessing & text validation
    tp = TextPreprocessor(min_words=min_word_count)
    df_id["clean_text"] = df_id["text"].apply(tp.clean)
    df_id["normalized_text"] = df_id["text"].apply(tp.normalize_for_lexical)
    df_id["word_count"] = df_id["clean_text"].apply(lambda x: len(x.split()))

    df_valid_txt = df_id[df_id["word_count"] >= min_word_count].copy()
    removed_invalid_text = int(len(df_id)) - int(len(df_valid_txt))

    # 5. Deduplicate normalized text so reposted/identical comments never straddle train & test
    df_clean = df_valid_txt.drop_duplicates(subset=["normalized_text"], keep="first").reset_index(drop=True)
    removed_dup_text = int(len(df_valid_txt)) - int(len(df_clean))

    # 6. Stratified 80/20 train/test split
    indices = np.arange(len(df_clean))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=df_clean["sentiment_clean"].values,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)

    train_df = df_clean.iloc[train_idx].reset_index(drop=True)
    test_df = df_clean.iloc[test_idx].reset_index(drop=True)

    # Zero-leakage assertions
    assert set(train_df["tweet_id"]).isdisjoint(set(test_df["tweet_id"]))
    assert set(train_df["normalized_text"]).isdisjoint(set(test_df["normalized_text"]))

    full_dist = {k: int(v) for k, v in df_clean["sentiment_clean"].value_counts().items()}
    train_dist = {k: int(v) for k, v in train_df["sentiment_clean"].value_counts().items()}
    test_dist = {k: int(v) for k, v in test_df["sentiment_clean"].value_counts().items()}

    manifest = {
        "dataset_path": csv_path,
        "raw_records_total": n_raw,
        "missing_required_counts": missing_summary,
        "removed_missing_required": removed_missing,
        "removed_invalid_label": removed_invalid_label,
        "removed_duplicate_tweet_id": removed_dup_id,
        "removed_invalid_or_short_text": removed_invalid_text,
        "removed_duplicate_normalized_text": removed_dup_text,
        "valid_deduplicated_total": int(len(df_clean)),
        "class_distribution_full": full_dist,
        "class_distribution_train": train_dist,
        "class_distribution_test": test_dist,
        "train_count": int(len(train_df)),
        "test_count": int(len(test_df)),
        "random_seed": random_seed,
        "test_size": test_size,
        "train_record_ids": [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in train_df["tweet_id"].tolist()],
        "test_record_ids": [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in test_df["tweet_id"].tolist()],
    }

    return {
        "train_df": train_df,
        "test_df": test_df,
        "manifest": manifest,
    }


def train_and_tune_logreg_baseline(
    train_texts: List[str],
    train_labels: List[str],
    random_seed: int = 42,
    cv_folds: int = 3,
    min_df: int = 2,
) -> Dict[str, Any]:
    """
    Tunes and trains a TF-IDF + LogisticRegression baseline STRICTLY using `train_texts`
    and `train_labels` via StratifiedKFold CV (never touches held-out test records).
    """
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)

    search_grid = [
        {"ngram_range": (1, 1), "C": 1.0, "class_weight": None},
        {"ngram_range": (1, 2), "C": 0.5, "class_weight": None},
        {"ngram_range": (1, 2), "C": 1.0, "class_weight": None},
        {"ngram_range": (1, 2), "C": 2.0, "class_weight": None},
        {"ngram_range": (1, 2), "C": 5.0, "class_weight": None},
        {"ngram_range": (1, 2), "C": 1.0, "class_weight": "balanced"},
        {"ngram_range": (1, 2), "C": 2.0, "class_weight": "balanced"},
    ]

    cv_records: List[Dict[str, Any]] = []
    best_cfg = None
    best_cv_f1 = -1.0

    y_train = np.array(train_labels)
    for cfg in search_grid:
        pipe = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=cfg["ngram_range"],
                    min_df=min_df,
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=cfg["C"],
                    class_weight=cfg["class_weight"],
                    max_iter=1000,
                    random_state=random_seed,
                ),
            ),
        ])
        scores = cross_val_score(pipe, train_texts, y_train, cv=skf, scoring="f1_macro")
        mean_f1 = float(np.mean(scores))
        std_f1 = float(np.std(scores))
        cv_records.append({
            "ngram_range": list(cfg["ngram_range"]),
            "C": cfg["C"],
            "class_weight": cfg["class_weight"] or "none",
            "cv_macro_f1_mean": round(mean_f1, 4),
            "cv_macro_f1_std": round(std_f1, 4),
        })
        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_cfg = cfg

    # Fit winning pipeline strictly on full training fold
    best_pipe = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=best_cfg["ngram_range"],
                min_df=min_df,
                max_features=20000,
                sublinear_tf=True,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                C=best_cfg["C"],
                class_weight=best_cfg["class_weight"],
                max_iter=1000,
                random_state=random_seed,
            ),
        ),
    ])
    best_pipe.fit(train_texts, y_train)
    fit_runtime = round(time.perf_counter() - t0, 3)

    vocab_size = len(best_pipe.named_steps["tfidf"].vocabulary_)
    return {
        "pipeline": best_pipe,
        "cv_folds": int(cv_folds),
        "best_params": {
            "ngram_range": list(best_cfg["ngram_range"]),
            "C": best_cfg["C"],
            "class_weight": best_cfg["class_weight"] or "none",
            "min_df": min_df,
            "max_features": 20000,
            "sublinear_tf": True,
            "cv_folds": int(cv_folds),
        },
        "best_cv_macro_f1": round(best_cv_f1, 4),
        "cv_trials": cv_records,
        "vocab_size": int(vocab_size),
        "train_tune_runtime_seconds": fit_runtime,
    }


def evaluate_roberta_with_cache(
    analyzer,
    test_texts: List[str],
    test_ids: List[Any],
    cache_path: Optional[str] = None,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Runs pretrained Transformer inference over held-out test records with batching, checkpoint
    caching, and explicit failure accounting. Never substitutes 'neutral' on inference errors.
    """
    assert len(test_texts) == len(test_ids)
    id_strs = [str(tid) for tid in test_ids]

    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
        except Exception:
            cached = {}

    missing_positions = [i for i, tid in enumerate(id_strs) if tid not in cached]
    t0 = time.perf_counter()

    if missing_positions:
        logger.info("Running RoBERTa inference on %d/%d uncached test texts (batch_size=%d)...", len(missing_positions), len(test_texts), batch_size)
        for start in range(0, len(missing_positions), batch_size):
            chunk_pos = missing_positions[start : start + batch_size]
            chunk_texts = [test_texts[p] for p in chunk_pos]
            preds = analyzer.analyze_batch(chunk_texts, batch_size=batch_size)
            for pos, pred in zip(chunk_pos, preds):
                tid = id_strs[pos]
                cached[tid] = {
                    "label": str(pred.get("label", "unknown")).lower(),
                    "score": float(pred.get("score", 0.0)),
                    "status": str(pred.get("status", "INFERENCE_ERROR")),
                }
            # Atomic periodic checkpoint so long CPU runs survive interruptions
            if cache_path:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                tmp = cache_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(cached, f)
                os.replace(tmp, cache_path)
            if (start // batch_size) % 5 == 0:
                done = min(start + batch_size, len(missing_positions))
                logger.info("  RoBERTa progress: %d / %d", done, len(missing_positions))

    elapsed = round(time.perf_counter() - t0, 3)
    records = [cached[tid] for tid in id_strs]
    n_total = len(test_texts)
    n_missed = len(missing_positions)
    n_cached = n_total - n_missed
    is_fresh = n_missed == n_total and n_total > 0
    cache_status = "fresh" if is_fresh else ("cached_replay" if n_missed == 0 else "partial_cache")
    return {
        "predictions": records,
        "inference_runtime_seconds": elapsed if is_fresh else None,
        "cache_replay_runtime_seconds": elapsed if not is_fresh else 0.0,
        "fresh_inference_measured": is_fresh,
        "is_cached_replay": n_missed == 0,
        "cache_status": cache_status,
        "used_cache_count": n_cached,
        "newly_inferred_count": n_missed,
    }


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    statuses: Optional[Sequence[str]] = None,
    labels: Sequence[str] = SENTIMENT_CLASSES,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes complete classification metrics, 3x3 confusion matrix, and 95% bootstrap CIs.
    Excludes explicit inference failures from metric denominators while reporting failure counts
    transparently (never substituting 'neutral' for failed predictions).
    """
    y_true_arr = [str(y).lower().strip() for y in y_true]
    y_pred_arr = [str(y).lower().strip() for y in y_pred]
    n_attempted = len(y_true_arr)

    valid_indices = []
    failed_indices = []
    for i in range(n_attempted):
        st = statuses[i] if statuses is not None else "SUCCESS"
        if st == "SUCCESS" and y_pred_arr[i] in labels:
            valid_indices.append(i)
        else:
            failed_indices.append(i)

    n_valid = len(valid_indices)
    n_failed = len(failed_indices)
    if n_valid == 0:
        raise ValueError("Zero successful inferences available to compute classification metrics.")

    yt = np.array([y_true_arr[i] for i in valid_indices])
    yp = np.array([y_pred_arr[i] for i in valid_indices])

    acc = float(accuracy_score(yt, yp))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        yt, yp, labels=list(labels), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        yt, yp, labels=list(labels), average="macro", zero_division=0
    )
    weighted_f1 = float(f1_score(yt, yp, labels=list(labels), average="weighted", zero_division=0))

    cm_arr = confusion_matrix(yt, yp, labels=list(labels))
    cm_dict = {
        true_l: {pred_l: int(cm_arr[i, j]) for j, pred_l in enumerate(labels)}
        for i, true_l in enumerate(labels)
    }

    per_class = {}
    for i, cls_name in enumerate(labels):
        per_class[cls_name] = {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }

    # 95% deterministic bootstrap confidence intervals on accuracy and macro-F1
    rng = np.random.default_rng(random_seed)
    boot_acc = []
    boot_f1 = []
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n_valid, size=n_valid)
        yb_t = yt[sample_idx]
        yb_p = yp[sample_idx]
        boot_acc.append(float(np.mean(yb_t == yb_p)))
        boot_f1.append(float(f1_score(yb_t, yb_p, labels=list(labels), average="macro", zero_division=0)))

    acc_ci = [round(float(np.percentile(boot_acc, 2.5)), 4), round(float(np.percentile(boot_acc, 97.5)), 4)]
    f1_ci = [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)]

    correct_count = int(np.sum(yt == yp))
    incorrect_count = int(n_valid - correct_count)

    return {
        "attempted_inferences": n_attempted,
        "successful_inferences": n_valid,
        "failed_inferences": n_failed,
        "inference_success_rate": round(n_valid / max(1, n_attempted), 4),
        "valid_indices": valid_indices,
        "correct_predictions": correct_count,
        "incorrect_predictions": incorrect_count,
        "accuracy": round(acc, 4),
        "accuracy_95_ci": acc_ci,
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "macro_f1_95_ci": f1_ci,
        "weighted_f1": round(weighted_f1, 4),
        "class_metrics": per_class,
        "confusion_matrix": cm_dict,
        "classes": list(labels),
    }


def _redact_handles(text: str) -> str:
    """Replaces leading @user mentions with @AIRLINE/@USER while preserving original wording."""
    return re.sub(r"@[\w_]+", "@mention", text)


def extract_representative_errors(
    test_df: pd.DataFrame,
    logreg_preds: Sequence[str],
    roberta_preds: Sequence[str],
    max_examples: int = 12,
) -> pd.DataFrame:
    """
    Collects real misclassified examples from the held-out test set spanning negation,
    sarcasm/irony cues, mixed sentiment, short/context-dependent text, airline terminology,
    and neutral/ambiguous wording without exposing tweet author names/handles.
    """
    rows = []
    for i, row in test_df.reset_index(drop=True).iterrows():
        gt = str(row["sentiment_clean"]).lower()
        lr_p = str(logreg_preds[i]).lower()
        rb_p = str(roberta_preds[i]).lower()
        if lr_p == gt and rb_p == gt:
            continue

        txt = str(row["clean_text"])
        low = txt.lower()
        wc = len(txt.split())

        if re.search(r"\b(thanks for|thank you for|great job|love waiting|awesome|wonderful)\b", low) and gt == "negative":
            cat = "Sarcasm / Irony Cue"
            note = "Positive surface expression conveying a negative complaint"
        elif re.search(r"\b(not|never|no|didn't|wasn't|can't|won't|neither|without)\b", low):
            cat = "Negation"
            note = "Polarity hinges on negation scope or negative construction"
        elif re.search(r"\b(but|however|though|although|yet)\b", low):
            cat = "Mixed Positive & Negative"
            note = "Contrasting positive acknowledgment and operational complaint"
        elif re.search(r"\b(gate|rebook|upgrade|standby|voucher|layover|tarmac|baggage|miles|status)\b", low):
            cat = "Airline Terminology"
            note = "Domain jargon with sentiment dependent on operational context"
        elif wc <= 8:
            cat = "Short / Context-Dependent"
            note = "Minimal lexical context makes polarity sensitive to implicit tone"
        else:
            cat = "Ambiguous / Borderline Sentiment"
            note = "Factual or mild wording near neutral/negative/positive boundary"

        rows.append({
            "tweet_id": row["tweet_id"],
            "text_redacted": _redact_handles(txt),
            "ground_truth": gt,
            "logreg_prediction": lr_p,
            "roberta_prediction": rb_p,
            "error_category": cat,
            "interpretation": note,
        })

    err_df = pd.DataFrame(rows)
    if err_df.empty:
        return err_df

    # Pick balanced real examples across categories (prefer cases differentiating models or both wrong)
    selected = []
    seen_ids = set()
    category_order = [
        "Negation",
        "Sarcasm / Irony Cue",
        "Mixed Positive & Negative",
        "Airline Terminology",
        "Short / Context-Dependent",
        "Ambiguous / Borderline Sentiment",
    ]
    for cat in category_order:
        sub = err_df[err_df["error_category"] == cat]
        for _, r in sub.head(2).iterrows():
            if r["tweet_id"] not in seen_ids:
                selected.append(r)
                seen_ids.add(r["tweet_id"])

    if len(selected) < max_examples:
        for _, r in err_df.iterrows():
            if len(selected) >= max_examples:
                break
            if r["tweet_id"] not in seen_ids:
                selected.append(r)
                seen_ids.add(r["tweet_id"])

    return pd.DataFrame(selected).reset_index(drop=True)


def compute_paired_model_comparison(
    y_true: Sequence[str],
    preds_model_a: Sequence[str],
    preds_model_b: Sequence[str],
    model_a_name: str = "twitter_roberta_pretrained",
    model_b_name: str = "tfidf_logistic_regression",
    labels: Sequence[str] = SENTIMENT_CLASSES,
    n_bootstrap: int = 5000,
    random_seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Performs rigorous paired statistical comparison between two classifiers evaluated on
    the exact same held-out records:
    1. Paired bootstrap 95% confidence intervals (identical sampled indices for both models)
       for Delta Accuracy and Delta Macro-F1 (Model A - Model B).
    2. Exact two-sided McNemar binomial test and continuity-corrected chi-square test on
       the 2x2 paired correctness contingency table.
    """
    from scipy.stats import binomtest, chi2

    yt = np.array([str(y).lower().strip() for y in y_true])
    ya = np.array([str(y).lower().strip() for y in preds_model_a])
    yb = np.array([str(y).lower().strip() for y in preds_model_b])

    n = len(yt)
    if len(ya) != n or len(yb) != n:
        raise ValueError("All prediction sequences must have identical length to y_true.")
    if n == 0:
        raise ValueError("Cannot compute paired comparison on empty population.")

    correct_a = (ya == yt)
    correct_b = (yb == yt)

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum((~correct_a) & correct_b))   # Model B (LogReg) correct, Model A (RoBERTa) wrong
    n01 = int(np.sum(correct_a & (~correct_b)))   # Model A (RoBERTa) correct, Model B (LogReg) wrong
    n00 = int(np.sum((~correct_a) & (~correct_b)))
    assert n11 + n10 + n01 + n00 == n

    acc_a = float(np.mean(correct_a))
    acc_b = float(np.mean(correct_b))
    delta_acc_obs = acc_a - acc_b

    macro_f1_a = float(f1_score(yt, ya, labels=list(labels), average="macro", zero_division=0))
    macro_f1_b = float(f1_score(yt, yb, labels=list(labels), average="macro", zero_division=0))
    delta_f1_obs = macro_f1_a - macro_f1_b

    rng = np.random.default_rng(random_seed)
    boot_delta_acc = np.empty(n_bootstrap, dtype=np.float64)
    boot_delta_f1 = np.empty(n_bootstrap, dtype=np.float64)

    for b_idx in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        yt_s = yt[sample_idx]
        ya_s = ya[sample_idx]
        yb_s = yb[sample_idx]

        boot_delta_acc[b_idx] = float(np.mean(ya_s == yt_s) - np.mean(yb_s == yt_s))
        f1_a_s = float(f1_score(yt_s, ya_s, labels=list(labels), average="macro", zero_division=0))
        f1_b_s = float(f1_score(yt_s, yb_s, labels=list(labels), average="macro", zero_division=0))
        boot_delta_f1[b_idx] = f1_a_s - f1_b_s

    acc_ci = [
        round(float(np.percentile(boot_delta_acc, 2.5)), 4),
        round(float(np.percentile(boot_delta_acc, 97.5)), 4),
    ]
    f1_ci = [
        round(float(np.percentile(boot_delta_f1, 2.5)), 4),
        round(float(np.percentile(boot_delta_f1, 97.5)), 4),
    ]

    acc_includes_zero = bool(acc_ci[0] <= 0.0 <= acc_ci[1])
    f1_includes_zero = bool(f1_ci[0] <= 0.0 <= f1_ci[1])

    n_discordant = n10 + n01
    if n_discordant > 0:
        exact_res = binomtest(k=min(n10, n01), n=n_discordant, p=0.5, alternative="two-sided")
        exact_p = float(exact_res.pvalue)
        chi2_cc = float((abs(n10 - n01) - 1.0) ** 2 / n_discordant) if abs(n10 - n01) >= 1 else 0.0
        chi2_p = float(chi2.sf(chi2_cc, df=1))
    else:
        exact_p = 1.0
        chi2_cc = 0.0
        chi2_p = 1.0

    return {
        "n_evaluated": n,
        "model_a": model_a_name,
        "model_b": model_b_name,
        "random_seed": int(random_seed),
        "n_bootstrap": int(n_bootstrap),
        "alpha": float(alpha),
        "point_estimates": {
            "accuracy_model_a": round(acc_a, 4),
            "accuracy_model_b": round(acc_b, 4),
            "delta_accuracy_a_minus_b": round(delta_acc_obs, 4),
            "macro_f1_model_a": round(macro_f1_a, 4),
            "macro_f1_model_b": round(macro_f1_b, 4),
            "delta_macro_f1_a_minus_b": round(delta_f1_obs, 4),
        },
        "paired_bootstrap": {
            "delta_accuracy": {
                "observed_diff": round(delta_acc_obs, 4),
                "ci_95": acc_ci,
                "includes_zero": acc_includes_zero,
                "statistically_significant_at_alpha": not acc_includes_zero,
            },
            "delta_macro_f1": {
                "observed_diff": round(delta_f1_obs, 4),
                "ci_95": f1_ci,
                "includes_zero": f1_includes_zero,
                "statistically_significant_at_alpha": not f1_includes_zero,
            },
        },
        "mcnemar_test": {
            "contingency_2x2": {
                "both_correct": n11,
                "model_b_only_correct_logreg_only": n10,
                "model_a_only_correct_roberta_only": n01,
                "both_wrong": n00,
                "total": n11 + n10 + n01 + n00,
            },
            "discordant_pairs": n_discordant,
            "net_correct_gain_a_over_b": n01 - n10,
            "exact_binomial_p_value": exact_p,
            "exact_binomial_p_value_formatted": f"{exact_p:.6e}",
            "continuity_corrected_chi2": round(chi2_cc, 4),
            "continuity_corrected_p_value": chi2_p,
            "continuity_corrected_p_value_formatted": f"{chi2_p:.6e}",
            "significant_at_alpha": bool(exact_p < alpha),
        },
    }

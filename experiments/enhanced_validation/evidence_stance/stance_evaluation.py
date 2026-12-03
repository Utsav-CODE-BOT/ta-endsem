"""
Evidence-Stance Annotation Preparation & Human-Labeled Evaluation Script (Phase 6).

CRITICAL INTEGRITY RULE:
- Never fabricates human labels, annotator identities, or fake agreement/accuracy metrics.
- Blind human template (`annotation_template.csv`) omits model predictions completely.
- When `annotator_1_label`, `annotator_2_label`, and `adjudicated_label` are blank, evaluation
  reports `NOT RUN — AWAITING HUMAN ANNOTATIONS` cleanly.
- Once real human annotations are populated, validates labels, computes inter-annotator
  agreement (Cohen's kappa), adjudicates metrics, compares EvidenceRetriever against a
  sentiment-only baseline, and generates 4x4 confusion matrix plots.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ml.evidence.evidence_retriever import EvidenceRetriever
from ml.preprocessing.text_cleaner import TextPreprocessor
from ml.embeddings.sentence_embedder import SentenceEmbedder
from ml.clustering.issue_clusterer import IssueClusterer
from ml.rootcause.candidate_miner import CandidateRootCauseMiner
from ml.aspects.aspect_extractor import AspectExtractor
from ml.sentiment.sentiment_analyzer import SentimentAnalyzer

VALID_STANCE_LABELS = ("SUPPORTING", "CONTRADICTING", "NEUTRAL", "UNCERTAIN")

DEFAULT_DIR = os.path.dirname(__file__)
RAW_CSV = os.path.join(ROOT, "data", "raw", "airline_customer_feedback.csv")
SAMPLE_OUT = os.path.join(DEFAULT_DIR, "annotation_sample.csv")
TEMPLATE_OUT = os.path.join(DEFAULT_DIR, "annotation_template.csv")
MANIFEST_OUT = os.path.join(DEFAULT_DIR, "sampling_manifest.json")
RESULTS_OUT = os.path.join(DEFAULT_DIR, "stance_evaluation_results.json")
REPORT_OUT = os.path.join(DEFAULT_DIR, "STANCE_EVALUATION_REPORT.md")
CM_PNG_OUT = os.path.join(DEFAULT_DIR, "stance_confusion_matrix.png")


def _redact_handles(text: str) -> str:
    return re.sub(r"@[\w_]+", "@mention", str(text))


def sentiment_only_baseline_stance(sentiment: str) -> str:
    """
    Simple sentiment-only evidence labeling baseline (ignores candidate-factor presence):
    negative -> SUPPORTING, positive -> CONTRADICTING, neutral -> NEUTRAL, else UNCERTAIN.
    """
    s = str(sentiment or "").strip().lower()
    if s == "negative":
        return "SUPPORTING"
    if s == "positive":
        return "CONTRADICTING"
    if s == "neutral":
        return "NEUTRAL"
    return "UNCERTAIN"


def prepare_annotation_dataset(
    csv_path: str = RAW_CSV,
    target_size: int = 100,
    random_seed: int = 42,
    sample_pool_rows: int = 1800,
    output_dir: str = DEFAULT_DIR,
) -> Dict[str, Any]:
    """
    Samples ~100 real airline evidence items paired with discovered issue names and mined
    candidate factors across diverse issues and predicted stance classes.
    Saves blind `annotation_template.csv` (blank human columns, no predictions) and
    separate `annotation_sample.csv` + `sampling_manifest.json`.
    """
    raw_df = pd.read_csv(csv_path)
    df_sub = raw_df.dropna(subset=["tweet_id", "text", "airline_sentiment"]).drop_duplicates(subset=["tweet_id"]).head(sample_pool_rows).copy()

    tp = TextPreprocessor(min_words=3)
    df_sub["clean_text"] = df_sub["text"].apply(tp.clean)
    df_sub["normalized_text"] = df_sub["text"].apply(tp.normalize_for_lexical)
    df_sub = df_sub[df_sub["clean_text"].apply(lambda x: len(x.split()) >= 3)].drop_duplicates(subset=["normalized_text"]).reset_index(drop=True)

    texts = df_sub["clean_text"].tolist()
    sentiments = df_sub["airline_sentiment"].astype(str).str.lower().str.strip().tolist()
    dates = df_sub["tweet_created"].astype(str).tolist() if "tweet_created" in df_sub.columns else ["N/A"] * len(df_sub)
    sources = df_sub["airline"].astype(str).tolist() if "airline" in df_sub.columns else ["Airline"] * len(df_sub)

    embedder = SentenceEmbedder()
    embeddings = embedder.encode(texts, batch_size=64, show_progress_bar=False, use_cache=True)

    clusterer = IssueClusterer(n_clusters=6, random_state=random_seed)
    c_res = clusterer.fit_predict(embeddings, texts, algorithm="kmeans")
    cluster_labels = c_res["labels"]
    profiles = c_res["cluster_profiles"]

    aspect_ext = AspectExtractor()
    aspects_list = [aspect_ext.extract_aspects(t) for t in texts]
    entity_list = [[s] if s else [] for s in sources]

    miner = CandidateRootCauseMiner(min_support=3)
    retriever = EvidenceRetriever(embedder=embedder, top_k=30)

    candidates_pool: List[Dict[str, Any]] = []
    seen_pairs = set()

    for cl in profiles:
        cid = int(cl["cluster_id"])
        cname = str(cl["name"])
        hyps = miner.mine_candidates_for_cluster(
            cluster_id=cid,
            cluster_name=cname,
            df=df_sub.assign(effective_sentiment=sentiments),
            cluster_labels=cluster_labels,
            aspect_lists=aspects_list,
            entity_lists=entity_list,
            timestamps=[pd.NaT] * len(df_sub),
            detected_surge_date=None,
        )
        # Supplement with substantive issue keyword factors if needed so all issues are represented
        factor_terms = [str(h["candidate_factor"]) for h in hyps[:4]]
        for kw in cl.get("top_terms", [])[:3]:
            if kw not in factor_terms and len(kw) >= 4:
                factor_terms.append(str(kw))

        for factor in factor_terms[:5]:
            ev = retriever.retrieve_evidence(
                query=f"{cname} {factor}",
                texts=texts,
                embeddings=embeddings,
                sentiments=sentiments,
                candidate_factor=factor,
                dates=dates,
                sources=sources,
                similarity_threshold=0.22,
            )
            for stance_bucket in ["supporting", "contradicting", "neutral", "uncertain"]:
                for item in ev[stance_bucket]:
                    row_idx = int(item["index"])
                    rec_id = int(df_sub.iloc[row_idx]["tweet_id"])
                    pair_key = (rec_id, factor.lower().strip())
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    candidates_pool.append({
                        "source_record_id": rec_id,
                        "issue_id": cid,
                        "issue_name": cname,
                        "candidate_factor": factor,
                        "evidence_text": _redact_handles(item["text"]),
                        "model_predicted_stance": str(item["stance"]),
                        "sentiment_label": str(item["sentiment"]),
                        "similarity": float(item["similarity"]),
                        "factor_verified": bool(item["factor_verified"]),
                        "dataset_source": "data/raw/airline_customer_feedback.csv",
                    })

    pool_df = pd.DataFrame(candidates_pool)
    if pool_df.empty:
        raise RuntimeError("Failed to sample any candidate evidence-stance pairs.")

    # Stratified sampling up to target_size across the 4 predicted stance classes (seeded)
    rng = np.random.default_rng(random_seed)
    per_class_quota = max(1, target_size // len(VALID_STANCE_LABELS))
    chosen_indices: List[int] = []

    for stance in VALID_STANCE_LABELS:
        sub_idx = pool_df.index[pool_df["model_predicted_stance"] == stance].tolist()
        if sub_idx:
            # Spread across different issues/factors where possible
            shuffled = rng.permutation(sub_idx).tolist()
            take = shuffled[:per_class_quota]
            chosen_indices.extend(take)

    # Top up to exact target_size without repeating source_record_id if avoidable
    used_set = set(chosen_indices)
    remaining = [idx for idx in rng.permutation(pool_df.index.tolist()).tolist() if idx not in used_set]
    for idx in remaining:
        if len(chosen_indices) >= target_size:
            break
        chosen_indices.append(idx)

    sampled = pool_df.loc[chosen_indices].sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    sampled.insert(0, "example_id", [f"VM_STANCE_{i+1:03d}" for i in range(len(sampled))])

    os.makedirs(output_dir, exist_ok=True)
    sample_path = os.path.join(output_dir, "annotation_sample.csv")
    template_path = os.path.join(output_dir, "annotation_template.csv")
    manifest_path = os.path.join(output_dir, "sampling_manifest.json")

    sampled.to_csv(sample_path, index=False, encoding="utf-8")

    # Blind annotation template: strictly excludes model predictions & retrieval scores
    blind_df = pd.DataFrame({
        "example_id": sampled["example_id"],
        "issue_name": sampled["issue_name"],
        "candidate_factor": sampled["candidate_factor"],
        "evidence_text": sampled["evidence_text"],
        "annotator_1_label": "",
        "annotator_2_label": "",
        "adjudicated_label": "",
    })
    blind_df.to_csv(template_path, index=False, encoding="utf-8")

    manifest = {
        "creation_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "source_dataset": "data/raw/airline_customer_feedback.csv",
        "pool_records_inspected": int(len(df_sub)),
        "total_sampled_examples": int(len(sampled)),
        "random_seed": random_seed,
        "sampling_strategy": (
            "Stratified by predicted stance class and distributed across 6 discovered K-Means issue clusters "
            "and mined/top-term candidate factors. Stratified quotas deliberately alter natural class prevalence "
            "and must not be presented as natural production class prevalence."
        ),
        "predicted_stance_distribution_in_sample": {
            str(k): int(v) for k, v in sampled["model_predicted_stance"].value_counts().items()
        },
        "unique_issues_covered": int(sampled["issue_name"].nunique()),
        "unique_factors_covered": int(sampled["candidate_factor"].nunique()),
        "pii_redaction": "@user handles replaced with @mention; raw usernames omitted from annotation files.",
        "human_annotation_status": "PENDING — annotator_1_label, annotator_2_label, and adjudicated_label are intentionally blank.",
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def evaluate_completed_annotations(
    sample_csv: str = SAMPLE_OUT,
    template_csv: str = TEMPLATE_OUT,
    results_json_out: Optional[str] = RESULTS_OUT,
    report_md_out: Optional[str] = REPORT_OUT,
    cm_png_out: Optional[str] = CM_PNG_OUT,
) -> Dict[str, Any]:
    """
    Validates human annotation completion and computes metrics strictly from authentic labels.
    If genuine annotations are blank/missing, records explicit `NOT RUN — AWAITING HUMAN ANNOTATIONS`
    status without generating fabricated scores.
    """
    sample_df = pd.read_csv(sample_csv)
    tmpl_df = pd.read_csv(template_csv, keep_default_na=False)

    # Validate template integrity: unique IDs, blank/valid checks
    if tmpl_df["example_id"].duplicated().any():
        raise ValueError("Duplicate example_id entries found in annotation template.")

    a1 = tmpl_df["annotator_1_label"].astype(str).str.strip().str.upper()
    a2 = tmpl_df["annotator_2_label"].astype(str).str.strip().str.upper()
    adj = tmpl_df["adjudicated_label"].astype(str).str.strip().str.upper()

    valid_set = set(VALID_STANCE_LABELS)
    for col_name, series in [("annotator_1_label", a1), ("annotator_2_label", a2), ("adjudicated_label", adj)]:
        bad = [v for v in series.tolist() if v != "" and v not in valid_set]
        if bad:
            raise ValueError(f"Invalid label(s) in {col_name}: {bad[:5]}. Allowed: {VALID_STANCE_LABELS}.")

    n_total = int(len(tmpl_df))
    completed_adj_mask = adj.isin(valid_set)
    completed_a1_mask = a1.isin(valid_set)
    completed_a2_mask = a2.isin(valid_set)

    if int(completed_adj_mask.sum()) == 0:
        pending_doc = {
            "status": "NOT RUN — AWAITING HUMAN ANNOTATIONS",
            "fabricated_scores": False,
            "total_annotation_items": n_total,
            "completed_annotator_1_count": int(completed_a1_mask.sum()),
            "completed_annotator_2_count": int(completed_a2_mask.sum()),
            "completed_adjudicated_count": 0,
            "missing_adjudicated_count": n_total,
            "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "blocker": "Human reviewers have not yet populated adjudicated_label in annotation_template.csv.",
        }
        if results_json_out:
            with open(results_json_out, "w", encoding="utf-8") as f:
                json.dump(pending_doc, f, indent=2)
        if report_md_out:
            _write_stance_report_md(pending_doc, report_md_out)
        return pending_doc

    # Authentic human annotations exist -> join cleanly by example_id and evaluate
    merged = pd.merge(
        sample_df,
        tmpl_df[["example_id", "annotator_1_label", "annotator_2_label", "adjudicated_label"]],
        on="example_id",
        how="inner",
        validate="one_to_one",
    )

    merged["a1_clean"] = merged["annotator_1_label"].astype(str).str.strip().str.upper()
    merged["a2_clean"] = merged["annotator_2_label"].astype(str).str.strip().str.upper()
    merged["adj_clean"] = merged["adjudicated_label"].astype(str).str.strip().str.upper()

    # Inter-annotator agreement on rows where BOTH annotator_1 and annotator_2 provided valid labels
    both_mask = merged["a1_clean"].isin(valid_set) & merged["a2_clean"].isin(valid_set)
    iaa_block: Dict[str, Any] = {"paired_double_annotated_count": int(both_mask.sum())}
    if int(both_mask.sum()) > 0:
        y1 = merged.loc[both_mask, "a1_clean"].tolist()
        y2 = merged.loc[both_mask, "a2_clean"].tolist()
        raw_agree = float(np.mean([x == y for x, y in zip(y1, y2)]))
        # cohen_kappa_score requires >= 2 labels present across union or handles cleanly
        try:
            kappa = float(cohen_kappa_score(y1, y2, labels=list(VALID_STANCE_LABELS)))
            kappa_val = None if np.isnan(kappa) else round(kappa, 4)
        except Exception:
            kappa_val = None
        iaa_block["raw_agreement"] = round(raw_agree, 4)
        iaa_block["cohens_kappa"] = kappa_val
        iaa_block["disagreement_count"] = int(sum(x != y for x, y in zip(y1, y2)))
    else:
        iaa_block["raw_agreement"] = None
        iaa_block["cohens_kappa"] = None
        iaa_block["disagreement_count"] = None

    eval_df = merged[merged["adj_clean"].isin(valid_set)].copy().reset_index(drop=True)
    y_true = eval_df["adj_clean"].tolist()
    y_model = eval_df["model_predicted_stance"].astype(str).str.strip().str.upper().tolist()
    y_base = [sentiment_only_baseline_stance(s) for s in eval_df["sentiment_label"].tolist()]

    def _score_predictions(y_pred_list: Sequence[str]) -> Dict[str, Any]:
        acc = float(accuracy_score(y_true, y_pred_list))
        p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(
            y_true, y_pred_list, labels=list(VALID_STANCE_LABELS), average=None, zero_division=0
        )
        present_labels = [lbl for lbl, sup in zip(VALID_STANCE_LABELS, sup_c) if sup > 0]
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred_list, labels=present_labels, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred_list, labels=list(VALID_STANCE_LABELS))
        per_cls = {
            lbl: {
                "precision": round(float(p_c[i]), 4),
                "recall": round(float(r_c[i]), 4),
                "f1_score": round(float(f1_c[i]), 4),
                "support": int(sup_c[i]),
            }
            for i, lbl in enumerate(VALID_STANCE_LABELS)
        }
        zero_support_classes = [lbl for lbl, sup in zip(VALID_STANCE_LABELS, sup_c) if sup == 0]
        return {
            "evaluated_count": len(y_true),
            "accuracy": round(acc, 4),
            "macro_precision_present_classes": round(float(macro_p), 4),
            "macro_recall_present_classes": round(float(macro_r), 4),
            "macro_f1_present_classes": round(float(macro_f1), 4),
            "abstention_uncertain_rate": round(sum(1 for p in y_pred_list if p == "UNCERTAIN") / max(1, len(y_pred_list)), 4),
            "zero_support_classes": zero_support_classes,
            "per_class": per_cls,
            "confusion_matrix": {
                r: {c: int(cm[i, j]) for j, c in enumerate(VALID_STANCE_LABELS)}
                for i, r in enumerate(VALID_STANCE_LABELS)
            },
        }

    model_metrics = _score_predictions(y_model)
    base_metrics = _score_predictions(y_base)

    errors = []
    for i, row in eval_df.iterrows():
        if y_model[i] != y_true[i]:
            errors.append({
                "example_id": row["example_id"],
                "candidate_factor": row["candidate_factor"],
                "adjudicated_label": y_true[i],
                "model_prediction": y_model[i],
                "baseline_prediction": y_base[i],
                "evidence_text": row["evidence_text"],
            })

    out_doc = {
        "status": "EVALUATED_WITH_HUMAN_ANNOTATIONS",
        "fabricated_scores": False,
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_annotation_items": n_total,
        "completed_adjudicated_count": int(len(eval_df)),
        "missing_adjudicated_count": int(n_total - len(eval_df)),
        "inter_annotator_agreement": iaa_block,
        "factor_aware_stance_classifier": model_metrics,
        "sentiment_only_baseline": base_metrics,
        "representative_errors": errors[:15],
    }

    if cm_png_out:
        _plot_stance_cm(model_metrics["confusion_matrix"], cm_png_out, len(eval_df))
    if results_json_out:
        with open(results_json_out, "w", encoding="utf-8") as f:
            json.dump(out_doc, f, indent=2)
    if report_md_out:
        _write_stance_report_md(out_doc, report_md_out)

    return out_doc


def _plot_stance_cm(cm_dict: dict, out_path: str, n_eval: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mat = np.array([[cm_dict[r][c] for c in VALID_STANCE_LABELS] for r in VALID_STANCE_LABELS], dtype=int)
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    im = ax.imshow(mat, cmap="Greys", aspect="equal")
    short = ["SUPPORT", "CONTRAD", "NEUTRAL", "UNCERT"]
    ax.set_xticks(range(4))
    ax.set_xticklabels(short, fontsize=8.8)
    ax.set_yticks(range(4))
    ax.set_yticklabels(short, fontsize=8.8)
    ax.set_xlabel("Predicted stance", fontsize=9.5)
    ax.set_ylabel("Human adjudicated stance", fontsize=9.5)
    ax.set_title(f"Evidence Stance Confusion Matrix (N={n_eval})", fontsize=10.2, fontweight="bold", pad=10)
    thresh = max(1, mat.max()) * 0.55
    for i in range(4):
        for j in range(4):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10, fontweight="bold",
                    color="#FFFFFF" if v >= thresh else "#111827")
    fig.colorbar(im, ax=ax, fraction=0.044, pad=0.05)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _write_stance_report_md(doc: Dict[str, Any], out_path: str) -> None:
    if doc["status"] != "EVALUATED_WITH_HUMAN_ANNOTATIONS":
        md = "\n".join([
            "# Evidence-Stance Human Evaluation Report",
            "",
            f"**Status:** `{doc['status']}`",
            f"**Checked Timestamp:** `{doc['evaluated_at']}`",
            "",
            "## Preparation Completed",
            f"- **Total prepared items:** `{doc['total_annotation_items']}` real airline feedback items (`annotation_template.csv`).",
            f"- **Completed annotator_1 labels:** `{doc['completed_annotator_1_count']}`",
            f"- **Completed annotator_2 labels:** `{doc['completed_annotator_2_count']}`",
            f"- **Completed adjudicated labels:** `{doc['completed_adjudicated_count']}`",
            "",
            "## Scientific Integrity Disclosure",
            "- Human accuracy, precision, recall, Macro-F1, and Cohen's kappa are intentionally **NOT RUN** because no human reviewers have labeled `annotation_template.csv` yet.",
            "- Model-predicted labels are stored separately in `annotation_sample.csv` and stripped from `annotation_template.csv` to eliminate anchoring bias during review.",
            "- Once two human reviewers populate `annotator_1_label`, `annotator_2_label`, and `adjudicated_label`, re-run `python experiments/enhanced_validation/evidence_stance/stance_evaluation.py` to generate empirical evaluation metrics and `stance_confusion_matrix.png`.",
            "",
        ])
    else:
        m = doc["factor_aware_stance_classifier"]
        b = doc["sentiment_only_baseline"]
        iaa = doc["inter_annotator_agreement"]
        lines = [
            "# Evidence-Stance Human Evaluation Report",
            "",
            f"**Status:** `{doc['status']}`",
            f"**Evaluated Count:** `{doc['completed_adjudicated_count']}` / `{doc['total_annotation_items']}`",
            f"**Inter-Annotator Agreement:** Raw `{iaa['raw_agreement']}`, Cohen's kappa `{iaa['cohens_kappa']}` (`N = {iaa['paired_double_annotated_count']}`)",
            "",
            "| Method | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Uncertain Rate |",
            "|---|---:|---:|---:|---:|---:|",
            f"| **Factor-Aware EvidenceRetriever** | {m['accuracy']:.4f} | {m['macro_precision_present_classes']:.4f} | {m['macro_recall_present_classes']:.4f} | {m['macro_f1_present_classes']:.4f} | {m['abstention_uncertain_rate']:.4f} |",
            f"| **Sentiment-Only Baseline** | {b['accuracy']:.4f} | {b['macro_precision_present_classes']:.4f} | {b['macro_recall_present_classes']:.4f} | {b['macro_f1_present_classes']:.4f} | {b['abstention_uncertain_rate']:.4f} |",
            "",
        ]
        if m["zero_support_classes"]:
            lines.append(f"- **Zero-support classes disclosed:** `{m['zero_support_classes']}`")
        md = "\n".join(lines)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)


def main():
    parser = argparse.ArgumentParser(description="Prepare or evaluate human-labeled evidence stance dataset.")
    parser.add_argument("--prepare", action="store_true", help="Sample ~100 real items and generate blank annotation_template.csv.")
    parser.add_argument("--size", type=int, default=100, help="Target sample count for --prepare.")
    args = parser.parse_args()

    if args.prepare:
        manifest = prepare_annotation_dataset(target_size=args.size)
        print(f"Prepared {manifest['total_sampled_examples']} real evidence annotation items across {manifest['unique_issues_covered']} issues.")

    res = evaluate_completed_annotations()
    print(f"Stance Evaluation Status: {res['status']} (adjudicated={res['completed_adjudicated_count']}/{res['total_annotation_items']})")


if __name__ == "__main__":
    main()

"""
External Clustering Validation Against Annotated Airline `negativereason` Categories.

Evaluates:
1. Held-out protocol: fit clustering representations & centroids strictly on training split,
   assign held-out evaluation samples to nearest centroids, and score NMI & ARI ONLY on held-out records.
2. Separate transductive full-corpus protocol (documented explicitly for comparison with original
   full-sample reporting without conflating protocols).
3. Sensitivity check comparing substantive complaint categories (9 classes, excluding 'Can\'t Tell')
   vs all 10 annotated classes.
4. Fair representation comparison: TF-IDF (1500d) + K-Means vs Raw SBERT (384d) + K-Means vs
   Proposed SBERT + SVD(10d) + K-Means, explicitly documenting non-identical feature geometries.
"""

import logging
from typing import Dict, List, Optional, Sequence, Any
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    homogeneity_score,
    completeness_score,
    v_measure_score,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

logger = logging.getLogger(__name__)


def _contingency_table(true_labels: Sequence[str], pred_labels: Sequence[int]) -> Dict[str, Any]:
    df_tmp = pd.DataFrame({"reason": list(true_labels), "cluster": list(pred_labels)})
    ct = pd.crosstab(df_tmp["reason"], df_tmp["cluster"])
    reasons = [str(r) for r in ct.index.tolist()]
    clusters = [int(c) for c in ct.columns.tolist()]
    matrix = [[int(ct.loc[r, c]) for c in clusters] for r in reasons]

    per_reason_dominant = {}
    for r in reasons:
        row = ct.loc[r]
        tot = int(row.sum())
        dom_cluster = int(row.idxmax())
        dom_count = int(row.max())
        per_reason_dominant[r] = {
            "total_records": tot,
            "dominant_cluster_id": dom_cluster,
            "dominant_cluster_count": dom_count,
            "dominant_cluster_share": round(dom_count / max(1, tot), 4),
        }

    return {
        "reasons": reasons,
        "clusters": clusters,
        "matrix": matrix,
        "per_reason_distribution": per_reason_dominant,
    }


def _safe_internal_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    metric_space_label: str,
    random_seed: int = 42,
    sample_size: Optional[int] = None,
) -> Dict[str, Any]:
    unique = set(labels.tolist() if isinstance(labels, np.ndarray) else labels)
    n = len(labels)
    if len(unique) <= 1 or len(unique) >= n:
        return {
            "metric_feature_space": metric_space_label,
            "silhouette_score": None,
            "davies_bouldin_index": None,
            "calinski_harabasz_index": None,
        }
    use_sub = sample_size is not None and sample_size < n
    sil = float(
        silhouette_score(
            features,
            labels,
            sample_size=sample_size if use_sub else None,
            random_state=random_seed if use_sub else None,
        )
    )
    db = float(davies_bouldin_score(features, labels))
    ch = float(calinski_harabasz_score(features, labels))
    return {
        "metric_feature_space": metric_space_label,
        "silhouette_score": round(sil, 4),
        "davies_bouldin_index": round(db, 4),
        "calinski_harabasz_index": round(ch, 2),
        "silhouette_subsampled": bool(use_sub),
    }


def _evaluate_three_representations_split(
    train_texts: List[str],
    eval_texts: List[str],
    train_embeddings: np.ndarray,
    eval_embeddings: np.ndarray,
    eval_reasons: List[str],
    eval_ids: List[Any],
    k: int,
    random_seed: int = 42,
    reduction_dims: int = 10,
) -> Dict[str, Any]:
    """
    Fits all 3 clustering representations on train ONLY, predicts cluster IDs on held-out eval,
    and evaluates NMI / ARI strictly against held-out `eval_reasons` aligned by `eval_ids`.
    """
    assert len(eval_texts) == len(eval_embeddings) == len(eval_reasons) == len(eval_ids)
    n_eval = len(eval_reasons)

    # 1. TF-IDF (1500d) + K-Means (fit vectorizer & KMeans strictly on train)
    tfidf = TfidfVectorizer(max_features=1500, stop_words="english")
    X_train_tfidf = tfidf.fit_transform(train_texts).toarray()
    X_eval_tfidf = tfidf.transform(eval_texts).toarray()
    km_tfidf = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
    km_tfidf.fit(X_train_tfidf)
    pred_eval_tfidf = km_tfidf.predict(X_eval_tfidf)

    res_tfidf = {
        "method": "TF-IDF (1500d) + K-Means",
        "k": k,
        "n_eval": n_eval,
        "nmi": round(float(normalized_mutual_info_score(eval_reasons, pred_eval_tfidf)), 4),
        "ari": round(float(adjusted_rand_score(eval_reasons, pred_eval_tfidf)), 4),
        "homogeneity": round(float(homogeneity_score(eval_reasons, pred_eval_tfidf)), 4),
        "completeness": round(float(completeness_score(eval_reasons, pred_eval_tfidf)), 4),
        "v_measure": round(float(v_measure_score(eval_reasons, pred_eval_tfidf)), 4),
        "internal_eval_metrics": _safe_internal_metrics(X_eval_tfidf, pred_eval_tfidf, "tfidf_1500d", random_seed),
    }

    # 2. Raw SBERT (384d) + K-Means (fit KMeans strictly on train embeddings)
    km_sbert = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
    km_sbert.fit(train_embeddings)
    pred_eval_sbert = km_sbert.predict(eval_embeddings)

    res_sbert = {
        "method": "Raw SBERT (384d) + K-Means",
        "k": k,
        "n_eval": n_eval,
        "nmi": round(float(normalized_mutual_info_score(eval_reasons, pred_eval_sbert)), 4),
        "ari": round(float(adjusted_rand_score(eval_reasons, pred_eval_sbert)), 4),
        "homogeneity": round(float(homogeneity_score(eval_reasons, pred_eval_sbert)), 4),
        "completeness": round(float(completeness_score(eval_reasons, pred_eval_sbert)), 4),
        "v_measure": round(float(v_measure_score(eval_reasons, pred_eval_sbert)), 4),
        "internal_eval_metrics": _safe_internal_metrics(eval_embeddings, pred_eval_sbert, "sbert_384d_normalized", random_seed),
    }

    # 3. Proposed: SBERT + TruncatedSVD(10d) + K-Means (fit SVD + KMeans strictly on train)
    svd = TruncatedSVD(n_components=reduction_dims, random_state=random_seed)
    X_train_svd = svd.fit_transform(train_embeddings)
    X_eval_svd = svd.transform(eval_embeddings)
    km_svd = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
    km_svd.fit(X_train_svd)
    pred_eval_svd = km_svd.predict(X_eval_svd)

    res_svd = {
        "method": f"SBERT + SVD-{reduction_dims}d + K-Means (Proposed)",
        "k": k,
        "n_eval": n_eval,
        "nmi": round(float(normalized_mutual_info_score(eval_reasons, pred_eval_svd)), 4),
        "ari": round(float(adjusted_rand_score(eval_reasons, pred_eval_svd)), 4),
        "homogeneity": round(float(homogeneity_score(eval_reasons, pred_eval_svd)), 4),
        "completeness": round(float(completeness_score(eval_reasons, pred_eval_svd)), 4),
        "v_measure": round(float(v_measure_score(eval_reasons, pred_eval_svd)), 4),
        "internal_eval_metrics": _safe_internal_metrics(eval_embeddings, pred_eval_svd, "sbert_384d_normalized", random_seed),
        "contingency_table": _contingency_table(eval_reasons, pred_eval_svd),
    }

    return {
        "k": k,
        "protocol": "held_out_eval_from_train_fit",
        "eval_record_ids": [int(x) if isinstance(x, (int, np.integer)) else str(x) for x in eval_ids],
        "models": {
            "tfidf_kmeans": res_tfidf,
            "sbert_raw_kmeans": res_sbert,
            "sbert_svd_kmeans": res_svd,
        },
    }


def _evaluate_three_representations_transductive(
    texts: List[str],
    embeddings: np.ndarray,
    reasons: List[str],
    k: int,
    random_seed: int = 42,
    reduction_dims: int = 10,
    silhouette_sample_size: Optional[int] = 3000,
) -> Dict[str, Any]:
    """
    Transductive full-sample protocol (fits unsupervised models on full corpus text/embeddings without
    labels, then scores external NMI/ARI against `reasons`) reported separately from held-out split.
    """
    n_total = len(reasons)

    tfidf = TfidfVectorizer(max_features=1500, stop_words="english")
    X_tfidf = tfidf.fit_transform(texts).toarray()
    labels_tfidf = KMeans(n_clusters=k, random_state=random_seed, n_init=10).fit_predict(X_tfidf)

    labels_sbert = KMeans(n_clusters=k, random_state=random_seed, n_init=10).fit_predict(embeddings)

    X_svd = TruncatedSVD(n_components=reduction_dims, random_state=random_seed).fit_transform(embeddings)
    labels_svd = KMeans(n_clusters=k, random_state=random_seed, n_init=10).fit_predict(X_svd)

    return {
        "k": k,
        "protocol": "transductive_full_corpus",
        "n_total": n_total,
        "models": {
            "tfidf_kmeans": {
                "nmi": round(float(normalized_mutual_info_score(reasons, labels_tfidf)), 4),
                "ari": round(float(adjusted_rand_score(reasons, labels_tfidf)), 4),
                "internal_metrics": _safe_internal_metrics(X_tfidf, labels_tfidf, "tfidf_1500d", random_seed, silhouette_sample_size),
            },
            "sbert_raw_kmeans": {
                "nmi": round(float(normalized_mutual_info_score(reasons, labels_sbert)), 4),
                "ari": round(float(adjusted_rand_score(reasons, labels_sbert)), 4),
                "internal_metrics": _safe_internal_metrics(embeddings, labels_sbert, "sbert_384d_normalized", random_seed, silhouette_sample_size),
            },
            "sbert_svd_kmeans": {
                "nmi": round(float(normalized_mutual_info_score(reasons, labels_svd)), 4),
                "ari": round(float(adjusted_rand_score(reasons, labels_svd)), 4),
                "internal_metrics": _safe_internal_metrics(embeddings, labels_svd, "sbert_384d_normalized", random_seed, silhouette_sample_size),
                "contingency_table": _contingency_table(reasons, labels_svd),
            },
        },
    }


def run_external_validation(
    dataset_bundle: Dict[str, Any],
    embeddings: np.ndarray,
    selected_k: int,
    reference_k: int = 6,
    random_seed: int = 42,
    reduction_dims: int = 10,
    embeddings_all_annotated: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Runs complete external validation against `negativereason` under both:
    - Held-out evaluation (primary unbiased validation) at `reference_k` (K=6) and `selected_k`.
    - Separate transductive full-corpus check + class-imbalance / Can\'t Tell sensitivity.
    """
    df = dataset_bundle["df"]
    train_idx = dataset_bundle["train_indices"]
    eval_idx = dataset_bundle["eval_indices"]

    train_texts = df.iloc[train_idx]["clean_text"].tolist()
    eval_texts = df.iloc[eval_idx]["clean_text"].tolist()
    eval_reasons = df.iloc[eval_idx]["negativereason_clean"].tolist()
    eval_ids = df.iloc[eval_idx]["tweet_id"].tolist()

    train_emb = embeddings[train_idx]
    eval_emb = embeddings[eval_idx]

    ks_to_evaluate = [reference_k]
    if selected_k != reference_k:
        ks_to_evaluate.append(selected_k)

    held_out_by_k: Dict[str, Any] = {}
    transductive_by_k: Dict[str, Any] = {}
    all_texts = df["clean_text"].tolist()
    all_reasons = df["negativereason_clean"].tolist()

    for k in ks_to_evaluate:
        held_out_by_k[str(k)] = _evaluate_three_representations_split(
            train_texts=train_texts,
            eval_texts=eval_texts,
            train_embeddings=train_emb,
            eval_embeddings=eval_emb,
            eval_reasons=eval_reasons,
            eval_ids=eval_ids,
            k=k,
            random_seed=random_seed,
            reduction_dims=reduction_dims,
        )
        transductive_by_k[str(k)] = _evaluate_three_representations_transductive(
            texts=all_texts,
            embeddings=embeddings,
            reasons=all_reasons,
            k=k,
            random_seed=random_seed,
            reduction_dims=reduction_dims,
        )

    # Also compute held-out NMI/ARI sensitivity if 'Can't Tell' is included (10 classes) when embeddings are provided
    sensitivity_including_cant_tell = None
    if embeddings_all_annotated is not None and "df_all_annotated" in dataset_bundle:
        from sklearn.model_selection import train_test_split
        df_all = dataset_bundle["df_all_annotated"]
        idx_all = np.arange(len(df_all))
        tr_a, ev_a = train_test_split(
            idx_all, test_size=0.20, random_state=random_seed, stratify=df_all["negativereason_clean"].values
        )
        tr_a = np.sort(tr_a)
        ev_a = np.sort(ev_a)
        sensitivity_including_cant_tell = _evaluate_three_representations_split(
            train_texts=df_all.iloc[tr_a]["clean_text"].tolist(),
            eval_texts=df_all.iloc[ev_a]["clean_text"].tolist(),
            train_embeddings=embeddings_all_annotated[tr_a],
            eval_embeddings=embeddings_all_annotated[ev_a],
            eval_reasons=df_all.iloc[ev_a]["negativereason_clean"].tolist(),
            eval_ids=df_all.iloc[ev_a]["tweet_id"].tolist(),
            k=reference_k,
            random_seed=random_seed,
            reduction_dims=reduction_dims,
        )

    return {
        "dataset_audit": dataset_bundle["audit"],
        "reference_k": reference_k,
        "selected_k_from_train_internal": selected_k,
        "random_seed": random_seed,
        "geometry_disclosure": (
            "TF-IDF internal metrics are evaluated in 1,500-D TF-IDF space, whereas Raw SBERT and "
            "SBERT + SVD-10d internal metrics are evaluated in shared 384-D normalized SBERT space. "
            "External NMI/ARI compare cluster assignments against annotated `negativereason` labels "
            "on the identical held-out tweet_id population."
        ),
        "held_out_evaluation": held_out_by_k,
        "transductive_full_corpus": transductive_by_k,
        "sensitivity_including_cant_tell_k6": sensitivity_including_cant_tell,
    }

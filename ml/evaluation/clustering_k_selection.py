"""
Enhanced Semantic Clustering Validation: K-Selection & Partition Stability.

Investigates:
1. External complaint-category dataset preparation from data/raw/airline_customer_feedback.csv
   with strict anti-leakage boundaries (negativereason is NEVER passed into unsupervised fitting).
2. Internal cluster-validity sweep over K = 4..12 using VoiceMiner's SBERT + TruncatedSVD + K-Means.
3. Multi-seed stability analysis (SEEDS = [21, 42, 123]) via pairwise Adjusted Rand Index (ARI).
"""

import os
import time
import json
import hashlib
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)

from ml.preprocessing.text_cleaner import TextPreprocessor

logger = logging.getLogger(__name__)


def get_embedding_cache_signature(
    model_name: str,
    texts: Sequence[str],
    preprocessing_signature: str = "TextPreprocessor(min_words=3,clean)",
    embedding_config: Optional[Dict[str, Any]] = None,
    model_revision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes a deterministic cryptographic SHA-256 dataset & model signature across all
    ordered cleaned input texts (not merely boundary IDs), preprocessing version,
    embedding configuration, and model identifier.
    """
    cfg = embedding_config if embedding_config is not None else {"normalize_embeddings": True}
    cfg_json = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    rev_str = str(model_revision) if model_revision else "unspecified"

    text_hasher = hashlib.sha256()
    text_hasher.update(f"count={len(texts)}|prep={preprocessing_signature}\n".encode("utf-8"))
    for idx, txt in enumerate(texts):
        line = f"{idx}:{txt}\n".encode("utf-8")
        text_hasher.update(line)
    dataset_hash = text_hasher.hexdigest()

    composite_payload = json.dumps(
        {
            "model_name": str(model_name),
            "model_revision": rev_str,
            "dataset_hash": dataset_hash,
            "record_count": int(len(texts)),
            "preprocessing_signature": str(preprocessing_signature),
            "embedding_config": json.loads(cfg_json),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    signature_hash = hashlib.sha256(composite_payload.encode("utf-8")).hexdigest()

    return {
        "model_name": str(model_name),
        "model_revision": rev_str,
        "dataset_hash": dataset_hash,
        "record_count": int(len(texts)),
        "preprocessing_signature": str(preprocessing_signature),
        "embedding_config": cfg_json,
        "signature": signature_hash,
    }


def encode_with_matrix_cache(
    embedder,
    texts: List[str],
    cache_path: str,
    dataset_signature: str = "",
    batch_size: int = 64,
    preprocessing_signature: str = "TextPreprocessor(min_words=3,clean)",
    embedding_config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Encodes texts into dense normalized SBERT vectors, caching the matrix with full SHA-256
    dataset, preprocessing, and model provenance metadata. Recomputes automatically whenever
    any intermediate text, model identifier, or preprocessing signature changes.
    """
    model_name = str(getattr(embedder, "model_name", "all-MiniLM-L6-v2"))
    model_revision = getattr(embedder, "model_revision", None)
    expected_dim = getattr(embedder, "embedding_dim", None)
    cfg = dict(embedding_config) if embedding_config is not None else {
        "batch_size_default": 64,
        "normalize_embeddings": True,
    }
    prov = get_embedding_cache_signature(
        model_name=model_name,
        texts=texts,
        preprocessing_signature=preprocessing_signature,
        embedding_config=cfg,
        model_revision=model_revision,
    )

    if os.path.exists(cache_path):
        try:
            with np.load(cache_path, allow_pickle=False) as loaded:
                required_keys = {
                    "embeddings",
                    "signature",
                    "dataset_hash",
                    "model_name",
                    "record_count",
                    "embedding_dimension",
                    "preprocessing_signature",
                }
                if required_keys.issubset(set(loaded.files)):
                    emb_cached = loaded["embeddings"]
                    sig_ok = str(loaded["signature"]) == prov["signature"]
                    dhash_ok = str(loaded["dataset_hash"]) == prov["dataset_hash"]
                    model_ok = str(loaded["model_name"]) == prov["model_name"]
                    prep_ok = str(loaded["preprocessing_signature"]) == prov["preprocessing_signature"]
                    cnt_ok = int(loaded["record_count"]) == len(texts)
                    dim_meta = int(loaded["embedding_dimension"])
                    shape_ok = (
                        emb_cached.ndim == 2
                        and emb_cached.shape[0] == len(texts)
                        and emb_cached.shape[1] == dim_meta
                        and (expected_dim is None or dim_meta == int(expected_dim))
                    )
                    if sig_ok and dhash_ok and model_ok and prep_ok and cnt_ok and shape_ok:
                        logger.info("Loaded verified SBERT matrix cache from %s (%d x %d).", cache_path, *emb_cached.shape)
                        return emb_cached.astype(np.float32), True
                    logger.info("Cache provenance mismatch for %s; recomputing embeddings.", cache_path)
                else:
                    logger.info("Legacy cache format missing provenance metadata at %s; recomputing embeddings.", cache_path)
        except Exception as e:
            logger.warning("Failed to load matrix cache %s (%s); recomputing embeddings.", cache_path, e)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    embeddings = embedder.encode(texts, batch_size=batch_size, show_progress_bar=False, use_cache=False)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    emb_dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else 0
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    tmp_path = cache_path + ".tmp.npz"
    np.savez_compressed(
        tmp_path,
        embeddings=embeddings,
        signature=np.array(prov["signature"]),
        dataset_hash=np.array(prov["dataset_hash"]),
        model_name=np.array(prov["model_name"]),
        model_revision=np.array(prov["model_revision"]),
        record_count=np.array(prov["record_count"], dtype=np.int64),
        embedding_dimension=np.array(emb_dim, dtype=np.int64),
        preprocessing_signature=np.array(prov["preprocessing_signature"]),
        embedding_config=np.array(prov["embedding_config"]),
        dataset_label=np.array(str(dataset_signature)),
        creation_timestamp=np.array(created_at),
    )
    os.replace(tmp_path, cache_path)
    logger.info("Saved verified SBERT matrix cache with SHA-256 provenance to %s.", cache_path)
    return embeddings, False


def prepare_external_clustering_dataset(
    csv_path: str = "data/raw/airline_customer_feedback.csv",
    min_word_count: int = 3,
    include_cant_tell: bool = False,
    test_size: float = 0.20,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Prepares deduplicated negative-sentiment airline records annotated with `negativereason`.
    Strictly separates feedback text (model input) from `negativereason` (external evaluation only).
    """
    raw_df = pd.read_csv(csv_path)
    n_raw = int(len(raw_df))

    # 1. Deduplicate exact tweet_id rows
    df_id = raw_df.drop_duplicates(subset=["tweet_id"], keep="first").copy()
    n_after_id_dedup = int(len(df_id))
    removed_dup_id = n_raw - n_after_id_dedup

    # 2. Keep negative sentiment with non-null negativereason
    df_neg = df_id[df_id["airline_sentiment"].astype(str).str.lower().str.strip() == "negative"].copy()
    n_negative_sentiment = int(len(df_neg))

    df_neg["negativereason_clean"] = df_neg["negativereason"].where(df_neg["negativereason"].notna(), "").astype(str).str.strip()
    df_reason = df_neg[df_neg["negativereason_clean"] != ""].copy()
    removed_missing_reason = n_negative_sentiment - int(len(df_reason))

    # 3. Apply VoiceMiner preprocessing consistently
    preprocessor = TextPreprocessor(min_words=min_word_count)
    df_reason["clean_text"] = df_reason["text"].apply(preprocessor.clean)
    df_reason["normalized_text"] = df_reason["text"].apply(preprocessor.normalize_for_lexical)
    df_reason["word_count"] = df_reason["clean_text"].apply(lambda x: len(x.split()))

    df_valid_text = df_reason[df_reason["word_count"] >= min_word_count].copy()
    removed_short_or_empty_text = int(len(df_reason)) - int(len(df_valid_text))

    # 4. Deduplicate near-identical normalized texts before splitting to avoid train/eval leakage
    df_dedup_text = df_valid_text.drop_duplicates(subset=["normalized_text"], keep="first").copy()
    removed_dup_text = int(len(df_valid_text)) - int(len(df_dedup_text))

    # Track optional Can't Tell ambiguity category cleanly
    cant_tell_count = int((df_dedup_text["negativereason_clean"] == "Can't Tell").sum())
    all_reasons_counts = {str(k): int(v) for k, v in df_dedup_text["negativereason_clean"].value_counts().items()}

    if not include_cant_tell:
        df_final = df_dedup_text[df_dedup_text["negativereason_clean"] != "Can't Tell"].copy()
    else:
        df_final = df_dedup_text.copy()

    df_final = df_final.reset_index(drop=True)
    substantive_counts = {str(k): int(v) for k, v in df_final["negativereason_clean"].value_counts().items()}

    # 5. Create stratified train / held-out evaluation split (preserving exact IDs & labels)
    indices = np.arange(len(df_final))
    train_idx, eval_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=df_final["negativereason_clean"].values,
    )
    train_idx = np.sort(train_idx)
    eval_idx = np.sort(eval_idx)

    audit = {
        "dataset_path": csv_path,
        "raw_records_total": n_raw,
        "removed_duplicate_tweet_id": removed_dup_id,
        "unique_id_records": n_after_id_dedup,
        "negative_sentiment_records": n_negative_sentiment,
        "removed_missing_negativereason": removed_missing_reason,
        "removed_empty_or_short_text": removed_short_or_empty_text,
        "removed_duplicate_normalized_text": removed_dup_text,
        "all_valid_annotated_negative_count": int(len(df_dedup_text)),
        "cant_tell_excluded_count": cant_tell_count if not include_cant_tell else 0,
        "include_cant_tell": include_cant_tell,
        "final_evaluated_records": int(len(df_final)),
        "num_complaint_categories": len(substantive_counts),
        "category_counts_including_cant_tell": all_reasons_counts,
        "category_counts_final": substantive_counts,
        "train_count": int(len(train_idx)),
        "eval_count": int(len(eval_idx)),
        "random_seed": random_seed,
        "test_size": test_size,
    }

    return {
        "df": df_final,
        "df_all_annotated": df_dedup_text.reset_index(drop=True),
        "train_indices": train_idx.tolist(),
        "eval_indices": eval_idx.tolist(),
        "audit": audit,
    }


def evaluate_k_range(
    embeddings: np.ndarray,
    k_values: Sequence[int] = tuple(range(4, 13)),
    reduction_dims: Optional[int] = 10,
    random_seed: int = 42,
    silhouette_sample_size: Optional[int] = None,
    min_cluster_fraction: float = 0.03,
) -> Dict[str, Any]:
    """
    Evaluates K-Means over k_values on unsupervised embeddings ONLY (never touches labels).
    K-Means is fitted in TruncatedSVD-reduced space (if enabled) while internal cluster-validity
    metrics are evaluated consistently in the 384-D normalized SBERT metric space.
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    n_samples, n_dims = emb.shape
    if n_samples < 3:
        raise ValueError(f"Need at least 3 samples for clustering K-selection, got {n_samples}.")

    # Optional TruncatedSVD reduction fitted strictly on provided (training) embeddings
    if reduction_dims is not None and reduction_dims > 0 and n_dims > reduction_dims and n_samples > reduction_dims:
        reducer = TruncatedSVD(n_components=reduction_dims, random_state=random_seed)
        cluster_features = reducer.fit_transform(emb)
        explained_var = float(np.sum(reducer.explained_variance_ratio_))
        clustering_space_desc = f"truncated_svd_{reduction_dims}d"
    else:
        reducer = None
        cluster_features = emb
        explained_var = 1.0
        clustering_space_desc = f"raw_{n_dims}d"

    per_k_results: List[Dict[str, Any]] = []
    skipped_invalid_k: List[Dict[str, Any]] = []

    for raw_k in k_values:
        if not isinstance(raw_k, (int, np.integer)) or int(raw_k) < 2 or int(raw_k) >= n_samples:
            skipped_invalid_k.append({"k": raw_k, "reason": f"Invalid k={raw_k} for n_samples={n_samples}"})
            continue
        k = int(raw_k)

        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, random_state=random_seed, n_init=10)
        labels = km.fit_predict(cluster_features)
        runtime_sec = round(time.perf_counter() - t0, 4)

        unique, counts = np.unique(labels, return_counts=True)
        size_map = {int(u): int(c) for u, c in zip(unique, counts)}
        sizes = list(size_map.values())
        min_sz = int(min(sizes))
        max_sz = int(max(sizes))

        # Internal validity in consistent 384-D SBERT space
        if len(unique) <= 1 or len(unique) >= n_samples:
            sil, db, ch = None, None, None
            sil_subsampled = False
        else:
            use_sub = silhouette_sample_size is not None and silhouette_sample_size < n_samples
            sil = float(
                silhouette_score(
                    emb,
                    labels,
                    sample_size=silhouette_sample_size if use_sub else None,
                    random_state=random_seed if use_sub else None,
                )
            )
            db = float(davies_bouldin_score(emb, labels))
            ch = float(calinski_harabasz_score(emb, labels))
            sil_subsampled = bool(use_sub)

        per_k_results.append({
            "k": k,
            "silhouette_score": round(sil, 4) if sil is not None else None,
            "davies_bouldin_index": round(db, 4) if db is not None else None,
            "calinski_harabasz_index": round(ch, 2) if ch is not None else None,
            "kmeans_inertia_cluster_space": round(float(km.inertia_), 2),
            "min_cluster_size": min_sz,
            "max_cluster_size": max_sz,
            "min_cluster_fraction": round(min_sz / n_samples, 4),
            "size_balance_ratio": round(min_sz / max(1, max_sz), 4),
            "cluster_sizes": size_map,
            "runtime_seconds": runtime_sec,
            "silhouette_subsampled": sil_subsampled,
            "silhouette_sample_size": silhouette_sample_size if sil_subsampled else n_samples,
        })

    if not per_k_results:
        raise ValueError("No valid K values remained to evaluate.")

    # Unbiased K selection strictly from training internal metrics + balance constraint (never uses external labels)
    min_allowed = max(2, int(min_cluster_fraction * n_samples))
    eligible = [r for r in per_k_results if r["min_cluster_size"] >= min_allowed and r["silhouette_score"] is not None]
    pool = eligible if eligible else [r for r in per_k_results if r["silhouette_score"] is not None]

    # Normalized internal composite score: 0.40 * Sil_norm + 0.35 * invDB_norm + 0.25 * CH_norm
    def _norm(vals: List[float], higher_better: bool = True) -> List[float]:
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-12:
            return [1.0 for _ in vals]
        if higher_better:
            return [(v - lo) / (hi - lo) for v in vals]
        return [(hi - v) / (hi - lo) for v in vals]

    sils = _norm([r["silhouette_score"] for r in pool], True)
    dbs = _norm([r["davies_bouldin_index"] for r in pool], False)
    chs = _norm([r["calinski_harabasz_index"] for r in pool], True)

    best_idx = 0
    best_composite = -1.0
    for idx, r in enumerate(pool):
        comp = round(0.40 * sils[idx] + 0.35 * dbs[idx] + 0.25 * chs[idx], 4)
        r["internal_composite_score"] = comp
        if comp > best_composite:
            best_composite = comp
            best_idx = idx

    best_sil_entry = max(pool, key=lambda r: r["silhouette_score"])
    best_db_entry = min(pool, key=lambda r: r["davies_bouldin_index"])
    best_ch_entry = max(pool, key=lambda r: r["calinski_harabasz_index"])
    recommended_k = int(pool[best_idx]["k"])

    return {
        "n_samples": n_samples,
        "embedding_dims": n_dims,
        "clustering_space": clustering_space_desc,
        "metric_evaluation_space": f"sbert_{n_dims}d_normalized",
        "svd_explained_variance_ratio": round(explained_var, 4),
        "random_seed": random_seed,
        "k_values_evaluated": [r["k"] for r in per_k_results],
        "skipped_invalid_k": skipped_invalid_k,
        "selection_rule": (
            f"Unsupervised internal composite (0.40*norm(Silhouette) + 0.35*norm(1/DB) + 0.25*norm(CH)) "
            f"among K with min_cluster_size >= {min_allowed} ({min_cluster_fraction*100:.1f}% of train)."
        ),
        "best_k_by_silhouette": int(best_sil_entry["k"]),
        "best_k_by_davies_bouldin": int(best_db_entry["k"]),
        "best_k_by_calinski_harabasz": int(best_ch_entry["k"]),
        "recommended_k": recommended_k,
        "per_k": per_k_results,
    }


def evaluate_clustering_stability(
    embeddings: np.ndarray,
    k_values: Sequence[int] = (6,),
    seeds: Sequence[int] = (21, 42, 123),
    reduction_dims: Optional[int] = 10,
    silhouette_sample_size: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Measures partition consistency across multiple random seeds via pairwise Adjusted Rand Index (ARI)
    and variance of internal cluster validity metrics.
    """
    emb = np.asarray(embeddings, dtype=np.float32)
    n_samples, n_dims = emb.shape
    seeds = [int(s) for s in seeds]

    # Fit TruncatedSVD once with canonical seed=42 (SVD uses deterministic randomized solver when seeded)
    # Wait: test full pipeline seed variation including SVD + KMeans per seed!
    stability_by_k: Dict[str, Any] = {}

    for k in k_values:
        k_int = int(k)
        if k_int < 2 or k_int >= n_samples:
            continue

        partitions: Dict[int, np.ndarray] = {}
        sils: List[float] = []
        dbs: List[float] = []
        chs: List[float] = []

        for seed in seeds:
            if reduction_dims is not None and reduction_dims > 0 and n_dims > reduction_dims and n_samples > reduction_dims:
                red = TruncatedSVD(n_components=reduction_dims, random_state=seed)
                feats = red.fit_transform(emb)
            else:
                feats = emb

            km = KMeans(n_clusters=k_int, random_state=seed, n_init=10)
            labels = km.fit_predict(feats)
            partitions[seed] = labels

            use_sub = silhouette_sample_size is not None and silhouette_sample_size < n_samples
            sils.append(
                float(
                    silhouette_score(
                        emb,
                        labels,
                        sample_size=silhouette_sample_size if use_sub else None,
                        random_state=seed if use_sub else None,
                    )
                )
            )
            dbs.append(float(davies_bouldin_score(emb, labels)))
            chs.append(float(calinski_harabasz_score(emb, labels)))

        pairwise_aris: List[Dict[str, Any]] = []
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                s1, s2 = seeds[i], seeds[j]
                ari_val = float(adjusted_rand_score(partitions[s1], partitions[s2]))
                pairwise_aris.append({"seed_a": s1, "seed_b": s2, "ari": round(ari_val, 4)})

        ari_vals = [p["ari"] for p in pairwise_aris]
        stability_by_k[str(k_int)] = {
            "k": k_int,
            "seeds": seeds,
            "n_samples": n_samples,
            "pairwise_ari": pairwise_aris,
            "mean_pairwise_ari": round(float(np.mean(ari_vals)), 4) if ari_vals else None,
            "std_pairwise_ari": round(float(np.std(ari_vals)), 4) if ari_vals else None,
            "min_pairwise_ari": round(float(np.min(ari_vals)), 4) if ari_vals else None,
            "silhouette_mean": round(float(np.mean(sils)), 4),
            "silhouette_std": round(float(np.std(sils)), 4),
            "davies_bouldin_mean": round(float(np.mean(dbs)), 4),
            "davies_bouldin_std": round(float(np.std(dbs)), 4),
            "calinski_harabasz_mean": round(float(np.mean(chs)), 2),
            "calinski_harabasz_std": round(float(np.std(chs)), 2),
        }

    return {
        "n_samples": n_samples,
        "seeds": seeds,
        "reduction_dims": reduction_dims,
        "stability_by_k": stability_by_k,
    }

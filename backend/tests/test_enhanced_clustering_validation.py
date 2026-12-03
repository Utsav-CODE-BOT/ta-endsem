"""
Automated Unit and Regression Tests for Phase 2 Clustering Validation:
K-selection, anti-leakage guarantees, external NMI/ARI alignment, invalid K safety,
and multi-seed partition stability.
"""

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.clustering_k_selection import (
    get_embedding_cache_signature,
    encode_with_matrix_cache,
    prepare_external_clustering_dataset,
    evaluate_k_range,
    evaluate_clustering_stability,
)
from ml.evaluation.clustering_external_validation import run_external_validation


def _synthetic_clustering_bundle(n_samples: int = 120, seed: int = 42):
    rng = np.random.default_rng(seed)
    reasons_pool = ["Late Flight", "Lost Luggage", "Customer Service Issue"]
    vocab = [
        ["delayed", "hours", "late", "schedule", "missed", "connection"],
        ["lost", "baggage", "suitcase", "claim", "luggage", "missing"],
        ["rude", "agent", "hold", "phone", "support", "service"],
    ]
    rows = []
    emb_list = []
    for i in range(n_samples):
        cls_idx = i % 3
        words = rng.choice(vocab[cls_idx], size=5, replace=True).tolist()
        text = " ".join(words) + f" ticket{i}"
        vec = np.zeros(24, dtype=np.float32)
        vec[cls_idx * 8 : (cls_idx + 1) * 8] = 1.0 + rng.normal(0, 0.08, size=8)
        vec = vec / np.linalg.norm(vec)
        emb_list.append(vec)
        rows.append({
            "tweet_id": 10000 + i,
            "clean_text": text,
            "negativereason_clean": reasons_pool[cls_idx],
        })
    df = pd.DataFrame(rows)
    emb = np.vstack(emb_list)
    idx = np.arange(n_samples)
    train_idx = idx[:90].tolist()
    eval_idx = idx[90:].tolist()
    bundle = {
        "df": df,
        "train_indices": train_idx,
        "eval_indices": eval_idx,
        "audit": {
            "final_evaluated_records": n_samples,
            "train_count": len(train_idx),
            "eval_count": len(eval_idx),
            "random_seed": seed,
        },
    }
    return bundle, emb


def test_k_selection_processes_all_requested_k_and_handles_invalid_k():
    _, emb = _synthetic_clustering_bundle(n_samples=60, seed=42)
    res = evaluate_k_range(
        emb,
        k_values=[1, 3, 4, 5, 6, 99],  # 1 and 99 are invalid for n=60
        reduction_dims=8,
        random_seed=42,
    )
    assert res["k_values_evaluated"] == [3, 4, 5, 6]
    assert len(res["skipped_invalid_k"]) == 2
    assert res["random_seed"] == 42
    assert res["n_samples"] == 60
    assert res["recommended_k"] in [3, 4, 5, 6]


def test_no_negativereason_leakage_in_clustering_fit():
    bundle_a, emb = _synthetic_clustering_bundle(n_samples=90, seed=42)
    bundle_b, _ = _synthetic_clustering_bundle(n_samples=90, seed=42)
    # Permute negativereason labels in bundle_b; unsupervised K-selection must remain bit-for-bit identical
    bundle_b["df"]["negativereason_clean"] = "Corrupted Label"

    res_k_a = evaluate_k_range(emb[bundle_a["train_indices"]], k_values=[3, 4, 5], reduction_dims=8, random_seed=42)
    res_k_b = evaluate_k_range(emb[bundle_b["train_indices"]], k_values=[3, 4, 5], reduction_dims=8, random_seed=42)
    strip_rt = lambda rows: [{k: v for k, v in r.items() if k != "runtime_seconds"} for r in rows]
    assert strip_rt(res_k_a["per_k"]) == strip_rt(res_k_b["per_k"])
    assert res_k_a["recommended_k"] == res_k_b["recommended_k"]


def test_external_validation_population_id_alignment_and_nmi_ari():
    bundle, emb = _synthetic_clustering_bundle(n_samples=120, seed=42)
    res = run_external_validation(
        dataset_bundle=bundle,
        embeddings=emb,
        selected_k=3,
        reference_k=3,
        random_seed=42,
        reduction_dims=8,
    )
    assert res["random_seed"] == 42
    block = res["held_out_evaluation"]["3"]
    expected_eval_ids = bundle["df"].iloc[bundle["eval_indices"]]["tweet_id"].tolist()
    assert block["eval_record_ids"] == expected_eval_ids

    for mkey in ["tfidf_kmeans", "sbert_raw_kmeans", "sbert_svd_kmeans"]:
        m = block["models"][mkey]
        assert m["n_eval"] == len(expected_eval_ids)
        assert 0.0 <= m["nmi"] <= 1.0
        assert -1.0 <= m["ari"] <= 1.0

    # On separable synthetic data, SBERT should score strong external alignment
    assert block["models"]["sbert_svd_kmeans"]["nmi"] > 0.70
    assert block["models"]["sbert_svd_kmeans"]["ari"] > 0.70


def test_clustering_stability_reports_seeds_and_pairwise_ari():
    _, emb = _synthetic_clustering_bundle(n_samples=90, seed=42)
    stab = evaluate_clustering_stability(
        emb,
        k_values=[3, 4],
        seeds=[21, 42, 123],
        reduction_dims=8,
    )
    assert stab["seeds"] == [21, 42, 123]
    assert stab["n_samples"] == 90
    s3 = stab["stability_by_k"]["3"]
    assert len(s3["pairwise_ari"]) == 3  # (21,42), (21,123), (42,123)
    assert -1.0 <= s3["mean_pairwise_ari"] <= 1.0
    assert s3["silhouette_std"] >= 0.0


def test_prepare_external_dataset_real_csv_counts_and_disjoint_split():
    import os
    csv_path = "data/raw/airline_customer_feedback.csv"
    if not os.path.exists(csv_path):
        pytest.skip("Full airline CSV unavailable")
    bundle = prepare_external_clustering_dataset(csv_path=csv_path, include_cant_tell=False, random_seed=42)
    df = bundle["df"]
    tr = set(df.iloc[bundle["train_indices"]]["tweet_id"].tolist())
    ev = set(df.iloc[bundle["eval_indices"]]["tweet_id"].tolist())
    assert tr.isdisjoint(ev)
    assert "Can't Tell" not in set(df["negativereason_clean"].tolist())
    assert bundle["audit"]["final_evaluated_records"] == len(df)


def test_embedding_cache_signature_changes_when_middle_text_changes(tmp_path):
    class CountingEmbedder:
        model_name = "mock-sbert-v1"
        embedding_dim = 4
        calls = 0

        def encode(self, texts, batch_size=64, show_progress_bar=False, use_cache=False):
            self.calls += 1
            return np.full((len(texts), 4), float(self.calls), dtype=np.float32)

    texts_a = [
        "first flight delayed",
        "middle record luggage missing",
        "last complaint service wait",
    ]
    texts_b = [
        "first flight delayed",
        "middle record luggage DAMAGED",  # Boundary items unchanged; middle altered
        "last complaint service wait",
    ]

    sig_a = get_embedding_cache_signature("mock-sbert-v1", texts_a)
    sig_b = get_embedding_cache_signature("mock-sbert-v1", texts_b)
    assert sig_a["dataset_hash"] != sig_b["dataset_hash"]
    assert sig_a["signature"] != sig_b["signature"]

    cache_file = str(tmp_path / "matrix_cache.npz")
    embedder = CountingEmbedder()
    _, hit1 = encode_with_matrix_cache(embedder, texts_a, cache_file, dataset_signature="same_boundary")
    assert hit1 is False and embedder.calls == 1

    # Exact replay hits cache and preserves metadata
    _, hit2 = encode_with_matrix_cache(embedder, texts_a, cache_file, dataset_signature="same_boundary")
    assert hit2 is True and embedder.calls == 1
    with np.load(cache_file, allow_pickle=False) as loaded:
        for req in [
            "model_name",
            "model_revision",
            "dataset_hash",
            "record_count",
            "embedding_dimension",
            "preprocessing_signature",
            "creation_timestamp",
        ]:
            assert req in loaded.files

    # Changing a middle text invalidates cache and forces recomputation even with same dataset_signature label
    _, hit3 = encode_with_matrix_cache(embedder, texts_b, cache_file, dataset_signature="same_boundary")
    assert hit3 is False and embedder.calls == 2


def test_external_validation_zero_label_leakage():
    bundle_a, emb = _synthetic_clustering_bundle(n_samples=120, seed=42)
    bundle_b, _ = _synthetic_clustering_bundle(n_samples=120, seed=42)
    bundle_b["df"]["negativereason_clean"] = "Uniform Corrupted Reason"

    res_a = run_external_validation(bundle_a, emb, selected_k=3, reference_k=3, random_seed=42, reduction_dims=8)
    res_b = run_external_validation(bundle_b, emb, selected_k=3, reference_k=3, random_seed=42, reduction_dims=8)
    for mkey in ["tfidf_kmeans", "sbert_raw_kmeans", "sbert_svd_kmeans"]:
        ma = res_a["held_out_evaluation"]["3"]["models"][mkey]["internal_eval_metrics"]
        mb = res_b["held_out_evaluation"]["3"]["models"][mkey]["internal_eval_metrics"]
        assert ma == mb

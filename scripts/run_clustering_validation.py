"""
Runs VoiceMiner Enhanced Clustering Validation (Phase 2) and generates
reproducible JSON artifacts and minimal academic figures under:
    experiments/enhanced_validation/clustering/
    experiments/enhanced_validation/figures/
"""

import os
import sys
import json
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ml.embeddings.sentence_embedder import SentenceEmbedder
from ml.evaluation.clustering_k_selection import (
    encode_with_matrix_cache,
    prepare_external_clustering_dataset,
    evaluate_k_range,
    evaluate_clustering_stability,
)
from ml.evaluation.clustering_external_validation import run_external_validation


RAW_CSV = os.path.join(ROOT, "data", "raw", "airline_customer_feedback.csv")
CLUST_DIR = os.path.join(ROOT, "experiments", "enhanced_validation", "clustering")
FIG_DIR = os.path.join(ROOT, "experiments", "enhanced_validation", "figures")
CACHE_DIR = os.path.join(ROOT, "data", "cache", "embeddings")

os.makedirs(CLUST_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})


def _plot_k_selection(k_res: dict) -> None:
    rows = k_res["per_k"]
    ks = [r["k"] for r in rows]
    sils = [r["silhouette_score"] for r in rows]
    dbs = [r["davies_bouldin_index"] for r in rows]
    chs = [r["calinski_harabasz_index"] for r in rows]
    rec_k = k_res["recommended_k"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), gridspec_kw={"wspace": 0.30})
    panels = [
        (axes[0], sils, "Silhouette score (higher is better)", "Silhouette (384-D space)"),
        (axes[1], dbs, "Davies-Bouldin (lower is better)", "Davies-Bouldin Index"),
        (axes[2], chs, "Calinski-Harabasz (higher is better)", "Calinski-Harabasz Index"),
    ]
    for ax, vals, title, ylab in panels:
        ax.plot(ks, vals, color="#222222", linewidth=1.6, marker="o", markersize=5.0, zorder=3)
        ax.axvline(6, color="#7A7A7A", linestyle="--", linewidth=1.0, label="Current K=6", zorder=2)
        if rec_k != 6:
            ax.axvline(rec_k, color="#1F4E79", linestyle=":", linewidth=1.2, label=f"Selected K={rec_k}", zorder=2)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8, color="#111111")
        ax.set_xlabel("Number of clusters (K)", fontsize=9.0)
        ax.set_ylabel(ylab, fontsize=9.0)
        ax.set_xticks(ks)
        ax.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8.0, loc="best")

    out = os.path.join(FIG_DIR, "clustering_k_selection.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_elbow(k_res: dict) -> None:
    rows = k_res["per_k"]
    ks = [r["k"] for r in rows]
    inertias = [r["kmeans_inertia_cluster_space"] for r in rows]
    rec_k = k_res["recommended_k"]

    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    ax.plot(ks, inertias, color="#1F2937", linewidth=1.8, marker="s", markersize=5.4, zorder=3)
    ax.axvline(6, color="#7A7A7A", linestyle="--", linewidth=1.1, label="Current default (K=6)", zorder=2)
    if rec_k != 6:
        ax.axvline(rec_k, color="#1F4E79", linestyle=":", linewidth=1.3, label=f"Internal composite K={rec_k}", zorder=2)
    for k, val in zip(ks, inertias):
        ax.annotate(f"{val:.0f}", (k, val), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, color="#374151")

    ax.set_title("K-Means Inertia Elbow Curve (SVD-10D Space, Train Split)", fontsize=10.5, fontweight="bold", pad=10, color="#111111")
    ax.set_xlabel("Number of clusters (K)", fontsize=9.5)
    ax.set_ylabel("Within-cluster SSE (inertia)", fontsize=9.5)
    ax.set_xticks(ks)
    ax.set_ylim(min(inertias) * 0.90, max(inertias) * 1.07)
    ax.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.6, loc="upper right")

    out = os.path.join(FIG_DIR, "clustering_elbow.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_external_validation(ext_res: dict) -> None:
    ref_k = str(ext_res["reference_k"])
    models = ext_res["held_out_evaluation"][ref_k]["models"]
    names = ["TF-IDF (1500d)", "Raw SBERT (384d)", "SBERT + SVD-10"]
    keys = ["tfidf_kmeans", "sbert_raw_kmeans", "sbert_svd_kmeans"]
    nmis = [models[k]["nmi"] for k in keys]
    aris = [models[k]["ari"] for k in keys]

    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    b1 = ax.bar(x - w / 2, nmis, width=w, color="#4B5563", label="NMI", zorder=3)
    b2 = ax.bar(x + w / 2, aris, width=w, color="#9CA3AF", edgecolor="#374151", linewidth=0.7, label="ARI", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8.6, color="#111827")

    n_eval = models["sbert_svd_kmeans"]["n_eval"]
    ax.set_title(f"External Agreement with negativereason (Held-Out N={n_eval}, K={ref_k})", fontsize=10.3, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.3)
    ax.set_ylabel("Agreement score", fontsize=9.5)
    ax.set_ylim(0, max(max(nmis), max(aris)) * 1.25 + 0.03)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9.0, loc="upper left")

    out = os.path.join(FIG_DIR, "clustering_external_validation.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_contingency_heatmap(ext_res: dict) -> None:
    ref_k = str(ext_res["reference_k"])
    ct = ext_res["held_out_evaluation"][ref_k]["models"]["sbert_svd_kmeans"]["contingency_table"]
    reasons = ct["reasons"]
    clusters = ct["clusters"]
    mat = np.array(ct["matrix"], dtype=int)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    im = ax.imshow(mat, cmap="Greys", aspect="auto")
    ax.set_xticks(range(len(clusters)))
    ax.set_xticklabels([f"Cluster {c}" for c in clusters], fontsize=9.0)
    ax.set_yticks(range(len(reasons)))
    ax.set_yticklabels(reasons, fontsize=8.8)
    ax.set_xlabel("Predicted Cluster Assignment (SBERT + SVD-10 + K-Means)", fontsize=9.4, labelpad=6)
    ax.set_ylabel("Annotated negativereason", fontsize=9.4, labelpad=6)
    ax.set_title(f"Cluster vs Annotated Complaint Reason Contingency (Held-Out K={ref_k})", fontsize=10.4, fontweight="bold", pad=10)

    thresh = mat.max() * 0.52
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF" if v >= thresh else "#111827")

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.ax.tick_params(labelsize=8.2)
    out = os.path.join(FIG_DIR, "cluster_reason_heatmap.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _plot_stability(stab_res: dict) -> None:
    by_k = stab_res["stability_by_k"]
    ks = sorted([int(k) for k in by_k.keys()])
    mean_ari = [by_k[str(k)]["mean_pairwise_ari"] for k in ks]
    std_ari = [by_k[str(k)]["std_pairwise_ari"] for k in ks]

    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.errorbar(ks, mean_ari, yerr=std_ari, color="#1F2937", ecolor="#6B7280", elinewidth=1.2, capsize=4, marker="o", linewidth=1.6, zorder=3)
    ax.axvline(6, color="#7A7A7A", linestyle="--", linewidth=1.0, label="Current K=6", zorder=2)
    for k, m, sd in zip(ks, mean_ari, std_ari):
        y_lbl = min(1.06, m + sd + 0.025)
        ax.text(k, y_lbl, f"{m:.3f}", ha="center", va="bottom", fontsize=7.8, color="#111827")

    ax.set_title("Multi-Seed Partition Stability Across K (Seeds: 21, 42, 123)", fontsize=10.3, fontweight="bold", pad=10)
    ax.set_xlabel("Number of clusters (K)", fontsize=9.5)
    ax.set_ylabel("Mean pairwise ARI (± SD)", fontsize=9.5)
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 1.15)
    ax.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E5E7EB", zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    out = os.path.join(FIG_DIR, "clustering_stability.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main():
    print("=======================================================")
    print("VOICEMINER ENHANCED CLUSTERING VALIDATION (PHASE 2)")
    print("=======================================================")

    bundle = prepare_external_clustering_dataset(
        csv_path=RAW_CSV,
        min_word_count=3,
        include_cant_tell=False,
        test_size=0.20,
        random_seed=42,
    )
    audit = bundle["audit"]
    print(f"Prepared external clustering dataset: {audit['final_evaluated_records']} substantive records "
          f"({audit['num_complaint_categories']} categories; train={audit['train_count']}, eval={audit['eval_count']}).")

    embedder = SentenceEmbedder()
    df_main = bundle["df"]
    sig_main = f"airline_neg_substantive_{len(df_main)}_{df_main['tweet_id'].iloc[0]}_{df_main['tweet_id'].iloc[-1]}"
    embeddings, from_cache = encode_with_matrix_cache(
        embedder=embedder,
        texts=df_main["clean_text"].tolist(),
        cache_path=os.path.join(CACHE_DIR, "enhanced_clustering_sbert_substantive.npz"),
        dataset_signature=sig_main,
    )
    print(f"Embeddings matrix shape={embeddings.shape}, cache_hit={from_cache}.")

    df_all = bundle["df_all_annotated"]
    sig_all = f"airline_neg_all_{len(df_all)}_{df_all['tweet_id'].iloc[0]}_{df_all['tweet_id'].iloc[-1]}"
    embeddings_all, _ = encode_with_matrix_cache(
        embedder=embedder,
        texts=df_all["clean_text"].tolist(),
        cache_path=os.path.join(CACHE_DIR, "enhanced_clustering_sbert_all.npz"),
        dataset_signature=sig_all,
    )

    train_idx = bundle["train_indices"]
    train_emb = embeddings[train_idx]

    # Step 2.2: K = 4..12 on unsupervised training embeddings ONLY
    print("\n--- Step 2.2: Evaluating K = 4..12 on Training Embeddings Only ---")
    k_res = evaluate_k_range(
        embeddings=train_emb,
        k_values=list(range(4, 13)),
        reduction_dims=10,
        random_seed=42,
        silhouette_sample_size=None,
        min_cluster_fraction=0.03,
    )
    k_res["dataset_audit"] = audit
    k_res["execution_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    for r in k_res["per_k"]:
        print(f"  K={r['k']:2d} | Sil={r['silhouette_score']:.4f} | DB={r['davies_bouldin_index']:.4f} | "
              f"CH={r['calinski_harabasz_index']:6.2f} | Inertia={r['kmeans_inertia_cluster_space']:7.2f} | "
              f"MinSz={r['min_cluster_size']} | t={r['runtime_seconds']}s")
    print(f"  -> Recommended K (unsupervised internal rule): {k_res['recommended_k']}")

    with open(os.path.join(CLUST_DIR, "k_selection_results.json"), "w", encoding="utf-8") as f:
        json.dump(k_res, f, indent=2)

    # Step 2.3: External validation (Held-out + Transductive + Sensitivity)
    print("\n--- Step 2.3: External Validation with NMI & ARI ---")
    ext_res = run_external_validation(
        dataset_bundle=bundle,
        embeddings=embeddings,
        selected_k=k_res["recommended_k"],
        reference_k=6,
        random_seed=42,
        reduction_dims=10,
        embeddings_all_annotated=embeddings_all,
    )
    ext_res["execution_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    for k_str, block in ext_res["held_out_evaluation"].items():
        print(f"  [Held-Out K={k_str}]")
        for mkey, mval in block["models"].items():
            print(f"    {mval['method']:40s} | NMI={mval['nmi']:.4f} | ARI={mval['ari']:.4f}")

    with open(os.path.join(CLUST_DIR, "external_validation_results.json"), "w", encoding="utf-8") as f:
        json.dump(ext_res, f, indent=2)

    # Step 2.4: Multi-seed stability across K=4..12 (Seeds = [21, 42, 123])
    print("\n--- Step 2.4: Multi-Seed Stability Analysis (Seeds=[21, 42, 123]) ---")
    stab_res = evaluate_clustering_stability(
        embeddings=train_emb,
        k_values=list(range(4, 13)),
        seeds=[21, 42, 123],
        reduction_dims=10,
        silhouette_sample_size=None,
    )
    stab_res["execution_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    for k_str, sblock in stab_res["stability_by_k"].items():
        print(f"  K={k_str:>2s} | Mean ARI={sblock['mean_pairwise_ari']:.4f} (SD={sblock['std_pairwise_ari']:.4f}) | "
              f"Sil={sblock['silhouette_mean']:.4f}±{sblock['silhouette_std']:.4f}")

    with open(os.path.join(CLUST_DIR, "stability_results.json"), "w", encoding="utf-8") as f:
        json.dump(stab_res, f, indent=2)

    # Step 2.5: Generate all 5 clustering visualizations
    _plot_k_selection(k_res)
    _plot_elbow(k_res)
    _plot_external_validation(ext_res)
    _plot_contingency_heatmap(ext_res)
    _plot_stability(stab_res)
    print("\nAll clustering validation outputs and 5 figures saved successfully!")


if __name__ == "__main__":
    main()

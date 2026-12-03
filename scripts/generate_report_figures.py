"""
Reproducible Figure Generator for VoiceMiner IEEE Report and Presentation Slides.

Reads genuine empirical measurements directly from committed experiment artifacts:
  - experiments/clustering_benchmark.json
  - experiments/sentiment_evaluation.json
  - experiments/ablation/empirical_ablation_results.json

Outputs vector PDFs into Presentables/figures/ (used by VoiceMiner_IEEE_7_Page_Report_Revised.tex)
and high-DPI PNGs into Presentables/figures/preview/ for visual verification and slide embedding.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
FIGURES_DIR = os.path.join(ROOT_DIR, "Presentables", "figures")
PNG_DIR = os.path.join(FIGURES_DIR, "preview")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(PNG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save_both(fig: plt.Figure, stem: str, tight_pad: float = 0.06) -> None:
    pdf_path = os.path.join(FIGURES_DIR, f"{stem}.pdf")
    png_path = os.path.join(PNG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=tight_pad)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=tight_pad)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def generate_architecture_diagram() -> None:
    """
    Fig. 1: Clean grayscale IEEE-grade system architecture reconstructed from PipelineService
    with explicit separation between Branch A (Emerging-Issue Prioritization) and Branch B
    (Candidate-Factor Investigation), eliminating spurious cross-branch dependencies.
    """
    fig, ax = plt.subplots(figsize=(12.4, 5.70))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 5.70)
    ax.axis("off")

    border_col = "#2E2E2E"
    fill_col = "#F4F5F7"
    branch_fill = "#FAFAFB"
    branch_border = "#8A8F98"
    header_col = "#111111"
    sub_col = "#383838"
    arrow_col = "#222222"

    def draw_node(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        subtitle: str,
        shaded: bool = False,
        title_pt: float = 8.4,
        sub_pt: float = 6.9,
    ):
        fc = "#E9ECEF" if shaded else fill_col
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.015,rounding_size=0.06",
            facecolor=fc,
            edgecolor=border_col,
            linewidth=1.05,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h * 0.67,
            title,
            ha="center",
            va="center",
            fontsize=title_pt,
            fontweight="bold",
            color=header_col,
            zorder=4,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_pt,
            color=sub_col,
            linespacing=1.15,
            zorder=4,
        )

    def draw_arrow(p1, p2):
        arr = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=4.8,head_width=2.9",
            color=arrow_col,
            linewidth=1.0,
            zorder=2,
        )
        ax.add_patch(arr)

    def draw_line(p1, p2):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=arrow_col, linewidth=1.0, zorder=2)

    # --- Tier 1: Upstream Ingestion & Semantic Clustering (y = 4.66 .. 5.50) ---
    r1_y, r1_h, r1_w = 4.66, 0.84, 2.18
    r1_xs = [0.22, 2.66, 5.10, 7.54, 9.98]
    r1_nodes = [
        ("1. Feedback Sources", "Airline | SaaS |\nCSV / JSON / Excel uploads"),
        ("2. Data Ingestion", "Clean text | Record IDs |\nTimestamps | Deduplication"),
        ("3. Semantic NLP", "Sentence-BERT\n(384-D embeddings)"),
        ("4. Issue Discovery", "TruncatedSVD (10-D) |\nK-Means | c-TF-IDF"),
        ("5. Cluster Profiles", "Issue names | Cluster IDs |\nEmpirical coherence"),
    ]
    for x, (t, s) in zip(r1_xs, r1_nodes):
        draw_node(x, r1_y, r1_w, r1_h, t, s)
    for i in range(len(r1_xs) - 1):
        draw_arrow((r1_xs[i] + r1_w + 0.015, r1_y + r1_h / 2), (r1_xs[i + 1] - 0.015, r1_y + r1_h / 2))

    # --- Two Downstream Branch Enclosures (y = 1.44 .. 4.22) ---
    ax.add_patch(FancyBboxPatch(
        (0.22, 1.44), 5.76, 2.78,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor=branch_fill, edgecolor=branch_border, linewidth=0.95, linestyle=(0, (5, 3)), zorder=1
    ))
    ax.text(3.10, 4.02, "Branch A — Emerging-Issue Prioritization", fontsize=8.5, fontweight="bold", color="#111111", ha="center", va="center", zorder=4)

    ax.add_patch(FancyBboxPatch(
        (6.42, 1.44), 5.76, 2.78,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor=branch_fill, edgecolor=branch_border, linewidth=0.95, linestyle=(0, (5, 3)), zorder=1
    ))
    ax.text(9.30, 4.02, "Branch B — Candidate-Factor Investigation", fontsize=8.5, fontweight="bold", color="#111111", ha="center", va="center", zorder=4)

    # --- Upstream Bus Routing (y = 4.42) ---
    bus1_y = 4.42
    ing_cx = r1_xs[1] + r1_w / 2.0
    sbert_cx = r1_xs[2] + r1_w / 2.0
    prof_cx = r1_xs[4] + r1_w / 2.0
    a_tap_l, a_tap_r = 0.92, 5.28
    b_tap_l, b_tap_r = 7.12, 11.48

    draw_line((ing_cx, r1_y - 0.015), (ing_cx, bus1_y))
    draw_line((sbert_cx, r1_y - 0.015), (sbert_cx, bus1_y))
    draw_line((prof_cx, r1_y - 0.015), (prof_cx, bus1_y))
    draw_line((a_tap_l, bus1_y), (b_tap_r, bus1_y))

    # --- Branch A Nodes ---
    a_top_y, a_top_h = 3.04, 0.74
    a1_x, a1_w = 0.40, 2.58
    a2_x, a2_w = 3.22, 2.58
    draw_node(a1_x, a_top_y, a1_w, a_top_h, "A1. Temporal Analysis", "Rolling Z-score | EWMA |\nCUSUM | Bayesian surge")
    draw_node(a2_x, a_top_y, a2_w, a_top_h, "A2. Sentiment & Volume", "RoBERTa / labels | Volume |\nEmpirical cluster coherence")

    draw_arrow((a_tap_l, bus1_y), (a_tap_l, a_top_y + a_top_h + 0.015))
    draw_arrow((a_tap_r, bus1_y), (a_tap_r, a_top_y + a_top_h + 0.015))

    a3_x, a3_y, a3_w, a3_h = 0.40, 2.20, 5.40, 0.58
    draw_node(
        a3_x, a3_y, a3_w, a3_h,
        "A3. EmergingScore Prioritization",
        "0.30 Growth + 0.20 Volume + 0.20 Recentness + 0.20 Negative + 0.10 Coherence",
        sub_pt=6.8,
    )
    draw_arrow((a1_x + a1_w / 2.0, a_top_y - 0.015), (a1_x + a1_w / 2.0, a3_y + a3_h + 0.015))
    draw_arrow((a2_x + a2_w / 2.0, a_top_y - 0.015), (a2_x + a2_w / 2.0, a3_y + a3_h + 0.015))

    a4_x, a4_y, a4_w, a4_h = 0.85, 1.52, 4.50, 0.48
    draw_node(a4_x, a4_y, a4_w, a4_h, "A4. Ranked Emerging Issues", "Priority tiers + separate sample-support confidence flags", shaded=True)
    draw_arrow((a3_x + a3_w / 2.0, a3_y - 0.015), (a3_x + a3_w / 2.0, a4_y + a4_h + 0.015))

    # --- Branch B Nodes ---
    b_top_y, b_top_h = 3.04, 0.74
    b1_x, b1_w = 6.60, 2.52
    b2_x, b2_w = 9.48, 2.52
    draw_node(b1_x, b_top_y, b1_w, b_top_h, "B1. Aspect & Metadata", "Aspect extraction | Entities |\nAllowlisted metadata")
    draw_node(b2_x, b_top_y, b2_w, b_top_h, "B2. Statistical Association", "2×2 table | Fisher Exact Test |\nLift | PMI / NPMI")

    draw_arrow((b_tap_l, bus1_y), (b_tap_l, b_top_y + b_top_h + 0.015))
    draw_arrow((b_tap_r, bus1_y), (b_tap_r, b_top_y + b_top_h + 0.015))
    draw_arrow((b1_x + b1_w + 0.015, b_top_y + b_top_h / 2.0), (b2_x - 0.015, b_top_y + b_top_h / 2.0))

    b3_x, b3_y, b3_w, b3_h = 6.60, 2.20, 2.52, 0.58
    b4_x, b4_w = 9.48, 2.52
    draw_node(b4_x, b3_y, b4_w, b3_h, "B3. Benjamini–Hochberg FDR", "Multiple-testing correction\n(α = 0.05) + screening")
    draw_node(b3_x, b3_y, b3_w, b3_h, "B4. Candidate Factors", "Non-causal ranked factors\n+ NetworkX topology graph", shaded=True)

    draw_arrow((b2_x + b2_w / 2.0, b_top_y - 0.015), (b2_x + b2_w / 2.0, b3_y + b3_h + 0.015))
    draw_arrow((b4_x - 0.015, b3_y + b3_h / 2.0), (b3_x + b3_w + 0.015, b3_y + b3_h / 2.0))

    b5_x, b5_y, b5_w, b5_h = 6.60, 1.52, 5.40, 0.48
    draw_node(
        b5_x, b5_y, b5_w, b5_h,
        "B5. Evidence Retrieval & Stance Audit",
        "Factor-checked retrieval → Supporting | Contradicting | Neutral | Uncertain",
        shaded=True,
    )
    draw_arrow((b3_x + b3_w / 2.0, b3_y - 0.015), (b3_x + b3_w / 2.0, b5_y + b5_h + 0.015))

    # --- Tier 3: Snapshot Publication, Backend & UI (y = 0.34 .. 1.00) ---
    r3_y, r3_h = 0.34, 0.66
    s1_x, s1_w = 0.56, 3.56
    s2_x, s2_w = 4.54, 3.32
    s3_x, s3_w = 8.28, 3.56
    draw_node(s1_x, r3_y, s1_w, r3_h, "Consistent Analysis Snapshot", "Atomic read-only state (clusters, issues,\nhypotheses, graph, evidence retriever)", shaded=True)
    draw_node(s2_x, r3_y, s2_w, r3_h, "FastAPI Backend + SQLite", "REST endpoints (/api/...) +\natomic SQLite rollback transaction")
    draw_node(s3_x, r3_y, s3_w, r3_h, "React / TypeScript Dashboard", "Overview | Emerging | Root-Cause |\nText Analyzer | Evaluation & RQ")

    bus2_y = 1.22
    a_out_x = a4_x + a4_w / 2.0
    b_out_x = b5_x + b5_w / 2.0
    snap_cx = s1_x + s1_w / 2.0
    draw_line((a_out_x, a4_y - 0.015), (a_out_x, bus2_y))
    draw_line((b_out_x, b5_y - 0.015), (b_out_x, bus2_y))
    draw_line((snap_cx, bus2_y), (b_out_x, bus2_y))
    draw_arrow((snap_cx, bus2_y), (snap_cx, r3_y + r3_h + 0.015))

    draw_arrow((s1_x + s1_w + 0.015, r3_y + r3_h / 2.0), (s2_x - 0.015, r3_y + r3_h / 2.0))
    draw_arrow((s2_x + s2_w + 0.015, r3_y + r3_h / 2.0), (s3_x - 0.015, r3_y + r3_h / 2.0))

    ax.text(
        6.20,
        0.07,
        "Note: Temporal modeling (A1) runs independently of sentiment; candidate factors (B4) indicate statistical associations, not proven causation.",
        fontsize=7.1,
        color="#333333",
        ha="center",
        va="bottom",
        style="italic",
    )

    _save_both(fig, "architecture", tight_pad=0.05)


def generate_clustering_benchmark() -> None:
    """
    Fig. 2: Clustering benchmark bars from experiments/clustering_benchmark.json.
    Fixes the literal 'Davies--Bouldin' typo to a clean en-dash 'Davies–Bouldin'.
    """
    with open(os.path.join(EXPERIMENTS_DIR, "clustering_benchmark.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    b = data["baselines"]
    labels = ["TF-IDF", "SBERT", "SBERT + SVD"]
    sils = [
        b["baseline_1_tfidf_kmeans"]["silhouette_score"],
        b["baseline_2_sbert_kmeans"]["silhouette_score"],
        b["proposed_sbert_reduced_kmeans"]["silhouette_score"],
    ]
    dbs = [
        b["baseline_1_tfidf_kmeans"]["davies_bouldin_index"],
        b["baseline_2_sbert_kmeans"]["davies_bouldin_index"],
        b["proposed_sbert_reduced_kmeans"]["davies_bouldin_index"],
    ]

    colors = ["#B8BCC2", "#787D84", "#2B3036"]
    y_pos = np.arange(len(labels))[::-1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.8, 4.35), gridspec_kw={"hspace": 0.56})

    # Top: Silhouette
    bars1 = ax1.barh(y_pos, sils, height=0.52, color=colors, edgecolor="none")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlim(0, 0.050)
    ax1.set_title("Silhouette (higher is better)", fontsize=10.2, pad=8)
    ax1.xaxis.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0")
    ax1.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax1.spines[spine].set_visible(False)
    for bar, val in zip(bars1, sils):
        ax1.text(val + 0.0012, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=9.0, color="#1E293B")

    # Bottom: Davies–Bouldin (proper Unicode en-dash!)
    bars2 = ax2.barh(y_pos, dbs, height=0.52, color=colors, edgecolor="none")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.set_xlim(0, 7.6)
    ax2.set_title("Davies–Bouldin (lower is better)", fontsize=10.2, pad=8)
    ax2.xaxis.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0")
    ax2.set_axisbelow(True)
    for spine in ["top", "right", "left"]:
        ax2.spines[spine].set_visible(False)
    for bar, val in zip(bars2, dbs):
        ax2.text(val + 0.16, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", ha="left", fontsize=9.0, color="#1E293B")

    _save_both(fig, "clustering_benchmark", tight_pad=0.06)


def generate_svd_sweep() -> None:
    """
    Fig. 3: TruncatedSVD dimensionality sweep from experiments/clustering_benchmark.json.
    Places the '0.0314' label below the point so the rising curve does not strike through the text.
    """
    with open(os.path.join(EXPERIMENTS_DIR, "clustering_benchmark.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    da = data["dimensionality_ablation"]
    dims = [5, 10, 25, 50]
    scores = [da[f"{d}_dimensions"]["silhouette_score"] for d in dims]

    fig, ax = plt.subplots(figsize=(4.6, 2.75))
    ax.plot(dims, scores, color="#262A2E", linewidth=1.6, marker="s", markersize=5.2, zorder=3)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims], fontsize=9.0)
    ax.set_xlim(2, 54)
    ax.set_ylim(0.0265, 0.0430)
    ax.set_yticks([0.030, 0.035, 0.040])
    ax.set_yticklabels(["0.030", "0.035", "0.040"], fontsize=9.0)
    ax.set_xlabel("Truncated SVD dimensions", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Silhouette score", fontsize=9.5, labelpad=6)
    ax.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0", zorder=0)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    # Smart non-colliding label offsets
    offsets = {
        5: (-1, -11, "left", "top"),      # cleanly under the 5 marker, well clear of the rising line
        10: (0, 8, "center", "bottom"),
        25: (0, 8, "center", "bottom"),
        50: (-4, 8, "center", "bottom"),
    }
    for d, val in zip(dims, scores):
        dx, dy, ha, va = offsets[d]
        ax.annotate(
            f"{val:.4f}",
            xy=(d, val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.6,
            color="#1E293B",
            fontweight="bold" if d == 10 else "normal",
        )

    _save_both(fig, "svd_sweep", tight_pad=0.06)


def generate_sentiment_cm() -> None:
    """
    Fig. 4: Three-class sentiment confusion matrix from experiments/sentiment_evaluation.json.
    """
    with open(os.path.join(EXPERIMENTS_DIR, "sentiment_evaluation.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    cm = data["confusion_matrix"]
    order = ["negative", "neutral", "positive"]
    labels = ["Neg.", "Neutral", "Pos."]
    mat = np.array([[cm[r][c] for c in order] for r in order], dtype=int)

    fig, ax = plt.subplots(figsize=(4.2, 3.45))
    im = ax.imshow(mat, cmap="Greys", vmin=0, vmax=72, aspect="equal")
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlabel("Predicted label", fontsize=9.6, labelpad=6)
    ax.set_ylabel("Reference label", fontsize=9.6, labelpad=6)

    for i in range(3):
        for j in range(3):
            val = mat[i, j]
            txt_color = "#FFFFFF" if val >= 40 else "#111827"
            ax.text(j, i, str(val), ha="center", va="center", fontsize=11.0, fontweight="bold", color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.05)
    cbar.ax.tick_params(labelsize=8.2)
    _save_both(fig, "sentiment_cm", tight_pad=0.06)


def generate_evidence_ablation() -> None:
    """
    Fig. 5: A5 shared-15 retrieved documents ablation from empirical_ablation_results.json.
    Adds a clean white padded bbox around the hatched '9' label for high-contrast legibility.
    """
    with open(os.path.join(EXPERIMENTS_DIR, "ablation", "empirical_ablation_results.json"), "r", encoding="utf-8") as f:
        data = json.load(f)

    a5 = data["configurations"]["A5_without_evidence_verification"]
    naive_supp = int(a5["naive_supporting_count"])
    naive_other = int(a5["naive_contradicting_count"]) + int(a5["naive_neutral_count"])
    ver_supp = int(a5["verified_supporting_count"])
    ver_other = int(a5["contradicting_count"]) + int(a5["neutral_count"])
    ver_unc = int(a5["uncertain_abstention_count"])
    shared_n = int(a5["shared_document_count"])

    rows = ["Factor-conditioned stance", "Naive sentiment-only"]
    y = np.array([0, 1])
    h = 0.44

    fig, ax = plt.subplots(figsize=(4.8, 2.75))

    # Supporting bars
    ax.barh(y, [ver_supp, naive_supp], height=h, color="#4B4F54", edgecolor="#3A3E42", label="Supporting", zorder=3)
    # Other / contradicting bars
    ax.barh(y, [ver_other, naive_other], left=[ver_supp, naive_supp], height=h, color="#9FA4AA", edgecolor="#6E7379", label="Other / contradicting", zorder=3)
    # Uncertain / abstained bar
    ax.barh(
        y[0:1],
        [ver_unc],
        left=[ver_supp + ver_other],
        height=h,
        color="#E5E7EB",
        edgecolor="#6E7379",
        hatch="///",
        label="Uncertain / abstained",
        zorder=3,
    )

    # Labels inside segments
    ax.text(naive_supp / 2.0, 1, str(naive_supp), ha="center", va="center", color="#FFFFFF", fontsize=9.8, fontweight="bold", zorder=5)
    if naive_other > 0:
        ax.text(naive_supp + naive_other / 2.0, 1, str(naive_other), ha="center", va="center", color="#111827", fontsize=9.5, fontweight="bold", zorder=5)

    ax.text(ver_supp / 2.0, 0, str(ver_supp), ha="center", va="center", color="#FFFFFF", fontsize=9.8, fontweight="bold", zorder=5)
    ax.text(
        ver_supp + ver_other + ver_unc / 2.0,
        0,
        str(ver_unc),
        ha="center",
        va="center",
        color="#111827",
        fontsize=9.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F3F4F6", edgecolor="none", alpha=0.95),
        zorder=6,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=9.5)
    ax.set_xlim(0, shared_n + 0.5)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel(f"Retrieved documents (shared top-{shared_n})", fontsize=9.3, labelpad=6)
    ax.xaxis.grid(True, linestyle="-", linewidth=0.5, color="#E2E8F0", zorder=0)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.26),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.2,
    )

    _save_both(fig, "evidence_ablation", tight_pad=0.06)


def generate_enhanced_clustering_figure() -> None:
    """
    Fig. (Enhanced Clustering): Compact 2-panel IEEE/PPT figure from enhanced_validation JSONs:
    (a) Held-Out K=6 External NMI & ARI (N=1,580), and (b) Multi-Seed ARI Stability (K=4..12).
    """
    ext_path = os.path.join(EXPERIMENTS_DIR, "enhanced_validation", "clustering", "external_validation_results.json")
    stab_path = os.path.join(EXPERIMENTS_DIR, "enhanced_validation", "clustering", "stability_results.json")
    with open(ext_path, "r", encoding="utf-8") as f:
        ext_res = json.load(f)
    with open(stab_path, "r", encoding="utf-8") as f:
        stab_res = json.load(f)

    models = ext_res["held_out_evaluation"]["6"]["models"]
    names = ["TF-IDF", "Raw SBERT", "SBERT+SVD"]
    keys = ["tfidf_kmeans", "sbert_raw_kmeans", "sbert_svd_kmeans"]
    nmis = [models[k]["nmi"] for k in keys]
    aris = [models[k]["ari"] for k in keys]

    stab = stab_res["stability_by_k"]
    ks = sorted(int(k) for k in stab.keys())
    means = [stab[str(k)]["mean_pairwise_ari"] for k in ks]
    stds = [stab[str(k)]["std_pairwise_ari"] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 2.85), gridspec_kw={"wspace": 0.32})

    # Panel (a): Held-Out NMI & ARI (N=1,580, K=6)
    x = np.arange(len(names)) * 1.18
    w = 0.40
    b1 = ax1.bar(x - w / 2 - 0.02, nmis, width=w, color="#374151", label="NMI", zorder=3)
    b2 = ax1.bar(x + w / 2 + 0.02, aris, width=w, color="#9CA3AF", edgecolor="#374151", linewidth=0.7, label="ARI", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, color="#111827")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylim(0, 0.215)
    ax1.set_ylabel("Score", fontsize=8.4)
    ax1.set_title("(a) Held-Out Agreement (N=1,580, K=6)", fontsize=8.8, fontweight="bold", pad=8)
    ax1.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E2E8F0", zorder=0)
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.6, loc="upper left")

    # Panel (b): Multi-Seed ARI Stability (K=4..12)
    ax2.errorbar(
        ks, means, yerr=stds, fmt="-o", color="#1F2937", ecolor="#6B7280",
        elinewidth=1.1, capsize=3, markersize=4.4, linewidth=1.4, zorder=3
    )
    ax2.axvline(6, color="#7A7A7A", linestyle="--", linewidth=0.95, zorder=2)
    ax2.text(6.14, 1.005, "K=6: 0.642±0.10", fontsize=7.0, color="#374151", va="center", ha="left")
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks], fontsize=7.8)
    ax2.set_ylim(0.45, 1.09)
    ax2.set_xlabel("Clusters (K)", fontsize=8.2)
    ax2.set_ylabel("Mean pairwise ARI", fontsize=8.4)
    ax2.set_title("(b) Multi-Seed Stability (Seeds: 21, 42, 123)", fontsize=8.8, fontweight="bold", pad=8)
    ax2.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E2E8F0", zorder=0)
    for sp in ["top", "right"]:
        ax2.spines[sp].set_visible(False)

    _save_both(fig, "enhanced_clustering_validation", tight_pad=0.06)


def generate_enhanced_sentiment_figure() -> None:
    """
    Fig. (Enhanced Sentiment): Compact 2-panel IEEE/PPT figure from enhanced_validation JSONs:
    (a) Held-Out Model Comparison (N=2,827), and (b) Twitter-RoBERTa 3x3 Confusion Matrix.
    """
    comp_path = os.path.join(EXPERIMENTS_DIR, "enhanced_validation", "sentiment", "sentiment_comparison_results.json")
    with open(comp_path, "r", encoding="utf-8") as f:
        comp = json.load(f)

    lr = comp["models"]["tfidf_logistic_regression"]
    rb = comp["models"]["twitter_roberta_pretrained"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.1, 2.85), gridspec_kw={"wspace": 0.34, "width_ratios": [1.18, 1.0]})

    # Panel (a): Metric Bars
    metrics = ["Accuracy", "Macro-F1", "Neut. Rec.", "Pos. F1"]
    lr_v = [lr["accuracy"], lr["macro_f1"], lr["class_metrics"]["neutral"]["recall"], lr["class_metrics"]["positive"]["f1_score"]]
    rb_v = [rb["accuracy"], rb["macro_f1"], rb["class_metrics"]["neutral"]["recall"], rb["class_metrics"]["positive"]["f1_score"]]
    x = np.arange(len(metrics)) * 1.25
    w = 0.42
    b1 = ax1.bar(x - w / 2 - 0.03, lr_v, width=w, color="#6B7280", label="TF-IDF + LogReg", zorder=3)
    b2 = ax1.bar(x + w / 2 + 0.03, rb_v, width=w, color="#1F2937", label="Twitter-RoBERTa", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8, color="#111827")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=7.8)
    ax1.set_ylim(0, 1.02)
    ax1.set_ylabel("Score", fontsize=8.4)
    ax1.set_title("(a) Held-Out Test (N=2,827)", fontsize=8.8, fontweight="bold", pad=22)
    ax1.yaxis.grid(True, linestyle="-", linewidth=0.45, color="#E2E8F0", zorder=0)
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)

    # Panel (b): RoBERTa CM (N=2,827)
    order = ["negative", "neutral", "positive"]
    lbls = ["Neg.", "Neut.", "Pos."]
    cm = rb["confusion_matrix"]
    mat = np.array([[cm[r][c] for c in order] for r in order], dtype=int)
    im = ax2.imshow(mat, cmap="Greys", aspect="equal")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(lbls, fontsize=8.0)
    ax2.set_yticks(range(3))
    ax2.set_yticklabels(lbls, fontsize=8.0)
    ax2.set_xlabel("Predicted", fontsize=8.2)
    ax2.set_ylabel("Reference", fontsize=8.2)
    ax2.set_title("(b) RoBERTa Confusion Matrix", fontsize=8.8, fontweight="bold", pad=10)
    thresh = mat.max() * 0.55
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            ax2.text(j, i, str(v), ha="center", va="center", fontsize=8.4, fontweight="bold",
                     color="#FFFFFF" if v >= thresh else "#111827")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.05)
    cbar.ax.tick_params(labelsize=7.0)

    _save_both(fig, "sentiment_full_comparison", tight_pad=0.06)


if __name__ == "__main__":
    generate_architecture_diagram()
    generate_clustering_benchmark()
    generate_svd_sweep()
    generate_sentiment_cm()
    generate_evidence_ablation()
    generate_enhanced_clustering_figure()
    generate_enhanced_sentiment_figure()
    print("All report figures generated successfully.")

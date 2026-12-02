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
    Fig. 1: Clean vector architecture diagram accurately reflecting PipelineService execution
    with generous padding so labels never cross borders or arrows.
    """
    fig, ax = plt.subplots(figsize=(11.2, 4.75))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    border_col = "#3B4A58"
    fill_col = "#F7F9FB"
    header_col = "#16212C"
    sub_col = "#364554"
    arrow_col = "#3B4A58"

    def draw_node(x: float, y: float, w: float, h: float, title: str, subtitle: str, highlight: bool = False):
        fc = "#F0F4F8" if highlight else fill_col
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=fc,
            edgecolor=border_col,
            linewidth=1.2,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=header_col,
            zorder=3,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=7.3,
            color=sub_col,
            linespacing=1.18,
            zorder=3,
        )

    def draw_arrow(p1, p2, rad: float = 0.0):
        arr = FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color=arrow_col,
            linewidth=1.15,
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
        ax.add_patch(arr)

    def draw_polyline(points):
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(xs, ys, color=arrow_col, linewidth=1.15, zorder=1)
        draw_arrow(points[-2], points[-1])

    # Row 1: Ingestion & Semantic Issue Discovery (y = 3.55, h = 0.90)
    r1_y, r1_h = 3.55, 0.90
    r1_w = 1.92
    r1_xs = [0.15, 2.39, 4.63, 6.87, 9.11]
    r1_nodes = [
        ("Feedback Sources", "Airline / SaaS / uploads"),
        ("Data Ingestion", "Clean, validate, deduplicate"),
        ("Semantic NLP", "SBERT embeddings (384-D)"),
        ("Issue Discovery", "SVD(10-D) + K-Means"),
        ("Cluster Profiles", "c-TF-IDF topics, centroids"),
    ]
    for x, (t, s) in zip(r1_xs, r1_nodes):
        draw_node(x, r1_y, r1_w, r1_h, t, s)

    for i in range(len(r1_xs) - 1):
        draw_arrow((r1_xs[i] + r1_w + 0.02, r1_y + r1_h / 2), (r1_xs[i + 1] - 0.02, r1_y + r1_h / 2))

    # Row 2: Enrichment, Temporal Trends, Scoring & Candidate Factor Mining (y = 1.85, h = 0.96)
    r2_y, r2_h = 1.85, 0.96
    r2_specs = [
        (0.45, 2.30, "Sentiment & Aspects", "RoBERTa + grammar aspects"),
        (3.05, 2.40, "Temporal Modeling", "Z-score, EWMA, CUSUM, Bayes"),
        (5.75, 2.55, "EmergingScore Ranker", "Growth + vol + recent +\nnegativity + coherence"),
        (8.60, 2.45, "Candidate Factors", "Fisher test, Lift, NPMI, BH-FDR"),
    ]
    for x, w, t, s in r2_specs:
        draw_node(x, r2_y, w, r2_h, t, s)

    # Clean orthogonal routing from Row 1 to Row 2
    bus1_y = 3.20
    # Feed Ingestion + Semantic NLP into horizontal bus at y=3.20
    ax.plot([r1_xs[1] + r1_w / 2, r1_xs[1] + r1_w / 2], [r1_y - 0.02, bus1_y], color=arrow_col, lw=1.15)
    ax.plot([r1_xs[2] + r1_w / 2, r1_xs[2] + r1_w / 2], [r1_y - 0.02, bus1_y], color=arrow_col, lw=1.15)
    ax.plot([r1_xs[4] + r1_w / 2, r1_xs[4] + r1_w / 2], [r1_y - 0.02, bus1_y], color=arrow_col, lw=1.15)
    ax.plot([1.60, r1_xs[4] + r1_w / 2], [bus1_y, bus1_y], color=arrow_col, lw=1.15)

    # Drops down from bus1_y to Row 2 nodes
    draw_arrow((1.60, bus1_y), (1.60, r2_y + r2_h + 0.02))           # into Sentiment & Aspects
    draw_arrow((4.25, bus1_y), (4.25, r2_y + r2_h + 0.02))           # into Temporal Modeling
    draw_arrow((7.025, bus1_y), (7.025, r2_y + r2_h + 0.02))         # into EmergingScore Ranker
    draw_arrow((9.825, bus1_y), (9.825, r2_y + r2_h + 0.02))         # into Candidate Factors

    # Horizontal dependencies within Row 2
    draw_arrow((0.45 + 2.30 + 0.02, r2_y + r2_h / 2), (3.05 - 0.02, r2_y + r2_h / 2))
    draw_arrow((3.05 + 2.40 + 0.02, r2_y + r2_h / 2), (5.75 - 0.02, r2_y + r2_h / 2))

    # Temporal CUSUM + Cluster Profiles -> Candidate Factors subtle top bypass below bus
    # Row 2 bottom connections to Row 3 (y = 0.42, h = 0.90)
    r3_y, r3_h = 0.42, 0.90
    r3_specs = [
        (0.95, 2.75, "Evidence Audit", "Retrieve, factor-match, stance"),
        (4.25, 2.95, "Backend & Storage", "FastAPI, immutable snapshot, SQLite"),
        (7.75, 2.85, "Research Dashboard", "React / TypeScript interactive UI"),
    ]
    for x, w, t, s in r3_specs:
        draw_node(x, r3_y, w, r3_h, t, s, highlight=(t == "Backend & Storage"))

    bus2_y = 1.56
    # EmergingScore & Candidate Factors feed Backend & Storage; Candidate Factors also informs Evidence Audit
    ax.plot([7.025, 7.025], [r2_y - 0.02, bus2_y], color=arrow_col, lw=1.15)
    ax.plot([9.825, 9.825], [r2_y - 0.02, bus2_y], color=arrow_col, lw=1.15)
    ax.plot([2.325, 9.825], [bus2_y, bus2_y], color=arrow_col, lw=1.15)

    draw_arrow((2.325, bus2_y), (2.325, r3_y + r3_h + 0.02))         # -> Evidence Audit
    draw_arrow((5.725, bus2_y), (5.725, r3_y + r3_h + 0.02))         # -> Backend & Storage

    # Row 3 horizontal arrows
    draw_arrow((0.95 + 2.75 + 0.02, r3_y + r3_h / 2), (4.25 - 0.02, r3_y + r3_h / 2))
    draw_arrow((4.25 + 2.95 + 0.02, r3_y + r3_h / 2), (7.75 - 0.02, r3_y + r3_h / 2))

    ax.text(
        0.15,
        0.08,
        "Each pipeline run publishes an atomic read-only AnalysisSnapshot; evidence retrieval queries the active snapshot.",
        fontsize=7.6,
        color="#475569",
        ha="left",
        va="bottom",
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


if __name__ == "__main__":
    generate_architecture_diagram()
    generate_clustering_benchmark()
    generate_svd_sweep()
    generate_sentiment_cm()
    generate_evidence_ablation()
    print("All report figures generated successfully.")

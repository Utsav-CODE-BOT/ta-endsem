"""
Idempotently updates Presentables/VoiceMiner_Presentation.pptx to fix visual/clipping bugs,
synchronize metrics/titles/authors/datasets/references with the IEEE 7-page report,
embed live UI screenshots and reproducible experimental charts, and add viva speaker notes.
"""

import json
import os
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PPTX_PATH = os.path.join(ROOT, "Presentables", "VoiceMiner_Presentation.pptx")
FIG_PREVIEW = os.path.join(ROOT, "Presentables", "figures", "preview")
EXP_DIR = os.path.join(ROOT, "experiments")

MAROON = RGBColor(0xB8, 0x11, 0x4F)
DARK_TEXT = RGBColor(0x1E, 0x1E, 0x1E)
MUTED_TEXT = RGBColor(0x5D, 0x5D, 0x5D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE_GRAY = RGBColor(0xD6, 0xD6, 0xD6)
HDR_FILL = RGBColor(0xF2, 0xF2, 0xF2)
ROW_ALT = RGBColor(0xF9, 0xF9, 0xF9)
ROW_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT_NAME = "Georgia"


def _set_text(shape, text: str, pt: float = None, bold: bool = None, color: RGBColor = None, align=None):
    tf = shape.text_frame
    tf.word_wrap = True
    tf.clear()
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    if pt is not None:
        r.font.size = Pt(pt)
    if bold is not None:
        r.font.bold = bold
    if color is not None:
        r.font.color.rgb = color


def _add_textbox(slide, left, top, width, height, text, pt=15.0, bold=False, color=DARK_TEXT, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(pt)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def _add_rect(slide, left, top, width, height, fill_rgb=ROW_ALT, line_rgb=LINE_GRAY):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_rgb
    sh.line.color.rgb = line_rgb
    sh.line.width = Pt(1.0)
    return sh


def _add_line(slide, x1, y1, x2, y2, color=LINE_GRAY, width_pt=1.0):
    conn = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    return conn


def _clear_body_shapes(slide):
    """Remove all shapes except Title placeholder (idx 0) and footer slide-number box."""
    to_remove = []
    for sh in slide.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 0:
            continue
        if sh.left.inches < 1.2 and sh.top.inches > 6.9:
            continue
        to_remove.append(sh._element)
    for el in to_remove:
        el.getparent().remove(el)


def _setup_content_chrome(slide, title_text: str, subtitle_text: str, page_num: int):
    for sh in slide.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 0:
            sh.text = title_text
        elif sh.is_placeholder and sh.placeholder_format.idx != 0:
            sh._element.getparent().remove(sh._element)

    num_box = None
    for sh in slide.shapes:
        if sh.has_text_frame and sh.left.inches < 1.2 and sh.top.inches > 6.9:
            num_box = sh
            break
    if num_box is None:
        _add_textbox(slide, 0.70, 7.06, 0.48, 0.25, str(page_num), pt=11.5, color=WHITE)
    else:
        _set_text(num_box, str(page_num), pt=11.5, bold=False, color=WHITE)

    _add_textbox(slide, 0.80, 1.36, 11.80, 0.42, subtitle_text, pt=20.0, bold=True, color=DARK_TEXT)
    _add_line(slide, 0.80, 1.84, 12.60, 1.84, color=LINE_GRAY, width_pt=0.9)


def _draw_styled_table(slide, x, top, col_widths, headers, rows, header_h=0.50, row_h=0.64, hdr_pt=14.5, cell_pt=13.8):
    total_w = sum(col_widths)
    _add_rect(slide, x, top, total_w, header_h, fill_rgb=HDR_FILL, line_rgb=LINE_GRAY)
    cx = x
    for w in col_widths[:-1]:
        cx += w
        _add_line(slide, cx, top, cx, top + header_h, color=LINE_GRAY, width_pt=0.8)

    cx = x
    for h_txt, w in zip(headers, col_widths):
        tb = _add_textbox(slide, cx + 0.08, top + 0.06, w - 0.16, header_h - 0.10, h_txt, pt=hdr_pt, bold=True, color=DARK_TEXT)
        tb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        cx += w

    cur_y = top + header_h
    for r_idx, row in enumerate(rows):
        fill = ROW_WHITE if (r_idx % 2 == 0) else ROW_ALT
        _add_rect(slide, x, cur_y, total_w, row_h, fill_rgb=fill, line_rgb=LINE_GRAY)
        cx = x
        for w in col_widths[:-1]:
            cx += w
            _add_line(slide, cx, cur_y, cx, cur_y + row_h, color=LINE_GRAY, width_pt=0.8)
        cx = x
        for val, w in zip(row, col_widths):
            tb = _add_textbox(slide, cx + 0.08, cur_y + 0.05, w - 0.16, row_h - 0.10, val, pt=cell_pt, bold=False, color=DARK_TEXT)
            tb.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            cx += w
        cur_y += row_h
    return cur_y


def _move_slide(prs: Presentation, old_idx: int, new_idx: int):
    sldIdLst = prs.slides._sldIdLst
    slides = list(sldIdLst)
    el = slides[old_idx]
    sldIdLst.remove(el)
    sldIdLst.insert(new_idx, el)


def _find_slide_by_title(prs: Presentation, prefix: str):
    for s in prs.slides:
        for sh in s.shapes:
            if sh.is_placeholder and sh.placeholder_format.idx == 0:
                if sh.text.strip().lower().startswith(prefix.lower()):
                    return s
    return None


def _delete_slide(prs: Presentation, slide):
    if slide is None:
        return
    sldIdLst = prs.slides._sldIdLst
    rId = None
    for sldId in list(sldIdLst):
        if prs.slides.get(sldId.id) is slide:
            rId = sldId.rId
            sldIdLst.remove(sldId)
            break
    if rId is not None:
        prs.part.drop_rel(rId)


def _set_footer_num(slide, page_num: int):
    num_box = None
    for sh in slide.shapes:
        if sh.has_text_frame and sh.left.inches < 1.2 and sh.top.inches > 6.9:
            num_box = sh
            break
    if num_box is None:
        _add_textbox(slide, 0.70, 7.06, 0.48, 0.25, str(page_num), pt=11.5, color=WHITE)
    else:
        _set_text(num_box, str(page_num), pt=11.5, bold=False, color=WHITE)


def _crop_ui_panels():
    """Crop redundant left nav sidebar from real UI screenshots while keeping breadcrumbs & aspect ratio."""
    crops = [
        ("ui_overview.png", "ui_overview_panel.png", (436, 26, 2708, 1664)),
        ("ui_rootcause.png", "ui_rootcause_panel.png", (436, 26, 2708, 1664)),
    ]
    for src_name, dst_name, box in crops:
        src = os.path.join(FIG_PREVIEW, src_name)
        dst = os.path.join(FIG_PREVIEW, dst_name)
        with Image.open(src) as im:
            im.crop(box).save(dst, format="PNG", optimize=True)
        print(f"Cropped lossless UI panel: {dst_name}")


def _set_notes(slide, note_text: str):
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = note_text


def main():
    _crop_ui_panels()
    cb = json.load(open(os.path.join(EXP_DIR, "clustering_benchmark.json"), encoding="utf-8"))
    se = json.load(open(os.path.join(EXP_DIR, "sentiment_evaluation.json"), encoding="utf-8"))
    ea = json.load(open(os.path.join(EXP_DIR, "ablation", "empirical_ablation_results.json"), encoding="utf-8"))

    prs = Presentation(PPTX_PATH)

    # Remove redundant Implementation Details slide if present to keep exact 15-slide structure
    s_impl = _find_slide_by_title(prs, "Implementation Details")
    if s_impl is not None:
        _delete_slide(prs, s_impl)

    # 1. Slide 1: Aligned Title + Full Formal Names & Roll Order (matches IEEE paper)
    s1 = prs.slides[0]
    for idx, sh in enumerate(s1.shapes):
        if idx == 1:
            sh.left = Inches(0.85)
            sh.top = Inches(5.22)
            sh.width = Inches(4.55)
            sh.height = Inches(1.46)
        elif idx == 2:
            sh.left = Inches(6.05)
        elif idx == 3:
            sh.left = Inches(5.78)
            sh.top = Inches(5.30)
            sh.height = Inches(1.70)
        elif idx == 5:
            _set_text(
                sh,
                "Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery",
                pt=22.0,
                bold=False,
                color=WHITE,
                align=PP_ALIGN.CENTER,
            )
            sh.left = Inches(0.65)
            sh.width = Inches(12.03)
        elif idx == 7:
            sh.left = Inches(6.05)
        elif idx == 8:
            sh.left = Inches(6.05)
            sh.width = Inches(4.10)
            _set_text(sh, "Tholeti Rishhav Sayyi", pt=15.0, color=WHITE)
        elif idx == 9:
            sh.left = Inches(10.25)
            sh.width = Inches(2.55)
            _set_text(sh, "BL.AI.U4AID24070", pt=15.0, color=WHITE)
        elif idx == 10:
            sh.left = Inches(6.05)
            sh.width = Inches(4.10)
            _set_text(sh, "Utsav D", pt=15.0, color=WHITE)
        elif idx == 11:
            sh.left = Inches(10.25)
            sh.width = Inches(2.55)
            _set_text(sh, "BL.AI.U4AID24071", pt=15.0, color=WHITE)
        elif idx == 12:
            sh.left = Inches(6.05)
            sh.width = Inches(4.10)
            _set_text(sh, "Busireddy Lakshmi Narasimha Reddy", pt=15.0, color=WHITE)
        elif idx == 13:
            sh.left = Inches(10.25)
            sh.width = Inches(2.55)
            _set_text(sh, "BL.AI.U4AID24086", pt=15.0, color=WHITE)

    # 2. Slide 2: Eliminate orphan line
    s2 = _find_slide_by_title(prs, "Introduction")
    sh12 = s2.shapes[12]
    sh12.left = Inches(0.85)
    sh12.width = Inches(11.80)
    _set_text(
        sh12,
        "VoiceMiner unites semantic discovery, temporal prioritization, and traceable evidence.",
        pt=18.5,
        bold=True,
        color=DARK_TEXT,
    )

    # 3. Slide 3: Clear separation between label and text
    s3 = _find_slide_by_title(prs, "Problem Statement")
    s3.shapes[6].width = Inches(1.75)
    s3.shapes[7].left = Inches(2.85)
    s3.shapes[7].width = Inches(9.45)
    s3.shapes[8].width = Inches(1.75)
    s3.shapes[9].left = Inches(2.85)
    s3.shapes[9].width = Inches(9.45)

    # 4. Slide 7: Embed Corrected Phase 3 Architecture Diagram cleanly with aspect ratio preserved
    s7 = _find_slide_by_title(prs, "Proposed Methodology")
    _clear_body_shapes(s7)
    _setup_content_chrome(
        s7,
        "Proposed Methodology",
        "System architecture: parallel prioritization and candidate-factor branches",
        7,
    )
    arch_img = os.path.join(FIG_PREVIEW, "architecture.png")
    with Image.open(arch_img) as im:
        aw, ah = im.size
    max_w, max_h = 11.40, 4.72
    scale = min(max_w / aw, max_h / ah)
    disp_w, disp_h = aw * scale, ah * scale
    disp_x = (13.333 - disp_w) / 2.0
    disp_y = 1.94 + (max_h - disp_h) / 2.0
    s7.shapes.add_picture(arch_img, Inches(disp_x), Inches(disp_y), width=Inches(disp_w), height=Inches(disp_h))

    # 5. Slide 8: Consolidated Module-wise Methodology & Implementation Slide
    s8 = _find_slide_by_title(prs, "Module-wise Methodology") or _find_slide_by_title(prs, "Methodology & Implementation")
    _clear_body_shapes(s8)
    _setup_content_chrome(
        s8,
        "Methodology & Implementation",
        "Processing modules, technology stack, and runtime safeguards",
        8,
    )
    end_y8 = _draw_styled_table(
        s8,
        x=0.80,
        top=1.94,
        col_widths=[2.65, 4.75, 4.35],
        headers=["Module / Layer", "Method & Libraries", "Output & Runtime Role"],
        rows=[
            ["Ingestion & Preprocess", "Python, pandas; CSV/JSON/XLS validation, dedup", "Cleaned feedback, IDs & preserved timestamps"],
            ["Semantic NLP & Aspects", "Sentence-BERT (384-D), RoBERTa, anchor/rules", "Embeddings, 3-class sentiment & aspects"],
            ["Issue Clustering", "scikit-learn TruncatedSVD (10-D), K-Means, c-TF-IDF", "Cluster profiles, labels & empirical coherence"],
            ["Branch A: Temporal & Score", "Prior-only Z-score, EWMA, CUSUM, Bayes; Ranker", "Growth trends & weighted EmergingScore"],
            ["Branch B: Factor & Stance", "SciPy Fisher test, Lift/NPMI, BH-FDR, NetworkX", "Screened factors & hypothesis-checked stance"],
            ["Serving & Research UI", "FastAPI, SQLAlchemy, SQLite; React, TypeScript", "Atomic AnalysisSnapshot, rollback & dashboard"],
        ],
        header_h=0.44,
        row_h=0.61,
        hdr_pt=14.0,
        cell_pt=12.6,
    )
    _add_textbox(
        s8, 0.80, end_y8 + 0.16, 11.75, 0.50,
        "Safeguards: Requires ≥5 valid timestamps & ≥50% coverage (else TEMPORAL_UNAVAILABLE)  |  "
        "CORS allowlist enforced  |  78 passing automated pytest tests.",
        pt=12.6, color=MUTED_TEXT,
    )

    # 6. Slide 9: EmergingScore Weights, Sensitivity & Controlled Surge Validation
    s9 = _find_slide_by_title(prs, "EmergingScore")
    _clear_body_shapes(s9)
    _setup_content_chrome(
        s9,
        "EmergingScore and Evidence Logic",
        "Weighted prioritization (5 signals), sensitivity & surge checks",
        9,
    )
    _add_textbox(
        s9, 0.82, 1.92, 11.75, 0.34,
        "Score = 0.30 Growth (sigmoid, 0%→0.50) + 0.20 Volume + 0.20 Recentness + 0.20 Neg. Sentiment + 0.10 Coherence",
        pt=13.4, bold=True, color=DARK_TEXT,
    )
    end_y9 = _draw_styled_table(
        s9,
        x=0.82,
        top=2.30,
        col_widths=[2.50, 1.15, 8.05],
        headers=["Signal / Guardrail", "Weight", "Operational Meaning & Sensitivity / Surge Findings"],
        rows=[
            ["Growth rate", "30%", "Logistic surge rate over baseline (0%→0.50 floor = +0.15 score baseline)"],
            ["Issue volume", "20%", "Log-scaled cluster share; high-volume stable control stays Rank #5 (0.5915)"],
            ["Recentness", "20%", "Recent-window share; pairs with Growth to detect #1 sudden surge (0.7550)"],
            ["Neg. sentiment", "20%", "Cluster negative polarity fraction; shifts Top-1 only under heavy 45% bias"],
            ["Cluster coherence", "10%", "Empirical c-TF-IDF tightness; separated from HIGH/LOW_SAMPLE_SUPPORT"],
        ],
        header_h=0.40,
        row_h=0.46,
        hdr_pt=12.6,
        cell_pt=11.8,
    )
    _add_rect(s9, 0.82, end_y9 + 0.14, 11.70, 1.62, fill_rgb=ROW_ALT, line_rgb=LINE_GRAY)
    _add_textbox(
        s9, 0.94, end_y9 + 0.20, 11.46, 1.50,
        "Verified Sensitivity & Controlled Synthetic Validation (Seed = 42, Production Weights Preserved):\n"
        "• 7 Weight Scenarios + 200 Dirichlet Perturbations (N=999 airline issues): Mean Spearman ρ = 0.9774 (min 0.8286), Top-3 overlap = 1.00.\n"
        "• 10 Controlled Synthetic Scenarios (3 injected surges vs 7 controls/guardrails): Default detects Top-1 surge (P@3 = R@3 = 0.67 vs Raw Volume 0.33);\n"
        "  Missing/Sparse timestamps trigger TEMPORAL_UNAVAILABLE / SPARSE_DATA guardrails cleanly. (Synthetic validation ≠ real outage accuracy.)",
        pt=11.4, color=DARK_TEXT,
    )

    # 7. Slide 10: Dataset roles and expanded held-out splits
    s10 = _find_slide_by_title(prs, "Data Description")
    _clear_body_shapes(s10)
    _setup_content_chrome(s10, "Data Description", "Datasets, deduplication & held-out evaluation splits (Airline corpus = 14,640 raw)", 10)
    end_y = _draw_styled_table(
        s10,
        x=0.82,
        top=1.96,
        col_widths=[3.45, 3.85, 4.34],
        headers=["Dataset / Split", "Records Used", "Research Role"],
        rows=[
            ["Airline UI demo / legacy slice", "999 valid demo  |  498 ablation", "Interactive UI demo & historical A0–A6"],
            ["External clustering split (9 classes)", "7,896 clean (6,316 train / 1,580 eval)", "K=4–12 sweep, NMI/ARI & 3-seed stability"],
            ["Full sentiment split (3 classes)", "14,132 clean (11,305 train / 2,827 eval)", "LogReg (3-fold CV) vs. RoBERTa + paired tests"],
            ["Legacy sentiment  |  Synthetic SaaS", "120 labeled  |  500 synthetic", "Prior baseline  |  Cross-domain UI demo"],
        ],
        header_h=0.46,
        row_h=0.66,
        hdr_pt=14.2,
        cell_pt=12.8,
    )
    _add_textbox(s10, 0.85, end_y + 0.22, 1.95, 0.38, "Typical fields", pt=15.5, bold=True, color=DARK_TEXT)
    _add_textbox(
        s10, 2.95, end_y + 0.20, 9.50, 0.58,
        "Feedback text • record ID • timestamp (when available) • sentiment label / negativereason (eval-only)",
        pt=14.4, color=DARK_TEXT,
    )
    _add_textbox(
        s10, 0.85, 6.46, 11.60, 0.30,
        "Leakage control: Exact tweet_id & normalized-text deduplication prior to stratified 80/20 splits (seed 42); negativereason never enters clustering.",
        pt=12.8, color=MUTED_TEXT,
    )

    # 8. Slide 11: Live Web Application Interface with tightly cropped readable panels
    ui_slide = _find_slide_by_title(prs, "Application Interface")
    if ui_slide is None:
        ui_slide = prs.slides.add_slide(prs.slide_layouts[1])
        added_new_ui = True
    else:
        _clear_body_shapes(ui_slide)
        added_new_ui = False

    _setup_content_chrome(
        ui_slide,
        "Application Interface",
        "Interactive dashboard & evidence investigation (Airline demo, N = 999)",
        11,
    )
    ov_path = os.path.join(FIG_PREVIEW, "ui_overview_panel.png")
    rc_path = os.path.join(FIG_PREVIEW, "ui_rootcause_panel.png")
    with Image.open(ov_path) as im:
        ow, oh = im.size
    with Image.open(rc_path) as im:
        rw, rh = im.size
    img_w = 5.30
    img_h = img_w * (oh / ow)
    rc_h = img_w * (rh / rw)
    y_img = 1.94
    x_left, x_right = 1.05, 6.98
    _add_rect(ui_slide, x_left - 0.02, y_img, img_w + 0.04, img_h + 0.04, fill_rgb=ROW_WHITE, line_rgb=LINE_GRAY)
    ui_slide.shapes.add_picture(ov_path, Inches(x_left), Inches(y_img + 0.02), width=Inches(img_w), height=Inches(img_h))

    _add_rect(ui_slide, x_right - 0.02, y_img, img_w + 0.04, rc_h + 0.04, fill_rgb=ROW_WHITE, line_rgb=LINE_GRAY)
    ui_slide.shapes.add_picture(rc_path, Inches(x_right), Inches(y_img + 0.02), width=Inches(img_w), height=Inches(rc_h))

    cap_y = y_img + max(img_h, rc_h) + 0.12
    _add_textbox(
        ui_slide, x_left, cap_y, img_w, 0.50,
        "Overview Console: Sentiment split, top aspects, 7-emotion spectrum & entities.",
        pt=12.6, bold=False, color=DARK_TEXT,
    )
    _add_textbox(
        ui_slide, x_right, cap_y, img_w, 0.50,
        "Root-Cause Investigation: Lift, PMI, BH-FDR cards, NetworkX graph & guardrail.",
        pt=12.6, bold=False, color=DARK_TEXT,
    )
    _add_textbox(
        ui_slide, 0.80, 6.50, 11.75, 0.28,
        "Supports Airline Twitter feedback and synthetic SaaS cross-domain switching with real-time single-text triage.",
        pt=12.4, color=MUTED_TEXT,
    )

    # 9. Slide 12: Results and Analysis — Held-Out Clustering (N=1,580, K=6) & Expanded Sentiment (N=2,827)
    s_res = _find_slide_by_title(prs, "Results and Analysis")
    _clear_body_shapes(s_res)
    _setup_content_chrome(
        s_res,
        "Results and Analysis",
        "Held-out clustering (N = 1,580, K = 6) & sentiment benchmark (N = 2,827)",
        12,
    )

    # Left column: Held-out K=6 external clustering evaluation (N=1,580)
    _add_textbox(s_res, 0.80, 1.92, 5.75, 0.30, "Held-Out K = 6 External Clustering (N = 1,580)", pt=13.6, bold=True, color=DARK_TEXT)
    _draw_styled_table(
        s_res,
        x=0.80,
        top=2.24,
        col_widths=[3.15, 1.30, 1.30],
        headers=["Model", "NMI ↑", "ARI ↑"],
        rows=[
            ["TF-IDF + K-Means", "0.1138", "0.0356"],
            ["Raw SBERT + K-Means", "0.1650", "0.1309"],
            ["SBERT + SVD-10 + K-Means", "0.1618", "0.1265"],
        ],
        header_h=0.38,
        row_h=0.38,
        hdr_pt=12.6,
        cell_pt=12.2,
    )
    _add_textbox(
        s_res, 0.80, 3.80, 5.75, 0.54,
        "• Default K=6 kept (stability 0.642; K=4 peak internal; K=5/9/10 ≥ 0.948).\n"
        "• EmergingScore: ρ=0.9774; surge P@3=0.67; stance human eval pending.",
        pt=10.2, color=MUTED_TEXT,
    )
    clust_fig = os.path.join(FIG_PREVIEW, "enhanced_clustering_validation.png")
    with Image.open(clust_fig) as im:
        cw, ch = im.size
    c_scale = min(5.65 / cw, 2.12 / ch)
    c_w, c_h = cw * c_scale, ch * c_scale
    _add_rect(s_res, 0.80, 4.42, 5.75, 2.22, fill_rgb=ROW_WHITE, line_rgb=LINE_GRAY)
    s_res.shapes.add_picture(
        clust_fig,
        Inches(0.80 + (5.75 - c_w) / 2.0),
        Inches(4.42 + (2.22 - c_h) / 2.0),
        width=Inches(c_w),
        height=Inches(c_h),
    )

    # Right column: Held-out Sentiment Benchmark (N=2,827)
    _add_textbox(s_res, 6.80, 1.92, 5.75, 0.30, "Held-Out Sentiment Comparison (N = 2,827)", pt=13.6, bold=True, color=DARK_TEXT)
    _draw_styled_table(
        s_res,
        x=6.80,
        top=2.24,
        col_widths=[2.45, 0.90, 1.20, 1.20],
        headers=["Model", "Test N", "Accuracy", "Macro-F1"],
        rows=[
            ["TF-IDF + LogReg", "2,827", "80.16%", "0.7452"],
            ["Twitter-RoBERTa", "2,827", "82.28%", "0.7697"],
        ],
        header_h=0.40,
        row_h=0.43,
        hdr_pt=11.6,
        cell_pt=12.0,
    )
    _add_textbox(
        s_res, 6.80, 3.56, 5.75, 0.82,
        "• Paired test (N=5,000 boot): ΔAcc +2.12pp, McNemar exact p = 0.0176.\n"
        "• Neutral recall: LogReg 0.6707 vs. RoBERTa 0.6224; 0/2,827 RoBERTa failures.\n"
        "• Uncached CPU infer: LogReg 0.115s vs. RoBERTa 213.2s (Legacy N=120: 83.33%).",
        pt=10.5, color=MUTED_TEXT,
    )
    sent_fig = os.path.join(FIG_PREVIEW, "sentiment_full_comparison.png")
    with Image.open(sent_fig) as im:
        sw, sh = im.size
    s_scale = min(5.65 / sw, 2.12 / sh)
    s_w, s_h = sw * s_scale, sh * s_scale
    _add_rect(s_res, 6.80, 4.42, 5.75, 2.22, fill_rgb=ROW_WHITE, line_rgb=LINE_GRAY)
    s_res.shapes.add_picture(
        sent_fig,
        Inches(6.80 + (5.75 - s_w) / 2.0),
        Inches(4.42 + (2.22 - s_h) / 2.0),
        width=Inches(s_w),
        height=Inches(s_h),
    )

    # 10. Slide 13: Ablation Study (A0-A6)
    s_abl = _find_slide_by_title(prs, "Ablation Study")
    _clear_body_shapes(s_abl)
    _setup_content_chrome(
        s_abl,
        "Ablation Study (A0–A6)",
        "Empirical comparison — identical 498-record airline sample",
        13,
    )
    a0 = ea["configurations"]["A0_full_system"]
    _draw_styled_table(
        s_abl,
        x=0.80,
        top=1.98,
        col_widths=[1.85, 3.15, 3.55],
        headers=["Config", "Change tested", "Measured observation"],
        rows=[
            ["A0 — Reference", "Full pipeline (dataset labels)", f"Sil. {a0['clustering_silhouette']:.4f}; DB {a0['davies_bouldin']:.4f}; top {a0['top_issue_score']:.4f}"],
            ["A1 — No temporal", "Static volume & sentiment only", "Issue ranks shift up to 2 positions; top changes"],
            ["A2 — No SBERT", "Lexical TF-IDF + K-Means", "Sil. 0.0176; DB 6.3747"],
            ["A3 — No sentiment", "Remove negative weight", "Issue ranks shift up to 1 position"],
            ["A4 — No FDR", "Raw vs BH-FDR factor test", "3 raw factors → 2 retained after FDR"],
            ["A5 — No stance", "Naive sentiment vs stance rules", "14 naive vs 6 verified + 9 uncertain (top-15)"],
            ["A6 — No SVD", "Raw 384-D SBERT + K-Means", "Sil. 0.0347; DB 3.8406"],
        ],
        header_h=0.45,
        row_h=0.55,
        hdr_pt=13.5,
        cell_pt=12.0,
    )

    _add_rect(s_abl, 9.52, 1.98, 3.08, 4.30, fill_rgb=ROW_ALT, line_rgb=LINE_GRAY)
    _add_textbox(s_abl, 9.60, 2.06, 2.92, 0.34, "A5 Evidence Guard (N = 15)", pt=12.8, bold=True, color=DARK_TEXT, align=PP_ALIGN.CENTER)
    _add_rect(s_abl, 9.62, 2.48, 2.88, 2.02, fill_rgb=ROW_WHITE, line_rgb=LINE_GRAY)
    s_abl.shapes.add_picture(os.path.join(FIG_PREVIEW, "evidence_ablation.png"), Inches(9.66), Inches(2.58), width=Inches(2.80))
    _add_textbox(
        s_abl, 9.65, 4.62, 2.82, 1.56,
        "• 8 of 14 naive 'supporting' quotes lacked a verified reference to candidate 'delay'.\n"
        "• Saved A0 top issue records 0 verified supporting quotes, demonstrating honest abstention.",
        pt=11.8, color=DARK_TEXT,
    )
    _add_textbox(
        s_abl, 0.80, 6.46, 11.75, 0.32,
        "Note: A0 uses dataset sentiment labels; A5 reports rule-based stance/abstention rather than annotated stance accuracy.",
        pt=12.8, color=MUTED_TEXT,
    )

    # 11. Slide 14: Discussion and Limitations (updated for held-out clustering & sentiment evidence)
    s_disc = _find_slide_by_title(prs, "Discussion and Limitations")
    _clear_body_shapes(s_disc)
    _setup_content_chrome(
        s_disc,
        "Discussion and Limitations",
        "Scientific interpretation, statistical scope & remaining caveats",
        14,
    )
    _add_textbox(s_disc, 0.85, 1.98, 11.65, 0.36, "Interpretation of Verified Results", pt=16.5, bold=True, color=DARK_TEXT)
    _add_textbox(
        s_disc, 1.00, 2.38, 11.40, 1.48,
        "• Contextual embeddings outperform TF-IDF on N=1,580 held-out labels (NMI 0.1618–0.1650 vs. 0.1138); Raw SBERT edges out SVD-10 while SVD cuts clustering dims (384→10).\n"
        "• Zero-shot Twitter-RoBERTa beats 3-fold-CV LogReg on N=2,827 test tweets (82.28% vs. 80.16%, McNemar p=0.0176); LogReg keeps higher neutral recall (0.6707 vs. 0.6224).\n"
        "• Weight sensitivity confirms robust EmergingScore rankings (ρ=0.9774) and synthetic surge/guardrail behavior (Top-1, P@3=0.67), while CORS allowlist & 78 pytest tests harden the API.",
        pt=13.2, color=DARK_TEXT,
    )
    _add_textbox(s_disc, 0.85, 4.00, 11.65, 0.36, "Methodological Limitations & Governance Boundaries", pt=16.5, bold=True, color=DARK_TEXT)
    _add_textbox(
        s_disc, 1.00, 4.40, 11.40, 2.15,
        "• Heuristic EmergingScore weights map 0% growth to 0.50 (+0.15 baseline) and depend on synthetic scenarios for surge benchmarking—not real-world outage logs.\n"
        "• Evidence stance lacks independent human labels: a 100-item blind annotation set is prepared (NOT RUN — AWAITING HUMAN ANNOTATIONS); Fisher/BH-FDR yields statistical hypotheses, never causal proof.\n"
        "• Modest clustering NMI/ARI (~0.16/0.13) reflects single-label annotations; K=6 trades stability (0.642) for granularity. Formal MIT licensing awaits team sign-off; local demo requires auth for public use.",
        pt=13.0, color=DARK_TEXT,
    )

    # 12. Slide 15: References
    s_ref = _find_slide_by_title(prs, "References")
    _clear_body_shapes(s_ref)
    _setup_content_chrome(s_ref, "References", "Research publications, models, dataset, and repository", 15)
    refs = [
        "[1] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP.",
        "[2] Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv:2203.05794.",
        "[3] Page, E. S. (1954). Continuous Inspection Schemes. Biometrika, 41(1/2), 100–115.",
        "[4] Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate. JRSS B, 57(1), 289–300.",
        "[5] Cardiff NLP. twitter-roberta-base-sentiment-latest. Hugging Face Model Card.",
        "[6] CrowdFlower. Twitter US Airline Sentiment Corpus. Kaggle Benchmark Dataset.",
        "[7] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825–2830.",
        "[8] VoiceMiner Source Code and Reproducible Experiments (Team 21): github.com/Utsav-CODE-BOT/ta-endsem",
    ]
    ry = 1.98
    for ref in refs:
        _add_textbox(s_ref, 0.88, ry, 11.65, 0.56, ref, pt=13.4, color=DARK_TEXT)
        ry += 0.58

    if added_new_ui:
        _move_slide(prs, len(prs.slides) - 1, 10)

    # Enforce sequential footer numbering across all content slides 2..15
    for idx in range(1, len(prs.slides)):
        _set_footer_num(prs.slides[idx], idx + 1)

    notes_list = [
        "Title Slide: Introduce Team 21 (Tholeti Rishhav Sayyi, Utsav D, Busireddy Lakshmi Narasimha Reddy) and VoiceMiner—an NLP pipeline uniting semantic clustering, temporal trend analysis, statistical candidate-factor mining, and evidence-grounded stance auditing.",
        "Introduction: Highlight why keyword/sentiment dashboards fail—paraphrases scatter issues, static counts hide accelerating glitches, and sentiment alone cannot pinpoint candidate operational factors.",
        "Problem Statement: State the inputs (text, optional timestamps, source, metadata) and 4 outputs (clusters, emerging rankings, candidate factors, and supporting/uncertain evidence).",
        "Literature Summary: Clarify that we combine 4 peer-reviewed building blocks cleanly (SBERT embeddings, c-TF-IDF labels, Page CUSUM change detection, Benjamini-Hochberg FDR) rather than claiming BERTopic verbatim.",
        "Research Gap: Walk row-by-row through the 4 limitations solved and stress causal discipline: candidate associations, not verified causal proof.",
        "Objectives: Summarize the 6 measurable engineering and research objectives from traceable ingestion to web UI and ablation validation.",
        "Architecture Flow: Explain that upstream ingestion/clustering branches cleanly into Branch A (Temporal Analysis independent of sentiment + Sentiment/Volume -> EmergingScore) and Branch B (Aspects/Metadata -> Fisher/Lift/NPMI -> BH-FDR -> Candidate Factors -> Evidence Stance), both published via atomic AnalysisSnapshot to FastAPI/SQLite and React.",
        "Methodology & Implementation: Walk through the 6 layers and highlight guardrails—temporal analysis requires >=5 valid timestamps and >=50% coverage (else TEMPORAL_UNAVAILABLE), atomic SQLite rollback, explicit env-configurable CORS allowlist (credentials disabled), and 78 passing automated pytest tests.",
        "EmergingScore Logic: Explain (1) Why EmergingScore blends 5 weighted signals (0.30 growth + 0.20 volume + 0.20 recentness + 0.20 negative sentiment + 0.10 coherence) rather than raw volume or sentiment alone, and note zero-growth sigmoid maps 0% to 0.50 (+0.15 floor). (2) What happens when weights change: across 7 scenarios and 200 Dirichlet perturbations on the real N=999 airline issues, rankings stay highly consistent (mean Spearman rho=0.9774, Top-3 overlap 1.00), shifting Top-1 only if growth is zeroed out or sentiment weighted at 45%. (3) Controlled synthetic surge scenarios: 10 deterministic scenarios (3 injected surges vs 7 controls/guardrails) test Top-1 surge detection, Precision@3/Recall@3 (0.67 for Default vs 0.33 Raw Volume because sparse 4-item noise is quarantined by SPARSE_DATA / LOW_SAMPLE_SUPPORT flags), and verify missing timestamps safely return TEMPORAL_UNAVAILABLE. (4) Stance verification classifies quotes relative to a specific candidate factor into SUPPORTING/CONTRADICTING/NEUTRAL/UNCERTAIN; even a supporting quote is NOT causal proof without intervention verification.",
        "Data Description: Clarify all dataset splits—999 valid airline UI demo; 498 legacy A0-A6 slice; 7,896 substantive negative tweets (6,316 train / 1,580 held-out eval) for clustering validation; 14,132 deduplicated tweets (11,305 train / 2,827 held-out test) for LogReg vs RoBERTa; 100 blind evidence-stance items prepared awaiting human review; and 500 synthetic SaaS entries for cross-domain UI demo only.",
        "Application Interface: Point to the cropped live Overview Console (999 airline records, 7-emotion cosine anchors) and Root-Cause Investigation page (Lift/NPMI/BH-FDR, NetworkX graph, and non-causal guardrail banner).",
        "Results & Analysis: Cover all viva defense points clearly: (1) Low ~0.03 silhouette reflects multi-topic overlap on a 384-D hypersphere; held-out K=6 N=1,580 NMI (0.1618-0.1650) and ARI (0.1265-0.1309) clearly beat TF-IDF (0.1138 / 0.0356), with K=6 retained alongside higher-stability K=5/9/10. (2) On N=2,827 held-out tweets, zero-shot RoBERTa (82.28%, Macro-F1 0.7697) significantly beats in-domain 3-fold-CV LogReg (80.16%, 0.7452) on paired bootstrap and McNemar exact test (p=0.0176), while LogReg retains higher neutral recall (0.6707 vs 0.6224) and 1,860x faster warm CPU speed. (3) Highlight Precision@3/Recall@3 (0.67) in controlled synthetic surge validation vs Raw Volume (0.33), noting synthetic tests never prove real-world outage recall. (4) State clearly that the 100-item human stance evaluation is prepared blind and awaits human labeling (no fabricated stance scores).",
        "Ablation Study (A0-A6): Explain rank displacement on the legacy N=498 slice (A1 shifts up to 2 spots; A3 shifts 1), FDR pruning (3->2 factors in A4), and the A5 chart showing 8 of 14 naive quotes abstained when checking candidate factor 'delay'.",
        "Discussion & Limitations: Summarize remaining limitations honestly—heuristic EmergingScore weights (zero-growth 0.50 floor), controlled synthetic surge tests are not real-world incident logs, 100-item evidence stance awaits genuine human annotation (what human review establishes is inter-annotator Cohen's kappa and factor-level stance precision/recall), candidate factors show association not causation, MIT licensing awaits team approval, and CORS hardening does not replace authentication on public servers.",
        "References: Acknowledge all foundational papers, the CardiffNLP sentiment model, Kaggle dataset, scikit-learn, and the reproducible GitHub repository.",
    ]
    assert len(prs.slides) == 15, f"Expected 15 slides, found {len(prs.slides)}"
    for s_idx, note in enumerate(notes_list):
        _set_notes(prs.slides[s_idx], note)

    prs.save(PPTX_PATH)
    print(f"Successfully updated {PPTX_PATH} ({len(prs.slides)} slides).")


if __name__ == "__main__":
    main()

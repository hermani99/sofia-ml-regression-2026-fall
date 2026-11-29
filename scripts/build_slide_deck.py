"""Generate the publication-grade PDF slide deck (`slides/approach.pdf`) using ReportLab."""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

from sofia_ml.config import ProjectPaths

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Widescreen 16:9 canvas (960 x 540 pt)
PAGE_W = 13.333 * inch
PAGE_H = 7.5 * inch
MARGIN_X = 0.55 * inch

# Cohesive palette (deep navy, slate, royal blue, emerald accent)
NAVY = colors.HexColor("#0F172A")
SLATE_DARK = colors.HexColor("#1E293B")
SLATE_MED = colors.HexColor("#475569")
SLATE_LIGHT = colors.HexColor("#94A3B8")
BG_LIGHT = colors.HexColor("#F8FAFC")
CARD_BG = colors.HexColor("#FFFFFF")
CARD_BORDER = colors.HexColor("#E2E8F0")
BLUE = colors.HexColor("#2563EB")
BLUE_SOFT = colors.HexColor("#EFF6FF")
EMERALD = colors.HexColor("#059669")
EMERALD_SOFT = colors.HexColor("#ECFDF5")
RED = colors.HexColor("#DC2626")
RED_SOFT = colors.HexColor("#FEF2F2")
AMBER = colors.HexColor("#D97706")
WHITE = colors.white

REPO_URL = "https://github.com/hermani99/sofia-ml-regression-2026-fall"
FINAL_CODE_URL = f"{REPO_URL}/blob/main/scripts/train_final.py"
MODEL_CODE_URL = f"{REPO_URL}/blob/main/src/sofia_ml/structural.py"


def _draw_wrapped_text(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    max_width: float,
    *,
    font: str = "Helvetica",
    size: float = 11.0,
    leading: float = 15.5,
    color: colors.Color = SLATE_DARK,
) -> float:
    """Draw word-wrapped text downward from y and return the new y position."""
    c.setFont(font, size)
    c.setFillColor(color)
    words = text.split()
    line = ""
    curr_y = y
    for word in words:
        trial = f"{line} {word}".strip()
        if c.stringWidth(trial, font, size) <= max_width:
            line = trial
        else:
            if line:
                c.drawString(x, curr_y, line)
                curr_y -= leading
            line = word
    if line:
        c.drawString(x, curr_y, line)
        curr_y -= leading
    return curr_y


def _draw_bullets(
    c: canvas.Canvas,
    items: list[tuple[str, str]],
    x: float,
    y: float,
    max_width: float,
    *,
    size: float = 10.8,
    leading: float = 15.0,
    gap: float = 7.0,
    bullet_color: colors.Color = BLUE,
) -> float:
    """Draw bold-lead bullet items with clean wrapping."""
    curr_y = y
    for lead, body in items:
        c.setFillColor(bullet_color)
        c.circle(x + 4, curr_y + 3.5, 2.7, stroke=0, fill=1)
        full = f"{lead} {body}" if lead else body
        # Draw lead inline if short, else wrap cleanly
        lead_w = c.stringWidth(lead + " ", "Helvetica-Bold", size) if lead else 0.0
        if lead and lead_w < max_width * 0.65:
            c.setFont("Helvetica-Bold", size)
            c.setFillColor(NAVY)
            c.drawString(x + 14, curr_y, lead)
            # Wrap remainder starting after lead on first line
            words = body.split()
            first_line = ""
            rest_words: list[str] = []
            avail_first = max_width - 14 - lead_w
            for idx, w in enumerate(words):
                trial = f"{first_line} {w}".strip()
                if c.stringWidth(trial, "Helvetica", size) <= avail_first:
                    first_line = trial
                else:
                    rest_words = words[idx:]
                    break
            c.setFont("Helvetica", size)
            c.setFillColor(SLATE_DARK)
            c.drawString(x + 14 + lead_w, curr_y, first_line)
            curr_y -= leading
            if rest_words:
                curr_y = _draw_wrapped_text(
                    c,
                    " ".join(rest_words),
                    x + 14,
                    curr_y,
                    max_width - 14,
                    font="Helvetica",
                    size=size,
                    leading=leading,
                    color=SLATE_DARK,
                )
        else:
            curr_y = _draw_wrapped_text(
                c,
                full,
                x + 14,
                curr_y,
                max_width - 14,
                font="Helvetica",
                size=size,
                leading=leading,
                color=SLATE_DARK,
            )
        curr_y -= gap
    return curr_y


def _draw_card(
    c: canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: colors.Color = CARD_BG,
    stroke: colors.Color = CARD_BORDER,
    radius: float = 8.0,
    stroke_w: float = 1.0,
) -> None:
    c.saveState()
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(stroke_w)
    c.roundRect(x, y, w, h, radius, stroke=1 if stroke_w > 0 else 0, fill=1)
    c.restoreState()


def _draw_image_fit(
    c: canvas.Canvas,
    img_path: Path,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
) -> None:
    """Draw an image centered inside (x, y, max_w, max_h) preserving aspect ratio."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    dw, dh = iw * scale, ih * scale
    dx = x + (max_w - dw) / 2.0
    dy = y + (max_h - dh) / 2.0
    c.drawImage(str(img_path), dx, dy, width=dw, height=dh, preserveAspectRatio=True, mask="auto")


def _draw_slide_chrome(
    c: canvas.Canvas,
    title: str,
    section_tag: str,
    slide_num: int,
    total_slides: int,
) -> None:
    """Draw consistent light canvas, top header bar, accent pill, and clean footer."""
    c.setFillColor(BG_LIGHT)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Top accent bar
    c.setFillColor(NAVY)
    c.rect(0, PAGE_H - 0.92 * inch, PAGE_W, 0.92 * inch, stroke=0, fill=1)
    c.setFillColor(BLUE)
    c.rect(0, PAGE_H - 0.96 * inch, PAGE_W, 0.04 * inch, stroke=0, fill=1)

    # Section tag pill
    c.setFont("Helvetica-Bold", 9.0)
    tag_w = c.stringWidth(section_tag.upper(), "Helvetica-Bold", 9.0) + 16
    c.setFillColor(BLUE)
    c.roundRect(MARGIN_X, PAGE_H - 0.34 * inch, tag_w, 16, 4, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X + 8, PAGE_H - 0.34 * inch + 4.5, section_tag.upper())

    # Slide title
    c.setFont("Helvetica-Bold", 21.0)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X, PAGE_H - 0.74 * inch, title)

    # Footer
    c.setStrokeColor(CARD_BORDER)
    c.setLineWidth(0.75)
    c.line(MARGIN_X, 0.42 * inch, PAGE_W - MARGIN_X, 0.42 * inch)
    c.setFont("Helvetica", 8.5)
    c.setFillColor(SLATE_LIGHT)
    c.drawString(
        MARGIN_X,
        0.22 * inch,
        "Sofia ML Regression 2026 Fall  |  Herman Ishengoma (Ishengoma_Herman)",
    )
    c.drawRightString(
        PAGE_W - MARGIN_X,
        0.22 * inch,
        f"Slide {slide_num} / {total_slides}",
    )


def _draw_table(
    c: canvas.Canvas,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    x: float,
    y_top: float,
    *,
    row_h: float = 22.0,
    highlight_rows: set[int] | None = None,
    warn_rows: set[int] | None = None,
    font_size: float = 9.5,
) -> float:
    highlight_rows = highlight_rows or set()
    warn_rows = warn_rows or set()
    total_w = sum(col_widths)

    # Header row
    c.setFillColor(NAVY)
    c.rect(x, y_top - row_h, total_w, row_h, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", font_size)
    c.setFillColor(WHITE)
    cx = x
    for h_text, cw in zip(headers, col_widths, strict=True):
        c.drawString(cx + 7, y_top - row_h + 7, h_text)
        cx += cw

    curr_y = y_top - row_h
    for r_idx, row in enumerate(rows):
        curr_y -= row_h
        if r_idx in highlight_rows:
            bg = EMERALD_SOFT
        elif r_idx in warn_rows:
            bg = RED_SOFT
        else:
            bg = WHITE if r_idx % 2 == 0 else colors.HexColor("#F1F5F9")
        c.setFillColor(bg)
        c.setStrokeColor(CARD_BORDER)
        c.setLineWidth(0.5)
        c.rect(x, curr_y, total_w, row_h, stroke=1, fill=1)

        cx = x
        is_hl = r_idx in highlight_rows
        for c_idx, (cell, cw) in enumerate(zip(row, col_widths, strict=True)):
            c.setFont("Helvetica-Bold" if (is_hl or c_idx == 0) else "Helvetica", font_size)
            c.setFillColor(EMERALD if (is_hl and c_idx >= 1) else SLATE_DARK)
            c.drawString(cx + 7, curr_y + 7, cell)
            cx += cw
    return curr_y


def build_deck(paths: ProjectPaths) -> Path:
    """Build the complete 8-slide PDF deck and return its path."""
    paths.ensure_output_dirs()
    out_pdf = paths.slides_dir / "approach.pdf"
    total_slides = 8

    c = canvas.Canvas(str(out_pdf), pagesize=(PAGE_W, PAGE_H))
    c.setTitle("Sofia ML Regression 2026 Fall - Approach & Results (Herman Ishengoma)")
    c.setAuthor("Herman Ishengoma")

    # =========================================================================
    # SLIDE 1: tl;dr (Strictly 1 Slide)
    # =========================================================================
    c.setFillColor(NAVY)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    # Subtle geometric accent bar
    c.setFillColor(BLUE)
    c.rect(0, PAGE_H - 0.14 * inch, PAGE_W, 0.14 * inch, stroke=0, fill=1)

    # Top pill
    c.setFillColor(EMERALD)
    c.roundRect(MARGIN_X, PAGE_H - 0.72 * inch, 1.35 * inch, 22, 5, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(WHITE)
    c.drawCentredString(MARGIN_X + 0.675 * inch, PAGE_H - 0.72 * inch + 6.5, "TL;DR  (1 SLIDE)")

    c.setFont("Helvetica-Bold", 28.0)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X, PAGE_H - 1.30 * inch, "Sofia ML Regression 2026 Fall")
    c.setFont("Helvetica", 14.0)
    c.setFillColor(SLATE_LIGHT)
    c.drawString(
        MARGIN_X,
        PAGE_H - 1.64 * inch,
        "Recovering Exact Piecewise Linear Structure, Bimodal Corruption & Bayes Missing-Value Integration",
    )
    c.setFont("Helvetica-Bold", 11.0)
    c.setFillColor(colors.HexColor("#93C5FD"))
    c.drawString(MARGIN_X, PAGE_H - 1.94 * inch, "Herman Ishengoma  |  Kaggle Team: Ishengoma_Herman")

    # 4 KPI Cards
    kpis = [
        ("PUBLIC LB R²", "0.65061", "#1 Overall (+0.0097 vs #2)", EMERALD),
        ("LIFT OVER BASELINE", "+0.3649", "2.28x Baseline (0.28575)", BLUE),
        ("5x10-FOLD CV R²", "0.63894", "Tight CV-to-LB Alignment", colors.HexColor("#8B5CF6")),
        ("SUBMISSIONS USED", "3 / 5", "Strict CV-Driven Discipline", AMBER),
    ]
    card_gap = 0.22 * inch
    card_w = (PAGE_W - 2 * MARGIN_X - 3 * card_gap) / 4.0
    card_y = PAGE_H - 3.30 * inch
    card_h = 1.12 * inch
    for idx, (lbl, val, sub, accent) in enumerate(kpis):
        cx = MARGIN_X + idx * (card_w + card_gap)
        _draw_card(c, cx, card_y, card_w, card_h, fill=SLATE_DARK, stroke=accent, radius=8, stroke_w=1.5)
        c.setFont("Helvetica-Bold", 9.0)
        c.setFillColor(SLATE_LIGHT)
        c.drawString(cx + 14, card_y + card_h - 20, lbl)
        c.setFont("Helvetica-Bold", 24.0)
        c.setFillColor(WHITE)
        c.drawString(cx + 14, card_y + card_h - 50, val)
        c.setFont("Helvetica", 9.5)
        c.setFillColor(accent)
        c.drawString(cx + 14, card_y + 12, sub)

    # Main Idea Card
    main_y = 0.68 * inch
    main_h = 3.25 * inch
    _draw_card(
        c,
        MARGIN_X,
        main_y,
        PAGE_W - 2 * MARGIN_X,
        main_h,
        fill=colors.HexColor("#172554"),
        stroke=colors.HexColor("#3B82F6"),
        radius=10,
        stroke_w=1.0,
    )
    c.setFont("Helvetica-Bold", 13.5)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X + 20, main_y + main_h - 28, "Main Idea & Key Findings")

    tldr_items = [
        (
            "1. Hidden Diagonal Regime Switch:",
            "Benchmarking 13 model families showed additive models stalled at 0.295 R² while interactions jumped to 0.44+. Residual and EM diagnostics uncovered two clean linear regimes (noise σ ≈ 0.71) switching sharply at x17 + x11 >= 0.",
        ),
        (
            "2. Independent Bimodal Corruption (~12.7%):",
            "Recovering unbiased regime hyperplanes via RANSAC+OLS exposed a sharp additive corruption offset Δ(x11, x6) ≈ -4.00·x11² + 4.42·ln(|x6|+0.5) (σ ≈ 0.68). Exhaustive tests + Sub #2 proved the corruption flag is unobserved/independent of X, setting a theoretical Bayes ceiling of ~0.64–0.66 R².",
        ),
        (
            "3. Exact Bayes-Optimal Prediction:",
            "Combining robust regime estimation (RANSAC+OLS and Joint EM MLE) with analytical truncated-normal Bayes integration for ~10% MCAR missing rows beat all tuned GBDT, Kernel, and Neural baselines by +0.08–0.15 R² (CV 0.6389 -> Public LB 0.65061, #1).",
        ),
        (
            "4. Reproducible Code:",
            f"Clean modular Python package with unit tests -> {REPO_URL}",
        ),
    ]
    cy = main_y + main_h - 56
    for lead, body in tldr_items:
        c.setFillColor(EMERALD)
        c.circle(MARGIN_X + 24, cy + 3.5, 3.0, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 10.5)
        c.setFillColor(colors.HexColor("#93C5FD"))
        c.drawString(MARGIN_X + 34, cy, lead)
        cy = _draw_wrapped_text(
            c,
            body,
            MARGIN_X + 34,
            cy - 14.5,
            PAGE_W - 2 * MARGIN_X - 54,
            font="Helvetica",
            size=10.3,
            leading=14.0,
            color=colors.HexColor("#E2E8F0"),
        )
        cy -= 6.5

    # Clickable link over Slide 1 URL
    c.linkURL(REPO_URL, (MARGIN_X + 34, main_y + 10, PAGE_W - MARGIN_X - 20, main_y + 38), relative=0)

    c.setFont("Helvetica", 8.5)
    c.setFillColor(SLATE_LIGHT)
    c.drawRightString(PAGE_W - MARGIN_X, 0.22 * inch, f"Slide 1 / {total_slides}")
    c.showPage()

    # =========================================================================
    # SLIDE 2: EDA Part 1 — Integrity, Target Skew, IID & Missingness
    # =========================================================================
    _draw_slide_chrome(
        c,
        "EDA (1/2): Dataset Integrity, Target Skew & Train/Test Alignment",
        "Exploratory Data Analysis",
        2,
        total_slides,
    )

    # Left: Target distribution plot card
    left_w = 7.25 * inch
    card_top = PAGE_H - 1.18 * inch
    card_bot = 0.62 * inch
    _draw_card(c, MARGIN_X, card_bot, left_w, card_top - card_bot)
    _draw_image_fit(
        c,
        paths.figures_dir / "01_target_distribution.png",
        MARGIN_X + 10,
        card_bot + 1.55 * inch,
        left_w - 20,
        3.95 * inch,
    )
    # Bottom annotation inside left card
    _draw_card(
        c,
        MARGIN_X + 14,
        card_bot + 14,
        left_w - 28,
        1.28 * inch,
        fill=BLUE_SOFT,
        stroke=colors.HexColor("#BFDBFE"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(BLUE)
    c.drawString(MARGIN_X + 26, card_bot + 1.20 * inch, "Why the Heavy Left Tail Matters (Skew = -1.22, Kurtosis = 5.00)")
    _draw_wrapped_text(
        c,
        "Target spans [-884.8, +295.8] with mean -33.70, median -26.24, and std 115.00. The Normal Q-Q plot stays nearly linear for >88% of observations, then bends sharply downward below -250 — an early clue of a negative quadratic or localized corruption mechanism rather than symmetric Gaussian noise.",
        MARGIN_X + 26,
        card_bot + 0.96 * inch,
        left_w - 52,
        size=9.8,
        leading=13.5,
    )

    # Right: Key EDA diagnostics card
    right_x = MARGIN_X + left_w + 0.25 * inch
    right_w = PAGE_W - MARGIN_X - right_x
    _draw_card(c, right_x, card_bot, right_w, card_top - card_bot)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(NAVY)
    c.drawString(right_x + 18, card_top - 26, "Dataset & Distributional Audit")

    eda1_bullets = [
        ("Dimensions:", "2,500 train rows and 2,500 test rows across 20 anonymized numeric features (x0–x19). Zero duplicate rows."),
        ("Exact IID Split:", "Adversarial Validation RF AUC = 0.4889 (indistinguishable). Train/test Id values partition [0, 4999] randomly with zero target leakage (r = -0.014)."),
        ("Independent Gaussians:", "Every feature x0–x19 is zero-mean Gaussian (|skew| < 0.09, max pairwise |r| < 0.05) with distinct scales σ ∈ [1.86, 14.44]."),
        ("MCAR Missingness (~10%):", "248 train (9.9%) and 252 test (10.1%) rows contain 1–3 missing entries (~1% per feature). Missingness flags show zero target correlation (|r| < 0.045)."),
        ("Validation Implication:", "Because train/test are strictly IID with skewed target tails, 10-Fold Stratified CV on 20 target quantile bins faithfully mirrors Public & Private LB."),
    ]
    _draw_bullets(
        c,
        eda1_bullets,
        right_x + 16,
        card_top - 52,
        right_w - 32,
        size=10.0,
        leading=14.0,
        gap=9.0,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 3: EDA Part 2 — Linear vs Nonlinear Feature Signal
    # =========================================================================
    _draw_slide_chrome(
        c,
        "EDA (2/2): Linear vs. Nonlinear Feature Signal & Interaction Clues",
        "Exploratory Data Analysis",
        3,
        total_slides,
    )

    # Top-left: Signal comparison
    col1_w = 6.35 * inch
    col2_x = MARGIN_X + col1_w + 0.22 * inch
    col2_w = PAGE_W - MARGIN_X - col2_x
    img_y = 1.62 * inch
    img_h = PAGE_H - 1.18 * inch - img_y

    _draw_card(c, MARGIN_X, img_y, col1_w, img_h)
    _draw_image_fit(c, paths.figures_dir / "02_feature_signal.png", MARGIN_X + 8, img_y + 8, col1_w - 16, img_h - 16)

    _draw_card(c, col2_x, img_y, col2_w, img_h)
    _draw_image_fit(c, paths.figures_dir / "03_top_feature_scatters.png", col2_x + 8, img_y + 8, col2_w - 16, img_h - 16)

    # Bottom insight strip
    strip_h = 0.88 * inch
    _draw_card(
        c,
        MARGIN_X,
        0.58 * inch,
        PAGE_W - 2 * MARGIN_X,
        strip_h,
        fill=EMERALD_SOFT,
        stroke=EMERALD,
        radius=8,
    )
    c.setFont("Helvetica-Bold", 11.0)
    c.setFillColor(EMERALD)
    c.drawString(MARGIN_X + 16, 0.58 * inch + strip_h - 20, "Two Smoking-Gun Signals Discovered in EDA:")
    _draw_wrapped_text(
        c,
        "1) x11 has weak linear correlation (|r| = 0.075) yet ranks #1 in Mutual Information (0.065) and #2 in ExtraTrees importance — its scatter reveals sharp symmetric downward wings plunging to -885 at |x11| ∈ [8, 14].   2) x0 has near-zero linear correlation (|r| = 0.032) AND zero univariate MI (0.000), yet ranks #4 in tree importance — proving strong multi-feature interactions.",
        MARGIN_X + 16,
        0.58 * inch + strip_h - 38,
        PAGE_W - 2 * MARGIN_X - 32,
        size=9.8,
        leading=13.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 4: Experiments Part 1 — Broad Model Benchmark & Diagnostic Pivot
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (1/3): Diverse Baseline Benchmark & Diagnostic Pivot",
        "Experiments & Motivations",
        4,
        total_slides,
    )

    # Left: Benchmark Table
    tbl_x = MARGIN_X
    tbl_w = 6.90 * inch
    headers = ["Model Family", "Configuration (Raw X)", "10-Fold OOF R²", "Fold Std", "RMSE"]
    col_ws = [1.25 * inch, 2.55 * inch, 1.15 * inch, 0.95 * inch, 1.00 * inch]
    rows = [
        ["Linear", "RidgeCV (median + std)", "0.2675", "±0.068", "98.43"],
        ["Robust Linear", "HuberRegressor", "0.2641", "±0.071", "98.65"],
        ["Forest", "ExtraTrees (500 trees)", "0.2873", "±0.052", "97.09"],
        ["Additive", "Cubic B-Spline + RidgeCV", "0.2945", "±0.060", "96.59"],
        ["GBDT", "XGBoost / HistGBDT", "0.4088", "±0.060", "88.42"],
        ["GBDT", "LightGBM (700 trees)", "0.4256", "±0.064", "87.16"],
        ["Kernel", "SVR (RBF kernel)", "0.4391", "±0.086", "86.12"],
        ["Polynomial", "Degree-2 Poly + RidgeCV", "0.4410", "±0.060", "85.98"],
        ["GBDT", "CatBoost (depth=6)", "0.4526", "±0.065", "85.08"],
        ["Kernel", "KernelRidge (RBF)", "0.4534", "±0.070", "85.02"],
        ["Neural", "Quantile MLP (128, 64)", "0.4948", "±0.079", "81.74"],
        ["Blend", "Top-5 Raw Convex Blend", "0.5100", "Nested CV", "80.50"],
    ]
    _draw_card(c, tbl_x - 6, 0.65 * inch, tbl_w + 12, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 11.5)
    c.setFillColor(NAVY)
    c.drawString(tbl_x + 6, PAGE_H - 1.42 * inch, "10-Fold Stratified CV Benchmark on Raw Features (Zero Leakage)")
    _draw_table(
        c,
        headers,
        rows,
        col_ws,
        tbl_x,
        PAGE_H - 1.56 * inch,
        row_h=24.0,
        highlight_rows={10, 11},
        font_size=9.2,
    )

    # Right: Motivations & Hypotheses Card
    rx = tbl_x + tbl_w + 0.30 * inch
    rw = PAGE_W - MARGIN_X - rx
    _draw_card(c, rx, 0.65 * inch, rw, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(NAVY)
    c.drawString(rx + 18, PAGE_H - 1.44 * inch, "Motivations & Diagnostic Pivots")

    exp1_bullets = [
        ("Reproduced Baseline:", "Raw RidgeCV scored 0.2675 OOF R², closely matching the 0.28575 Kaggle Baseline."),
        ("Pivot 1 — Not Additive:", "Cubic B-splines (0.2945) barely beat linear (+0.027), whereas Degree-2 Poly (0.4410) jumped +0.174 — proving pairwise interactions dominate univariate curves."),
        ("Pivot 2 — Oblique > Axis-Aligned:", "A simple 2-layer MLP (0.4948) crushed CatBoost (0.4526) and LightGBM (0.4256) by +0.042, signaling linear combinations or oblique regime boundaries that axis-aligned trees struggle to approximate."),
        ("Pivot 3 — Inspect Poly-2 Lasso:", "Standardized Degree-2 Lasso (0.4680 CV) revealed x17 and x11 multiplying nearly every other feature (x0·x17, x13·x17, x19·x17, x0·x11, x19·x11) with matching signs — motivating targeted regime discovery!"),
    ]
    _draw_bullets(
        c,
        exp1_bullets,
        rx + 16,
        PAGE_H - 1.78 * inch,
        rw - 32,
        size=10.1,
        leading=14.2,
        gap=11.0,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 5: Experiments Part 2 — Reverse-Engineering the Exact Structure
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (2/3): Uncovering the Exact Data-Generating Structure",
        "Structural Discovery",
        5,
        total_slides,
    )

    # Top full-width 3-panel discovery figure
    fig_y = 2.68 * inch
    fig_h = PAGE_H - 1.15 * inch - fig_y
    _draw_card(c, MARGIN_X, fig_y, PAGE_W - 2 * MARGIN_X, fig_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "06_structural_discoveries.png",
        MARGIN_X + 10,
        fig_y + 8,
        PAGE_W - 2 * MARGIN_X - 20,
        fig_h - 16,
    )

    # Bottom 3 horizontal explanation cards
    b_y = 0.58 * inch
    b_h = 1.92 * inch
    b_gap = 0.20 * inch
    b_w = (PAGE_W - 2 * MARGIN_X - 2 * b_gap) / 3.0
    discoveries = [
        (
            "Step A: Oblique Regime Switch",
            BLUE,
            "Smooth gates tanh(x17/7)·X + tanh(x11/6)·X jumped CV to 0.548 while all other 18 features added +0.000. Scanning angles in (x17, x11) and running 2-component EM pinpointed an exact hard boundary at x17 + x11 >= 0 (LogReg AUC 0.897 using only x17 + x11).",
        ),
        (
            "Step B: Bimodal Corruption Offset",
            RED,
            "Fitting RANSAC + clean-inlier OLS on each regime collapsed clean residual noise to σ = 0.71 (R² = 0.99995 on 87.3% of rows!). The remaining ~12.7% follow an exact curve: Δ = -0.14 - 4.00·x11² + 4.42·ln(|x6|+0.5) (residual σ = 0.68).",
        ),
        (
            "Step C: Bayes Ceiling Analysis",
            EMERALD,
            "Testing GBDT, QDA, KNN, SVM, ratios, and norms confirmed corruption flag z ~ Bernoulli(p ≈ 0.127) is unobservable from X. This fixes an irreducible variance floor p(1-p)·E[Δ²], giving a theoretical Bayes ceiling of R² ≈ 0.64–0.66.",
        ),
    ]
    for idx, (heading, accent, body) in enumerate(discoveries):
        bx = MARGIN_X + idx * (b_w + b_gap)
        _draw_card(c, bx, b_y, b_w, b_h, stroke=accent, stroke_w=1.2)
        c.setFont("Helvetica-Bold", 11.0)
        c.setFillColor(accent)
        c.drawString(bx + 14, b_y + b_h - 22, heading)
        _draw_wrapped_text(
            c,
            body,
            bx + 14,
            b_y + b_h - 42,
            b_w - 28,
            size=9.5,
            leading=13.2,
        )
    c.showPage()

    # =========================================================================
    # SLIDE 6: Experiments Part 3 — Feature Engineering, Bayes Integration & Progression
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (3/3): Structural FE, Bayes Missingness & Full Progression",
        "Modeling & Ablations",
        6,
        total_slides,
    )

    # Left: Experiment progression figure
    prog_w = 7.45 * inch
    _draw_card(c, MARGIN_X, 0.62 * inch, prog_w, PAGE_H - 1.80 * inch)
    _draw_image_fit(
        c,
        paths.figures_dir / "07_experiment_progression.png",
        MARGIN_X + 8,
        0.72 * inch,
        prog_w - 16,
        PAGE_H - 2.00 * inch,
    )

    # Right: Why PiecewiseBayes beats everything + math box
    rx = MARGIN_X + prog_w + 0.25 * inch
    rw = PAGE_W - MARGIN_X - rx
    _draw_card(c, rx, 0.62 * inch, rw, PAGE_H - 1.80 * inch)
    c.setFont("Helvetica-Bold", 12.5)
    c.setFillColor(NAVY)
    c.drawString(rx + 16, PAGE_H - 1.44 * inch, "Why PiecewiseBayes Outperforms")

    exp3_bullets = [
        ("Universal FE Lift:", "Adding StructuralFeatureTransformer lifted CatBoost (+0.108 -> 0.561), MLP (+0.101 -> 0.596), KernelRidge (+0.156 -> 0.609), and Ridge (+0.357 -> 0.625)."),
        ("Eliminating Outlier Bias (+0.014):", "Standard OLS/Ridge fits w0, w1 across corrupted rows, pulling slopes away from the true hyperplanes. RANSAC+OLS and Joint EM isolate clean inliers (σ=0.71) first."),
        ("Exact Truncated-Normal NaNs:", "When x11 or x17 is NaN (~50 test rows), naive median imputation sets x11=0 and x11²=0. Our model integrates P(x17+x11>=0) via Φ(z), adds exact truncated-normal term (w1-w0)σ·φ(z), and uses E[x11²]=σ²+μ²."),
        ("Ensemble Check:", "Nested-CV convex blending across PiecewiseBayes, Ridge+FE, KernelRidge+FE, MLP+FE, and CatBoost+FE assigned weight 1.000 to PiecewiseBayes."),
    ]
    _draw_bullets(
        c,
        exp3_bullets,
        rx + 14,
        PAGE_H - 1.76 * inch,
        rw - 28,
        size=9.7,
        leading=13.5,
        gap=8.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 7: Submission Discipline & Out-of-Sample Validation
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Submission Budget (Max 5/Day) & Out-of-Sample Hypothesis Testing",
        "Kaggle Strategy & Validation",
        7,
        total_slides,
    )

    # Top table: All 3 Kaggle Submissions
    sub_headers = ["Sub #", "Model & Hypothesis Tested", "5x10-CV R²", "Public LB R²", "Private LB Pick"]
    sub_widths = [0.75 * inch, 5.55 * inch, 1.35 * inch, 1.45 * inch, 3.13 * inch]
    sub_rows = [
        [
            "Sub 1",
            "PiecewiseBayes (RANSAC+OLS, const p=0.1270, trunc-normal NaN)",
            "0.63894",
            "0.65061 (#1)",
            "SELECTED (1/2) — Primary",
        ],
        [
            "Sub 2",
            "PiecewiseBayes + logistic p(|x0|) (30/30 nested CV folds)",
            "0.64210",
            "0.63970",
            "Not selected — |x0| overfit",
        ],
        [
            "Sub 3",
            "PiecewiseBayes Joint-EM MLE (full-data EM p=0.1274, trunc NaN)",
            "0.63894",
            "0.65040",
            "SELECTED (2/2) — EM MLE",
        ],
    ]
    _draw_card(c, MARGIN_X - 4, 3.85 * inch, PAGE_W - 2 * MARGIN_X + 8, 2.38 * inch)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(NAVY)
    c.drawString(MARGIN_X + 10, 5.96 * inch, "Disciplined Submission Log (3 of 5 Daily Submissions Used; Team Name: Ishengoma_Herman)")
    _draw_table(
        c,
        sub_headers,
        sub_rows,
        sub_widths,
        MARGIN_X,
        5.80 * inch,
        row_h=30.0,
        highlight_rows={0, 2},
        warn_rows={1},
        font_size=9.5,
    )

    # Bottom 2 cards: Scientific Lesson from Sub 2 + Private LB Hedging
    card_w2 = (PAGE_W - 2 * MARGIN_X - 0.25 * inch) / 2.0
    _draw_card(c, MARGIN_X, 0.65 * inch, card_w2, 2.95 * inch)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(RED)
    c.drawString(MARGIN_X + 18, 3.34 * inch, "Critical Lesson: Refuting the |x0| Hypothesis (Sub 2)")
    _draw_bullets(
        c,
        [
            ("Observed Training Signal:", "Screening all 20 |x_j| features against corruption flag z flagged |x0| (AUC 0.573, p_Bonf = 0.0028), and strict nested CV picked |x0| in 30/30 folds (+0.0032 CV R²)."),
            ("Clean Out-of-Sample Test:", "Dedicated Submission #2 tested p(|x0|) on 1,200 unseen Public test rows — score dropped -0.0109 (0.65061 -> 0.63970)."),
            ("Takeaway:", "Even nested CV can be fooled when scanning 20 features against rare heavy-tailed events (~250 outliers). Testing cleanly protected our Private LB score!"),
        ],
        MARGIN_X + 16,
        3.04 * inch,
        card_w2 - 32,
        size=9.8,
        leading=13.8,
        gap=8.0,
        bullet_color=RED,
    )

    rx2 = MARGIN_X + card_w2 + 0.25 * inch
    _draw_card(c, rx2, 0.65 * inch, card_w2, 2.95 * inch)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(EMERALD)
    c.drawString(rx2 + 18, 3.34 * inch, "Leaderboard Standing & Private LB Protection")
    _draw_bullets(
        c,
        [
            ("Current Standing:", "#1 on Public LB at 0.65061 (+0.00970 ahead of #2 at 0.64091; +0.36486 above Baseline at 0.28575)."),
            ("Zero LB Overfitting:", "Zero hyperparameters were tuned on Public LB; Sub 1 and Sub 3 are pure closed-form / EM maximum-likelihood estimators fit strictly on train.csv."),
            ("2/2 Private LB Selections:", "Locked Sub 1 (RANSAC+OLS, 0.65061) and Sub 3 (Joint EM MLE, 0.65040) to maximize stability across the 52% Private test split."),
        ],
        rx2 + 16,
        3.04 * inch,
        card_w2 - 32,
        size=9.8,
        leading=13.8,
        gap=8.0,
        bullet_color=EMERALD,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 8: Reproducible Production Codebase & Direct GitHub Links
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Reproducible Codebase & Final Score Code Links",
        "Production Code & Links",
        8,
        total_slides,
    )

    # Left: Clean Repo Architecture Card
    left_w8 = 6.10 * inch
    _draw_card(c, MARGIN_X, 0.65 * inch, left_w8, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 12.5)
    c.setFillColor(NAVY)
    c.drawString(MARGIN_X + 18, PAGE_H - 1.44 * inch, "Modular Package Architecture")

    tree_lines = [
        "sofia-ml-regression-2026-fall/",
        "|-- pyproject.toml            # Dependencies, pytest & ruff config",
        "|-- README.md                 # End-to-end setup & reproduction guide",
        "|-- src/sofia_ml/",
        "|   |-- config.py             # Immutable paths, constants, CVConfig",
        "|   |-- data.py               # Schema-validated CSV data loader",
        "|   |-- eda.py                # Automated EDA & report figures",
        "|   |-- features.py           # Leak-free StructuralFeatureTransformer",
        "|   |-- structural.py         # PiecewiseBayesRegressor (RANSAC & EM)",
        "|   |-- models.py             # 13-model diverse benchmark registry",
        "|   |-- ensemble.py           # Nested-CV convex blend & Ridge stack",
        "|   |-- validation.py         # Stratified K-Fold CV & experiment log",
        "|   \\-- submission.py         # Integrity checks & audit manifest",
        "|-- scripts/",
        "|   |-- train_final.py        # Single-command final reproduction",
        "|   |-- run_eda.py            # Reproduces EDA summary & plots",
        "|   |-- run_benchmarks.py     # Reproduces 13-model CV table",
        "|   \\-- build_slide_deck.py   # Reproduces this PDF slide deck",
        "|-- tests/test_pipeline.py    # Automated unit & synthetic DGP tests",
        "\\-- slides/approach.pdf       # This slide deck",
    ]
    _draw_card(
        c,
        MARGIN_X + 16,
        0.88 * inch,
        left_w8 - 32,
        PAGE_H - 2.52 * inch,
        fill=NAVY,
        stroke=NAVY,
        radius=6,
    )
    c.setFont("Courier", 8.6)
    c.setFillColor(colors.HexColor("#E2E8F0"))
    ty = PAGE_H - 1.84 * inch
    for line in tree_lines:
        c.drawString(MARGIN_X + 26, ty, line)
        ty -= 14.5

    # Right: Clickable Code Links + Reproduction Commands
    rx8 = MARGIN_X + left_w8 + 0.28 * inch
    rw8 = PAGE_W - MARGIN_X - rx8

    # Prominent Links Card
    links_y = 3.20 * inch
    links_h = PAGE_H - 1.18 * inch - links_y
    _draw_card(c, rx8, links_y, rw8, links_h, fill=BLUE_SOFT, stroke=BLUE, radius=8, stroke_w=1.5)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(BLUE)
    c.drawString(rx8 + 18, links_y + links_h - 28, "Direct Links to Code Producing Final Score (0.65061)")

    link_entries = [
        ("GitHub Repository:", REPO_URL),
        ("Final Training & Submission Script:", FINAL_CODE_URL),
        ("PiecewiseBayesRegressor Implementation:", MODEL_CODE_URL),
    ]
    ly = links_y + links_h - 60
    for lbl, url in link_entries:
        c.setFont("Helvetica-Bold", 10.0)
        c.setFillColor(NAVY)
        c.drawString(rx8 + 18, ly, lbl)
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(BLUE)
        c.drawString(rx8 + 18, ly - 15, url)
        # Underline + clickable PDF annotation
        uw = c.stringWidth(url, "Helvetica-Bold", 8.2)
        c.setStrokeColor(BLUE)
        c.setLineWidth(0.6)
        c.line(rx8 + 18, ly - 17, rx8 + 18 + uw, ly - 17)
        c.linkURL(url, (rx8 + 16, ly - 20, rx8 + 20 + uw, ly - 5), relative=0)
        ly -= 48

    # Reproduction Commands & Engineering Standards Card
    cmd_h = 2.32 * inch
    _draw_card(c, rx8, 0.65 * inch, rw8, cmd_h)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(NAVY)
    c.drawString(rx8 + 18, 0.65 * inch + cmd_h - 24, "Exact Reproduction (Single Command)")

    _draw_card(
        c,
        rx8 + 16,
        1.52 * inch,
        rw8 - 32,
        1.02 * inch,
        fill=SLATE_DARK,
        stroke=SLATE_DARK,
        radius=6,
    )
    cmds = [
        "git clone https://github.com/hermani99/sofia-ml-regression-2026-fall.git",
        "pip install -e '.[dev,slides]'",
        "pytest && ruff check src scripts tests",
        "python scripts/train_final.py   # -> submissions/Ishengoma_Herman_final.csv",
    ]
    c.setFont("Courier", 8.2)
    c.setFillColor(colors.HexColor("#A7F3D0"))
    cy_cmd = 2.34 * inch
    for cmd in cmds:
        c.drawString(rx8 + 24, cy_cmd, cmd)
        cy_cmd -= 15.5

    _draw_wrapped_text(
        c,
        "Engineering Quality: 100% typed modules, leak-free scikit-learn estimators, deterministic random seeds (seed=42), automated submission integrity checks, and passing pytest + ruff checks.",
        rx8 + 18,
        1.28 * inch,
        rw8 - 36,
        size=9.5,
        leading=13.5,
        color=SLATE_MED,
    )

    c.showPage()
    c.save()
    logger.info("Saved PDF slide deck -> %s", out_pdf)
    return out_pdf


def main() -> None:
    paths = ProjectPaths.discover()
    build_deck(paths)


if __name__ == "__main__":
    main()

"""Generate the clear, course-aligned PDF slide deck (`slides/approach.pdf`) using ReportLab."""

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

# Cohesive palette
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
    size: float = 10.6,
    leading: float = 15.0,
    gap: float = 8.0,
    bullet_color: colors.Color = BLUE,
) -> float:
    """Draw bold-lead bullet items with clean wrapping."""
    curr_y = y
    for lead, body in items:
        c.setFillColor(bullet_color)
        c.circle(x + 4, curr_y + 3.5, 2.7, stroke=0, fill=1)
        lead_w = c.stringWidth(lead + " ", "Helvetica-Bold", size) if lead else 0.0
        if lead and lead_w < max_width * 0.65:
            c.setFont("Helvetica-Bold", size)
            c.setFillColor(NAVY)
            c.drawString(x + 14, curr_y, lead)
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
            full = f"{lead} {body}" if lead else body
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
    c.drawImage(
        str(img_path),
        dx,
        dy,
        width=dw,
        height=dh,
        preserveAspectRatio=True,
        mask="auto",
    )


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

    c.setFillColor(NAVY)
    c.rect(0, PAGE_H - 0.92 * inch, PAGE_W, 0.92 * inch, stroke=0, fill=1)
    c.setFillColor(BLUE)
    c.rect(0, PAGE_H - 0.96 * inch, PAGE_W, 0.04 * inch, stroke=0, fill=1)

    c.setFont("Helvetica-Bold", 9.0)
    tag_w = c.stringWidth(section_tag.upper(), "Helvetica-Bold", 9.0) + 16
    c.setFillColor(BLUE)
    c.roundRect(MARGIN_X, PAGE_H - 0.34 * inch, tag_w, 16, 4, stroke=0, fill=1)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X + 8, PAGE_H - 0.34 * inch + 4.5, section_tag.upper())

    c.setFont("Helvetica-Bold", 20.5)
    c.setFillColor(WHITE)
    c.drawString(MARGIN_X, PAGE_H - 0.74 * inch, title)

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
    """Build the clear, course-aligned 8-slide PDF deck and return its path."""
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
    c.setFillColor(BLUE)
    c.rect(0, PAGE_H - 0.14 * inch, PAGE_W, 0.14 * inch, stroke=0, fill=1)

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
        "From Linear Regression Underfitting to Two Clean Linear Models + Smart Outlier & Missing-Data Handling",
    )
    c.setFont("Helvetica-Bold", 11.0)
    c.setFillColor(colors.HexColor("#93C5FD"))
    c.drawString(
        MARGIN_X,
        PAGE_H - 1.94 * inch,
        "Herman Ishengoma  |  Kaggle Team: Ishengoma_Herman",
    )

    kpis = [
        ("PUBLIC LB R²", "0.65061", "#1 Overall (+0.0097 vs #2)", EMERALD),
        ("VS. BASELINE", "+0.3649", "2.28x Baseline (0.28575)", BLUE),
        ("10-FOLD CV R²", "0.63894", "Consistent Local-to-LB Score", colors.HexColor("#8B5CF6")),
        ("SUBMISSIONS USED", "3 / 5", "Guided by Cross-Validation", AMBER),
    ]
    card_gap = 0.22 * inch
    card_w = (PAGE_W - 2 * MARGIN_X - 3 * card_gap) / 4.0
    card_y = PAGE_H - 3.30 * inch
    card_h = 1.12 * inch
    for idx, (lbl, val, sub, accent) in enumerate(kpis):
        cx = MARGIN_X + idx * (card_w + card_gap)
        _draw_card(
            c,
            cx,
            card_y,
            card_w,
            card_h,
            fill=SLATE_DARK,
            stroke=accent,
            radius=8,
            stroke_w=1.5,
        )
        c.setFont("Helvetica-Bold", 9.0)
        c.setFillColor(SLATE_LIGHT)
        c.drawString(cx + 14, card_y + card_h - 20, lbl)
        c.setFont("Helvetica-Bold", 24.0)
        c.setFillColor(WHITE)
        c.drawString(cx + 14, card_y + card_h - 50, val)
        c.setFont("Helvetica", 9.5)
        c.setFillColor(accent)
        c.drawString(cx + 14, card_y + 12, sub)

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
    c.drawString(MARGIN_X + 20, main_y + main_h - 28, "Main Idea & Results in Brief")

    tldr_items = [
        (
            "1. Why One Linear Model Underfits (0.27 R²):",
            "Polynomial Regression + LASSO feature selection revealed that x17 and x11 multiply almost every other feature. Splitting the data at x17 + x11 >= 0 into two separate Linear Regressions immediately jumped R² from 0.27 to 0.60+.",
        ),
        (
            "2. Handling Huge Outliers (~12.7% of Rows):",
            "Linear regression is sensitive to outliers. Plotting prediction errors showed ~87.3% of rows sit tightly on the two lines (error ±0.7), while ~12.7% drop along -4·x11² + 4.4·ln(|x6|+0.5). Because classifiers get AUROC ≈ 0.50 on who is an outlier, we fit the lines on clean points only and add the expected outlier shift (0.127 × curve).",
        ),
        (
            "3. Smart Missing-Data Handling (~10% of Rows):",
            "When x11 or x17 is missing, instead of guessing one group or filling x11² with 0, we blend both lines using normal probabilities and plug in the true average of x11² (31.3). Result: 0.6389 CV -> 0.65061 Public LB (#1).",
        ),
        (
            "4. Reproducible Code:",
            f"Clean, modular Python repository with unit tests -> {REPO_URL}",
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

    c.linkURL(
        REPO_URL, (MARGIN_X + 34, main_y + 10, PAGE_W - MARGIN_X - 20, main_y + 38), relative=0
    )
    c.setFont("Helvetica", 8.5)
    c.setFillColor(SLATE_LIGHT)
    c.drawRightString(PAGE_W - MARGIN_X, 0.22 * inch, f"Slide 1 / {total_slides}")
    c.showPage()

    # =========================================================================
    # SLIDE 2: EDA Part 1 — Dataset Summary, Missing Values & Target Tail
    # =========================================================================
    _draw_slide_chrome(
        c,
        "EDA (1/2): Dataset Overview, Missing Data & Target Outliers",
        "Exploratory Data Analysis",
        2,
        total_slides,
    )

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
    c.drawString(
        MARGIN_X + 26,
        card_bot + 1.20 * inch,
        "First Clue: A Sharp Downward Tail in the Target (Min = -884.8, Max = +295.8)",
    )
    _draw_wrapped_text(
        c,
        "Most target values behave like a normal bell curve around -26 (std = 115), as seen on the Q-Q plot. However, roughly 10–15% of points bend sharply downward below -250. That heavy left tail (skew = -1.22) hinted early on that extreme negative outliers were present.",
        MARGIN_X + 26,
        card_bot + 0.96 * inch,
        left_w - 52,
        size=9.8,
        leading=13.5,
    )

    right_x = MARGIN_X + left_w + 0.25 * inch
    right_w = PAGE_W - MARGIN_X - right_x
    _draw_card(c, right_x, card_bot, right_w, card_top - card_bot)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(NAVY)
    c.drawString(right_x + 18, card_top - 26, "What We Found in the Data")

    eda1_bullets = [
        (
            "Dataset Size:",
            "2,500 training rows and 2,500 test rows, with 20 numeric features (x0–x19) and zero duplicate rows.",
        ),
        (
            "Train Matches Test:",
            "Train and test distributions overlap closely on every feature (a classifier trying to tell train from test gets AUROC = 0.49 — random chance). Row IDs (0–4999) are randomly split with no target correlation (r = -0.01).",
        ),
        (
            "Independent Bell Curves:",
            "All 20 features are independent normal distributions centered near 0 (pairwise correlations < 0.05), but with very different scales (std from 1.9 to 14.4) — so scaling matters for k-NN, Ridge, LASSO, and Neural Nets.",
        ),
        (
            "Missing Values (~10%):",
            "248 train rows and 252 test rows have 1 to 3 blank cells (~1% missing per column), appearing randomly with no correlation to target.",
        ),
        (
            "Validation Plan (Lecture 2):",
            "Because train and test come from the same distribution, 10-Fold Cross-Validation optimizing R² reliably tracks Kaggle performance without wasting our 5/day submissions.",
        ),
    ]
    _draw_bullets(
        c,
        eda1_bullets,
        right_x + 16,
        card_top - 52,
        right_w - 32,
        size=9.8,
        leading=13.8,
        gap=8.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 3: EDA Part 2 — Linear vs Nonlinear Feature Clues
    # =========================================================================
    _draw_slide_chrome(
        c,
        "EDA (2/2): Which Features Carry Linear vs. Nonlinear Signal?",
        "Exploratory Data Analysis",
        3,
        total_slides,
    )

    col1_w = 6.35 * inch
    col2_x = MARGIN_X + col1_w + 0.22 * inch
    col2_w = PAGE_W - MARGIN_X - col2_x
    img_y = 1.62 * inch
    img_h = PAGE_H - 1.18 * inch - img_y

    _draw_card(c, MARGIN_X, img_y, col1_w, img_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "02_feature_signal.png",
        MARGIN_X + 8,
        img_y + 8,
        col1_w - 16,
        img_h - 16,
    )

    _draw_card(c, col2_x, img_y, col2_w, img_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "03_top_feature_scatters.png",
        col2_x + 8,
        img_y + 8,
        col2_w - 16,
        img_h - 16,
    )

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
    c.drawString(MARGIN_X + 16, 0.58 * inch + strip_h - 20, "Two Big Clues From Feature Plots:")
    _draw_wrapped_text(
        c,
        "1) Look at x11 vs. target (top middle scatter): its linear correlation is tiny (|r| = 0.075), yet it ranks #1 in nonlinear Mutual Information — because large |x11| values drop sharply down to -885 on BOTH sides!   2) Look at x0: almost zero correlation alone (|r| = 0.032), yet high tree importance — proving x0 only matters when combined with another feature.",
        MARGIN_X + 16,
        0.58 * inch + strip_h - 38,
        PAGE_W - 2 * MARGIN_X - 32,
        size=9.8,
        leading=13.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 4: Experiments Part 1 — Testing Course Models & Finding the Clue
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (1/3): Comparing Course Models & Why Simple Models Struggled",
        "Experiments & Motivations",
        4,
        total_slides,
    )

    tbl_x = MARGIN_X
    tbl_w = 6.95 * inch
    headers = ["Model (Raw Features)", "Course Connection", "10-Fold CV R²", "RMSE"]
    col_ws = [2.45 * inch, 2.25 * inch, 1.25 * inch, 1.00 * inch]
    rows = [
        ["Weighted k-NN (k=25)", "Lecture 6 (Non-parametric)", "0.2602", "98.91"],
        ["Ridge Linear Regression (L2)", "Lecture 7 (Linear / MAP)", "0.2675", "98.43"],
        ["Cubic Splines + Ridge", "1D nonlinear curves only", "0.2945", "96.59"],
        ["LightGBM / XGBoost", "Tree ensembles", "0.4256", "87.16"],
        ["Degree-2 Polynomial + Ridge", "Lecture 7 (Poly Regression)", "0.4410", "85.98"],
        ["CatBoost (depth=6)", "Tree ensemble", "0.4526", "85.08"],
        ["Degree-2 Polynomial + LASSO", "Lecture 7 (L1 selection)", "0.4680", "83.85"],
        ["Neural Network / MLP", "Lecture 9 (Deep Learning)", "0.4948", "81.74"],
        ["Blend of Top 5 Raw Models", "Averaging diverse models", "0.5100", "80.50"],
    ]
    _draw_card(c, tbl_x - 6, 0.65 * inch, tbl_w + 12, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 11.5)
    c.setFillColor(NAVY)
    c.drawString(
        tbl_x + 6, PAGE_H - 1.42 * inch, "10-Fold Cross-Validation Benchmark on Raw Features"
    )
    _draw_table(
        c,
        headers,
        rows,
        col_ws,
        tbl_x,
        PAGE_H - 1.58 * inch,
        row_h=28.0,
        highlight_rows={6, 7, 8},
        font_size=9.4,
    )

    rx = tbl_x + tbl_w + 0.25 * inch
    rw = PAGE_W - MARGIN_X - rx
    _draw_card(c, rx, 0.65 * inch, rw, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(NAVY)
    c.drawString(rx + 18, PAGE_H - 1.44 * inch, "What Each Experiment Taught Us")

    exp1_bullets = [
        (
            "k-NN (Lecture 6) -> 0.260:",
            "Tuning k showed classic Bias-Variance tradeoff (k=5 overfit at 0.205; k=25 peaked at 0.260; k=40 underfit at 0.249). With 20 features, neighbors are simply too far apart.",
        ),
        (
            "Linear / Ridge (Lecture 7) -> 0.268:",
            "Reproduced the ~0.286 Kaggle Baseline — confirming one linear equation severely underfits (high bias, Lecture 3).",
        ),
        (
            "Polynomial + LASSO (Lecture 7) -> 0.468:",
            "Adding pairwise products (x_i · x_j) jumped R² by +0.20! Inspecting LASSO's selected terms gave the breakthrough: x17 and x11 were multiplying almost EVERY other feature (x0·x17, x13·x17, x0·x11, etc.).",
        ),
        (
            "Why MLP Beat Trees (0.495 vs 0.453):",
            "Trees only split one column at a time, while Neural Nets naturally combine columns (like x17 + x11).",
        ),
    ]
    _draw_bullets(
        c,
        exp1_bullets,
        rx + 16,
        PAGE_H - 1.76 * inch,
        rw - 32,
        size=9.9,
        leading=13.9,
        gap=10.0,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 5: Experiments Part 2 — Discovering the Exact Structure
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (2/3): Two Linear Models + Outlier Pattern Discovery",
        "Key Breakthrough",
        5,
        total_slides,
    )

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

    b_y = 0.58 * inch
    b_h = 1.92 * inch
    b_gap = 0.20 * inch
    b_w = (PAGE_W - 2 * MARGIN_X - 2 * b_gap) / 3.0
    discoveries = [
        (
            "1. Split Into Two Linear Models",
            BLUE,
            "Because LASSO showed x17 and x11 changing every feature's slope, we tested splitting the data by (x17 + x11 >= 0) vs (x17 + x11 < 0) and fitting a separate Linear Regression on each half. CV R² jumped immediately from 0.27 to 0.604!",
        ),
        (
            "2. Outliers Hurt Least Squares (Lec 7)",
            RED,
            "Plotting errors revealed ~87.3% of points sit right on the two lines (tiny error ±0.7!), while ~12.7% drop down along -4·x11² + 4.4·ln(|x6|+0.5). Just like Lecture 7 warns, normal OLS gets pulled off-track by those -800 outliers.",
        ),
        (
            "3. Are Outliers Predictable? (Lec 3 & 8)",
            EMERALD,
            "We tested classifiers to predict which rows are in the 12.7% outlier group — every model got AUROC ≈ 0.50 (coin flip, Lecture 8). That random 12.7% jump is irreducible noise (Lecture 3), capping the maximum possible R² at ~0.64–0.66.",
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
            size=9.6,
            leading=13.4,
        )
    c.showPage()

    # =========================================================================
    # SLIDE 6: Experiments Part 3 — Final Model Design & Full Progression
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Experiments (3/3): How Our Final Model Works & Full CV Progression",
        "Final Model & Results",
        6,
        total_slides,
    )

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

    rx = MARGIN_X + prog_w + 0.25 * inch
    rw = PAGE_W - MARGIN_X - rx
    _draw_card(c, rx, 0.62 * inch, rw, PAGE_H - 1.80 * inch)
    c.setFont("Helvetica-Bold", 12.5)
    c.setFillColor(NAVY)
    c.drawString(rx + 16, PAGE_H - 1.44 * inch, "3 Simple Steps in Our Final Model")

    exp3_bullets = [
        (
            "Step 1 — Fit Clean Lines (+0.014 R²):",
            "First ignore the ~12.7% extreme outliers (using RANSAC / error filtering), then fit ordinary Linear Regression on the ~87.3% clean rows in each group (x17+x11 < 0 and >= 0).",
        ),
        (
            "Step 2 — Add Expected Outlier Shift:",
            "Since any test row has a p = 12.7% chance of getting hit by Δ = -4·x11² + 4.4·ln(|x6|+0.5), minimizing MSE / maximizing R² means predicting:  clean_line + 0.127 × Δ.",
        ),
        (
            "Step 3 — Smart Missing-Data Rules:",
            "For the ~10% of rows with blanks: (a) if x11 is blank, fill x11² with its true average (31.3), not 0² = 0; (b) if x11 or x17 is blank, blend Line 1 & Line 2 by the normal-curve probability P(x17+x11 >= 0).",
        ),
        (
            "Why It Beat Trees & MLPs:",
            "Giving our new features to CatBoost (0.561), MLP (0.596), and Ridge (0.625) helped every model, and our clean two-line model won at 0.6389 CV.",
        ),
    ]
    _draw_bullets(
        c,
        exp3_bullets,
        rx + 14,
        PAGE_H - 1.76 * inch,
        rw - 28,
        size=9.6,
        leading=13.5,
        gap=8.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 7: Managing the 5/Day Submission Limit & Overfitting Lesson
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Submission Strategy (Max 5/Day) & A Real Overfitting Lesson",
        "Validation & Submissions",
        7,
        total_slides,
    )

    sub_headers = ["Sub #", "What We Tested", "10-Fold CV R²", "Public LB R²", "Final Decision"]
    sub_widths = [0.75 * inch, 5.55 * inch, 1.35 * inch, 1.45 * inch, 3.13 * inch]
    sub_rows = [
        [
            "Sub 1",
            "Clean Two-Line Model (RANSAC + OLS) + constant p = 12.7% outlier shift",
            "0.63894",
            "0.65061 (#1)",
            "SELECTED (1/2) — Primary",
        ],
        [
            "Sub 2",
            "Tried predicting outlier chance using |x0| (looked good in CV!)",
            "0.64210",
            "0.63970",
            "Rejected — overfit training noise",
        ],
        [
            "Sub 3",
            "Clean Two-Line Model refined via iterative weighting (EM, p = 12.74%)",
            "0.63894",
            "0.65040",
            "SELECTED (2/2) — Backup",
        ],
    ]
    _draw_card(c, MARGIN_X - 4, 3.85 * inch, PAGE_W - 2 * MARGIN_X + 8, 2.38 * inch)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(NAVY)
    c.drawString(
        MARGIN_X + 10,
        5.96 * inch,
        "All 3 Kaggle Submissions (2 Daily Slots Kept Unused; Team Name: Ishengoma_Herman)",
    )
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

    card_w2 = (PAGE_W - 2 * MARGIN_X - 0.25 * inch) / 2.0
    _draw_card(c, MARGIN_X, 0.65 * inch, card_w2, 2.95 * inch)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(RED)
    c.drawString(MARGIN_X + 18, 3.34 * inch, "Overfitting Lesson in Action (Lecture 3)")
    _draw_bullets(
        c,
        [
            (
                "What Tempted Us:",
                "When we checked all 20 features against the ~250 outliers, |x0| had a slight correlation (AUROC = 0.57) and nudged CV up from 0.6389 to 0.6421.",
            ),
            (
                "What Happened on Kaggle:",
                "We spent Sub #2 to test this hypothesis cleanly on the unseen Public test set — the score dropped by -0.0109 (from 0.65061 down to 0.63970).",
            ),
            (
                "Lesson Learned:",
                "Scanning 20 features on rare outliers easily picks up random chance (high variance / overfitting). Dropping |x0| kept our model simpler and stronger!",
            ),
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
    c.drawString(rx2 + 18, 3.34 * inch, "Protecting Our Private Leaderboard Score")
    _draw_bullets(
        c,
        [
            (
                "Current Standing:",
                "#1 on Public LB at 0.65061 (+0.0097 ahead of #2 at 0.64091; +0.3649 above Baseline at 0.28575).",
            ),
            (
                "No Leaderboard Probing:",
                "All model choices came from EDA and 10-fold CV — we never chased Public LB noise.",
            ),
            (
                "Final 2/2 Selections:",
                "Selected Sub 1 (0.65061) and Sub 3 (0.65040) — our two simplest, lowest-variance models — so performance holds steady on the 52% Private test set.",
            ),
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
    # SLIDE 8: Reproducible Codebase & Direct GitHub Links
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Clean, Modular Codebase & Links to Reproduce Final Score",
        "Code & Reproducibility",
        8,
        total_slides,
    )

    left_w8 = 6.10 * inch
    _draw_card(c, MARGIN_X, 0.65 * inch, left_w8, PAGE_H - 1.82 * inch)
    c.setFont("Helvetica-Bold", 12.5)
    c.setFillColor(NAVY)
    c.drawString(MARGIN_X + 18, PAGE_H - 1.44 * inch, "Modular Project Structure")

    tree_lines = [
        "sofia-ml-regression-2026-fall/",
        "|-- pyproject.toml            # Dependencies, pytest & ruff config",
        "|-- README.md                 # Setup & reproduction instructions",
        "|-- src/sofia_ml/",
        "|   |-- config.py             # Paths, constants & CV settings",
        "|   |-- data.py               # Validated CSV data loader",
        "|   |-- eda.py                # EDA metrics & report charts",
        "|   |-- features.py           # Split & outlier feature builder",
        "|   |-- structural.py         # Final Two-Line + Outlier model",
        "|   |-- models.py             # k-NN, Linear, Poly, Tree, MLP suite",
        "|   |-- ensemble.py           # Cross-validated model blending",
        "|   |-- validation.py         # 10-Fold CV engine & experiment log",
        "|   \\-- submission.py         # CSV format & sanity checks",
        "|-- scripts/",
        "|   |-- train_final.py        # 1-command reproduction of 0.65061",
        "|   |-- run_eda.py            # Reproduces EDA summary & plots",
        "|   |-- run_benchmarks.py     # Reproduces model comparison table",
        "|   \\-- build_slide_deck.py   # Reproduces this PDF slide deck",
        "|-- tests/test_pipeline.py    # Automated unit tests",
        "\\-- slides/approach.pdf       # This presentation",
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

    rx8 = MARGIN_X + left_w8 + 0.28 * inch
    rw8 = PAGE_W - MARGIN_X - rx8

    links_y = 3.20 * inch
    links_h = PAGE_H - 1.18 * inch - links_y
    _draw_card(c, rx8, links_y, rw8, links_h, fill=BLUE_SOFT, stroke=BLUE, radius=8, stroke_w=1.5)
    c.setFont("Helvetica-Bold", 13.0)
    c.setFillColor(BLUE)
    c.drawString(
        rx8 + 18, links_y + links_h - 28, "Direct Links to Code Producing Final Score (0.65061)"
    )

    link_entries = [
        ("GitHub Repository:", REPO_URL),
        ("Final Training & Submission Script:", FINAL_CODE_URL),
        ("Final Model Implementation:", MODEL_CODE_URL),
    ]
    ly = links_y + links_h - 60
    for lbl, url in link_entries:
        c.setFont("Helvetica-Bold", 10.0)
        c.setFillColor(NAVY)
        c.drawString(rx8 + 18, ly, lbl)
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(BLUE)
        c.drawString(rx8 + 18, ly - 15, url)
        uw = c.stringWidth(url, "Helvetica-Bold", 8.2)
        c.setStrokeColor(BLUE)
        c.setLineWidth(0.6)
        c.line(rx8 + 18, ly - 17, rx8 + 18 + uw, ly - 17)
        c.linkURL(url, (rx8 + 16, ly - 20, rx8 + 20 + uw, ly - 5), relative=0)
        ly -= 48

    cmd_h = 2.32 * inch
    _draw_card(c, rx8, 0.65 * inch, rw8, cmd_h)
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(NAVY)
    c.drawString(rx8 + 18, 0.65 * inch + cmd_h - 24, "Reproduce Final Score in One Command")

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
        "Verified: all automated unit tests pass (pytest), code passes linter (ruff), and train_final.py reproduces our exact 0.65061 Kaggle submission byte-for-byte.",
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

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

    max_title_w = PAGE_W - 2 * MARGIN_X
    title_size = 19.5
    while title_size > 14.5 and c.stringWidth(title, "Helvetica-Bold", title_size) > max_title_w:
        title_size -= 0.5
    c.setFont("Helvetica-Bold", title_size)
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


def _wrap_lines(
    c: canvas.Canvas,
    text: str,
    font: str,
    size: float,
    max_width: float,
) -> list[str]:
    """Split text into wrapped lines fitting within max_width."""
    words = text.split()
    lines: list[str] = []
    line = ""
    for word in words:
        trial = f"{line} {word}".strip()
        if c.stringWidth(trial, font, size) <= max_width:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def _draw_proof_takeaway_table(
    c: canvas.Canvas,
    rows: list[tuple[str, str, str, str]],
    x: float,
    y_top: float,
    left_w: float,
    right_w: float,
    *,
    font_size: float = 9.3,
    leading: float = 12.6,
    pad_y: float = 7.0,
) -> float:
    """Draw a clean 2-column 'Because of This (Proof) -> Therefore Takeaway' table.

    Each row is (proof_lead, proof_body, takeaway_lead, takeaway_body).
    """
    header_h = 22.0
    total_w = left_w + right_w

    # Header bar
    c.setFillColor(NAVY)
    c.rect(x, y_top - header_h, left_w, header_h, stroke=0, fill=1)
    c.setFillColor(EMERALD)
    c.rect(x + left_w, y_top - header_h, right_w, header_h, stroke=0, fill=1)

    c.setFont("Helvetica-Bold", 9.6)
    c.setFillColor(WHITE)
    c.drawString(x + 10, y_top - header_h + 7, "Because of This (Proof)")
    c.drawString(x + left_w + 10, y_top - header_h + 7, "Therefore  ->  Key Takeaway")

    curr_y = y_top - header_h
    pad_x = 10.0

    for r_idx, (p_lead, p_body, t_lead, t_body) in enumerate(rows):
        p_full = f"{p_lead} {p_body}"
        t_full = f"{t_lead} {t_body}"
        p_lines = _wrap_lines(c, p_full, "Helvetica", font_size, left_w - 2 * pad_x)
        t_lines = _wrap_lines(c, t_full, "Helvetica", font_size, right_w - 2 * pad_x)
        n_lines = max(len(p_lines), len(t_lines))
        row_h = n_lines * leading + 2 * pad_y
        curr_y -= row_h

        # Left cell background
        c.setFillColor(WHITE if r_idx % 2 == 0 else colors.HexColor("#F8FAFC"))
        c.setStrokeColor(CARD_BORDER)
        c.setLineWidth(0.6)
        c.rect(x, curr_y, left_w, row_h, stroke=1, fill=1)

        # Right cell soft green tint
        c.setFillColor(EMERALD_SOFT if r_idx % 2 == 0 else colors.HexColor("#F0FDF4"))
        c.rect(x + left_w, curr_y, right_w, row_h, stroke=1, fill=1)

        # Draw left cell (bold lead inline)
        start_y = curr_y + row_h - pad_y - font_size + 1.5
        _draw_inline_bold_wrapped(
            c, p_lead, p_body, x + pad_x, start_y, left_w - 2 * pad_x, font_size, leading, NAVY
        )
        _draw_inline_bold_wrapped(
            c,
            t_lead,
            t_body,
            x + left_w + pad_x,
            start_y,
            right_w - 2 * pad_x,
            font_size,
            leading,
            EMERALD,
        )

    # Outer border
    c.setStrokeColor(CARD_BORDER)
    c.setLineWidth(0.8)
    c.rect(x, curr_y, total_w, y_top - curr_y, stroke=1, fill=0)
    return curr_y


def _draw_inline_bold_wrapped(
    c: canvas.Canvas,
    lead: str,
    body: str,
    x: float,
    y: float,
    max_width: float,
    size: float,
    leading: float,
    lead_color: colors.Color,
) -> None:
    lead_w = c.stringWidth(lead + " ", "Helvetica-Bold", size)
    c.setFont("Helvetica-Bold", size)
    c.setFillColor(lead_color)
    c.drawString(x, y, lead)

    words = body.split()
    first_line = ""
    rest: list[str] = []
    avail = max_width - lead_w
    for idx, w in enumerate(words):
        trial = f"{first_line} {w}".strip()
        if c.stringWidth(trial, "Helvetica", size) <= avail:
            first_line = trial
        else:
            rest = words[idx:]
            break
    c.setFont("Helvetica", size)
    c.setFillColor(SLATE_DARK)
    c.drawString(x + lead_w, y, first_line)
    if rest:
        _draw_wrapped_text(
            c,
            " ".join(rest),
            x,
            y - leading,
            max_width,
            font="Helvetica",
            size=size,
            leading=leading,
            color=SLATE_DARK,
        )


def _draw_numbered_cues(
    c: canvas.Canvas,
    items: list[tuple[str, str]],
    x: float,
    y: float,
    max_width: float,
    *,
    size: float = 9.5,
    leading: float = 13.4,
    gap: float = 8.0,
    badge_color: colors.Color = BLUE,
) -> float:
    """Draw short numbered cue items (1, 2, 3...) for effortless zero-notes delivery."""
    curr_y = y
    indent = 22.0
    for idx, (lead, body) in enumerate(items, start=1):
        # Circular numbered badge
        c.saveState()
        c.setFillColor(badge_color)
        c.circle(x + 7.5, curr_y + 3.2, 7.2, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(WHITE)
        c.drawCentredString(x + 7.5, curr_y + 0.5, str(idx))
        c.restoreState()

        if lead:
            lead_w = c.stringWidth(lead + " ", "Helvetica-Bold", size)
            if lead_w < max_width * 0.65:
                c.setFont("Helvetica-Bold", size)
                c.setFillColor(NAVY)
                c.drawString(x + indent, curr_y, lead)
                words = body.split()
                first_line = ""
                rest_words: list[str] = []
                avail_first = max_width - indent - lead_w
                for w_idx, w in enumerate(words):
                    trial = f"{first_line} {w}".strip()
                    if c.stringWidth(trial, "Helvetica", size) <= avail_first:
                        first_line = trial
                    else:
                        rest_words = words[w_idx:]
                        break
                c.setFont("Helvetica", size)
                c.setFillColor(SLATE_DARK)
                c.drawString(x + indent + lead_w, curr_y, first_line)
                curr_y -= leading
                if rest_words:
                    curr_y = _draw_wrapped_text(
                        c,
                        " ".join(rest_words),
                        x + indent,
                        curr_y,
                        max_width - indent,
                        font="Helvetica",
                        size=size,
                        leading=leading,
                        color=SLATE_DARK,
                    )
            else:
                curr_y = _draw_wrapped_text(
                    c,
                    f"{lead} {body}",
                    x + indent,
                    curr_y,
                    max_width - indent,
                    font="Helvetica",
                    size=size,
                    leading=leading,
                    color=SLATE_DARK,
                )
        else:
            curr_y = _draw_wrapped_text(
                c,
                body,
                x + indent,
                curr_y,
                max_width - indent,
                font="Helvetica",
                size=size,
                leading=leading,
                color=SLATE_DARK,
            )
        curr_y -= gap
    return curr_y


def _draw_arrow_right(
    c: canvas.Canvas,
    x1: float,
    x2: float,
    y: float,
    *,
    color: colors.Color = SLATE_MED,
    lw: float = 2.0,
) -> None:
    """Draw a crisp horizontal arrow pointing right from x1 to x2 at height y."""
    c.saveState()
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(lw)
    head = 7.5
    c.line(x1, y, x2 - head, y)
    path = c.beginPath()
    path.moveTo(x2, y)
    path.lineTo(x2 - head, y + 4.5)
    path.lineTo(x2 - head, y - 4.5)
    path.close()
    c.drawPath(path, stroke=0, fill=1)
    c.restoreState()


def build_deck(paths: ProjectPaths) -> Path:
    """Build the clear, Assertion-Evidence 10-slide PDF deck and return its path."""
    paths.ensure_output_dirs()
    out_pdf = paths.slides_dir / "approach.pdf"
    total_slides = 10

    c = canvas.Canvas(str(out_pdf), pagesize=(PAGE_W, PAGE_H))
    c.setTitle("Sofia ML Regression 2026 Fall - Approach & Results (Herman Ishengoma)")
    c.setAuthor("Herman Ishengoma")

    # =========================================================================
    # SLIDE 1: Minimalist tl;dr (Strictly 1 Slide)
    # =========================================================================
    c.setFillColor(WHITE)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    # Subtle left accent stripe
    c.setFillColor(NAVY)
    c.rect(0, 0, 0.22 * inch, PAGE_H, stroke=0, fill=1)
    c.setFillColor(BLUE)
    c.rect(0.22 * inch, 0, 0.05 * inch, PAGE_H, stroke=0, fill=1)

    sx = 0.85 * inch
    content_w = PAGE_W - sx - 0.75 * inch

    c.setFont("Helvetica-Bold", 10.0)
    c.setFillColor(BLUE)
    c.drawString(sx, PAGE_H - 0.85 * inch, "TL;DR  —  APPROACH & RESULTS")

    c.setFont("Helvetica-Bold", 32.0)
    c.setFillColor(NAVY)
    c.drawString(sx, PAGE_H - 1.38 * inch, "Sofia ML Regression 2026 Fall")
    c.setFont("Helvetica", 13.0)
    c.setFillColor(SLATE_MED)
    c.drawString(sx, PAGE_H - 1.74 * inch, "Herman Ishengoma  ·  Kaggle: Ishengoma_Herman")

    c.setStrokeColor(CARD_BORDER)
    c.setLineWidth(1.0)
    c.line(sx, PAGE_H - 2.02 * inch, sx + content_w, PAGE_H - 2.02 * inch)

    # 3 clean headline numbers (minimalist, no heavy boxes)
    metrics = [
        ("0.65061", "Public Leaderboard R²  (#1)", EMERALD),
        ("+0.3649", "Gain Over Baseline (0.28575)", BLUE),
        ("0.63894", "10-Fold Cross-Validation R²", NAVY),
    ]
    col_span = content_w / 3.0
    m_y = PAGE_H - 2.72 * inch
    for idx, (big_val, caption, col) in enumerate(metrics):
        mx = sx + idx * col_span
        if idx > 0:
            c.setStrokeColor(CARD_BORDER)
            c.setLineWidth(0.8)
            c.line(mx - 0.22 * inch, m_y - 0.22 * inch, mx - 0.22 * inch, m_y + 0.44 * inch)
        c.setFont("Helvetica-Bold", 34.0)
        c.setFillColor(col)
        c.drawString(mx, m_y, big_val)
        c.setFont("Helvetica", 10.5)
        c.setFillColor(SLATE_MED)
        c.drawString(mx, m_y - 0.26 * inch, caption)

    c.setStrokeColor(CARD_BORDER)
    c.setLineWidth(1.0)
    c.line(sx, PAGE_H - 3.28 * inch, sx + content_w, PAGE_H - 3.28 * inch)

    c.setFont("Helvetica-Bold", 12.5)
    c.setFillColor(NAVY)
    c.drawString(sx, PAGE_H - 3.72 * inch, "Main Idea")

    tldr_simple = [
        (
            "Two linear models (+0.336 CV R²):",
            "Instead of one line (0.267), we split the dataset into two halves using x17 + x11 < 0 and x17 + x11 >= 0, fit a separate linear regression on each half, and check each test row's x17 + x11 value to pick the matching equation (0.267 -> 0.603).",
        ),
        (
            "Outlier-safe fitting (+0.033 CV R²):",
            "We first train both lines on only the ~87% clean rows so extreme outliers don't pull them off-track, then train on the ~13% outlier rows to learn their shift (Δ = -4·x11² + 4.4·ln(|x6|+0.5)), and add 0.127 × Δ to predictions (0.603 -> 0.635).",
        ),
        (
            "Smart missing values (+0.004 CV R²):",
            "For the ~10% of rows with blanks, regular columns are filled with their training mean (~0). Three columns need special care: when x11 or x6 is blank, we plug in the actual training averages of x11² (31.3) and ln(|x6|+0.5) (2.14) instead of 0; and when x11 or x17 is blank — the two columns that decide which half a row belongs to — we estimate the chance it falls in each half and take a weighted average of both linear models (0.635 -> 0.639).",
        ),
    ]
    _draw_bullets(
        c,
        tldr_simple,
        sx,
        PAGE_H - 4.06 * inch,
        content_w,
        size=10.6,
        leading=15.4,
        gap=12.0,
        bullet_color=BLUE,
    )

    c.setStrokeColor(CARD_BORDER)
    c.setLineWidth(0.75)
    c.line(sx, 0.72 * inch, sx + content_w, 0.72 * inch)
    c.setFont("Helvetica-Bold", 9.5)
    c.setFillColor(BLUE)
    c.drawString(sx, 0.42 * inch, f"Code & Slides:  {REPO_URL}")
    uw1 = c.stringWidth(f"Code & Slides:  {REPO_URL}", "Helvetica-Bold", 9.5)
    c.linkURL(REPO_URL, (sx, 0.36 * inch, sx + uw1, 0.56 * inch), relative=0)
    c.setFont("Helvetica", 9.0)
    c.setFillColor(SLATE_LIGHT)
    c.drawRightString(sx + content_w, 0.42 * inch, f"Slide 1 / {total_slides}")
    c.showPage()

    # =========================================================================
    # SLIDE 2: EDA (1/2) — Data Quality, Outliers & Validation Setup
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Training and test data follow the same pattern, with extreme outliers down to -885.",
        "Exploratory Data Analysis (1/2)",
        2,
        total_slides,
    )

    top_card_y = 3.22 * inch
    top_card_h = PAGE_H - 1.14 * inch - top_card_y

    # Top-left: Histogram + Box Plot proof visual
    plot_w = 8.45 * inch
    _draw_card(c, MARGIN_X, top_card_y, plot_w, top_card_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "01_target_distribution.png",
        MARGIN_X + 10,
        top_card_y + 8,
        plot_w - 20,
        top_card_h - 16,
    )

    # Top-right: Clean Dataset Snapshot card
    snap_x = MARGIN_X + plot_w + 0.22 * inch
    snap_w = PAGE_W - MARGIN_X - snap_x
    _draw_card(
        c, snap_x, top_card_y, snap_w, top_card_h, fill=BLUE_SOFT, stroke=colors.HexColor("#BFDBFE")
    )
    c.setFont("Helvetica-Bold", 12.0)
    c.setFillColor(NAVY)
    c.drawString(snap_x + 16, top_card_y + top_card_h - 26, "Dataset Snapshot")
    snap_items = [
        ("Rows:", "2,500 train / 2,500 test"),
        ("Columns:", "20 inputs (x0–x19) + target"),
        ("Duplicates:", "0 duplicate rows"),
        ("Missingness:", "~10% of rows (1–3 blanks)"),
        ("Feature Scales:", "std from 1.9 to 14.4"),
        ("Target Range:", "-884.8 to +295.8 (med -26.2)"),
    ]
    sy = top_card_y + top_card_h - 54
    for lbl, val in snap_items:
        c.setFont("Helvetica-Bold", 9.6)
        c.setFillColor(BLUE)
        c.drawString(snap_x + 16, sy, lbl)
        c.setFont("Helvetica", 9.6)
        c.setFillColor(SLATE_DARK)
        c.drawString(snap_x + 112, sy, val)
        sy -= 27

    # Bottom: 3-row "Because of This (Proof) -> Therefore Key Takeaway" table
    eda1_rows = [
        (
            "Train matches test:",
            "All 20 columns share matching train/test bell curves, and a 5-fold Random Forest gets 0.49 AUROC (coin flip) trying to tell them apart.",
            "Takeaway 1 — Trust 10-Fold CV (R²):",
            "Local 10-fold cross-validation reliably reflects unseen Kaggle test performance (Lecture 2).",
        ),
        (
            "Extreme negative outliers:",
            "The Box Plot above shows most target values between -92 and +38, with a trail of red outliers plunging down to -885.",
            "Takeaway 2 — Protect against outliers:",
            "Standard linear regression gets pulled off-track by -885 points, so we must handle outliers carefully (Lecture 7).",
        ),
        (
            "Blanks, mixed scales & independent columns:",
            "~10% of rows have 1–3 blanks; column stds span 1.9–14.4; Pearson correlation matrix across all 190 pairs has |r| < 0.05.",
            "Takeaway 3 — Scale, impute & keep all 20:",
            "Scale features for k-NN/Ridge/LASSO/MLP, handle missing values carefully, and keep all 20 non-redundant columns.",
        ),
    ]
    table_w = PAGE_W - 2 * MARGIN_X
    _draw_proof_takeaway_table(
        c,
        eda1_rows,
        MARGIN_X,
        3.04 * inch,
        left_w=table_w * 0.54,
        right_w=table_w * 0.46,
        font_size=9.2,
        leading=12.4,
        pad_y=7.0,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 3: EDA (2/2) — Why a Straight Line Isn't Enough
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Every single column has weak linear correlation (max r = 0.28), so one straight line isn't enough.",
        "Exploratory Data Analysis (2/2)",
        3,
        total_slides,
    )

    col1_w = 5.75 * inch
    col2_x = MARGIN_X + col1_w + 0.22 * inch
    col2_w = PAGE_W - MARGIN_X - col2_x
    img_y = 2.48 * inch
    img_h = PAGE_H - 1.14 * inch - img_y

    _draw_card(c, MARGIN_X, img_y, col1_w, img_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "02_feature_signal.png",
        MARGIN_X + 8,
        img_y + 6,
        col1_w - 16,
        img_h - 12,
    )

    _draw_card(c, col2_x, img_y, col2_w, img_h)
    _draw_image_fit(
        c,
        paths.figures_dir / "03_top_feature_scatters.png",
        col2_x + 8,
        img_y + 6,
        col2_w - 16,
        img_h - 12,
    )

    # Bottom: 2-row "Because of This (Proof) -> Therefore Key Takeaway" table
    eda2_rows = [
        (
            "Weak single-column linear signal:",
            "Even the strongest column (x16) only reaches Pearson r = +0.28, with heavy scatter around the dashed straight-line fit.",
            "Takeaway 4 — One straight line will underfit:",
            "Plain Linear Regression will only explain a small slice of target (~0.27 R², high bias).",
        ),
        (
            "Curved drop missed by straight lines:",
            "x11 looks nearly flat linearly (r = +0.07), yet the scatter plot shows BOTH large -x11 and +x11 plunging to -885 and canceling out.",
            "Takeaway 5 — Test nonlinear & interaction models:",
            "Next we test Polynomial Regression, LASSO feature interactions, k-NN, trees, and neural nets.",
        ),
    ]
    _draw_proof_takeaway_table(
        c,
        eda2_rows,
        MARGIN_X,
        2.32 * inch,
        left_w=table_w * 0.54,
        right_w=table_w * 0.46,
        font_size=9.3,
        leading=12.6,
        pad_y=7.5,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 4: Experiments (1/5) — Benchmarking Course Models & Finding the Clue
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Standard models stall around 0.51 R², while LASSO points to x17 and x11.",
        "Experiments (1/5)",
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
        ["1D Curves + Ridge", "Single-column curves only", "0.2945", "96.59"],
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
    c.drawString(rx + 18, PAGE_H - 1.44 * inch, "4 Quick Takeaways")

    exp1_cues = [
        (
            "k-NN (0.260, Lec 6):",
            "With 20 columns, nearest neighbors are too far apart (k=5 overfit, k=25 peaked, k=40 underfit).",
        ),
        (
            "One Straight Line (0.268, Lec 7):",
            "Matches the Kaggle Baseline — proving one linear equation severely underfits.",
        ),
        (
            "Black-Box Models Stall (~0.51):",
            "Even averaging our top 5 raw models plateaued at 0.51 — we had to inspect the data itself.",
        ),
        (
            "The LASSO Clue (0.468, Lec 7):",
            "Almost every top product LASSO kept multiplied other columns by x17 or x11 (x0·x17, x13·x17, x17·x19, x0·x11) — hinting they act like a switch!",
        ),
    ]
    _draw_numbered_cues(
        c,
        exp1_cues,
        rx + 16,
        PAGE_H - 1.82 * inch,
        rw - 32,
        size=9.7,
        leading=14.0,
        gap=14.0,
        badge_color=BLUE,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 5: Experiments (2/5) — Testing Candidate Splits & Two Linear Halves
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Splitting the data in half at x17 + x11 >= 0 jumps R² from 0.27 to 0.603.",
        "Key Breakthrough (1/2)",
        5,
        total_slides,
    )

    col_gap5 = 0.24 * inch
    left_w5 = (PAGE_W - 2 * MARGIN_X - col_gap5) * 0.51
    right_w5 = (PAGE_W - 2 * MARGIN_X - col_gap5) * 0.49
    right_x5 = MARGIN_X + left_w5 + col_gap5

    fig_y5 = 2.68 * inch
    fig_h5 = PAGE_H - 1.15 * inch - fig_y5

    _draw_card(c, MARGIN_X, fig_y5, left_w5, fig_h5)
    _draw_image_fit(
        c,
        paths.figures_dir / "05_split_search.png",
        MARGIN_X + 8,
        fig_y5 + 8,
        left_w5 - 16,
        fig_h5 - 16,
    )

    _draw_card(c, right_x5, fig_y5, right_w5, fig_h5)
    _draw_image_fit(
        c,
        paths.figures_dir / "06a_slope_flip.png",
        right_x5 + 8,
        fig_y5 + 8,
        right_w5 - 16,
        fig_h5 - 16,
    )

    card_y5 = 0.58 * inch
    card_h5 = 1.92 * inch

    _draw_card(c, MARGIN_X, card_y5, left_w5, card_h5, stroke=EMERALD, stroke_w=1.2)
    c.setFont("Helvetica-Bold", 11.2)
    c.setFillColor(EMERALD)
    c.drawString(MARGIN_X + 14, card_y5 + card_h5 - 22, "How We Found x17 + x11 >= 0")
    _draw_numbered_cues(
        c,
        [
            ("Clue:", "LASSO showed x17 and x11 changing almost every column's slope."),
            ("Test:", "We tested candidate if/else splits on x17 and x11 using 10-fold CV."),
            (
                "Result:",
                "x17 + x11 >= 0 spiked to 0.603 R² — beating every raw black-box model.",
            ),
        ],
        MARGIN_X + 14,
        card_y5 + card_h5 - 46,
        left_w5 - 28,
        size=9.5,
        leading=13.2,
        gap=8.5,
        badge_color=EMERALD,
    )

    _draw_card(c, right_x5, card_y5, right_w5, card_h5, stroke=BLUE, stroke_w=1.2)
    c.setFont("Helvetica-Bold", 11.2)
    c.setFillColor(BLUE)
    c.drawString(right_x5 + 14, card_y5 + card_h5 - 22, "What Splitting in Half Does")
    _draw_numbered_cues(
        c,
        [
            ("Divide:", "Split rows into Half A (x17+x11 < 0) and Half B (>= 0), ~50% each."),
            ("Fit:", "Train a separate Linear Regression on Half A and on Half B."),
            (
                "Proof:",
                "Blue vs. orange slopes flip sign (e.g. x0: -3.1 vs +2.9) — 1 line cancelled both.",
            ),
        ],
        right_x5 + 14,
        card_y5 + card_h5 - 46,
        right_w5 - 28,
        size=9.5,
        leading=13.2,
        gap=8.5,
        badge_color=BLUE,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 6: Experiments (3/5) — Error Analysis & Outlier Pattern Discovery
    # =========================================================================
    _draw_slide_chrome(
        c,
        "After splitting, 87% of rows fit nearly exactly while 13% drop along one curve.",
        "Key Breakthrough (2/2)",
        6,
        total_slides,
    )

    col_gap6 = 0.24 * inch
    half_w6 = (PAGE_W - 2 * MARGIN_X - col_gap6) / 2.0
    right_x6 = MARGIN_X + half_w6 + col_gap6

    fig_y6 = 2.68 * inch
    fig_h6 = PAGE_H - 1.15 * inch - fig_y6

    _draw_card(c, MARGIN_X, fig_y6, half_w6, fig_h6)
    _draw_image_fit(
        c,
        paths.figures_dir / "06b_outlier_parabola.png",
        MARGIN_X + 8,
        fig_y6 + 8,
        half_w6 - 16,
        fig_h6 - 16,
    )

    _draw_card(c, right_x6, fig_y6, half_w6, fig_h6)
    _draw_image_fit(
        c,
        paths.figures_dir / "06c_outlier_x6_curve.png",
        right_x6 + 8,
        fig_y6 + 8,
        half_w6 - 16,
        fig_h6 - 16,
    )

    card_y6 = 0.58 * inch
    card_h6 = 1.92 * inch

    _draw_card(c, MARGIN_X, card_y6, half_w6, card_h6, stroke=RED, stroke_w=1.2)
    c.setFont("Helvetica-Bold", 11.2)
    c.setFillColor(RED)
    c.drawString(MARGIN_X + 14, card_y6 + card_h6 - 22, "Graph 1: 87% Clean vs. 13% Outliers")
    _draw_numbered_cues(
        c,
        [
            (
                "What dots show:",
                "Each dot is one row's error (Actual − 2-Line Prediction) vs. x11.",
            ),
            ("87.3% Clean (green):", "Sit flat at error = 0 (±0.7 — nearly exact!)."),
            (
                "12.7% Outliers (red):",
                "Drop along -4·x11², pulling normal OLS off-track (Lecture 7).",
            ),
        ],
        MARGIN_X + 14,
        card_y6 + card_h6 - 46,
        half_w6 - 28,
        size=9.5,
        leading=13.2,
        gap=8.5,
        badge_color=RED,
    )

    _draw_card(c, right_x6, card_y6, half_w6, card_h6, stroke=EMERALD, stroke_w=1.2)
    c.setFont("Helvetica-Bold", 11.2)
    c.setFillColor(EMERALD)
    c.drawString(
        right_x6 + 14, card_y6 + card_h6 - 22, "Graph 2: Leftover |x6| Curve & Noise Limit"
    )
    _draw_numbered_cues(
        c,
        [
            ("Zooming in:", "Removing -4·x11² from red rows leaves +4.4·ln(|x6|+0.5) (r = 0.985)."),
            (
                "Unpredictable flag:",
                "Classifiers trying to spot red vs. green got 0.50 AUROC (coin flip, Lec 8).",
            ),
            (
                "Natural ceiling:",
                "That random 12.7% jump is irreducible noise (Lec 3), capping max R² at ~0.64–0.66.",
            ),
        ],
        right_x6 + 14,
        card_y6 + card_h6 - 46,
        half_w6 - 28,
        size=9.5,
        leading=13.2,
        gap=8.5,
        badge_color=EMERALD,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 7: NEW — Visual Flowchart ("Follow One New Row in 4 Simple Steps")
    # =========================================================================
    _draw_slide_chrome(
        c,
        "How our final model predicts any new row in 4 simple steps.",
        "Final Model Flowchart",
        7,
        total_slides,
    )

    flow_y = 2.18 * inch
    flow_h = 3.98 * inch
    arrow_w = 0.40 * inch
    arrow_mid_y = flow_y + flow_h * 0.52

    w1 = 2.40 * inch
    w2 = 3.25 * inch
    w3 = 3.05 * inch
    w4 = PAGE_W - 2 * MARGIN_X - w1 - w2 - w3 - 3 * arrow_w

    x1 = MARGIN_X
    x2 = x1 + w1 + arrow_w
    x3 = x2 + w2 + arrow_w
    x4 = x3 + w3 + arrow_w

    def _draw_step_header(
        bx: float, bw: float, step_lbl: str, step_title: str, col: colors.Color
    ) -> None:
        c.saveState()
        c.setFillColor(col)
        c.roundRect(bx + 12, flow_y + flow_h - 32, 54, 18, 4, stroke=0, fill=1)
        c.setFont("Helvetica-Bold", 8.5)
        c.setFillColor(WHITE)
        c.drawCentredString(bx + 39, flow_y + flow_h - 26, step_lbl)
        c.setFont("Helvetica-Bold", 11.8)
        c.setFillColor(NAVY)
        c.drawString(bx + 12, flow_y + flow_h - 54, step_title)
        c.setStrokeColor(CARD_BORDER)
        c.setLineWidth(0.8)
        c.line(bx + 12, flow_y + flow_h - 64, bx + bw - 12, flow_y + flow_h - 64)
        c.restoreState()

    # --- STEP 1: New Test Row ---
    _draw_card(c, x1, flow_y, w1, flow_h, stroke=BLUE, stroke_w=1.3)
    _draw_step_header(x1, w1, "STEP 1", "New Test Row", BLUE)
    _draw_card(
        c,
        x1 + 12,
        flow_y + 2.02 * inch,
        w1 - 24,
        0.92 * inch,
        fill=BLUE_SOFT,
        stroke=colors.HexColor("#BFDBFE"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.8)
    c.setFillColor(NAVY)
    c.drawCentredString(x1 + w1 / 2.0, flow_y + 2.66 * inch, "20 Numeric Inputs")
    c.setFont("Helvetica", 9.3)
    c.setFillColor(SLATE_MED)
    c.drawCentredString(x1 + w1 / 2.0, flow_y + 2.40 * inch, "x0,  x1,  x2,  ...  x19")
    c.setFont("Helvetica", 8.6)
    c.setFillColor(BLUE)
    c.drawCentredString(x1 + w1 / 2.0, flow_y + 2.16 * inch, "(~10% of rows have 1–3 blanks)")

    c.setFont("Helvetica-Bold", 9.3)
    c.setFillColor(NAVY)
    c.drawString(x1 + 12, flow_y + 1.66 * inch, "Regular Blank Columns:")
    _draw_wrapped_text(
        c,
        "If any regular column (like x0, x4, or x16) is blank, fill it with that column's training average (~0).",
        x1 + 12,
        flow_y + 1.44 * inch,
        w1 - 24,
        size=9.2,
        leading=13.2,
        color=SLATE_DARK,
    )

    _draw_arrow_right(c, x1 + w1 + 4, x2 - 4, arrow_mid_y, color=BLUE, lw=2.2)

    # --- STEP 2: Check Split (x17 + x11 >= 0?) ---
    _draw_card(c, x2, flow_y, w2, flow_h, stroke=BLUE, stroke_w=1.3)
    _draw_step_header(x2, w2, "STEP 2", "Pick the Matching Line", BLUE)

    _draw_card(
        c,
        x2 + 12,
        flow_y + 2.46 * inch,
        w2 - 24,
        0.48 * inch,
        fill=NAVY,
        stroke=NAVY,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 10.2)
    c.setFillColor(WHITE)
    c.drawCentredString(x2 + w2 / 2.0, flow_y + 2.64 * inch, "Check:   x17 + x11 >= 0 ?")

    # Branch A
    _draw_card(
        c,
        x2 + 12,
        flow_y + 1.72 * inch,
        w2 - 24,
        0.58 * inch,
        fill=BLUE_SOFT,
        stroke=BLUE,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(BLUE)
    c.drawString(x2 + 22, flow_y + 2.08 * inch, "If  x17 + x11 < 0   (Half A):")
    c.setFont("Helvetica", 9.1)
    c.setFillColor(SLATE_DARK)
    c.drawString(x2 + 22, flow_y + 1.87 * inch, "Use Clean Line A   (trained on Half A clean rows)")

    # Branch B
    _draw_card(
        c,
        x2 + 12,
        flow_y + 1.02 * inch,
        w2 - 24,
        0.58 * inch,
        fill=colors.HexColor("#FFF7ED"),
        stroke=colors.HexColor("#F97316"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(colors.HexColor("#C2410C"))
    c.drawString(x2 + 22, flow_y + 1.38 * inch, "If  x17 + x11 >= 0   (Half B):")
    c.setFont("Helvetica", 9.1)
    c.setFillColor(SLATE_DARK)
    c.drawString(x2 + 22, flow_y + 1.17 * inch, "Use Clean Line B   (trained on Half B clean rows)")

    # Branch C (missing x11 or x17)
    _draw_card(
        c,
        x2 + 12,
        flow_y + 0.18 * inch,
        w2 - 24,
        0.72 * inch,
        fill=colors.HexColor("#FEFCE8"),
        stroke=AMBER,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.1)
    c.setFillColor(AMBER)
    c.drawString(x2 + 22, flow_y + 0.68 * inch, "If  x11 or x17 is blank:")
    _draw_wrapped_text(
        c,
        "Estimate the chance of each half and take a weighted average of Line A and Line B.",
        x2 + 22,
        flow_y + 0.50 * inch,
        w2 - 44,
        size=8.7,
        leading=12.0,
        color=SLATE_DARK,
    )

    _draw_arrow_right(c, x2 + w2 + 4, x3 - 4, arrow_mid_y, color=RED, lw=2.2)

    # --- STEP 3: Add Expected Outlier Shift ---
    _draw_card(c, x3, flow_y, w3, flow_h, stroke=RED, stroke_w=1.3)
    _draw_step_header(x3, w3, "STEP 3", "Add Outlier Adjustment", RED)

    _draw_card(
        c,
        x3 + 12,
        flow_y + 2.02 * inch,
        w3 - 24,
        0.92 * inch,
        fill=RED_SOFT,
        stroke=colors.HexColor("#FECACA"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.2)
    c.setFillColor(RED)
    c.drawString(x3 + 20, flow_y + 2.68 * inch, "Outlier Drop Formula (Δ):")
    c.setFont("Helvetica-Bold", 9.3)
    c.setFillColor(NAVY)
    c.drawString(x3 + 20, flow_y + 2.44 * inch, "Δ = -4.00·x11² + 4.42·ln(|x6|+0.5) - 0.14")
    c.setFont("Helvetica", 8.7)
    c.setFillColor(SLATE_MED)
    c.drawString(x3 + 20, flow_y + 2.18 * inch, "Every row has a 12.7% chance of this drop.")

    _draw_card(
        c,
        x3 + 12,
        flow_y + 1.32 * inch,
        w3 - 24,
        0.54 * inch,
        fill=BG_LIGHT,
        stroke=CARD_BORDER,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 10.2)
    c.setFillColor(NAVY)
    c.drawCentredString(x3 + w3 / 2.0, flow_y + 1.54 * inch, "Add expected shift:   + 0.127 × Δ")

    c.setFont("Helvetica-Bold", 9.1)
    c.setFillColor(NAVY)
    c.drawString(x3 + 12, flow_y + 1.04 * inch, "If x11 or x6 is blank:")
    _draw_wrapped_text(
        c,
        "Plug in the true training averages of x11² (31.3) and ln(|x6|+0.5) (2.14) instead of 0.",
        x3 + 12,
        flow_y + 0.82 * inch,
        w3 - 24,
        size=9.0,
        leading=12.8,
        color=SLATE_DARK,
    )

    _draw_arrow_right(c, x3 + w3 + 4, x4 - 4, arrow_mid_y, color=EMERALD, lw=2.2)

    # --- STEP 4: Final Prediction ---
    _draw_card(c, x4, flow_y, w4, flow_h, fill=EMERALD_SOFT, stroke=EMERALD, stroke_w=1.6)
    _draw_step_header(x4, w4, "STEP 4", "Final Prediction", EMERALD)

    _draw_card(
        c,
        x4 + 12,
        flow_y + 1.88 * inch,
        w4 - 24,
        1.04 * inch,
        fill=WHITE,
        stroke=EMERALD,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.2)
    c.setFillColor(SLATE_MED)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 2.66 * inch, "Model 1 Equation")
    c.setFont("Helvetica-Bold", 11.4)
    c.setFillColor(NAVY)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 2.34 * inch, "y_pred =")
    c.setFont("Helvetica-Bold", 10.4)
    c.setFillColor(EMERALD)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 2.06 * inch, "clean_line + 0.127 × Δ")

    c.setFont("Helvetica-Bold", 22.0)
    c.setFillColor(EMERALD)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 1.24 * inch, "0.65061")
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(NAVY)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 0.96 * inch, "Public LB R²  (#1)")
    c.setFont("Helvetica", 9.0)
    c.setFillColor(SLATE_MED)
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 0.62 * inch, "10-Fold CV:  0.63894")
    c.drawCentredString(x4 + w4 / 2.0, flow_y + 0.38 * inch, "Gain vs Baseline:  +0.365")

    # --- Bottom strip: How We Trained Both Pieces ---
    tr_y = 0.58 * inch
    tr_h = 1.38 * inch
    _draw_card(c, MARGIN_X, tr_y, PAGE_W - 2 * MARGIN_X, tr_h, fill=WHITE, stroke=CARD_BORDER)
    c.setFont("Helvetica-Bold", 10.6)
    c.setFillColor(NAVY)
    c.drawString(
        MARGIN_X + 16, tr_y + tr_h - 22, "How We Trained the Two Pieces (Zero Outlier Distortion)"
    )

    tr_half = (PAGE_W - 2 * MARGIN_X - 48) / 2.0
    _draw_card(
        c,
        MARGIN_X + 16,
        tr_y + 12,
        tr_half,
        tr_h - 44,
        fill=BLUE_SOFT,
        stroke=colors.HexColor("#BFDBFE"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(BLUE)
    c.drawString(MARGIN_X + 26, tr_y + tr_h - 48, "Training Part A — Clean Lines (87% Clean Rows)")
    _draw_wrapped_text(
        c,
        "First filter out the ~13% extreme red outliers, then run ordinary Linear Regression on the ~87% clean rows in Half A and Half B so outliers never tilt the slopes.",
        MARGIN_X + 26,
        tr_y + tr_h - 65,
        tr_half - 20,
        size=8.9,
        leading=12.0,
        color=SLATE_DARK,
    )

    tr_rx = MARGIN_X + 32 + tr_half
    _draw_card(
        c,
        tr_rx,
        tr_y + 12,
        tr_half,
        tr_h - 44,
        fill=RED_SOFT,
        stroke=colors.HexColor("#FECACA"),
        radius=6,
    )
    c.setFont("Helvetica-Bold", 9.4)
    c.setFillColor(RED)
    c.drawString(tr_rx + 10, tr_y + tr_h - 48, "Training Part B — Outlier Curve Δ (13% Red Rows)")
    _draw_wrapped_text(
        c,
        "Take ONLY the ~13% red outlier errors (Actual − clean_line) and fit a small Linear Regression on [x11², ln(|x6|+0.5)] to learn the exact weights (-4.00, +4.42, -0.14).",
        tr_rx + 10,
        tr_y + tr_h - 65,
        tr_half - 20,
        size=8.9,
        leading=12.0,
        color=SLATE_DARK,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 8: Experiments (5/5) — Full CV Progression & Gain Scorecard
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Every improvement built steadily from 0.260 up to 0.639 CV and 0.651 Public LB.",
        "Full Experiment Progression",
        8,
        total_slides,
    )

    prog_w = 7.45 * inch
    _draw_card(c, MARGIN_X, 0.60 * inch, prog_w, PAGE_H - 1.78 * inch)
    _draw_image_fit(
        c,
        paths.figures_dir / "07_experiment_progression.png",
        MARGIN_X + 8,
        0.70 * inch,
        prog_w - 16,
        PAGE_H - 1.98 * inch,
    )

    rx = MARGIN_X + prog_w + 0.24 * inch
    rw = PAGE_W - MARGIN_X - rx
    _draw_card(c, rx, 0.60 * inch, rw, PAGE_H - 1.78 * inch)
    c.setFont("Helvetica-Bold", 12.6)
    c.setFillColor(NAVY)
    c.drawString(rx + 16, PAGE_H - 1.44 * inch, "Where Every Gain Came From")

    ladder = [
        (
            "1. Single Straight Line",
            "0.267 CV",
            "Baseline floor (matches Kaggle ~0.286)",
            SLATE_MED,
            BG_LIGHT,
            CARD_BORDER,
        ),
        (
            "2. Split Into Two Halves",
            "0.603 CV   (+0.336)",
            "Separate lines for x17 + x11 < 0 vs. >= 0",
            BLUE,
            BLUE_SOFT,
            BLUE,
        ),
        (
            "3. Outlier-Safe Fit + Shift",
            "0.635 CV   (+0.033)",
            "Fit on 87% clean rows + add 0.127 × Δ",
            BLUE,
            BLUE_SOFT,
            BLUE,
        ),
        (
            "4. Smart Missing Values",
            "0.639 CV   (+0.004)",
            "True averages (31.3, 2.14) + split blending",
            EMERALD,
            EMERALD_SOFT,
            EMERALD,
        ),
    ]
    ly8 = PAGE_H - 1.74 * inch
    step_h8 = 0.94 * inch
    step_gap8 = 0.15 * inch
    for title_s, score_s, desc_s, acc_c, bg_c, brd_c in ladder:
        ly8 -= step_h8
        _draw_card(
            c, rx + 14, ly8, rw - 28, step_h8, fill=bg_c, stroke=brd_c, radius=7, stroke_w=1.1
        )
        c.setFont("Helvetica-Bold", 10.2)
        c.setFillColor(NAVY)
        c.drawString(rx + 26, ly8 + step_h8 - 22, title_s)
        c.setFont("Helvetica-Bold", 12.0)
        c.setFillColor(acc_c)
        c.drawString(rx + 26, ly8 + step_h8 - 42, score_s)
        c.setFont("Helvetica", 8.9)
        c.setFillColor(SLATE_MED)
        c.drawString(rx + 26, ly8 + 12, desc_s)
        ly8 -= step_gap8

    # Final Kaggle callout pill at bottom of right card
    _draw_card(
        c,
        rx + 14,
        0.78 * inch,
        rw - 28,
        0.54 * inch,
        fill=NAVY,
        stroke=NAVY,
        radius=6,
    )
    c.setFont("Helvetica-Bold", 10.5)
    c.setFillColor(WHITE)
    c.drawCentredString(rx + rw / 2.0, 0.99 * inch, "Final Kaggle Public LB:   0.65061   (#1)")
    c.showPage()

    # =========================================================================
    # SLIDE 9: Validation & Overfitting Lesson
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Adding |x0| raised training CV but dropped unseen Kaggle score — proving it overfit.",
        "Validation & Final Selection",
        9,
        total_slides,
    )

    sub_headers = [
        "Model",
        "Formula & How It Was Trained",
        "10-Fold CV R²",
        "Public LB R²",
        "Kaggle Selection",
    ]
    sub_widths = [0.78 * inch, 6.22 * inch, 1.22 * inch, 1.32 * inch, 2.69 * inch]
    sub_rows = [
        [
            "Model 1",
            "y_pred = clean_line + 0.127 × Δ  |  Filters out red outliers to fit 2 clean lines; same fixed 12.7% chance for every row",
            "0.63894",
            "0.65061 (#1)",
            "SELECTED (1/2) — Primary",
        ],
        [
            "Model 2",
            "y_pred = clean_line + p(|x0|) × Δ  |  Same 2 clean lines, but uses |x0| to vary the outlier chance per row",
            "0.64210",
            "0.63970",
            "Rejected — overfit!",
        ],
        [
            "Model 3",
            "y_pred = clean_line + 0.128 × Δ  |  Same fixed-chance formula, but subtracts Δ from red rows & fits on 100% of rows",
            "0.63894",
            "0.65040",
            "SELECTED (2/2) — Backup",
        ],
    ]
    _draw_card(c, MARGIN_X - 4, 3.66 * inch, PAGE_W - 2 * MARGIN_X + 8, 2.58 * inch)
    c.setFont("Helvetica-Bold", 11.8)
    c.setFillColor(NAVY)
    c.drawString(
        MARGIN_X + 10,
        5.98 * inch,
        "Comparing Our 3 Final Candidate Models (CV on Training Data vs. Unseen Kaggle Test Data)",
    )

    t_x = MARGIN_X
    t_y = 5.82 * inch
    hdr_h = 24.0
    c.setFillColor(NAVY)
    c.rect(t_x, t_y - hdr_h, sum(sub_widths), hdr_h, stroke=0, fill=1)
    c.setFont("Helvetica-Bold", 9.2)
    c.setFillColor(WHITE)
    cx = t_x
    for h_txt, w_col in zip(sub_headers, sub_widths, strict=True):
        c.drawString(cx + 7, t_y - hdr_h + 7.5, h_txt)
        cx += w_col

    curr_y8 = t_y - hdr_h
    row_h8 = 40.0
    for r_idx, row in enumerate(sub_rows):
        curr_y8 -= row_h8
        if r_idx in (0, 2):
            c.setFillColor(EMERALD_SOFT)
        else:
            c.setFillColor(RED_SOFT)
        c.setStrokeColor(CARD_BORDER)
        c.setLineWidth(0.5)
        c.rect(t_x, curr_y8, sum(sub_widths), row_h8, stroke=1, fill=1)

        cx = t_x
        for c_idx, (cell, w_col) in enumerate(zip(row, sub_widths, strict=True)):
            is_bold = c_idx in (0, 2, 3, 4)
            font_name = "Helvetica-Bold" if is_bold else "Helvetica"
            if r_idx in (0, 2) and c_idx in (3, 4):
                txt_col = EMERALD
            elif r_idx == 1 and c_idx in (3, 4):
                txt_col = RED
            else:
                txt_col = SLATE_DARK

            if c_idx == 1:
                parts = cell.split("  |  ")
                c.setFont("Helvetica-Bold", 9.1)
                c.setFillColor(NAVY)
                c.drawString(cx + 7, curr_y8 + row_h8 - 14.0, parts[0])
                _draw_wrapped_text(
                    c,
                    parts[1],
                    cx + 7,
                    curr_y8 + row_h8 - 27.0,
                    w_col - 14,
                    font="Helvetica",
                    size=8.5,
                    leading=10.8,
                    color=SLATE_DARK,
                )
            else:
                c.setFont(font_name, 9.1)
                c.setFillColor(txt_col)
                c.drawString(cx + 7, curr_y8 + row_h8 / 2.0 - 3.5, cell)
            cx += w_col

    card_w2 = (PAGE_W - 2 * MARGIN_X - 0.24 * inch) / 2.0
    _draw_card(c, MARGIN_X, 0.56 * inch, card_w2, 2.90 * inch, stroke=RED, stroke_w=1.1)
    c.setFont("Helvetica-Bold", 11.6)
    c.setFillColor(RED)
    c.drawString(MARGIN_X + 16, 3.23 * inch, "How We Knew Model 2 Overfit (Lecture 3)")
    _draw_numbered_cues(
        c,
        [
            (
                "What changed:",
                "Checking all 20 columns against ~300 red outliers made |x0| look slightly correlated, so Model 2 let |x0| adjust the outlier chance per row (~9%–18%).",
            ),
            (
                "Overfitting proof:",
                "Training CV went UP (0.6389 -> 0.6421), yet unseen Kaggle score DROPPED (-0.0109, to 0.63970).",
            ),
            (
                "20 Fair Coins lesson:",
                "Testing 20 columns on ~300 rows easily picks up random luck that vanishes on new data.",
            ),
        ],
        MARGIN_X + 14,
        2.92 * inch,
        card_w2 - 28,
        size=9.3,
        leading=13.0,
        gap=10.0,
        badge_color=RED,
    )

    rx2 = MARGIN_X + card_w2 + 0.24 * inch
    _draw_card(c, rx2, 0.56 * inch, card_w2, 2.90 * inch, stroke=EMERALD, stroke_w=1.1)
    c.setFont("Helvetica-Bold", 11.6)
    c.setFillColor(EMERALD)
    c.drawString(rx2 + 16, 3.23 * inch, "Kaggle Final Grading & Why Model 1 + Model 3")
    _draw_numbered_cues(
        c,
        [
            (
                "Kaggle's 2-pick rule:",
                "Kaggle splits test.csv into 48% Public (live) and 52% Private (hidden final grade) and lets us select 2 models.",
            ),
            (
                "Model 1 vs. Model 3:",
                "Same formula (constant ~12.7% chance). Model 1 drops red rows to fit the lines; Model 3 subtracts Δ iteratively to fit on 100% of rows.",
            ),
            (
                "Why pick both:",
                "Two independent fitting methods scored nearly identically (0.65061 & 0.65040) — our two simplest, safest choices.",
            ),
        ],
        rx2 + 14,
        2.92 * inch,
        card_w2 - 28,
        size=9.3,
        leading=13.0,
        gap=10.0,
        badge_color=EMERALD,
    )
    c.showPage()

    # =========================================================================
    # SLIDE 10: Reproducible Codebase & Direct GitHub Links
    # =========================================================================
    _draw_slide_chrome(
        c,
        "Clean, modular code reproduces our exact 0.65061 score in one command.",
        "Code & Reproducibility",
        10,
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

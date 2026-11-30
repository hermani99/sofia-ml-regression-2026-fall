"""Generate final diagnostic and experiment-progression figures for the approach slide deck."""

from __future__ import annotations

import logging

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from sofia_ml.config import BASELINE_PUBLIC_R2, CVConfig, ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.structural import PiecewiseBayesRegressor
from sofia_ml.validation import iter_stratified_splits

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 200,
            "savefig.dpi": 240,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "font.family": "DejaVu Sans",
        }
    )


def save_split_search_figure(paths: ProjectPaths) -> None:
    """Compare candidate 2-half split rules on 10-fold stratified CV."""
    bundle = load_dataset(paths)
    X_raw = bundle.X_train.to_numpy(dtype=float)
    y_arr = bundle.y_train.to_numpy(dtype=float)
    splits = iter_stratified_splits(y_arr, CVConfig())

    def eval_split(cond_fn: object) -> float:
        oof = np.zeros_like(y_arr)
        for tr_idx, va_idx in splits:
            imp = SimpleImputer(strategy="median")
            X_tr = imp.fit_transform(X_raw[tr_idx])
            X_va = imp.transform(X_raw[va_idx])
            if cond_fn is None:
                model = LinearRegression().fit(X_tr, y_arr[tr_idx])
                oof[va_idx] = model.predict(X_va)
            else:
                m_tr = cond_fn(X_tr)
                m_va = cond_fn(X_va)
                r0 = LinearRegression().fit(X_tr[~m_tr], y_arr[tr_idx][~m_tr])
                r1 = LinearRegression().fit(X_tr[m_tr], y_arr[tr_idx][m_tr])
                oof[va_idx] = np.where(m_va, r1.predict(X_va), r0.predict(X_va))
        return float(r2_score(y_arr, oof))

    candidates = [
        ("No split (1 straight line)", None, "#94A3B8"),
        ("x11 >= 0  (x11 only)", lambda Z: Z[:, 11] >= 0.0, "#94A3B8"),
        ("x17 - x11 >= 0  (wrong sign)", lambda Z: (Z[:, 17] - Z[:, 11]) >= 0.0, "#94A3B8"),
        ("x17 >= 0  (x17 only)", lambda Z: Z[:, 17] >= 0.0, "#64748B"),
        ("x17 + x11 >= 5  (wrong cutoff)", lambda Z: (Z[:, 17] + Z[:, 11]) >= 5.0, "#64748B"),
        (
            "x17 + 2·x11 >= 0  (wrong weight)",
            lambda Z: (Z[:, 17] + 2.0 * Z[:, 11]) >= 0.0,
            "#3B82F6",
        ),
        (
            "x17 + 0.5·x11 >= 0  (wrong weight)",
            lambda Z: (Z[:, 17] + 0.5 * Z[:, 11]) >= 0.0,
            "#3B82F6",
        ),
        ("x17 + x11 >= 0  (exact 1:1 split!)", lambda Z: (Z[:, 17] + Z[:, 11]) >= 0.0, "#059669"),
    ]

    labels = [c[0] for c in candidates]
    scores = [eval_split(c[1]) for c in candidates]
    bar_colors = [c[2] for c in candidates]

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    y_pos = np.arange(len(candidates))
    bars = ax.barh(y_pos, scores, color=bar_colors, height=0.66, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.6)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color("#047857")

    ax.axvline(
        0.4948,
        color="#2563EB",
        ls="--",
        lw=1.4,
        label="Best Raw Model (MLP: 0.495)",
    )
    for idx, (bar, score) in enumerate(zip(bars, scores, strict=True)):
        is_best = idx == len(scores) - 1
        ax.text(
            score + 0.009,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.3f}",
            va="center",
            ha="left",
            fontsize=9.4 if is_best else 8.8,
            fontweight="bold",
            color="#047857" if is_best else "#1E293B",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5, "alpha": 0.85},
        )

    ax.set_xlim(0.0, 0.74)
    ax.set_xlabel("10-Fold Stratified CV R² (2 Separate Linear Models)")
    ax.set_title("10-Fold CV Search Over Candidate Split Rules", fontsize=12.0, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.3, framealpha=0.96)
    fig.tight_layout()
    out_path = paths.figures_dir / "05_split_search.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def save_regime_and_corruption_discovery_figure(paths: ProjectPaths) -> None:
    """Generate clean, spacious standalone figures for Slide 5 (slope flip) and Slide 6 (outliers)."""
    bundle = load_dataset(paths)
    X_arr = bundle.X_train.to_numpy(dtype=float)
    y_arr = bundle.y_train.to_numpy(dtype=float)

    model = PiecewiseBayesRegressor(
        corruption_prob_mode="constant",
        use_em_refinement=True,
        random_state=42,
    ).fit(bundle.X_train, bundle.y_train)

    comp = ~np.isnan(X_arr).any(axis=1)
    Xc, yc = X_arr[comp], y_arr[comp]
    regime1 = (Xc[:, 17] + Xc[:, 11]) >= 0.0
    base_pred = np.where(regime1, model.reg1_.predict(Xc), model.reg0_.predict(Xc))
    res = yc - base_pred
    x11 = Xc[:, 11]
    x6 = Xc[:, 6]
    delta_fit = model.delta_reg_.predict(np.column_stack([x11**2, np.log(np.abs(x6) + 0.5)]))
    is_corrupt = (np.abs(delta_fit) > 5.0) & (np.abs(res - delta_fit) < np.abs(res))

    # --- Figure 6a: Slope flip between Half A and Half B (for Slide 5 Right) ---
    w0 = model.reg0_.coef_
    w1 = model.reg1_.coef_
    diffs = np.abs(w1 - w0)
    top_idx = np.argsort(diffs)[::-1][:8]
    feat_labels = [f"x{i}" for i in top_idx]
    y_pos = np.arange(len(top_idx))

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.barh(y_pos - 0.19, w0[top_idx], height=0.35, color="#2563EB", label="Half A: x17 + x11 < 0")
    ax.barh(y_pos + 0.19, w1[top_idx], height=0.35, color="#F97316", label="Half B: x17 + x11 >= 0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_labels, fontsize=10.2, fontweight="bold")
    ax.invert_yaxis()
    ax.axvline(0.0, color="#334155", lw=1.0)
    ax.set_xlim(-5.1, 4.9)
    ax.set_title(
        "Proof: Feature Slopes Flip Sign Across the Two Halves", fontsize=11.5, fontweight="bold"
    )
    ax.set_xlabel("Linear Regression Slope (Weight)")
    ax.text(
        2.75,
        5.45,
        "Blue & orange point\nopposite ways!\n(1 line cancels them out)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#FEF3C7", "edgecolor": "#D97706"},
    )
    ax.legend(fontsize=8.6, loc="lower left", framealpha=0.95)
    fig.tight_layout()
    out_6a = paths.figures_dir / "06a_slope_flip.png"
    fig.savefig(out_6a, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_6a)

    # --- Figure 6b: 2-Line Prediction Errors vs. x11 (for Slide 6 Left) ---
    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    ax.scatter(
        x11[~is_corrupt],
        res[~is_corrupt],
        s=13,
        alpha=0.40,
        color="#10B981",
        label=f"Clean rows (~87.3%, err ±{model.noise_std_:.1f})",
    )
    ax.scatter(
        x11[is_corrupt],
        res[is_corrupt],
        s=18,
        alpha=0.82,
        color="#DC2626",
        label=f"Outlier rows (~{100 * model.base_corruption_prob_:.1f}%)",
    )
    x_grid = np.linspace(-15, 15, 200)
    ax.plot(
        x_grid,
        -4.0 * x_grid**2 + 9.5,
        color="#111827",
        ls="--",
        lw=1.5,
        label=r"Curve: $-4·x_{11}^2 + 4.4·\ln(|x_6|+0.5)$",
    )
    ax.set_title("Graph 1: 2-Line Prediction Errors vs. x11", fontsize=12.0, fontweight="bold")
    ax.set_xlabel("x11")
    ax.set_ylabel("Error = Actual − 2-Line Prediction")
    ax.set_ylim(-850, 150)
    ax.annotate(
        "87.3% sit flat at 0\n(nearly exact fit!)",
        xy=(8.5, 4),
        xytext=(3.0, 68),
        fontsize=8.8,
        fontweight="bold",
        color="#047857",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#ECFDF5", "edgecolor": "#10B981"},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.4},
    )
    ax.annotate(
        "12.7% drop down\nalong -4·x11²",
        xy=(-9.5, -352),
        xytext=(-18.5, -240),
        fontsize=8.8,
        fontweight="bold",
        color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FEF2F2", "edgecolor": "#DC2626"},
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.4},
    )
    ax.legend(fontsize=8.4, loc="lower center", framealpha=0.95)
    fig.tight_layout()
    out_6b = paths.figures_dir / "06b_outlier_parabola.png"
    fig.savefig(out_6b, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_6b)

    # --- Figure 6c: Zooming in on Red Outliers vs. |x6| (for Slide 6 Right) ---
    rem = res[is_corrupt] + 4.0 * (x11[is_corrupt] ** 2)
    a6 = np.abs(x6[is_corrupt])

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    ax.scatter(a6, rem, s=20, alpha=0.70, color="#7C3AED", label="12.7% red outlier rows only")
    g6 = np.linspace(0.05, 55, 200)
    ax.plot(
        g6,
        model.delta_reg_.intercept_ + model.delta_reg_.coef_[1] * np.log(g6 + 0.5),
        color="#111827",
        lw=2.0,
        label=f"Fit: {model.delta_reg_.coef_[1]:.2f}·ln(|x6|+0.5) {model.delta_reg_.intercept_:+.2f}",
    )
    ax.set_title("Graph 2: Zooming In on the 12.7% Red Outliers", fontsize=12.0, fontweight="bold")
    ax.set_xlabel("|x6|  (Distance of x6 from 0)")
    ax.set_ylabel("Leftover Error After Removing -4·x11²")
    ax.annotate(
        "Remaining shift follows a\nsmooth log curve of |x6|",
        xy=(16.0, model.delta_reg_.intercept_ + model.delta_reg_.coef_[1] * np.log(16.5)),
        xytext=(21.5, 4.8),
        fontsize=8.8,
        fontweight="bold",
        color="#5B21B6",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F5F3FF", "edgecolor": "#7C3AED"},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 1.4},
    )
    ax.legend(fontsize=8.6, loc="lower right", framealpha=0.95)
    fig.tight_layout()
    out_6c = paths.figures_dir / "06c_outlier_x6_curve.png"
    fig.savefig(out_6c, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_6c)


def save_experiment_progression_figure(paths: ProjectPaths, final_lb: float) -> None:
    """Create a crisp horizontal bar chart showing CV progression from Baseline to Final."""
    stages = [
        ("Weighted k-NN (k=25, Lecture 6)", 0.2602, "#94A3B8"),
        ("Ridge Linear Regression (Lecture 7)", 0.2675, "#94A3B8"),
        ("Cubic Spline Ridge (1D Curves Only)", 0.2945, "#94A3B8"),
        ("LightGBM (Raw Features)", 0.4256, "#64748B"),
        ("Degree-2 Polynomial + Ridge (Lecture 7)", 0.4410, "#64748B"),
        ("CatBoost (Raw Features)", 0.4526, "#64748B"),
        ("Degree-2 Polynomial + LASSO (Lecture 7)", 0.4680, "#3B82F6"),
        ("Neural Net / MLP (Raw Features)", 0.4948, "#3B82F6"),
        ("CatBoost + Split & Outlier Features", 0.5611, "#2563EB"),
        ("MLP + Split & Outlier Features", 0.5962, "#2563EB"),
        ("Two Linear Models (Split x17+x11 ≥ 0)", 0.6036, "#1D4ED8"),
        ("Ridge + Split & Outlier Features", 0.6246, "#1D4ED8"),
        ("Final: Clean Two-Line + Outlier Expectation", 0.6389, "#059669"),
    ]

    labels = [s[0] for s in stages]
    scores = [s[1] for s in stages]
    colors = [s[2] for s in stages]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y_pos = np.arange(len(stages))
    bars = ax.barh(y_pos, scores, color=colors, height=0.68, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.axvline(
        BASELINE_PUBLIC_R2,
        color="#DC2626",
        ls="--",
        lw=1.4,
        label=f"Kaggle Baseline Public LB ({BASELINE_PUBLIC_R2:.5f})",
    )
    ax.axvline(
        final_lb,
        color="#047857",
        ls=":",
        lw=1.6,
        label=f"Our Final Public LB — #1 ({final_lb:.5f})",
    )

    for bar, score in zip(bars, scores, strict=True):
        ax.text(
            score + 0.006,
            bar.get_y() + bar.get_height() / 2.0,
            f"{score:.4f}",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )

    ax.set_xlim(0.0, 0.72)
    ax.set_xlabel("10-Fold Stratified Out-of-Fold R²")
    ax.set_title("Iterative Experiment Progression (CV R² vs. Kaggle Benchmarks)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    out_path = paths.figures_dir / "07_experiment_progression.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


def main() -> None:
    _style()
    paths = ProjectPaths.discover()
    paths.ensure_output_dirs()
    save_split_search_figure(paths)
    save_regime_and_corruption_discovery_figure(paths)
    save_experiment_progression_figure(paths, final_lb=0.65061)


if __name__ == "__main__":
    main()

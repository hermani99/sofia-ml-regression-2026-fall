"""Generate final diagnostic and experiment-progression figures for the approach slide deck."""

from __future__ import annotations

import logging

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sofia_ml.config import BASELINE_PUBLIC_R2, ProjectPaths
from sofia_ml.data import load_dataset
from sofia_ml.structural import PiecewiseBayesRegressor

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


def save_regime_and_corruption_discovery_figure(paths: ProjectPaths) -> None:
    """Visualize the two core structural discoveries: x17+x11>=0 boundary and -4*x11^2 corruption."""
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

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel 1: Weight flip between Regime 0 and Regime 1
    w0 = model.reg0_.coef_
    w1 = model.reg1_.coef_
    diffs = np.abs(w1 - w0)
    top_idx = np.argsort(diffs)[::-1][:10]
    feat_labels = [f"x{i}" for i in top_idx]
    y_pos = np.arange(len(top_idx))
    axes[0].barh(y_pos - 0.18, w0[top_idx], height=0.34, color="#2563EB", label="x17 + x11 < 0")
    axes[0].barh(y_pos + 0.18, w1[top_idx], height=0.34, color="#F97316", label="x17 + x11 >= 0")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(feat_labels)
    axes[0].invert_yaxis()
    axes[0].axvline(0.0, color="#334155", lw=0.8)
    axes[0].set_title("1. Two Linear Models (x17 + x11 >= 0)")
    axes[0].set_xlabel("Linear Weight (Slope)")
    axes[0].legend(fontsize=8.5, loc="lower left")

    # Panel 2: Exact bimodal residual vs x11
    axes[1].scatter(
        x11[~is_corrupt],
        res[~is_corrupt],
        s=10,
        alpha=0.35,
        color="#10B981",
        label=f"Clean (~87.3%, std={model.noise_std_:.2f})",
    )
    axes[1].scatter(
        x11[is_corrupt],
        res[is_corrupt],
        s=14,
        alpha=0.75,
        color="#DC2626",
        label=f"Outliers (~{100 * model.base_corruption_prob_:.1f}%)",
    )
    x_grid = np.linspace(-15, 15, 200)
    axes[1].plot(
        x_grid,
        -4.0 * x_grid**2 + 9.5,
        color="#111827",
        ls="--",
        lw=1.4,
        label=r"$-4.0\,x_{11}^2 + 4.4\ln(|x_6|+0.5)$",
    )
    axes[1].set_title("2. Prediction Errors vs. x11")
    axes[1].set_xlabel("x11")
    axes[1].set_ylabel("Actual − Linear Prediction")
    axes[1].set_ylim(-850, 120)
    axes[1].legend(fontsize=8, loc="lower center")

    # Panel 3: Exact recovery of +4.42*log(|x6|+0.5) on corrupted rows
    rem = res[is_corrupt] + 4.0 * (x11[is_corrupt] ** 2)
    a6 = np.abs(x6[is_corrupt])
    axes[2].scatter(a6, rem, s=16, alpha=0.65, color="#7C3AED", label="Outlier rows")
    g6 = np.linspace(0.05, 55, 200)
    axes[2].plot(
        g6,
        model.delta_reg_.intercept_ + model.delta_reg_.coef_[1] * np.log(g6 + 0.5),
        color="#111827",
        lw=1.8,
        label=f"{model.delta_reg_.coef_[1]:.2f}·ln(|x6|+0.5) {model.delta_reg_.intercept_:+.2f}",
    )
    axes[2].set_title("3. Secondary Outlier Curve vs. |x6|")
    axes[2].set_xlabel("|x6|")
    axes[2].set_ylabel("Error + 4·x11²")
    axes[2].legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out_path = paths.figures_dir / "06_structural_discoveries.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)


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
    save_regime_and_corruption_discovery_figure(paths)
    save_experiment_progression_figure(paths, final_lb=0.65061)


if __name__ == "__main__":
    main()

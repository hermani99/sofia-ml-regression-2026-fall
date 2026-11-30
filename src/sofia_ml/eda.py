"""Exploratory data analysis and publication-quality figure generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sofia_ml.config import DEFAULT_RANDOM_SEED, ID_COLUMN, ProjectPaths
from sofia_ml.data import DatasetBundle


@dataclass(frozen=True)
class FeatureProfile:
    """Summary statistics and signal metrics for a single feature."""

    feature: str
    missing_train: int
    missing_test: int
    n_unique_train: int
    mean: float
    std: float
    skew: float
    min_val: float
    max_val: float
    pearson_r: float
    spearman_r: float
    mutual_info: float
    univariate_tree_r2: float
    ks_stat: float
    ks_pvalue: float


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 220,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "font.family": "DejaVu Sans",
        }
    )


def compute_feature_profiles(bundle: DatasetBundle) -> list[FeatureProfile]:
    """Compute distribution, signal, and train/test shift diagnostics per feature."""
    X_tr = bundle.X_train
    X_te = bundle.X_test
    y_tr = bundle.y_train.to_numpy(dtype=float)

    mi_scores = mutual_info_regression(
        X_tr.fillna(X_tr.median()),
        y_tr,
        random_state=DEFAULT_RANDOM_SEED,
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_SEED)

    profiles: list[FeatureProfile] = []
    for idx, col in enumerate(bundle.feature_names):
        s_tr = X_tr[col]
        s_te = X_te[col]
        tr_clean = s_tr.dropna().to_numpy(dtype=float)
        te_clean = s_te.dropna().to_numpy(dtype=float)

        valid_mask = s_tr.notna().to_numpy()
        pearson_r = float(stats.pearsonr(s_tr[valid_mask], y_tr[valid_mask]).statistic)
        spearman_r = float(stats.spearmanr(s_tr[valid_mask], y_tr[valid_mask]).statistic)
        ks_res = stats.ks_2samp(tr_clean, te_clean)

        tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=20, random_state=42)
        filled_col = s_tr.fillna(s_tr.median()).to_numpy().reshape(-1, 1)
        uni_r2 = float(np.mean(cross_val_score(tree, filled_col, y_tr, cv=kf, scoring="r2")))

        profiles.append(
            FeatureProfile(
                feature=col,
                missing_train=int(s_tr.isna().sum()),
                missing_test=int(s_te.isna().sum()),
                n_unique_train=int(s_tr.nunique(dropna=True)),
                mean=round(float(np.mean(tr_clean)), 5),
                std=round(float(np.std(tr_clean)), 5),
                skew=round(float(stats.skew(tr_clean)), 5),
                min_val=round(float(np.min(tr_clean)), 5),
                max_val=round(float(np.max(tr_clean)), 5),
                pearson_r=round(pearson_r, 5),
                spearman_r=round(spearman_r, 5),
                mutual_info=round(float(mi_scores[idx]), 5),
                univariate_tree_r2=round(uni_r2, 5),
                ks_stat=round(float(ks_res.statistic), 5),
                ks_pvalue=round(float(ks_res.pvalue), 5),
            )
        )
    return profiles


def compute_adversarial_auc(bundle: DatasetBundle) -> float:
    """Measure train-vs-test distinguishability using a 5-fold Random Forest classifier."""
    X_all = pd.concat([bundle.X_train, bundle.X_test], axis=0, ignore_index=True)
    X_all = X_all.fillna(X_all.median())
    y_domain = np.concatenate(
        [np.zeros(len(bundle.X_train), dtype=int), np.ones(len(bundle.X_test), dtype=int)]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_SEED)
    oof_prob = np.zeros(len(y_domain), dtype=float)
    for tr_idx, val_idx in skf.split(X_all, y_domain):
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            random_state=DEFAULT_RANDOM_SEED,
            n_jobs=-1,
        )
        clf.fit(X_all.iloc[tr_idx], y_domain[tr_idx])
        oof_prob[val_idx] = clf.predict_proba(X_all.iloc[val_idx])[:, 1]
    return float(roc_auc_score(y_domain, oof_prob))


def compute_et_importances(bundle: DatasetBundle) -> pd.Series:
    """Compute quick nonlinear feature importances via ExtraTreesRegressor."""
    X_tr = bundle.X_train.fillna(bundle.X_train.median())
    et = ExtraTreesRegressor(
        n_estimators=300,
        random_state=DEFAULT_RANDOM_SEED,
        n_jobs=-1,
    )
    et.fit(X_tr, bundle.y_train)
    return pd.Series(et.feature_importances_, index=list(bundle.feature_names)).sort_values(
        ascending=False
    )


def _save_target_plot(bundle: DatasetBundle, figures_dir: Path) -> None:
    y = bundle.y_train.to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    sns.histplot(y, bins=50, kde=True, color="#2563EB", ax=axes[0])
    axes[0].axvline(np.mean(y), color="#DC2626", linestyle="--", label=f"Mean: {np.mean(y):.1f}")
    axes[0].axvline(
        np.median(y), color="#059669", linestyle=":", label=f"Median: {np.median(y):.1f}"
    )
    axes[0].set_title("Target Distribution (Histogram, n = 2,500)")
    axes[0].set_xlabel("target (answer column to predict)")
    axes[0].set_ylabel("Number of Rows")
    axes[0].legend()

    axes[1].boxplot(
        y,
        vert=False,
        patch_artist=True,
        widths=0.42,
        boxprops={"facecolor": "#DBEAFE", "edgecolor": "#1D4ED8", "linewidth": 1.4},
        medianprops={"color": "#059669", "linewidth": 2.0},
        whiskerprops={"color": "#334155", "linewidth": 1.2},
        capprops={"color": "#334155", "linewidth": 1.2},
        flierprops={
            "marker": "o",
            "markersize": 3.5,
            "markerfacecolor": "#DC2626",
            "markeredgecolor": "none",
            "alpha": 0.55,
        },
    )
    axes[1].set_title("Target Box Plot (Outliers in Red)")
    axes[1].set_xlabel("target (answer column to predict)")
    axes[1].set_yticks([])
    axes[1].annotate(
        "Extreme negative\noutliers down to -885",
        xy=(-620, 1.04),
        xytext=(-860, 1.32),
        fontsize=9.0,
        fontweight="bold",
        color="#DC2626",
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
    )

    fig.tight_layout()
    fig.savefig(figures_dir / "01_target_distribution.png", bbox_inches="tight")
    plt.close(fig)


def _save_signal_comparison_plot(
    profiles_df: pd.DataFrame,
    et_imp: pd.Series,
    figures_dir: Path,
) -> None:
    _ = et_imp
    df = profiles_df.set_index("feature").copy()
    df["abs_pearson"] = df["pearson_r"].abs()
    df = df.sort_values("abs_pearson", ascending=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    bar_colors = ["#2563EB" if v >= 0 else "#F97316" for v in df["pearson_r"]]
    bars = ax.barh(df.index, df["pearson_r"], color=bar_colors, height=0.72)
    ax.axvline(0.0, color="#334155", lw=1.0)
    ax.set_xlim(-0.34, 0.36)
    ax.set_title("Linear Correlation (Pearson r) With Target", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Pearson Correlation r  (Blue = Positive, Orange = Negative)")

    for bar, feat, val in zip(bars, df.index, df["pearson_r"], strict=True):
        if feat in {"x16", "x4", "x14", "x18", "x11", "x17", "x0"}:
            offset = 0.008 if val >= 0 else -0.008
            ha = "left" if val >= 0 else "right"
            weight = "bold" if feat in {"x16", "x11", "x17"} else "normal"
            color = "#DC2626" if feat in {"x11", "x17"} else "#1E293B"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:+.2f}",
                va="center",
                ha=ha,
                fontsize=8.5,
                fontweight=weight,
                color=color,
            )

    ax.text(
        0.345,
        2.2,
        "x11 (+0.07) & x17 (-0.05)\nlook weak linearly,\nbut drive the main pattern!",
        ha="right",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#DC2626",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5"},
    )

    fig.tight_layout()
    fig.savefig(figures_dir / "02_feature_signal.png", bbox_inches="tight")
    plt.close(fig)


def _save_top_scatter_plot(
    bundle: DatasetBundle,
    top_features: list[str],
    figures_dir: Path,
) -> None:
    _ = top_features
    y = bundle.y_train.to_numpy(dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.6))

    # Top panel: strongest linear feature (x16)
    x16 = bundle.X_train["x16"].to_numpy(dtype=float)
    valid16 = ~np.isnan(x16)
    r16 = float(stats.pearsonr(x16[valid16], y[valid16]).statistic)
    m16, b16 = np.polyfit(x16[valid16], y[valid16], 1)
    xg16 = np.linspace(np.nanmin(x16), np.nanmax(x16), 100)

    axes[0].scatter(x16, y, s=11, alpha=0.35, color="#2563EB", edgecolors="none")
    axes[0].plot(
        xg16,
        m16 * xg16 + b16,
        color="#111827",
        ls="--",
        lw=1.8,
        label=f"Straight-line fit (r = {r16:+.2f})",
    )
    axes[0].set_title(
        "x16 vs. target  (Strongest Linear Feature, Still Noisy)", fontsize=11.5, fontweight="bold"
    )
    axes[0].set_xlabel("x16")
    axes[0].set_ylabel("target")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Bottom panel: x11 (looks flat linearly, dramatic downward wings on BOTH sides!)
    x11 = bundle.X_train["x11"].to_numpy(dtype=float)
    valid11 = ~np.isnan(x11)
    r11 = float(stats.pearsonr(x11[valid11], y[valid11]).statistic)
    m11, b11 = np.polyfit(x11[valid11], y[valid11], 1)
    xg11 = np.linspace(np.nanmin(x11), np.nanmax(x11), 100)

    extreme = y < -300.0
    axes[1].scatter(
        x11[~extreme],
        y[~extreme],
        s=11,
        alpha=0.32,
        color="#2563EB",
        edgecolors="none",
        label="Typical rows",
    )
    axes[1].scatter(
        x11[extreme],
        y[extreme],
        s=16,
        alpha=0.80,
        color="#DC2626",
        edgecolors="none",
        label="Extreme negative rows (< -300)",
    )
    axes[1].plot(
        xg11,
        m11 * xg11 + b11,
        color="#111827",
        ls="--",
        lw=1.8,
        label=f"Straight-line fit (r = {r11:+.2f}, nearly flat)",
    )
    axes[1].annotate(
        "Both large -x11 and +x11\ndrop sharply down to -885",
        xy=(-11.5, -520),
        xytext=(-4.2, -770),
        fontsize=8.5,
        fontweight="bold",
        color="#DC2626",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
    )
    axes[1].annotate(
        "",
        xy=(11.5, -520),
        xytext=(3.2, -680),
        arrowprops={"arrowstyle": "->", "color": "#DC2626", "lw": 1.2},
    )
    axes[1].set_title(
        "x11 vs. target  (Curved Pattern Missed by Straight-Line r)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_xlabel("x11")
    axes[1].set_ylabel("target")
    axes[1].legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(figures_dir / "03_top_feature_scatters.png", bbox_inches="tight")
    plt.close(fig)


def _save_correlation_heatmap(bundle: DatasetBundle, figures_dir: Path) -> None:
    corr = bundle.train_df.loc[:, [*bundle.feature_names, "target"]].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title("Feature & Target Pearson Correlation Matrix")
    fig.tight_layout()
    fig.savefig(figures_dir / "04_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def _save_feature_distributions_plot(bundle: DatasetBundle, figures_dir: Path) -> None:
    fig, axes = plt.subplots(4, 5, figsize=(14, 9.2))
    for ax, col in zip(axes.flat, bundle.feature_names, strict=True):
        sns.kdeplot(bundle.X_train[col].dropna(), ax=ax, label="Train", color="#2563EB", lw=1.4)
        sns.kdeplot(
            bundle.X_test[col].dropna(), ax=ax, label="Test", color="#F97316", lw=1.2, ls="--"
        )
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=True)
    fig.suptitle(
        "Train vs. Test Feature Distributions (x0–x19)", fontsize=14, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "05_train_test_distributions.png", bbox_inches="tight")
    plt.close(fig)


def run_eda(bundle: DatasetBundle, paths: ProjectPaths) -> dict:
    """Execute full EDA suite, persist JSON report and figures, and return summary dict."""
    paths.ensure_output_dirs()
    _configure_plot_style()

    profiles = compute_feature_profiles(bundle)
    profiles_df = pd.DataFrame([asdict(p) for p in profiles])
    et_imp = compute_et_importances(bundle)
    adv_auc = compute_adversarial_auc(bundle)

    y = bundle.y_train.to_numpy(dtype=float)
    id_pearson = float(stats.pearsonr(bundle.train_df[ID_COLUMN], y).statistic)
    id_spearman = float(stats.spearmanr(bundle.train_df[ID_COLUMN], y).statistic)

    top_features = list(et_imp.index[:6])
    _save_target_plot(bundle, paths.figures_dir)
    _save_signal_comparison_plot(profiles_df, et_imp, paths.figures_dir)
    _save_top_scatter_plot(bundle, top_features, paths.figures_dir)
    _save_correlation_heatmap(bundle, paths.figures_dir)
    _save_feature_distributions_plot(bundle, paths.figures_dir)

    summary = {
        "n_train": int(len(bundle.train_df)),
        "n_test": int(len(bundle.test_df)),
        "n_features": len(bundle.feature_names),
        "total_missing_train": int(bundle.X_train.isna().sum().sum()),
        "total_missing_test": int(bundle.X_test.isna().sum().sum()),
        "duplicate_train_rows": int(bundle.X_train.duplicated().sum()),
        "target_stats": {
            "mean": round(float(np.mean(y)), 5),
            "std": round(float(np.std(y)), 5),
            "min": round(float(np.min(y)), 5),
            "q25": round(float(np.quantile(y, 0.25)), 5),
            "median": round(float(np.median(y)), 5),
            "q75": round(float(np.quantile(y, 0.75)), 5),
            "max": round(float(np.max(y)), 5),
            "skew": round(float(stats.skew(y)), 5),
            "kurtosis": round(float(stats.kurtosis(y)), 5),
        },
        "id_signal": {
            "train_id_min": int(bundle.train_df[ID_COLUMN].min()),
            "train_id_max": int(bundle.train_df[ID_COLUMN].max()),
            "test_id_min": int(bundle.test_df[ID_COLUMN].min()),
            "test_id_max": int(bundle.test_df[ID_COLUMN].max()),
            "id_target_pearson": round(id_pearson, 5),
            "id_target_spearman": round(id_spearman, 5),
        },
        "adversarial_validation_auc": round(adv_auc, 5),
        "et_feature_importances": {k: round(float(v), 5) for k, v in et_imp.items()},
        "feature_profiles": [asdict(p) for p in profiles],
    }

    report_path = paths.reports_dir / "eda_summary.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    profiles_df.to_csv(paths.reports_dir / "feature_profiles.csv", index=False)
    return summary

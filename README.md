# Sofia ML Regression 2026 Fall

Modular, reproducible machine learning pipeline and slide deck for the **Sofia ML Regression 2026 Fall** Kaggle competition (**Team: `Ishengoma_Herman`**).

- **Final Public Leaderboard $R^2$:** **`0.65061`** (**#1 Overall**, `+0.0097` over #2 at `0.64091`, and **`+0.3649`** / **2.28×** over the `0.28575` Baseline)
- **5×10-Fold Stratified CV $R^2$:** **`0.63894`** (strictly leak-free out-of-fold evaluation)
- **Approach Slide Deck (PDF):** [`slides/approach.pdf`](slides/approach.pdf)
- **Final Score Reproduction Script:** [`scripts/train_final.py`](scripts/train_final.py)
- **Core Estimator Implementation:** [`src/sofia_ml/structural.py`](src/sofia_ml/structural.py)

---

## Key Approach Summary

1. **Exploratory Data Analysis (`src/sofia_ml/eda.py`)**
   - 2,500 training rows and 2,500 test rows across 20 independent zero-mean Gaussian features (`x0`–`x19`).
   - Adversarial validation AUC = `0.4889` confirms train and test are strictly IID.
   - ~10% of rows contain 1–3 MCAR missing values (~1% per column), and `target` exhibits a sharp left tail (`skew = -1.22`, `min = -884.8`, `max = +295.8`).

2. **Structural Discovery**
   - Across 13 benchmarked model families, additive splines stalled at `0.2945` CV $R^2$ while interaction models (`Poly-2`: `0.4410`, `MLP`: `0.4948`) jumped sharply.
   - Residual and EM diagnostics uncovered **two nearly noiseless linear regimes** ($\sigma \approx 0.71$, $R^2 = 0.99995$ on 87.3% of rows) switching sharply across the oblique boundary $x_{17} + x_{11} \ge 0$.
   - The remaining ~12.7% of rows carry an independent additive corruption offset:
     $$\Delta(x_{11}, x_6) \approx -0.14 - 4.00\,x_{11}^2 + 4.42\,\ln(|x_6| + 0.5) \quad (\sigma \approx 0.68)$$

3. **Exact Bayes-Optimal Estimator (`PiecewiseBayesRegressor`)**
   - Recovers unbiased regime weights $w_0, w_1$ via RANSAC + clean-inlier OLS (and full-likelihood Joint EM MLE), eliminating outlier bias from the `-4 * x11^2` corruption.
   - Integrates MCAR missing values analytically via Gaussian CDF $\Phi(z)$, truncated-normal corrections $(w_{1,j} - w_{0,j})\sigma_j \phi(z)$ when `x11` or `x17` is missing, and exact $E[x_{11}^2] = \sigma_{11}^2 + \mu_{11}^2$.

---

## Experiment Progression

| Stage | Model / Approach | 10-Fold OOF $R^2$ | Public LB $R^2$ | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Baseline | RidgeCV (Raw `X`) | `0.2675` | `0.28575` *(Kaggle Baseline)* | Linear floor |
| Additive | Cubic B-Spline + RidgeCV | `0.2945` | — | Proved interactions > 1D curves |
| Trees (Raw) | LightGBM / CatBoost | `0.4256` / `0.4526` | — | Axis-aligned splits struggle on oblique boundary |
| Kernel / Neural (Raw) | KernelRidge RBF / Quantile MLP | `0.4534` / `0.4948` | — | Best raw model (`0.5100` Top-5 blend) |
| Structural FE | CatBoost+FE / MLP+FE / Ridge+FE | `0.5611` / `0.5962` / `0.6246` | — | Universal lift from `StructuralFeatureTransformer` |
| **Final (Sub 1)** | **`PiecewiseBayesRegressor` (RANSAC+OLS, const $p$)** | **`0.63894`** *(5×10-CV)* | **`0.65061` (#1)** | **Selected (1/2) for Private LB** |
| Hypothesis Test (Sub 2) | `PiecewiseBayesRegressor` (`p(|x0|)`) | `0.64210` *(5×10-CV)* | `0.63970` | Refuted `|x0|` modulation out-of-sample |
| **Final (Sub 3)** | **`PiecewiseBayesRegressor` (Joint-EM MLE, const $p$)** | **`0.63894`** *(5×10-CV)* | **`0.65040`** | **Selected (2/2) for Private LB** |

---

## Project Structure

```text
sofia-ml-regression-2026-fall/
├── pyproject.toml              # Package metadata, dependencies, pytest & ruff config
├── README.md                   # Documentation & reproduction commands
├── src/sofia_ml/
│   ├── config.py               # Immutable paths, constants, CVConfig
│   ├── data.py                 # Schema-validated CSV data loader
│   ├── eda.py                  # Automated EDA metrics & report figures
│   ├── features.py             # Leak-free StructuralFeatureTransformer
│   ├── structural.py           # PiecewiseBayesRegressor (RANSAC+OLS & Joint EM)
│   ├── models.py               # 13-model diverse benchmark registry
│   ├── ensemble.py             # Nested-CV convex blend & Ridge stacker
│   ├── validation.py           # Stratified K-Fold CV engine & CSV logger
│   └── submission.py           # Submission integrity checks & audit manifest
├── scripts/
│   ├── train_final.py          # Single-command reproduction of final score (0.65061)
│   ├── generate_submission.py  # Parameterized CLI for candidate submissions
│   ├── run_eda.py              # Reproduces EDA summary & figures
│   ├── run_benchmarks.py       # Reproduces 13-model CV benchmark table
│   ├── diagnose_structure.py   # Polynomial & missingness structure diagnostics
│   ├── generate_deck_figures.py# Generates discovery & progression charts
│   └── build_slide_deck.py     # Builds slides/approach.pdf
├── tests/test_pipeline.py      # Unit & synthetic DGP recovery tests
├── reports/                    # Logged metrics, feature profiles & figures
└── slides/approach.pdf         # Competition approach slide deck
```

---

## Reproduction

Place the three competition CSVs from Kaggle inside `data/`, then run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,slides]"

# Verify unit tests & code style
pytest
ruff check src scripts tests

# Reproduce the final winning submission (Public LB 0.65061)
python scripts/train_final.py
```

The verified submission is written to `submissions/Ishengoma_Herman_final.csv` alongside its statistical audit record in `submissions/submission_manifest.json`.

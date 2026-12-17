# ml-walkforward-alpha-lab

A rigorous, lookahead-free **Purged Walk-Forward Machine Learning Meta-Labeling** research lab built with LightGBM, scikit-learn, NumPy, Pandas, and Matplotlib on clearly labeled synthetic multi-regime OHLCV data (`SYNTHETIC_DEMO`).

> **Synthetic Demo Notice (`SYNTHETIC_DEMO`):** This repository contains zero private alpha models, zero broker API keys, and zero personal file paths. All data is synthetically generated to demonstrate anti-leakage ML validation and post-fee meta-labeling ablation.

---

## Meta-Labeling & Purged Walk-Forward CV

Standard random K-fold cross-validation leaks serial correlation and overlapping trade labels in financial time series. This framework prevents leakage at three layers:

1. **Strictly Causal Stationary Features (`src/feature_engineering.py`):** Zero raw price columns (`open`, `high`, `low`, `close`, `volume`). Every feature uses backward-only rolling windows:
   - `breakout_strength_atr`: `(close - prior_20_high) / ATR_14`
   - `close_location_value`: intrabar close conviction `[(close - low) - (high - close)] / (high - low)`
   - `volume_zscore`: 40-bar backward rolling z-score of `log1p(volume)`
   - `vol_ratio_short_long`: `10-bar vol / 50-bar vol`
   - `squeeze_percentile`: 60-bar backward rolling percentile rank of `ATR_14 / close`
   - `binary_trend_state`: `close > EMA_50`
2. **Purged Expanding Walk-Forward CV (`src/purged_cv.py`):** Splits chronological breakout events into 5 expanding folds with an explicit **16-bar Purge + Embargo gap** (`12`-bar max holding horizon + `4`-bar embargo) between the latest training trade exit and earliest OOS test signal, verified programmatically via `assert_zero_leakage`.
3. **Post-Fee Meta-Labeling A/B Engine (`src/meta_labeling_ab.py`):** Trains deterministic LightGBM + chronological Platt calibration strictly inside each expanding fold and compares 3 out-of-fold execution schedules net of `10 bps` per side fees:
   - **Baseline:** Pure 20-bar breakout rule (`1.0x` on every signal)
   - **Meta-Filter:** Executes only when calibrated OOF probability `p >= 0.55`
   - **Dynamic Sizing:** Discrete bet sizing (`0.0x` for `p < 0.50`, `0.5x` for `0.50 <= p < 0.65`, `1.0x` for `p >= 0.65`)

---

## Architecture Overview

| Component | Path | Responsibility |
| --- | --- | --- |
| **Causal Feature Engine** | `src/feature_engineering.py` | Multi-regime 4,000-bar synthetic OHLCV generator, 6 stationary features, triple-barrier labeling (`10 bps` fee/side). |
| **Purged CV Splitter** | `src/purged_cv.py` | Expanding chronological splitter with 16-bar purge + embargo gap and zero-leakage assertions. |
| **Meta-Labeling A/B Lab** | `src/meta_labeling_ab.py` | Fold-wise LightGBM + Platt calibration, OOF permutation importance, and post-fee equity simulation. |
| **Report & Chart Builder** | `src/generate_report.py` | Generates `reports/ml_ablation_summary.md` and 3 publication-grade 300-DPI PNG charts. |
| **Test Suite** | `tests/test_ml_pipeline.py` | 12 pytest checks verifying causality under future perturbation, zero CV overlap, reproducibility, and P&L reconciliation. |
| **CI Pipeline** | `.github/workflows/ci.yml` | Runs `pytest -q` on Python `3.12` via GitHub Actions. |

---

## How to Run

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Walk-Forward Meta-Labeling Experiment & Generate Report
```bash
python -m src.generate_report
```
Outputs [`reports/ml_ablation_summary.md`](reports/ml_ablation_summary.md) and the 3 figures in `reports/figures/`.

### 3. Run Unit & Integration Tests
```bash
pytest -q
```

---

## Generated Audit Charts

| Chart | Description |
| --- | --- |
| ![Meta-Labeling A/B Equity Curves](reports/figures/ml_ab_equity_curves.png) | **Out-of-Fold A/B Equity & Drawdown** — Compares Pure Rule Baseline vs. ML Meta-Filter (`p >= 0.55`) vs. Dynamic Sizing net of transaction fees. |
| ![Out-of-Fold Feature Importance](reports/figures/feature_importance_oof.png) | **OOF Permutation Feature Importance** — Quantifies ROC-AUC drop across all 6 causal stationary features strictly on out-of-sample test folds. |
| ![Purged Walk-Forward CV Timeline](reports/figures/purged_cv_timeline.png) | **Purged Walk-Forward CV Timeline** — Visualizes all 5 expanding train windows, explicit 16-bar purge + embargo gaps, and OOS test windows. |

---

## Limitations & Disclaimer

- **Limitations:** Synthetic multi-regime OHLCV bars (`SYNTHETIC_DEMO`) simplify real market microstructure, gap risk, and non-stationary regime transitions. Fixed `10 bps` per side fees do not model order-book slippage.
- **Educational Disclaimer:** All code, models, and results in this repository are strictly for educational, research, and software engineering demonstration purposes only and do not constitute investment advice.

# Purged Walk-Forward ML Meta-Labeling Ablation Report

> **Dataset Classification:** `SYNTHETIC_DEMO` (4,000-bar synthetic multi-regime 4H OHLCV)  
> **Educational & Portfolio Notice:** Strictly for quantitative research and engineering demonstration; contains zero live alpha signals or investment advice.

---

## 1. Out-of-Fold A/B Strategy Comparison (Post-10 bps Fee/Side)

All three strategies share the exact same primary 20-bar Donchian breakout signal and `94` strictly out-of-sample (OOS) events across `5` expanding purged folds (`20 bps` round-trip fee deducted on every executed trade).

| Strategy | OOS Signals | Trades Taken | Skip Rate | Final Equity | Total Return | Max DD | Sharpe | Win Rate | Profit Factor | Avg Net (bps) | Total Fees |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (Pure Rule) | 94 | 94 | 0.0% | $142,596.42 | +42.60% | -22.45% | 1.41 | 58.5% | 1.42 | +40.9 | $20,745.75 |
| Meta-Filter (p >= 0.55) | 94 | 52 | 44.7% | $146,775.77 | +46.78% | -6.53% | 2.28 | 65.4% | 2.19 | +76.2 | $12,426.38 |
| Dynamic Sizing (0x/0.5x/1.0x) | 94 | 60 | 36.2% | $142,116.30 | +42.12% | -5.79% | 2.47 | 63.3% | 2.30 | +60.0 | $10,256.29 |

### Out-of-Fold Meta-Model Calibration Quality
- **Aggregate OOF ROC-AUC:** `0.6499`
- **Aggregate OOF Brier Score:** `0.2360`
- **Filtered Precision (`p >= 0.55`):** `65.4%`

![Meta-Labeling A/B Equity Curves](figures/ml_ab_equity_curves.png)

---

## 2. Out-of-Fold Permutation Feature Importance

All 6 model inputs are strictly backward-looking stationary ratios/oscillators (`FEATURE_COLUMNS`) with zero raw price levels.

| Causal Stationary Feature | Mean OOF AUC Drop | Std Dev | Rank |
| --- | --- | --- | --- |
| close_location_value | +0.0751 | 0.1292 | 1 |
| volume_zscore | +0.0310 | 0.1005 | 2 |
| breakout_strength_atr | +0.0237 | 0.0548 | 3 |
| vol_ratio_short_long | +0.0103 | 0.0703 | 4 |
| binary_trend_state | +0.0000 | 0.0000 | 5 |
| squeeze_percentile | -0.0160 | 0.0450 | 6 |

![Out-of-Fold Feature Importance](figures/feature_importance_oof.png)

---

## 3. Purged Walk-Forward Cross-Validation Audit

Each fold enforces an explicit **16-bar Purge + Embargo gap** (`12`-bar max holding horizon + `4`-bar embargo) between the latest training trade exit and the earliest OOS test signal, verified programmatically via `assert_zero_leakage`.

| Fold | Train Events | Purged Events | OOS Test Events | OOF ROC-AUC |
| --- | --- | --- | --- | --- |
| 1 | 48 | 2 | 19 | 0.602 |
| 2 | 69 | 0 | 19 | 0.648 |
| 3 | 88 | 0 | 19 | 0.822 |
| 4 | 105 | 2 | 19 | 0.784 |
| 5 | 124 | 2 | 18 | 0.523 |

![Purged Walk-Forward CV Timeline](figures/purged_cv_timeline.png)

---

## 4. Limitations & Assumptions

1. **Synthetic Multi-Regime Data:** Market bars are generated deterministically by `generate_multi_regime_ohlcv` (`SYNTHETIC_DEMO`). Real markets exhibit regime shifts and non-stationary liquidity shocks beyond two-state synthetic dynamics.
2. **Execution & Fee Model:** Assumes fixed `10 bps` per side linear transaction fees and non-overlapping single-position holding up to `12` bars.
3. **Educational Scope:** Intended strictly to demonstrate purged walk-forward CV, stationary meta-labeling, and zero-leakage validation practices.

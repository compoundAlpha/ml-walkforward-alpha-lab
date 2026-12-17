"""Unit and integration tests for purged walk-forward meta-labeling pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    FEATURE_COLUMNS,
    SYNTHETIC_LABEL,
    compute_causal_features,
    extract_breakout_events,
    generate_multi_regime_ohlcv,
)
from src.generate_report import generate_ml_report
from src.meta_labeling_ab import (
    INITIAL_CAPITAL,
    compute_bet_sizes,
    run_meta_labeling_experiment,
    simulate_strategy_curve,
)
from src.purged_cv import FoldSpec, PurgedWalkForwardSplitter, assert_zero_leakage


def test_feature_columns_contain_zero_raw_price_columns() -> None:
    forbidden = {"open", "high", "low", "close", "volume", "price", "adj_close"}
    assert set(FEATURE_COLUMNS).isdisjoint(forbidden)
    assert len(FEATURE_COLUMNS) == 6


def test_feature_causality_under_future_perturbation() -> None:
    ohlcv = generate_multi_regime_ohlcv(n_bars=400, seed=42)
    f_orig = compute_causal_features(ohlcv)

    t_check = 250
    ohlcv_perturbed = ohlcv.copy()
    ohlcv_perturbed.loc[t_check + 1 :, ["open", "high", "low", "close"]] *= 3.5
    ohlcv_perturbed.loc[t_check + 1 :, "volume"] *= 10.0
    f_pert = compute_causal_features(ohlcv_perturbed)

    pd.testing.assert_frame_equal(
        f_orig.iloc[: t_check + 1][FEATURE_COLUMNS],
        f_pert.iloc[: t_check + 1][FEATURE_COLUMNS],
        check_exact=False,
        atol=1e-12,
    )
    pd.testing.assert_series_equal(
        f_orig.iloc[: t_check + 1]["primary_breakout_signal"],
        f_pert.iloc[: t_check + 1]["primary_breakout_signal"],
    )


def test_primary_breakout_signal_is_strictly_backward_looking() -> None:
    ohlcv = generate_multi_regime_ohlcv(n_bars=250, seed=7)
    feats = compute_causal_features(ohlcv, donchian_len=20)
    # Manually verify at bar 120: signal True iff close[120] > max(high[100:120])
    for b in (80, 120, 180):
        expected = bool(ohlcv["close"].iloc[b] > ohlcv["high"].iloc[b - 20 : b].max())
        assert bool(feats["primary_breakout_signal"].iloc[b]) is expected


def test_purged_cv_zero_overlap_purge_gap_and_expanding_train() -> None:
    ohlcv = generate_multi_regime_ohlcv(n_bars=2000, seed=42)
    feats = compute_causal_features(ohlcv)
    events = extract_breakout_events(ohlcv, feats, max_hold_bars=12)

    splitter = PurgedWalkForwardSplitter(
        n_splits=5, min_train_fraction=0.35, purge_bars=12, embargo_bars=4
    )
    folds = splitter.split(events)
    assert len(folds) == 5
    assert_zero_leakage(events, folds, min_gap_bars=16)

    for fold in folds:
        max_train_exit = int(events["exit_bar"].iloc[fold.train_indices].max())
        min_test_signal = int(events["signal_bar"].iloc[fold.test_indices].min())
        assert min_test_signal - max_train_exit >= 16


def test_assert_zero_leakage_catches_injected_overlap() -> None:
    ohlcv = generate_multi_regime_ohlcv(n_bars=1500, seed=42)
    feats = compute_causal_features(ohlcv)
    events = extract_breakout_events(ohlcv, feats, max_hold_bars=12)

    splitter = PurgedWalkForwardSplitter(n_splits=3, min_train_fraction=0.4, purge_bars=12, embargo_bars=4)
    folds = splitter.split(events)

    bad_fold = FoldSpec(
        fold_id=1,
        train_indices=np.append(folds[0].train_indices, folds[0].test_indices[0]),
        test_indices=folds[0].test_indices,
        purged_indices=folds[0].purged_indices,
        train_start_bar=folds[0].train_start_bar,
        train_end_bar=folds[0].train_end_bar,
        purge_start_bar=folds[0].purge_start_bar,
        purge_end_bar=folds[0].purge_end_bar,
        test_start_bar=folds[0].test_start_bar,
        test_end_bar=folds[0].test_end_bar,
    )
    with pytest.raises(ValueError, match="overlap"):
        assert_zero_leakage(events, [bad_fold], min_gap_bars=16)


def test_deterministic_reproducibility() -> None:
    exp1 = run_meta_labeling_experiment(seed=42, n_bars=2500)
    exp2 = run_meta_labeling_experiment(seed=42, n_bars=2500)

    assert exp1["oof_roc_auc"] == pytest.approx(exp2["oof_roc_auc"], abs=1e-12)
    pd.testing.assert_frame_equal(exp1["ab_summary_df"], exp2["ab_summary_df"])
    pd.testing.assert_frame_equal(exp1["oof_events"], exp2["oof_events"])


def test_bet_sizing_thresholds_meta_filter_and_dynamic() -> None:
    probs = np.array([0.30, 0.50, 0.5499, 0.55, 0.6499, 0.65, 0.90])
    sizes = compute_bet_sizes(probs)

    np.testing.assert_array_equal(sizes["Baseline (Pure Rule)"], np.ones(7))
    np.testing.assert_array_equal(sizes["Meta-Filter (p >= 0.55)"], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(
        sizes["Dynamic Sizing (0x/0.5x/1.0x)"], [0.0, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0]
    )


def test_post_fee_pnl_and_equity_reconciliation() -> None:
    events = pd.DataFrame(
        {
            "event_id": [1, 2, 3],
            "entry_time": pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC"),
            "exit_time": pd.date_range("2025-01-02", periods=3, freq="D", tz="UTC"),
            "net_ret": [0.02, -0.01, 0.03],
            "fee_ret": [0.002, 0.002, 0.002],
        }
    )
    sizes = np.array([1.0, 0.5, 0.0])
    curve, summary = simulate_strategy_curve(events, sizes, "TEST", initial_capital=INITIAL_CAPITAL)

    expected_eq = INITIAL_CAPITAL * (1.0 + 0.02) * (1.0 - 0.005) * 1.0
    np.testing.assert_allclose(summary["final_equity_usd"], expected_eq, rtol=0.0, atol=1e-9)
    assert summary["trades_taken"] == 2
    np.testing.assert_allclose(summary["skip_rate_pct"], 100.0 / 3.0, atol=1e-9)
    expected_fees = INITIAL_CAPITAL * 1.0 * 0.002 + (INITIAL_CAPITAL * 1.02) * 0.5 * 0.002
    np.testing.assert_allclose(summary["total_fees_usd"], expected_fees, atol=1e-9)
    assert len(curve) == 3


def test_oof_model_lift_and_ml_ablation_improvement() -> None:
    exp = run_meta_labeling_experiment(seed=42, n_bars=4000)
    assert exp["oof_roc_auc"] > 0.60

    ab = exp["ab_summary_df"].set_index("strategy")
    base = ab.loc["Baseline (Pure Rule)"]
    meta = ab.loc["Meta-Filter (p >= 0.55)"]
    dyn = ab.loc["Dynamic Sizing (0x/0.5x/1.0x)"]

    assert meta["trades_taken"] < base["trades_taken"]
    assert meta["sharpe_ratio"] > base["sharpe_ratio"]
    assert dyn["sharpe_ratio"] > base["sharpe_ratio"]


def test_oof_permutation_importance_covers_all_features() -> None:
    exp = run_meta_labeling_experiment(seed=42, n_bars=3000)
    imp = exp["feature_importance_df"]
    assert set(imp["feature"]) == set(FEATURE_COLUMNS)
    assert imp["mean_auc_drop"].max() > 0.0


def test_synthetic_demo_labeling() -> None:
    ohlcv = generate_multi_regime_ohlcv(n_bars=500, seed=42)
    feats = compute_causal_features(ohlcv)
    events = extract_breakout_events(ohlcv, feats)
    assert set(ohlcv["data_source"].unique()) == {SYNTHETIC_LABEL}
    if not events.empty:
        assert set(events["data_source"].unique()) == {SYNTHETIC_LABEL}


def test_end_to_end_report_generation_public_safe(tmp_path: Path) -> None:
    out = generate_ml_report(
        report_path=tmp_path / "reports" / "ml_ablation_summary.md",
        figures_dir=tmp_path / "reports" / "figures",
        seed=42,
    )
    rep_path = Path(out["report_path"])
    assert rep_path.exists()
    rep_text = rep_path.read_text(encoding="utf-8")

    assert SYNTHETIC_LABEL in rep_text
    assert "figures/ml_ab_equity_curves.png" in rep_text
    assert "figures/feature_importance_oof.png" in rep_text
    assert "figures/purged_cv_timeline.png" in rep_text
    assert "C:\\Users" not in rep_text
    assert "/Users/" not in rep_text
    assert (os.environ.get("USER") or os.environ.get("USERNAME") or "") not in rep_text

    for fig_p in out["figures"]:
        p = Path(fig_p)
        assert p.exists()
        assert p.stat().st_size > 10_000

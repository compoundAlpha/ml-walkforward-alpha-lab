"""Purged walk-forward LightGBM meta-labeling & 3-way post-fee A/B evaluation."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, roc_auc_score

from src.feature_engineering import (
    FEATURE_COLUMNS,
    SYNTHETIC_LABEL,
    compute_causal_features,
    extract_breakout_events,
    generate_multi_regime_ohlcv,
)
from src.purged_cv import FoldSpec, PurgedWalkForwardSplitter, assert_zero_leakage

INITIAL_CAPITAL: Final[float] = 100_000.0
META_FILTER_THRESHOLD: Final[float] = 0.55
DYNAMIC_LOW_THRESHOLD: Final[float] = 0.50
DYNAMIC_HIGH_THRESHOLD: Final[float] = 0.65


def compute_bet_sizes(oof_probs: np.ndarray) -> dict[str, np.ndarray]:
    """Map calibrated out-of-fold probabilities to 3 A/B bet-sizing schedules."""
    probs = np.asarray(oof_probs, dtype=np.float64)
    baseline = np.ones_like(probs, dtype=np.float64)
    meta_filter = np.where(probs >= META_FILTER_THRESHOLD, 1.0, 0.0)
    dynamic_sizing = np.where(
        probs < DYNAMIC_LOW_THRESHOLD,
        0.0,
        np.where(probs < DYNAMIC_HIGH_THRESHOLD, 0.5, 1.0),
    )
    return {
        "Baseline (Pure Rule)": baseline,
        "Meta-Filter (p >= 0.55)": meta_filter,
        "Dynamic Sizing (0x/0.5x/1.0x)": dynamic_sizing,
    }


def _fit_calibrated_lgbm(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    purge_bars: int,
    seed: int,
) -> tuple[LGBMClassifier, LogisticRegression | None]:
    """Fit LightGBM on chronological training events + purged Platt calibrator."""
    n_train = len(train_df)
    split_pos = int(np.floor(n_train * 0.78))

    # Reserve trailing ~22% of train fold for chronological Platt calibration (with purge)
    cal_df = train_df.iloc[split_pos:]
    if len(cal_df) >= 12:
        cal_start_bar = int(cal_df["signal_bar"].iloc[0])
        sub_mask = train_df["exit_bar"].to_numpy() <= (cal_start_bar - purge_bars)
        sub_mask[split_pos:] = False
        fit_df = train_df.loc[sub_mask]
    else:
        fit_df = train_df
        cal_df = train_df.iloc[0:0]

    use_calibration = (
        len(fit_df) >= 25
        and len(cal_df) >= 12
        and fit_df["meta_label"].nunique() == 2
        and cal_df["meta_label"].nunique() == 2
    )

    model_kwargs: dict[str, Any] = {
        "n_estimators": 80,
        "learning_rate": 0.05,
        "num_leaves": 7,
        "max_depth": 3,
        "min_child_samples": 10,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": seed,
        "deterministic": True,
        "force_col_wise": True,
        "n_jobs": 1,
        "verbose": -1,
    }

    if use_calibration:
        clf_sub = LGBMClassifier(**model_kwargs)
        clf_sub.fit(fit_df[feature_cols], fit_df["meta_label"])
        cal_raw = clf_sub.predict_proba(cal_df[feature_cols])[:, 1]
        eps = 1e-6
        cal_logit = np.log(np.clip(cal_raw, eps, 1.0 - eps) / (1.0 - np.clip(cal_raw, eps, 1.0 - eps)))
        calibrator = LogisticRegression(solver="lbfgs")
        calibrator.fit(cal_logit.reshape(-1, 1), cal_df["meta_label"].to_numpy())

        # Refit full LGBM on all training events in the fold for maximum sample efficiency
        clf_full = LGBMClassifier(**model_kwargs)
        clf_full.fit(train_df[feature_cols], train_df["meta_label"])
        return clf_full, calibrator

    clf_full = LGBMClassifier(**model_kwargs)
    clf_full.fit(train_df[feature_cols], train_df["meta_label"])
    return clf_full, None


def _predict_calibrated(
    clf: LGBMClassifier,
    calibrator: LogisticRegression | None,
    X: pd.DataFrame,
) -> np.ndarray:
    raw = clf.predict_proba(X)[:, 1]
    if calibrator is None:
        return raw
    eps = 1e-6
    clipped = np.clip(raw, eps, 1.0 - eps)
    logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logit)[:, 1]


def compute_oof_permutation_importance(
    fold_models: list[tuple[FoldSpec, LGBMClassifier, LogisticRegression | None]],
    events_df: pd.DataFrame,
    feature_cols: list[str],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure out-of-fold ROC-AUC drop under feature permutation across all OOS test folds."""
    rng = np.random.default_rng(seed)
    records: dict[str, list[float]] = {col: [] for col in feature_cols}

    for fold, clf, calibrator in fold_models:
        test_df = events_df.iloc[fold.test_indices]
        y_test = test_df["meta_label"].to_numpy()
        if len(np.unique(y_test)) < 2:
            continue

        X_test = test_df[feature_cols].copy()
        base_probs = _predict_calibrated(clf, calibrator, X_test)
        base_auc = float(roc_auc_score(y_test, base_probs))

        for col in feature_cols:
            orig_vals = X_test[col].to_numpy().copy()
            for _ in range(n_repeats):
                X_perm = X_test.copy()
                X_perm[col] = rng.permutation(orig_vals)
                perm_probs = _predict_calibrated(clf, calibrator, X_perm)
                perm_auc = float(roc_auc_score(y_test, perm_probs))
                records[col].append(base_auc - perm_auc)

    rows = []
    for col in feature_cols:
        drops = np.asarray(records[col], dtype=np.float64)
        rows.append(
            {
                "feature": col,
                "mean_auc_drop": float(np.mean(drops)) if len(drops) > 0 else 0.0,
                "std_auc_drop": float(np.std(drops, ddof=1)) if len(drops) > 1 else 0.0,
            }
        )
    imp_df = pd.DataFrame(rows).sort_values("mean_auc_drop", ascending=False).reset_index(drop=True)
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    return imp_df


def simulate_strategy_curve(
    oof_events: pd.DataFrame,
    sizes: np.ndarray,
    strategy_name: str,
    initial_capital: float = INITIAL_CAPITAL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate compounded post-fee OOS equity curve and summary risk metrics."""
    n = len(oof_events)
    if len(sizes) != n:
        raise ValueError("Bet sizes length must match OOS events length.")

    net_rets = oof_events["net_ret"].to_numpy(dtype=np.float64)
    fee_rets = oof_events["fee_ret"].to_numpy(dtype=np.float64)

    equity = np.empty(n, dtype=np.float64)
    strat_ret = np.empty(n, dtype=np.float64)
    fee_usd = np.empty(n, dtype=np.float64)

    curr_eq = float(initial_capital)
    for i in range(n):
        r_i = float(sizes[i]) * float(net_rets[i])
        f_i = curr_eq * float(sizes[i]) * float(fee_rets[i])
        curr_eq = curr_eq * (1.0 + r_i)
        equity[i] = curr_eq
        strat_ret[i] = r_i
        fee_usd[i] = f_i

    curve_df = pd.DataFrame(
        {
            "event_id": oof_events["event_id"].to_numpy(),
            "exit_time": pd.to_datetime(oof_events["exit_time"], utc=True),
            "bet_size": sizes,
            "strat_ret": strat_ret,
            "equity_usd": equity,
            "fee_usd": fee_usd,
        }
    )
    curve_df["peak_usd"] = np.maximum(initial_capital, curve_df["equity_usd"].cummax())
    curve_df["drawdown_pct"] = (curve_df["equity_usd"] / curve_df["peak_usd"] - 1.0) * 100.0

    taken_mask = sizes > 0.0
    trades_taken = int(np.sum(taken_mask))
    skip_rate_pct = float((1.0 - np.mean(taken_mask)) * 100.0)

    taken_rets = strat_ret[taken_mask]
    win_rate_pct = float(np.mean(taken_rets > 0.0) * 100.0) if trades_taken > 0 else 0.0
    gross_wins = float(np.sum(taken_rets[taken_rets > 0.0]))
    gross_losses = float(abs(np.sum(taken_rets[taken_rets < 0.0])))
    profit_factor = (
        gross_wins / gross_losses if gross_losses > 1e-12 else (float("inf") if gross_wins > 0 else 0.0)
    )

    span_days = max(
        1.0,
        (
            pd.to_datetime(oof_events["exit_time"].iloc[-1], utc=True)
            - pd.to_datetime(oof_events["entry_time"].iloc[0], utc=True)
        ).total_seconds()
        / 86400.0,
    )
    events_per_year = n * (365.25 / span_days)
    std_ret = float(np.std(strat_ret, ddof=1)) if n > 1 else 0.0
    sharpe = (
        float((np.mean(strat_ret) / std_ret) * np.sqrt(events_per_year))
        if std_ret > 1e-12
        else 0.0
    )

    summary = {
        "strategy": strategy_name,
        "oos_events": n,
        "trades_taken": trades_taken,
        "skip_rate_pct": skip_rate_pct,
        "final_equity_usd": float(equity[-1]),
        "total_return_pct": float((equity[-1] / initial_capital - 1.0) * 100.0),
        "max_drawdown_pct": float(curve_df["drawdown_pct"].min()),
        "sharpe_ratio": sharpe,
        "win_rate_pct": win_rate_pct,
        "profit_factor": float(profit_factor),
        "avg_net_ret_bps": float(np.mean(taken_rets) * 10_000.0) if trades_taken > 0 else 0.0,
        "total_fees_usd": float(np.sum(fee_usd)),
    }
    return curve_df, summary


def run_meta_labeling_experiment(
    seed: int = 42,
    n_bars: int = 4000,
    max_hold_bars: int = 12,
    embargo_bars: int = 4,
    fee_bps_per_side: float = 10.0,
) -> dict[str, Any]:
    """Run full causal feature -> purged walk-forward -> calibrated LightGBM A/B experiment."""
    ohlcv = generate_multi_regime_ohlcv(n_bars=n_bars, seed=seed)
    features_df = compute_causal_features(ohlcv)
    events_df = extract_breakout_events(
        ohlcv=ohlcv,
        features_df=features_df,
        max_hold_bars=max_hold_bars,
        fee_bps_per_side=fee_bps_per_side,
    )

    splitter = PurgedWalkForwardSplitter(
        n_splits=5,
        min_train_fraction=0.35,
        purge_bars=max_hold_bars,
        embargo_bars=embargo_bars,
    )
    folds = splitter.split(events_df)
    assert_zero_leakage(events_df, folds, min_gap_bars=max_hold_bars + embargo_bars)

    oof_indices: list[int] = []
    oof_probs_list: list[float] = []
    oof_fold_ids: list[int] = []
    fold_models: list[tuple[FoldSpec, LGBMClassifier, LogisticRegression | None]] = []
    fold_metrics: list[dict[str, Any]] = []

    for fold in folds:
        train_df = events_df.iloc[fold.train_indices]
        test_df = events_df.iloc[fold.test_indices]

        clf, calibrator = _fit_calibrated_lgbm(
            train_df=train_df,
            feature_cols=FEATURE_COLUMNS,
            purge_bars=max_hold_bars,
            seed=seed + fold.fold_id,
        )
        probs = _predict_calibrated(clf, calibrator, test_df[FEATURE_COLUMNS])

        fold_models.append((fold, clf, calibrator))
        oof_indices.extend(fold.test_indices.tolist())
        oof_probs_list.extend(probs.tolist())
        oof_fold_ids.extend([fold.fold_id] * len(fold.test_indices))

        y_t = test_df["meta_label"].to_numpy()
        fold_auc = float(roc_auc_score(y_t, probs)) if len(np.unique(y_t)) == 2 else float("nan")
        fold_metrics.append(
            {
                "fold_id": fold.fold_id,
                "train_events": len(fold.train_indices),
                "purged_events": len(fold.purged_indices),
                "test_events": len(fold.test_indices),
                "fold_roc_auc": fold_auc,
            }
        )

    oof_events = events_df.iloc[oof_indices].copy().reset_index(drop=True)
    oof_probs = np.asarray(oof_probs_list, dtype=np.float64)
    oof_events["oof_prob"] = oof_probs
    oof_events["fold_id"] = oof_fold_ids

    y_oof = oof_events["meta_label"].to_numpy()
    oof_auc = float(roc_auc_score(y_oof, oof_probs))
    oof_brier = float(brier_score_loss(y_oof, oof_probs))
    oof_preds_55 = (oof_probs >= META_FILTER_THRESHOLD).astype(int)
    oof_prec_55 = (
        float(precision_score(y_oof, oof_preds_55, zero_division=0)) * 100.0
    )

    bet_schedules = compute_bet_sizes(oof_probs)
    curves: dict[str, pd.DataFrame] = {}
    summaries: list[dict[str, Any]] = []

    for strat_name, sizes in bet_schedules.items():
        c_df, s_dict = simulate_strategy_curve(oof_events, sizes, strat_name)
        curves[strat_name] = c_df
        summaries.append(s_dict)

    ab_summary_df = pd.DataFrame(summaries)
    imp_df = compute_oof_permutation_importance(
        fold_models=fold_models,
        events_df=events_df,
        feature_cols=FEATURE_COLUMNS,
        n_repeats=10,
        seed=seed,
    )

    return {
        "data_source": SYNTHETIC_LABEL,
        "ohlcv": ohlcv,
        "events_df": events_df,
        "folds": folds,
        "fold_metrics_df": pd.DataFrame(fold_metrics),
        "oof_events": oof_events,
        "oof_roc_auc": oof_auc,
        "oof_brier": oof_brier,
        "oof_precision_55_pct": oof_prec_55,
        "ab_curves": curves,
        "ab_summary_df": ab_summary_df,
        "feature_importance_df": imp_df,
    }

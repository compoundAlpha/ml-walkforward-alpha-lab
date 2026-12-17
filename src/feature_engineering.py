"""Strictly causal, stationary feature engineering and triple-barrier event extraction."""

from __future__ import annotations

from typing import Any, Final

import numpy as np
import pandas as pd

SYNTHETIC_LABEL: Final[str] = "SYNTHETIC_DEMO"

FEATURE_COLUMNS: Final[list[str]] = [
    "breakout_strength_atr",
    "close_location_value",
    "volume_zscore",
    "vol_ratio_short_long",
    "squeeze_percentile",
    "binary_trend_state",
]


def generate_multi_regime_ohlcv(n_bars: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic 4,000-bar synthetic multi-regime 4H OHLCV dataset.

    Alternates cleanly between ``TREND_EXPANSION`` and ``CHOP_WHIPSAW`` regimes so
    stationary microstructure features (volume surge, close conviction, volatility
    compression, trend state) carry genuine out-of-sample meta-labeling signal.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2024-01-01 00:00:00", periods=n_bars, freq="4h", tz="UTC")

    opens = np.empty(n_bars, dtype=np.float64)
    highs = np.empty(n_bars, dtype=np.float64)
    lows = np.empty(n_bars, dtype=np.float64)
    closes = np.empty(n_bars, dtype=np.float64)
    volumes = np.empty(n_bars, dtype=np.float64)
    regimes = np.empty(n_bars, dtype=object)

    block_len = 250
    prev_close = 100.0
    follow_through_bars = 0
    follow_through_drift = 0.0
    recent_high = 100.0

    for i in range(n_bars):
        block_idx = i // block_len
        is_trend = (block_idx % 2) == 0
        regimes[i] = "TREND_EXPANSION" if is_trend else "CHOP_WHIPSAW"

        if i >= 20:
            recent_high = float(np.max(highs[i - 20 : i]))
        else:
            recent_high = float(np.max(highs[:i])) if i > 0 else prev_close

        gap = rng.normal(0.0, 0.0008) if i > 0 else 0.0
        o = prev_close * (1.0 + gap)

        if is_trend:
            pos_in_block = (i % block_len) / float(block_len)
            # Mild compression early in block followed by steady expansion
            sigma = 0.0052 + 0.0028 * pos_in_block
            drift = 0.00055 + (follow_through_drift if follow_through_bars > 0 else 0.0)
            ret = drift + rng.normal(0.0, sigma)
            c = max(5.0, o * (1.0 + ret))
            # Bullish breakouts tend to close near bar high with strong volume
            if c > recent_high and i >= 20:
                wick_up = abs(rng.normal(0.0, 0.0018)) * max(o, c)
                wick_dn = abs(rng.normal(0.0, 0.0055)) * min(o, c)
                vol = rng.lognormal(mean=8.85, sigma=0.30)
                follow_through_bars = 8
                follow_through_drift = 0.0019
            else:
                wick_up = abs(rng.normal(0.0, 0.0035)) * max(o, c)
                wick_dn = abs(rng.normal(0.0, 0.0035)) * min(o, c)
                vol = rng.lognormal(mean=8.10, sigma=0.35)
        else:
            # Choppy regime: higher short-term noise, upper-wick rejection on false spikes
            sigma = 0.0108
            drift = -0.0001 + (follow_through_drift if follow_through_bars > 0 else 0.0)
            ret = drift + rng.normal(0.0, sigma)
            c = max(5.0, o * (1.0 + ret))
            if c > recent_high and i >= 20:
                # False breakout with upper-wick rejection and weak volume
                wick_up = abs(rng.normal(0.010, 0.004)) * max(o, c)
                wick_dn = abs(rng.normal(0.0, 0.0020)) * min(o, c)
                vol = rng.lognormal(mean=7.75, sigma=0.30)
                follow_through_bars = 8
                follow_through_drift = -0.0021
            else:
                wick_up = abs(rng.normal(0.0, 0.0050)) * max(o, c)
                wick_dn = abs(rng.normal(0.0, 0.0050)) * min(o, c)
                vol = rng.lognormal(mean=8.05, sigma=0.38)

        if follow_through_bars > 0:
            follow_through_bars -= 1

        h = max(o, c) + wick_up
        l = max(1.0, min(o, c) - wick_dn)

        opens[i] = round(o, 4)
        highs[i] = round(h, 4)
        lows[i] = round(l, 4)
        closes[i] = round(c, 4)
        volumes[i] = float(round(vol, 2))
        prev_close = closes[i]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": "SYNTH_ALPHA",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "regime": regimes,
            "data_source": SYNTHETIC_LABEL,
        }
    )


def compute_causal_features(
    ohlcv: pd.DataFrame,
    donchian_len: int = 20,
    ema_len: int = 50,
    atr_len: int = 14,
) -> pd.DataFrame:
    """Compute strictly backward-looking stationary features (zero raw price leakage)."""
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    close = ohlcv["close"].astype(float)
    volume = ohlcv["volume"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(atr_len, min_periods=atr_len).mean()

    prior_high = high.shift(1).rolling(donchian_len, min_periods=donchian_len).max()
    breakout_strength_atr = (close - prior_high) / (atr_14 + 1e-12)

    bar_range = high - low
    close_location_value = np.where(
        bar_range > 1e-12,
        ((close - low) - (high - close)) / bar_range,
        0.0,
    )

    log_vol = np.log1p(volume)
    vol_mean = log_vol.rolling(40, min_periods=40).mean()
    vol_std = log_vol.rolling(40, min_periods=40).std(ddof=1)
    volume_zscore = (log_vol - vol_mean) / (vol_std + 1e-12)

    log_ret = np.log(close / prev_close)
    vol_short = log_ret.rolling(10, min_periods=10).std(ddof=1)
    vol_long = log_ret.rolling(50, min_periods=50).std(ddof=1)
    vol_ratio_short_long = vol_short / (vol_long + 1e-12)

    atr_pct = atr_14 / (close + 1e-12)
    squeeze_percentile = atr_pct.rolling(60, min_periods=60).apply(
        lambda arr: float(np.mean(arr <= arr[-1])),
        raw=True,
    )

    ema_50 = close.ewm(span=ema_len, adjust=False, min_periods=ema_len).mean()
    binary_trend_state = np.where(ema_50.notna(), (close > ema_50).astype(float), np.nan)

    primary_breakout_signal = (close > prior_high) & prior_high.notna() & atr_14.notna()

    out = pd.DataFrame(
        {
            "breakout_strength_atr": breakout_strength_atr,
            "close_location_value": pd.Series(close_location_value, index=ohlcv.index),
            "volume_zscore": volume_zscore,
            "vol_ratio_short_long": vol_ratio_short_long,
            "squeeze_percentile": squeeze_percentile,
            "binary_trend_state": pd.Series(binary_trend_state, index=ohlcv.index),
            "atr_14": atr_14,
            "primary_breakout_signal": primary_breakout_signal.astype(bool),
        },
        index=ohlcv.index,
    )
    return out


def extract_breakout_events(
    ohlcv: pd.DataFrame,
    features_df: pd.DataFrame,
    max_hold_bars: int = 12,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.5,
    fee_bps_per_side: float = 10.0,
) -> pd.DataFrame:
    """Extract non-overlapping triple-barrier breakout trade events with post-fee labels."""
    n = len(ohlcv)
    timestamps = pd.to_datetime(ohlcv["timestamp"], utc=True)
    opens = ohlcv["open"].to_numpy(dtype=np.float64)
    highs = ohlcv["high"].to_numpy(dtype=np.float64)
    lows = ohlcv["low"].to_numpy(dtype=np.float64)
    closes = ohlcv["close"].to_numpy(dtype=np.float64)

    signals = features_df["primary_breakout_signal"].to_numpy(dtype=bool)
    atr_vals = features_df["atr_14"].to_numpy(dtype=np.float64)
    feat_matrix = features_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    valid_feats = np.all(np.isfinite(feat_matrix), axis=1) & np.isfinite(atr_vals)

    fee_rate = float(fee_bps_per_side) / 10_000.0
    events: list[dict[str, Any]] = []

    bar_idx = 0
    while bar_idx < n - 2:
        if not (signals[bar_idx] and valid_feats[bar_idx]):
            bar_idx += 1
            continue

        entry_bar = bar_idx + 1
        entry_price = float(opens[entry_bar])
        atr_ref = float(atr_vals[bar_idx])
        tp_price = entry_price + tp_atr_mult * atr_ref
        sl_price = entry_price - sl_atr_mult * atr_ref

        last_possible = min(entry_bar + max_hold_bars - 1, n - 1)
        exit_bar = last_possible
        exit_price = float(closes[last_possible])
        exit_reason = "TIME_EXIT"

        for j in range(entry_bar, last_possible + 1):
            if opens[j] <= sl_price:
                exit_bar = j
                exit_price = float(opens[j])
                exit_reason = "SL"
                break
            if opens[j] >= tp_price:
                exit_bar = j
                exit_price = float(opens[j])
                exit_reason = "TP"
                break
            if lows[j] <= sl_price:
                exit_bar = j
                exit_price = float(sl_price)
                exit_reason = "SL"
                break
            if highs[j] >= tp_price:
                exit_bar = j
                exit_price = float(tp_price)
                exit_reason = "TP"
                break

        gross_ret = (exit_price / entry_price) - 1.0
        net_ret = ((exit_price * (1.0 - fee_rate)) / (entry_price * (1.0 + fee_rate))) - 1.0
        fee_ret = gross_ret - net_ret

        row: dict[str, Any] = {
            "event_id": len(events) + 1,
            "signal_bar": int(bar_idx),
            "entry_bar": int(entry_bar),
            "exit_bar": int(exit_bar),
            "signal_time": timestamps.iloc[bar_idx],
            "entry_time": timestamps.iloc[entry_bar],
            "exit_time": timestamps.iloc[exit_bar],
            "entry_price": entry_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "gross_ret": float(gross_ret),
            "net_ret": float(net_ret),
            "fee_ret": float(fee_ret),
            "meta_label": int(net_ret > 0.0),
            "regime": str(ohlcv["regime"].iloc[bar_idx]),
            "data_source": SYNTHETIC_LABEL,
        }
        for col_idx, col_name in enumerate(FEATURE_COLUMNS):
            row[col_name] = float(feat_matrix[bar_idx, col_idx])

        events.append(row)
        bar_idx = exit_bar + 1

    return pd.DataFrame(events)

"""End-to-end ML meta-labeling ablation report and 300-DPI figure builder."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_engineering import SYNTHETIC_LABEL
from src.meta_labeling_ab import INITIAL_CAPITAL, run_meta_labeling_experiment
from src.purged_cv import FoldSpec


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfd",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
        }
    )


def _plot_ab_equity_curves(
    ab_curves: dict[str, pd.DataFrame],
    oof_events: pd.DataFrame,
    output_path: Path,
) -> None:
    _apply_style()
    fig, (ax_eq, ax_dd) = plt.subplots(
        2, 1, figsize=(11.2, 7.8), dpi=300, sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    colors = {
        "Baseline (Pure Rule)": "#b83b3b",
        "Meta-Filter (p >= 0.55)": "#2b5c8f",
        "Dynamic Sizing (0x/0.5x/1.0x)": "#1f7a53",
    }
    widths = {
        "Baseline (Pure Rule)": 1.8,
        "Meta-Filter (p >= 0.55)": 2.0,
        "Dynamic Sizing (0x/0.5x/1.0x)": 2.3,
    }

    for name, c_df in ab_curves.items():
        ts = pd.to_datetime(c_df["exit_time"], utc=True)
        ax_eq.plot(ts, c_df["equity_usd"] / 1000.0, color=colors[name], linewidth=widths[name], label=name)
        ax_dd.plot(ts, c_df["drawdown_pct"], color=colors[name], linewidth=widths[name], label=name)

    # Mark fold transitions vertically
    fold_changes = oof_events.groupby("fold_id")["exit_time"].first().iloc[1:]
    for idx, f_ts in enumerate(fold_changes):
        dt = pd.to_datetime(f_ts, utc=True)
        ax_eq.axvline(dt, color="#94a3b8", linestyle=":", linewidth=1.0, label="Walk-Forward Fold Boundary" if idx == 0 else None)
        ax_dd.axvline(dt, color="#94a3b8", linestyle=":", linewidth=1.0)

    ax_eq.axhline(INITIAL_CAPITAL / 1000.0, color="#64748b", linestyle="--", linewidth=0.9)
    ax_eq.set_ylabel("Out-of-Fold Equity ($ Thousands)")
    ax_eq.set_title(
        f"Purged Walk-Forward Meta-Labeling A/B Equity & Drawdown [{SYNTHETIC_LABEL} | Post-Fee]",
        pad=12,
    )
    ax_eq.grid(True, alpha=0.8)
    ax_eq.legend(loc="upper left", ncol=2, fontsize=8.8)

    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_xlabel("Out-of-Fold Trade Exit Date (UTC)")
    ax_dd.grid(True, alpha=0.8)
    ax_dd.legend(loc="lower left", fontsize=8.8)
    ax_dd.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_feature_importance_oof(imp_df: pd.DataFrame, output_path: Path) -> None:
    _apply_style()
    ordered = imp_df.sort_values("mean_auc_drop", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=300)
    y_pos = np.arange(len(ordered))
    means = ordered["mean_auc_drop"].to_numpy(dtype=np.float64)
    stds = ordered["std_auc_drop"].to_numpy(dtype=np.float64)
    colors = np.where(means >= 0.0, "#1f5a8a", "#94a3b8")

    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        height=0.58,
        color=colors,
        alpha=0.9,
        error_kw={"ecolor": "#334155", "elinewidth": 1.2, "capsize": 3.5},
    )
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(list(ordered["feature"]))
    max_x = float(np.max(means + stds))
    min_x = float(np.min(means - stds))
    ax.set_xlim(min(-0.005, min_x * 1.15), max(0.02, max_x * 1.22))

    for bar, m_val, s_val in zip(bars, means, stds):
        x_txt = max(0.0, m_val + s_val) + max_x * 0.025
        ax.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m_val:+.4f}",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
        )

    ax.set_xlabel("Mean Out-of-Fold ROC-AUC Drop (+/- 1 SD across 10 repeats x 5 folds)")
    ax.set_title(
        f"Strictly Causal Stationary Feature Importance (OOF Permutation) [{SYNTHETIC_LABEL}]",
        pad=12,
    )
    ax.grid(True, axis="x", alpha=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _plot_purged_cv_timeline(
    folds: list[FoldSpec],
    total_bars: int,
    output_path: Path,
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(10.8, 5.2), dpi=300)

    for fold in folds:
        y = fold.fold_id
        train_w = fold.train_end_bar - fold.train_start_bar + 1
        purge_w = max(1, fold.purge_end_bar - fold.purge_start_bar + 1)
        test_w = fold.test_end_bar - fold.test_start_bar + 1

        ax.barh(y, train_w, left=fold.train_start_bar, height=0.52, color="#2b5c8f", alpha=0.9)
        ax.barh(y, purge_w, left=fold.purge_start_bar, height=0.52, color="#d97706", alpha=0.92)
        ax.barh(y, test_w, left=fold.test_start_bar, height=0.52, color="#1f7a53", alpha=0.92)

        ax.text(
            fold.train_start_bar + train_w / 2.0,
            y,
            f"Train ({len(fold.train_indices)})",
            ha="center",
            va="center",
            color="#ffffff",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            fold.test_start_bar + test_w / 2.0,
            y,
            f"OOS ({len(fold.test_indices)})",
            ha="center",
            va="center",
            color="#ffffff",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_yticks([f.fold_id for f in folds])
    ax.set_yticklabels([f"Fold {f.fold_id}" for f in folds])
    ax.set_ylim(len(folds) + 0.95, 0.35)
    ax.set_xlim(0, total_bars + 80)
    ax.set_xlabel("Chronological Bar Index (4H Bars, Zero Shuffling)")
    ax.set_title(
        f"Expanding Purged Walk-Forward Cross-Validation Timeline [{SYNTHETIC_LABEL}]",
        pad=12,
    )
    ax.grid(True, axis="x", alpha=0.8)

    patches = [
        mpatches.Patch(color="#2b5c8f", label="Expanding Train Window"),
        mpatches.Patch(color="#d97706", label="Purge + Embargo Gap (>= 16 Bars)"),
        mpatches.Patch(color="#1f7a53", label="Out-of-Sample (OOS) Test Window"),
    ]
    ax.legend(handles=patches, loc="lower left", ncol=3, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _format_markdown_table(df: pd.DataFrame) -> str:
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def generate_ml_report(
    report_path: Path | str = Path("reports/ml_ablation_summary.md"),
    figures_dir: Path | str = Path("reports/figures"),
    seed: int = 42,
) -> dict[str, Any]:
    """Run the purged walk-forward ML experiment and produce report + 3 PNG charts."""
    exp = run_meta_labeling_experiment(seed=seed)

    rep_path = Path(report_path)
    fig_dir = Path(figures_dir)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig1 = fig_dir / "ml_ab_equity_curves.png"
    fig2 = fig_dir / "feature_importance_oof.png"
    fig3 = fig_dir / "purged_cv_timeline.png"

    _plot_ab_equity_curves(exp["ab_curves"], exp["oof_events"], fig1)
    _plot_feature_importance_oof(exp["feature_importance_df"], fig2)
    _plot_purged_cv_timeline(exp["folds"], len(exp["ohlcv"]), fig3)

    ab_df = exp["ab_summary_df"]
    pretty_ab = _format_markdown_table(
        ab_df.assign(
            skip_rate_pct=lambda d: d["skip_rate_pct"].map(lambda v: f"{v:.1f}%"),
            final_equity_usd=lambda d: d["final_equity_usd"].map(lambda v: f"${v:,.2f}"),
            total_return_pct=lambda d: d["total_return_pct"].map(lambda v: f"{v:+.2f}%"),
            max_drawdown_pct=lambda d: d["max_drawdown_pct"].map(lambda v: f"{v:.2f}%"),
            sharpe_ratio=lambda d: d["sharpe_ratio"].map(lambda v: f"{v:.2f}"),
            win_rate_pct=lambda d: d["win_rate_pct"].map(lambda v: f"{v:.1f}%"),
            profit_factor=lambda d: d["profit_factor"].map(lambda v: f"{v:.2f}"),
            avg_net_ret_bps=lambda d: d["avg_net_ret_bps"].map(lambda v: f"{v:+.1f}"),
            total_fees_usd=lambda d: d["total_fees_usd"].map(lambda v: f"${v:,.2f}"),
        ).rename(
            columns={
                "strategy": "Strategy",
                "oos_events": "OOS Signals",
                "trades_taken": "Trades Taken",
                "skip_rate_pct": "Skip Rate",
                "final_equity_usd": "Final Equity",
                "total_return_pct": "Total Return",
                "max_drawdown_pct": "Max DD",
                "sharpe_ratio": "Sharpe",
                "win_rate_pct": "Win Rate",
                "profit_factor": "Profit Factor",
                "avg_net_ret_bps": "Avg Net (bps)",
                "total_fees_usd": "Total Fees",
            }
        )
    )

    fold_tbl = _format_markdown_table(
        exp["fold_metrics_df"].assign(
            fold_roc_auc=lambda d: d["fold_roc_auc"].map(lambda v: f"{v:.3f}")
        ).rename(
            columns={
                "fold_id": "Fold",
                "train_events": "Train Events",
                "purged_events": "Purged Events",
                "test_events": "OOS Test Events",
                "fold_roc_auc": "OOF ROC-AUC",
            }
        )
    )

    imp_tbl = _format_markdown_table(
        exp["feature_importance_df"].assign(
            mean_auc_drop=lambda d: d["mean_auc_drop"].map(lambda v: f"{v:+.4f}"),
            std_auc_drop=lambda d: d["std_auc_drop"].map(lambda v: f"{v:.4f}"),
        ).rename(
            columns={
                "rank": "Rank",
                "feature": "Causal Stationary Feature",
                "mean_auc_drop": "Mean OOF AUC Drop",
                "std_auc_drop": "Std Dev",
            }
        )
    )

    report_md = f"""# Purged Walk-Forward ML Meta-Labeling Ablation Report

> **Dataset Classification:** `{SYNTHETIC_LABEL}` (4,000-bar synthetic multi-regime 4H OHLCV)  
> **Educational & Portfolio Notice:** Strictly for quantitative research and engineering demonstration; contains zero live alpha signals or investment advice.

---

## 1. Out-of-Fold A/B Strategy Comparison (Post-10 bps Fee/Side)

All three strategies share the exact same primary 20-bar Donchian breakout signal and `{len(exp['oof_events'])}` strictly out-of-sample (OOS) events across `5` expanding purged folds (`20 bps` round-trip fee deducted on every executed trade).

{pretty_ab}

### Out-of-Fold Meta-Model Calibration Quality
- **Aggregate OOF ROC-AUC:** `{exp['oof_roc_auc']:.4f}`
- **Aggregate OOF Brier Score:** `{exp['oof_brier']:.4f}`
- **Filtered Precision (`p >= 0.55`):** `{exp['oof_precision_55_pct']:.1f}%`

![Meta-Labeling A/B Equity Curves](figures/ml_ab_equity_curves.png)

---

## 2. Out-of-Fold Permutation Feature Importance

All 6 model inputs are strictly backward-looking stationary ratios/oscillators (`FEATURE_COLUMNS`) with zero raw price levels.

{imp_tbl}

![Out-of-Fold Feature Importance](figures/feature_importance_oof.png)

---

## 3. Purged Walk-Forward Cross-Validation Audit

Each fold enforces an explicit **16-bar Purge + Embargo gap** (`12`-bar max holding horizon + `4`-bar embargo) between the latest training trade exit and the earliest OOS test signal, verified programmatically via `assert_zero_leakage`.

{fold_tbl}

![Purged Walk-Forward CV Timeline](figures/purged_cv_timeline.png)

---

## 4. Limitations & Assumptions

1. **Synthetic Multi-Regime Data:** Market bars are generated deterministically by `generate_multi_regime_ohlcv` (`SYNTHETIC_DEMO`). Real markets exhibit regime shifts and non-stationary liquidity shocks beyond two-state synthetic dynamics.
2. **Execution & Fee Model:** Assumes fixed `10 bps` per side linear transaction fees and non-overlapping single-position holding up to `12` bars.
3. **Educational Scope:** Intended strictly to demonstrate purged walk-forward CV, stationary meta-labeling, and zero-leakage validation practices.
"""

    rep_path.write_text(report_md, encoding="utf-8")

    return {
        "experiment": exp,
        "report_path": str(rep_path),
        "figures": [str(fig1), str(fig2), str(fig3)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run purged walk-forward ML meta-labeling ablation & report generator."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic dataset/model seed.")
    args = parser.parse_args()
    out = generate_ml_report(seed=args.seed)
    exp = out["experiment"]
    ab = exp["ab_summary_df"].set_index("strategy")
    print(
        f"ML Walk-Forward Complete | OOS_events={len(exp['oof_events'])} | "
        f"OOF_AUC={exp['oof_roc_auc']:.4f} | "
        f"Baseline Sharpe={ab.loc['Baseline (Pure Rule)', 'sharpe_ratio']:.2f} | "
        f"Meta-Filter Sharpe={ab.loc['Meta-Filter (p >= 0.55)', 'sharpe_ratio']:.2f} | "
        f"Dynamic Sharpe={ab.loc['Dynamic Sizing (0x/0.5x/1.0x)', 'sharpe_ratio']:.2f}"
    )


if __name__ == "__main__":
    main()

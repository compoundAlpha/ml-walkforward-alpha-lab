"""Expanding chronological Purged Walk-Forward CV splitter with purge & embargo gaps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSpec:
    """Audit record for one expanding walk-forward fold."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_indices: np.ndarray
    train_start_bar: int
    train_end_bar: int
    purge_start_bar: int
    purge_end_bar: int
    test_start_bar: int
    test_end_bar: int


class PurgedWalkForwardSplitter:
    """Chronological expanding walk-forward CV with explicit purge + embargo gap."""

    def __init__(
        self,
        n_splits: int = 5,
        min_train_fraction: float = 0.35,
        purge_bars: int = 12,
        embargo_bars: int = 4,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if not (0.1 <= min_train_fraction < 0.9):
            raise ValueError("min_train_fraction must lie in [0.1, 0.9).")
        if purge_bars < 1 or embargo_bars < 0:
            raise ValueError("purge_bars must be >= 1 and embargo_bars >= 0.")

        self.n_splits = n_splits
        self.min_train_fraction = min_train_fraction
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars

    def split(self, events_df: pd.DataFrame) -> list[FoldSpec]:
        """Generate expanding chronological folds with zero train/test label overlap."""
        required = {"signal_bar", "exit_bar"}
        missing = required - set(events_df.columns)
        if missing:
            raise ValueError(f"events_df missing required columns: {sorted(missing)}")

        n_events = len(events_df)
        if n_events < self.n_splits + 20:
            raise ValueError(f"Insufficient events ({n_events}) for {self.n_splits} splits.")

        if not events_df["signal_bar"].is_monotonic_increasing:
            raise ValueError("events_df must be sorted chronologically by signal_bar.")

        signal_bars = events_df["signal_bar"].to_numpy(dtype=np.int64)
        exit_bars = events_df["exit_bar"].to_numpy(dtype=np.int64)

        init_train_end = int(np.floor(n_events * self.min_train_fraction))
        oos_indices = np.arange(init_train_end, n_events, dtype=np.int64)
        test_chunks = np.array_split(oos_indices, self.n_splits)

        total_gap = self.purge_bars + self.embargo_bars
        folds: list[FoldSpec] = []

        for fold_num, test_idx in enumerate(test_chunks, start=1):
            if len(test_idx) == 0:
                continue
            test_start_pos = int(test_idx[0])
            test_start_bar = int(signal_bars[test_start_pos])
            test_end_bar = int(exit_bars[int(test_idx[-1])])

            candidate_train = np.arange(0, test_start_pos, dtype=np.int64)
            # Purge any training event whose holding period or signal enters [test_start_bar - total_gap, ...)
            keep_mask = (exit_bars[candidate_train] <= test_start_bar - total_gap) & (
                signal_bars[candidate_train] <= test_start_bar - total_gap
            )
            train_idx = candidate_train[keep_mask]
            purged_idx = candidate_train[~keep_mask]

            if len(train_idx) == 0:
                raise ValueError(
                    f"Fold {fold_num} has zero training events after {total_gap}-bar purge+embargo."
                )

            folds.append(
                FoldSpec(
                    fold_id=fold_num,
                    train_indices=train_idx,
                    test_indices=test_idx,
                    purged_indices=purged_idx,
                    train_start_bar=int(signal_bars[train_idx[0]]),
                    train_end_bar=int(exit_bars[train_idx[-1]]),
                    purge_start_bar=int(exit_bars[train_idx[-1]] + 1),
                    purge_end_bar=int(test_start_bar - 1),
                    test_start_bar=test_start_bar,
                    test_end_bar=test_end_bar,
                )
            )

        return folds


def assert_zero_leakage(
    events_df: pd.DataFrame,
    folds: list[FoldSpec],
    min_gap_bars: int,
) -> None:
    """Strictly verify zero train/test overlap, purge+embargo gap, and expanding history."""
    if not folds:
        raise ValueError("Folds list is empty.")

    signal_bars = events_df["signal_bar"].to_numpy(dtype=np.int64)
    exit_bars = events_df["exit_bar"].to_numpy(dtype=np.int64)

    prev_train_len = 0
    seen_test: set[int] = set()

    for fold in folds:
        train_set = set(int(i) for i in fold.train_indices)
        test_set = set(int(i) for i in fold.test_indices)

        if train_set & test_set:
            raise ValueError(f"Fold {fold.fold_id}: train and test indices overlap.")
        if seen_test & test_set:
            raise ValueError(f"Fold {fold.fold_id}: duplicate OOS test indices across folds.")
        seen_test.update(test_set)

        max_train_exit = int(np.max(exit_bars[fold.train_indices]))
        min_test_signal = int(np.min(signal_bars[fold.test_indices]))
        observed_gap = min_test_signal - max_train_exit

        if max_train_exit >= min_test_signal:
            raise ValueError(
                f"Fold {fold.fold_id}: label leakage detected "
                f"(max train exit_bar={max_train_exit} >= min test signal_bar={min_test_signal})."
            )
        if observed_gap < min_gap_bars:
            raise ValueError(
                f"Fold {fold.fold_id}: purge+embargo gap {observed_gap} < required {min_gap_bars}."
            )
        if len(fold.train_indices) <= prev_train_len:
            raise ValueError(
                f"Fold {fold.fold_id}: training set must expand chronologically "
                f"({len(fold.train_indices)} <= {prev_train_len})."
            )
        prev_train_len = len(fold.train_indices)

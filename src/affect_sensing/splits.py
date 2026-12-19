"""Leakage-free subject/speaker-grouped cross-validation utilities."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def assert_no_group_leakage(
    groups: np.ndarray | list[Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> None:
    """Raise AssertionError if any subject/group appears in both train and val."""
    groups_arr = np.asarray(groups)
    train_groups = set(groups_arr[train_idx].tolist())
    val_groups = set(groups_arr[val_idx].tolist())
    overlap = train_groups & val_groups
    if overlap:
        raise AssertionError(f"Group leakage detected across {len(overlap)} groups: {sorted(overlap)[:5]}")


def iter_group_folds(
    X: Any,
    y: np.ndarray | list[int],
    groups: np.ndarray | list[Any],
    n_splits: int = 5,
    stratified: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) folds guaranteed to have zero group overlap."""
    y_arr = np.asarray(y)
    groups_arr = np.asarray(groups)
    splitter = (
        StratifiedGroupKFold(n_splits=n_splits)
        if stratified
        else GroupKFold(n_splits=n_splits)
    )
    for train_idx, val_idx in splitter.split(X, y_arr, groups_arr):
        assert_no_group_leakage(groups_arr, train_idx, val_idx)
        yield train_idx, val_idx

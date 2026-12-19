"""Evaluation metrics: Macro-F1, OvR AUROC, and Expected Calibration Error."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over probability predictions."""
    y_true_arr = np.asarray(y_true)
    probs = np.asarray(y_prob, dtype=float)
    if probs.ndim == 1:
        confidences = np.maximum(probs, 1.0 - probs)
        preds = (probs >= 0.5).astype(int)
    else:
        confidences = probs.max(axis=1)
        preds = probs.argmax(axis=1)

    accuracies = (preds == y_true_arr).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_arr)
    if n == 0:
        return 0.0

    for low, high in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        in_bin = (confidences > low) & (confidences <= high) if low > 0 else (confidences >= low) & (confidences <= high)
        count = int(in_bin.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Return accuracy, macro-F1, OvR AUROC, and ECE for binary or multiclass outputs."""
    y_true_arr = np.asarray(y_true)
    probs = np.asarray(y_prob, dtype=float)
    preds = (probs >= 0.5).astype(int) if probs.ndim == 1 else probs.argmax(axis=1)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, preds)),
        "macro_f1": float(f1_score(y_true_arr, preds, average="macro", zero_division=0)),
        "ece": expected_calibration_error(y_true_arr, probs),
    }

    unique_classes = np.unique(y_true_arr)
    if len(unique_classes) == 2:
        pos_probs = probs if probs.ndim == 1 else probs[:, 1]
        metrics["auroc"] = float(roc_auc_score(y_true_arr, pos_probs))
    elif len(unique_classes) > 2 and probs.ndim == 2:
        metrics["auroc"] = float(roc_auc_score(y_true_arr, probs, multi_class="ovr", average="macro"))
    else:
        metrics["auroc"] = 0.0
    return metrics


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to probability predictions (T > 0)."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    t = max(float(temperature), 1e-3)
    scaled = np.power(p, 1.0 / t)
    if scaled.ndim == 1:
        return scaled / (scaled + np.power(1.0 - p, 1.0 / t))
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature_scaling(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Grid-search temperature T in [0.5, 3.0] minimizing ECE on validation probabilities."""
    best_t = 1.0
    best_ece = expected_calibration_error(y_true, probs)
    for t in np.linspace(0.5, 3.0, 51):
        cal_probs = apply_temperature_scaling(probs, float(t))
        ece = expected_calibration_error(y_true, cal_probs)
        if ece < best_ece:
            best_ece = ece
            best_t = float(t)
    return best_t, best_ece

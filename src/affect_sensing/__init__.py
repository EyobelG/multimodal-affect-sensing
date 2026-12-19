"""Multimodal affect and mental-health sensing research package."""

from affect_sensing.metrics import compute_classification_metrics, expected_calibration_error
from affect_sensing.splits import assert_no_group_leakage, iter_group_folds

__all__ = [
    "assert_no_group_leakage",
    "compute_classification_metrics",
    "expected_calibration_error",
    "iter_group_folds",
]

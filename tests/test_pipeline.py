"""Offline unit tests for leakage-free splits, metrics, text baseline, and multimodal fusion."""

from __future__ import annotations

import numpy as np
import pytest

from affect_sensing.fusion import evaluate_ensemble, run_ablation_cv
from affect_sensing.metrics import compute_classification_metrics, expected_calibration_error
from affect_sensing.splits import assert_no_group_leakage, iter_group_folds
from affect_sensing.text_baseline import evaluate_tfidf_cv


def test_group_leakage_guard_catches_overlap() -> None:
    groups = np.array(["s1", "s1", "s2", "s3"])
    with pytest.raises(AssertionError, match="Group leakage"):
        assert_no_group_leakage(groups, np.array([0, 2]), np.array([1, 3]))


def test_iter_group_folds_disjoint() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    y = np.array([0, 1] * 20)
    groups = np.repeat(np.arange(10), 4)
    folds = list(iter_group_folds(X, y, groups, n_splits=5))
    assert len(folds) == 5
    for tr, va in folds:
        assert set(groups[tr]).isdisjoint(set(groups[va]))


def test_expected_calibration_error_bounds() -> None:
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99]])
    ece = expected_calibration_error(y, perfect)
    assert 0.0 <= ece < 0.05
    metrics = compute_classification_metrics(y, perfect)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["auroc"] == 1.0


def test_tfidf_cv_baseline_runs_offline() -> None:
    texts = [
        "feeling hopeless and exhausted every morning",
        "very sad and anxious about everything today",
        "grateful and happy with supportive friends",
        "energized and calm after a good walk",
    ] * 10
    labels = [0, 0, 1, 1] * 10
    groups = np.repeat(np.arange(10), 4)
    res = evaluate_tfidf_cv(texts, labels, groups, n_splits=5)
    assert res["metrics"]["accuracy"] > 0.75
    assert res["oof_probs"].shape == (40, 2)


def test_multimodal_ablation_cv_shapes_and_signal() -> None:
    rng = np.random.default_rng(42)
    n = 60
    y = np.array([0, 1, 2] * 20)
    groups = np.repeat(np.arange(15), 4)
    text_emb = rng.normal(scale=0.3, size=(n, 16))
    audio_emb = rng.normal(scale=0.3, size=(n, 16))
    text_emb[np.arange(n), y] += 1.5
    audio_emb[np.arange(n), y + 3] += 1.2

    results = run_ablation_cv(text_emb, audio_emb, y, groups, n_splits=5)
    assert set(results.keys()) == {"text_only", "audio_only", "late_fusion_xgb", "joint_mlp"}
    for mode_metrics in results.values():
        assert mode_metrics["macro_f1"] > 0.6
        assert 0.0 <= mode_metrics["ece"] <= 1.0


def test_ensemble_comparison_runs_cleanly() -> None:
    rng = np.random.default_rng(7)
    n = 60
    y = np.array([0, 1, 2] * 20)
    groups = np.repeat(np.arange(15), 4)

    logits_a = rng.normal(scale=0.5, size=(n, 3))
    logits_b = rng.normal(scale=0.5, size=(n, 3))
    logits_a[np.arange(n), y] += 2.0
    logits_b[np.arange(n), y] += 1.4
    probs_a = np.exp(logits_a) / np.exp(logits_a).sum(axis=1, keepdims=True)
    probs_b = np.exp(logits_b) / np.exp(logits_b).sum(axis=1, keepdims=True)

    summary = evaluate_ensemble(y, probs_a, probs_b, groups, n_splits=5)
    assert set(summary.keys()) == {"tfidf_only", "deberta_only", "mean_blend", "blend_75_25", "stack_logreg", "stack_xgb"}
    assert summary["blend_75_25"]["auroc"] > 0.9

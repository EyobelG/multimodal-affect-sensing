"""Multimodal late-fusion (XGBoost) and joint-MLP models with ablation runner."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from xgboost.core import XGBoostError

from affect_sensing.metrics import compute_classification_metrics
from affect_sensing.splits import iter_group_folds


def _fit_predict_gbdt(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    n_classes: int,
    seed: int,
) -> np.ndarray:
    """Fit XGBoost on CPU and fall back to sklearn HistGradientBoosting on CUDA-driver errors."""
    try:
        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            tree_method="hist",
            n_jobs=1,
            device="cpu",
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        return clf.predict_proba(x_val)
    except XGBoostError:
        fallback = HistGradientBoostingClassifier(
            max_iter=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed,
        )
        fallback.fit(x_train, y_train)
        return fallback.predict_proba(x_val)


class JointFusionMLP(nn.Module):
    """Two-layer MLP fusing concatenated text and audio embeddings."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_joint_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    num_classes: int,
    epochs: int = 25,
    lr: float = 1e-3,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    model = JointFusionMLP(X_train.shape[1], num_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    x_v = torch.tensor(X_val, dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(x_t), y_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        return torch.softmax(model(x_v), dim=-1).numpy()


def run_ablation_cv(
    text_emb: np.ndarray,
    audio_emb: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Run leakage-free group CV comparing text-only, audio-only, XGBoost fusion, and MLP fusion."""
    y_arr = np.asarray(labels)
    n_classes = int(len(np.unique(y_arr)))
    joint_emb = np.hstack([text_emb, audio_emb])

    oof: dict[str, np.ndarray] = {
        "text_only": np.zeros((len(y_arr), n_classes), dtype=float),
        "audio_only": np.zeros((len(y_arr), n_classes), dtype=float),
        "late_fusion_xgb": np.zeros((len(y_arr), n_classes), dtype=float),
        "joint_mlp": np.zeros((len(y_arr), n_classes), dtype=float),
    }

    for train_idx, val_idx in iter_group_folds(joint_emb, y_arr, groups, n_splits=n_splits):
        # Text-only linear probe
        clf_t = LogisticRegression(max_iter=1000, random_state=seed)
        clf_t.fit(text_emb[train_idx], y_arr[train_idx])
        oof["text_only"][val_idx] = clf_t.predict_proba(text_emb[val_idx])

        # Audio-only linear probe
        clf_a = LogisticRegression(max_iter=1000, random_state=seed)
        clf_a.fit(audio_emb[train_idx], y_arr[train_idx])
        oof["audio_only"][val_idx] = clf_a.predict_proba(audio_emb[val_idx])

        # Late fusion (XGBoost over concatenated modality features, with CPU HistGB fallback)
        oof["late_fusion_xgb"][val_idx] = _fit_predict_gbdt(
            joint_emb[train_idx],
            y_arr[train_idx],
            joint_emb[val_idx],
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            n_classes=n_classes,
            seed=seed,
        )

        # Joint MLP
        oof["joint_mlp"][val_idx] = _train_joint_mlp(
            joint_emb[train_idx],
            y_arr[train_idx],
            joint_emb[val_idx],
            num_classes=n_classes,
            seed=seed,
        )

    return {name: compute_classification_metrics(y_arr, probs) for name, probs in oof.items()}


def blend_probabilities(
    probs_list: list[np.ndarray] | np.ndarray,
    probs_b: np.ndarray | None = None,
    weight_a: float = 0.75,
) -> np.ndarray:
    """Blend two or more probability matrices (equal average for list, or weighted for pair)."""
    if probs_b is not None:
        if not 0.0 <= weight_a <= 1.0:
            raise ValueError("weight_a must be between 0.0 and 1.0")
        blended = weight_a * np.asarray(probs_list, dtype=float) + (1.0 - weight_a) * np.asarray(probs_b, dtype=float)
    else:
        matrices = [np.asarray(p, dtype=float) for p in probs_list]
        if not matrices:
            raise ValueError("probs_list must not be empty")
        blended = sum(matrices) / len(matrices)
    row_sums = blended.sum(axis=1, keepdims=True)
    return np.divide(blended, row_sums, out=blended, where=row_sums > 0)


def evaluate_multi_model_ensemble(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compare individual models against mean blend and stacked LogReg/XGBoost ensembles."""
    y_arr = np.asarray(y_true)
    n_classes = int(len(np.unique(y_arr)))
    finite_models: dict[str, np.ndarray] = {}
    skipped: list[str] = []
    for name, probs in model_probs.items():
        arr = np.asarray(probs, dtype=float)
        if np.all(np.isfinite(arr)):
            finite_models[name] = arr
        else:
            skipped.append(name)

    if not finite_models:
        raise ValueError("All models produced non-finite probabilities")

    ordered_probs = list(finite_models.values())
    stacked_features = np.hstack(ordered_probs)

    oof_logreg = np.zeros((len(y_arr), n_classes), dtype=float)
    oof_xgb = np.zeros((len(y_arr), n_classes), dtype=float)

    for train_idx, val_idx in iter_group_folds(stacked_features, y_arr, groups, n_splits=n_splits):
        meta_lr = LogisticRegression(max_iter=1000, random_state=seed)
        meta_lr.fit(stacked_features[train_idx], y_arr[train_idx])
        oof_logreg[val_idx] = meta_lr.predict_proba(stacked_features[val_idx])

        oof_xgb[val_idx] = _fit_predict_gbdt(
            stacked_features[train_idx],
            y_arr[train_idx],
            stacked_features[val_idx],
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08,
            n_classes=n_classes,
            seed=seed,
        )

    results = {name: compute_classification_metrics(y_arr, probs) for name, probs in finite_models.items()}
    for name in skipped:
        results[name] = {"error": "non_finite_probs"}  # type: ignore[assignment]
    results["mean_blend"] = compute_classification_metrics(y_arr, blend_probabilities(ordered_probs))
    results["stack_logreg"] = compute_classification_metrics(y_arr, oof_logreg)
    results["stack_xgb"] = compute_classification_metrics(y_arr, oof_xgb)
    return results


def evaluate_ensemble(
    y_true: np.ndarray,
    probs_deberta: np.ndarray,
    probs_tfidf: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Backward-compatible wrapper comparing TF-IDF, DeBERTa, blend, and stacked ensembles."""
    res = evaluate_multi_model_ensemble(
        y_true,
        {"tfidf_only": probs_tfidf, "deberta_only": probs_deberta},
        groups=groups,
        n_splits=n_splits,
        seed=seed,
    )
    res["blend_75_25"] = compute_classification_metrics(
        np.asarray(y_true),
        blend_probabilities(probs_deberta, probs_tfidf, 0.75),
    )
    return res

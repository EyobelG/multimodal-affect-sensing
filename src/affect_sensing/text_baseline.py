"""TF-IDF + L2 Logistic Regression baseline with group-aware cross-validation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from affect_sensing.metrics import compute_classification_metrics
from affect_sensing.splits import iter_group_folds


def build_tfidf_pipeline(c_reg: float = 1.0, max_features: int = 20_000) -> Pipeline:
    """Create a TF-IDF (1-2 gram) + L2 Logistic Regression pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features, sublinear_tf=True)),
            ("clf", LogisticRegression(C=c_reg, max_iter=1000)),
        ]
    )


def evaluate_tfidf_cv(
    texts: list[str],
    labels: list[int] | np.ndarray,
    groups: list[Any] | np.ndarray,
    n_splits: int = 5,
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Run leakage-free group CV for the TF-IDF baseline and return metrics + OOF probs."""
    y_arr = np.asarray(labels)
    n_classes = int(len(np.unique(y_arr)))
    oof_probs = np.zeros((len(texts), n_classes), dtype=float)
    text_arr = np.asarray(texts, dtype=object)

    for train_idx, val_idx in iter_group_folds(text_arr, y_arr, groups, n_splits=n_splits):
        pipe = build_tfidf_pipeline(c_reg=c_reg)
        pipe.fit(text_arr[train_idx].tolist(), y_arr[train_idx])
        oof_probs[val_idx] = pipe.predict_proba(text_arr[val_idx].tolist())

    metrics = compute_classification_metrics(y_arr, oof_probs)
    return {"metrics": metrics, "oof_probs": oof_probs}

"""Train and calibrate a real dair-ai/emotion TF-IDF + LogisticRegression artifact for the UI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from datasets import load_dataset
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from affect_sensing.metrics import (  # noqa: E402
    apply_temperature_scaling,
    compute_classification_metrics,
    fit_temperature_scaling,
)
from affect_sensing.text_baseline import build_tfidf_pipeline  # noqa: E402


def main() -> None:
    ds = load_dataset("dair-ai/emotion")
    train_texts = list(ds["train"]["text"])
    train_labels = np.asarray(ds["train"]["label"])
    val_texts = list(ds["validation"]["text"])
    val_labels = np.asarray(ds["validation"]["label"])

    pipe = build_tfidf_pipeline(c_reg=2.0)
    pipe.fit(train_texts, train_labels)

    raw_probs = pipe.predict_proba(val_texts)
    raw_metrics = compute_classification_metrics(val_labels, raw_probs)
    best_t, best_ece = fit_temperature_scaling(val_labels, raw_probs)
    cal_probs = apply_temperature_scaling(raw_probs, best_t)
    cal_metrics = compute_classification_metrics(val_labels, cal_probs)
    preds = cal_probs.argmax(axis=1)
    cm = confusion_matrix(val_labels, preds).tolist()

    out_dir = ROOT / "app" / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "temperature": best_t}, out_dir / "emotion_tfidf.joblib")

    summary = {
        "dataset": "dair-ai/emotion",
        "labels": ["sadness", "joy", "love", "anger", "fear", "surprise"],
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
        "temperature": round(best_t, 3),
        "raw_metrics": raw_metrics,
        "calibrated_metrics": cal_metrics,
        "confusion_matrix": cm,
    }
    (out_dir / "emotion_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Train diverse models (DeBERTa-v3, RoBERTa, ELECTRA, TF-IDF) and evaluate ensembles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from affect_sensing.fusion import evaluate_multi_model_ensemble  # noqa: E402
from affect_sensing.text_baseline import build_tfidf_pipeline  # noqa: E402
from affect_sensing.text_transformer import train_text_transformer  # noqa: E402

DEFAULT_MODELS = [
    "microsoft/deberta-v3-base",
    "roberta-base",
    "google/electra-base-discriminator",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-architecture transformer + TF-IDF ensemble.")
    parser.add_argument("--dataset", default="dair-ai/emotion")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=16000)
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset)
    train_split = ds["train"].select(range(min(args.max_samples, len(ds["train"]))))
    val_split = ds["validation"]

    train_texts = list(train_split["text"])
    train_labels = list(train_split["label"])
    val_texts = list(val_split["text"])
    val_labels = np.asarray(val_split["label"])
    num_labels = len(set(train_labels))

    model_probs: dict[str, np.ndarray] = {}

    tfidf = build_tfidf_pipeline(c_reg=2.0)
    tfidf.fit(train_texts, train_labels)
    model_probs["tfidf_logreg"] = tfidf.predict_proba(val_texts)

    for model_name in args.models:
        res = train_text_transformer(
            train_texts,
            train_labels,
            val_texts,
            val_labels.tolist(),
            model_name=model_name,
            num_labels=num_labels,
            epochs=args.epochs,
        )
        model_probs[model_name] = res["val_probs"]

    groups = np.arange(len(val_labels)) // 4
    comparison = evaluate_multi_model_ensemble(val_labels, model_probs, groups=groups, n_splits=5)
    print(json.dumps({"dataset": args.dataset, "models": args.models, "results": comparison}, indent=2))


if __name__ == "__main__":
    main()

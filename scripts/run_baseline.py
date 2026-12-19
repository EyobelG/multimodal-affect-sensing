"""Run the TF-IDF text baseline on a free Hugging Face dataset (e.g. dair-ai/emotion)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from affect_sensing.text_baseline import evaluate_tfidf_cv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-free TF-IDF baseline on Hugging Face text data.")
    parser.add_argument("--dataset", default="dair-ai/emotion", help="Free Hugging Face dataset id")
    parser.add_argument("--max-samples", type=int, default=2000, help="Number of training rows to sample")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of group CV folds")
    args = parser.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split="train")
    subset = ds.select(range(min(args.max_samples, len(ds))))
    texts = list(subset["text"])
    labels = list(subset["label"])
    # Assign deterministic pseudo-speaker IDs when dataset has no speaker column
    groups = np.arange(len(texts)) // 4

    result = evaluate_tfidf_cv(texts, labels, groups, n_splits=args.n_splits)
    print(json.dumps({"dataset": args.dataset, "samples": len(texts), **result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()

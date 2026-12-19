"""Transformer text encoder & sequence classifier (DeBERTa-v3 / DistilBERT)."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TextClassificationDataset(Dataset):
    """Tokenized text dataset for PyTorch sequence classification."""

    def __init__(self, encodings: dict[str, torch.Tensor], labels: list[int] | np.ndarray) -> None:
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_text_transformer(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    model_name: str = "microsoft/deberta-v3-base",
    num_labels: int = 6,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = 256,
) -> dict[str, Any]:
    """Fine-tune a Hugging Face sequence classifier and return validation probabilities."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fast = "deberta" not in model_name.lower()
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels).to(device)

    train_enc = tokenizer([str(t) for t in train_texts], truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    val_enc = tokenizer([str(t) for t in val_texts], truncation=True, padding=True, max_length=max_length, return_tensors="pt")

    train_loader = DataLoader(TextClassificationDataset(train_enc, train_labels), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TextClassificationDataset(val_enc, val_labels), batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, len(train_loader) * epochs)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps)

    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            inputs = {k: v.to(device) for k, v in batch.items()}
            loss = model(**inputs).loss
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in val_loader:
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**inputs).logits
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())

    return {"val_probs": np.vstack(probs_list), "device": str(device)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3 on a Hugging Face text dataset.")
    parser.add_argument("--dataset", default="dair-ai/emotion")
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=2000)
    args = parser.parse_args()

    from datasets import load_dataset

    from affect_sensing.metrics import compute_classification_metrics

    ds = load_dataset(args.dataset)
    train_split = ds["train"].select(range(min(args.max_samples, len(ds["train"]))))
    val_split = ds["validation"].select(range(min(args.max_samples // 4, len(ds["validation"]))))
    num_labels = len(set(train_split["label"]))

    res = train_text_transformer(
        list(train_split["text"]),
        list(train_split["label"]),
        list(val_split["text"]),
        list(val_split["label"]),
        model_name=args.model,
        num_labels=num_labels,
        epochs=args.epochs,
    )
    metrics = compute_classification_metrics(np.asarray(val_split["label"]), res["val_probs"])
    print(f"Model={args.model} Device={res['device']} Metrics={metrics}")


if __name__ == "__main__":
    main()

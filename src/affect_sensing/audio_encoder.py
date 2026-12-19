"""Frozen audio embedding extractor using wav2vec 2.0 or Whisper."""

from __future__ import annotations

import numpy as np
import torch


def extract_audio_embeddings(
    waveforms: list[np.ndarray],
    sampling_rate: int = 16_000,
    model_name: str = "facebook/wav2vec2-base",
    batch_size: int = 8,
) -> np.ndarray:
    """Extract mean-pooled L2-normalized embeddings from a frozen speech encoder."""
    from transformers import AutoFeatureExtractor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    all_embs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(waveforms), batch_size):
            batch_waves = waveforms[start : start + batch_size]
            inputs = extractor(
                batch_waves,
                sampling_rate=sampling_rate,
                padding=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state
            pooled = hidden.mean(dim=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            all_embs.append(pooled.cpu().numpy())

    return np.vstack(all_embs)

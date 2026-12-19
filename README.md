# Multimodal Affect & Mental-Health Sensing

A leakage-free research pipeline for **text, audio, and multimodal affect/symptom classification** using free, ungated **Hugging Face** datasets (`dair-ai/emotion`, `google/go_emotions`, or local DAIC-WOZ/E-DAIC when approved).

## Architecture

```text
  Text Transcript ──▶ DeBERTa-v3 / TF-IDF ──┐
                                            ├──▶ Late Fusion (XGBoost / LogReg) or Joint MLP ──▶ Calibrated Predictions
  Audio Waveform  ──▶ wav2vec2 / Whisper ───┘
```

### Key Methodological Guards
- **Zero-leakage subject/speaker splits:** `StratifiedGroupKFold` (or `GroupKFold`) enforced with an explicit train/val group-disjoint assertion.
- **Calibration & ablation:** Reports Macro-F1, OvR AUROC, and **Expected Calibration Error (ECE)** across `Text-only`, `Audio-only`, `Late Fusion (XGBoost)`, and `Joint MLP`.
- **Non-diagnostic framing:** Built strictly for academic/research benchmarking, not clinical diagnosis.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run unit tests (offline, fast)
pytest -v

# 2. Run TF-IDF baseline on free Hugging Face dataset (dair-ai/emotion)
python scripts/run_baseline.py --dataset dair-ai/emotion --max-samples 2000

# 3. Fine-tune DeBERTa-v3 on GPU / Tufts HPC
python -m affect_sensing.text_transformer --dataset dair-ai/emotion --model microsoft/deberta-v3-base --epochs 3
```

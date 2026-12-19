# Multimodal Affect & Mental-Health Sensing

**Live Studio:** [https://multimodal-affect-sensing.onrender.com/](https://multimodal-affect-sensing.onrender.com/) · **About & Vision:** [`/about`](https://multimodal-affect-sensing.onrender.com/about)

A leakage-free research pipeline and interactive studio for **text, audio, and multimodal affect classification** using `dair-ai/emotion`, `google/go_emotions`, `AbstractTTS/CREMA-D` (91 speakers), `ajyy/MELD_audio`, or local `DAIC-WOZ`/`E-DAIC`.

## Architecture

```text
  Text Transcript ──▶ DeBERTa-v3 / TF-IDF ──┐
                                            ├──▶ Late Fusion (XGBoost / LogReg) or Joint MLP ──▶ Temperature-Calibrated Predictions
  Audio Waveform  ──▶ wav2vec2 / Whisper ───┘                                                       (Macro-F1, OvR AUROC, ECE)
```

### Key Methodological & Engineering Guards
- **Zero-leakage subject/speaker splits:** `StratifiedGroupKFold` / `GroupKFold` enforced with `assert_no_group_leakage()` (`src/affect_sensing/splits.py`).
- **Calibration & abstention:** Post-hoc temperature scaling (`fit_temperature_scaling`), 6&times;6 confusion matrix, and modality-disagreement gating (`compute_modality_disagreement`).
- **On-device privacy mode:** Client-side in-browser affect scoring (`On-Device (0B sent)`) and zero raw audio persistence.
- **Human-in-the-loop reflection:** Longitudinal within-person z-score baseline, adaptive non-diagnostic journaling prompts, and 1-click Markdown clinician summary export.
- **Live Voice & Tone (`Gemini Live API`):** Real-time 16kHz PCM mic streaming + 24kHz audio response + acoustic prosody telemetry (`RMS dB`, `energy_std`, `ZCR`).

## Verified Benchmark Results (`dair-ai/emotion`, 16,000 train / 2,000 validation)

| Model | Accuracy | Macro-F1 | OvR AUROC | ECE (&darr; better) |
|---|---|---|---|---|
| `TF-IDF + LogReg (raw)` | 0.8655 | 0.8192 | 0.9873 | 0.2066 |
| `TF-IDF + LogReg (Temperature Scaled, T=0.5)` | 0.8655 | 0.8192 | 0.9867 | **0.0201** |

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Run unit tests
PYTHONPATH=src pytest -v

# 2. Run the interactive research studio locally
PYTHONPATH=src uvicorn app.server:app --host 127.0.0.1 --port 8765

# 3. Run speaker-disjoint CREMA-D (91 speakers) or Tufts HPC multi-transformer ensemble
python3 scripts/run_crema_d_benchmark.py --dataset AbstractTTS/CREMA-D --max-samples 1500
sbatch scripts/submit_tufts_hpc.sh
```

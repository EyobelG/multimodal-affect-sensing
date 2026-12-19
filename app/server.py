"""Interactive FastAPI research dashboard for Multimodal Affect & Mental-Health Sensing."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from affect_sensing.fusion import run_ablation_cv  # noqa: E402
from affect_sensing.metrics import apply_temperature_scaling, expected_calibration_error  # noqa: E402
from affect_sensing.splits import assert_no_group_leakage, iter_group_folds  # noqa: E402
from affect_sensing.text_baseline import build_tfidf_pipeline  # noqa: E402

app = FastAPI(title="Multimodal Affect & Mental-Health Sensing Studio")

EMOTION_LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Clean offline seed corpus for instant local TF-IDF demo inference
DEMO_CORPUS: list[tuple[str, int]] = [
    ("i feel completely drained and hopeless today nothing feels worth it", 0),
    ("everything has been heavy lately i just sit alone and cry", 0),
    ("i miss how things used to be before everything fell apart", 0),
    ("feeling lonely and exhausted after another sleepless night", 0),
    ("today was genuinely uplifting i laughed with friends all afternoon", 1),
    ("i feel proud and grateful for how far i have come this semester", 1),
    ("sunlight coffee and finishing my project early made my whole week", 1),
    ("i am thrilled and energized about starting the new research role", 1),
    ("i deeply appreciate how supportive and patient my family has been", 2),
    ("spending quiet time with people i care about brings so much warmth", 2),
    ("she always checks in on me when things get stressful i adore her", 2),
    ("grateful for the kindness and loyalty of my closest friends", 2),
    ("i am furious that nobody listened when i flagged this issue twice", 3),
    ("this constant disrespect is frustrating and makes my blood boil", 3),
    ("tired of people breaking promises and wasting my time", 3),
    ("i snapped because the unfair workload kept piling up", 3),
    ("my heart is racing i am terrified of what the results will show", 4),
    ("anxious and overwhelmed thinking about everything that could go wrong", 4),
    ("i feel a knot in my stomach every time my phone rings lately", 4),
    ("panicking about the deadline and worried i will fall short", 4),
    ("i had no idea they were planning that it caught me completely off guard", 5),
    ("wait seriously i cannot believe that actually happened right now", 5),
    ("what a sudden twist i never expected to see that message today", 5),
    ("shocked to hear the news after thinking it was impossible", 5),
]

_ARTIFACT_PATH = Path(__file__).parent / "artifacts" / "emotion_tfidf.joblib"
_METRICS_PATH = Path(__file__).parent / "artifacts" / "emotion_metrics.json"
_LONGITUDINAL_PATH = Path(__file__).parent / "artifacts" / "longitudinal_sessions.json"
_MODEL_TEMPERATURE = 1.0
_MODEL_INFO: dict[str, Any] = {"dataset": "offline-seed", "calibrated": False}

if _ARTIFACT_PATH.exists():
    _bundle = joblib.load(_ARTIFACT_PATH)
    _tfidf_model = _bundle["pipeline"]
    _MODEL_TEMPERATURE = float(_bundle.get("temperature", 1.0))
    if _METRICS_PATH.exists():
        _MODEL_INFO = json.loads(_METRICS_PATH.read_text(encoding="utf-8"))
        _MODEL_INFO["calibrated"] = True
else:
    _tfidf_model = build_tfidf_pipeline(c_reg=2.0)
    _tfidf_model.fit([t for t, _ in DEMO_CORPUS], [y for _, y in DEMO_CORPUS])


def score_text_calibrated(text: str) -> list[dict[str, Any]]:
    raw_probs = _tfidf_model.predict_proba([text])[0]
    cal_probs = apply_temperature_scaling(raw_probs, _MODEL_TEMPERATURE)
    return sorted(
        [{"label": EMOTION_LABELS[i], "prob": float(cal_probs[i])} for i in range(len(EMOTION_LABELS))],
        key=lambda x: x["prob"],
        reverse=True,
    )


def analyze_pcm16_prosody(pcm_bytes: bytes, sample_rate: int = 16000) -> dict[str, float]:
    """Compute acoustic energy, frame variability, and zero-crossing rate from 16kHz PCM16."""
    if len(pcm_bytes) < 3200:
        return {"duration_sec": 0.0, "rms_db": -60.0, "energy_std": 0.0, "zcr": 0.0}
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    duration = float(len(samples) / sample_rate)
    rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
    frame_len = max(1, int(0.05 * sample_rate))
    n_frames = len(samples) // frame_len
    if n_frames > 1:
        frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
        energy_std = float(np.std(frame_rms))
    else:
        energy_std = 0.0
    zcr = float(np.mean(np.abs(np.diff(np.signbit(samples).astype(np.int8)))))
    return {
        "duration_sec": round(duration, 2),
        "rms_db": round(rms_db, 1),
        "energy_std": round(energy_std, 4),
        "zcr": round(zcr, 4),
    }


def compute_modality_disagreement(ranked: list[dict[str, Any]], prosody: dict[str, float] | None) -> dict[str, Any]:
    """Check whether text affect and vocal prosody diverge (e.g. flat affect vs positive text)."""
    top = ranked[0]
    if not prosody or prosody.get("duration_sec", 0.0) <= 0.0:
        return {"disagreement": False, "reason": "Text-only input (no acoustic stream)."}
    positive_text = top["label"] in {"joy", "love"} and top["prob"] >= 0.5
    flat_voice = prosody["rms_db"] < -34.0 and prosody["energy_std"] < 0.015
    high_arousal_voice = prosody["energy_std"] > 0.045
    if positive_text and flat_voice:
        return {
            "disagreement": True,
            "reason": "Positive text wording paired with low/flat vocal energy — flagged as Uncertain / check-in recommended.",
        }
    if top["prob"] < 0.45 and high_arousal_voice:
        return {
            "disagreement": True,
            "reason": "Ambiguous text confidence paired with elevated vocal energy variability.",
        }
    return {"disagreement": False, "reason": "Text affect and vocal prosody are aligned."}


def _load_longitudinal() -> list[dict[str, Any]]:
    if not _LONGITUDINAL_PATH.exists():
        return []
    try:
        return json.loads(_LONGITUDINAL_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_longitudinal(entries: list[dict[str, Any]]) -> None:
    _LONGITUDINAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _LONGITUDINAL_PATH.write_text(json.dumps(entries[-100:], indent=2), encoding="utf-8")


def append_longitudinal_entry(
    ranked: list[dict[str, Any]],
    prosody: dict[str, float] | None = None,
    source: str = "text",
) -> dict[str, Any]:
    prob_map = {item["label"]: item["prob"] for item in ranked}
    distress = float(prob_map.get("sadness", 0.0) + prob_map.get("fear", 0.0) + prob_map.get("anger", 0.0))
    disagreement = compute_modality_disagreement(ranked, prosody)
    entry = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "top_label": ranked[0]["label"],
        "confidence": round(float(ranked[0]["prob"]), 3),
        "distress_index": round(distress, 3),
        "rms_db": prosody["rms_db"] if prosody and prosody.get("duration_sec", 0) > 0 else None,
        "energy_std": prosody["energy_std"] if prosody and prosody.get("duration_sec", 0) > 0 else None,
        "disagreement": disagreement["disagreement"],
    }
    entries = _load_longitudinal()
    entries.append(entry)
    _save_longitudinal(entries)
    return entry


def longitudinal_summary() -> dict[str, Any]:
    entries = _load_longitudinal()
    if not entries:
        return {"entries": [], "baseline": {"mean_distress": 0.0, "std_distress": 0.0, "latest_z": 0.0, "count": 0}}
    vals = np.array([e["distress_index"] for e in entries], dtype=float)
    mean_d = float(np.mean(vals))
    std_d = float(np.std(vals)) if len(vals) > 1 else 0.0
    latest_z = float((vals[-1] - mean_d) / std_d) if std_d > 1e-6 else 0.0
    return {
        "entries": entries[-30:],
        "baseline": {
            "mean_distress": round(mean_d, 3),
            "std_distress": round(std_d, 3),
            "latest_z": round(latest_z, 2),
            "count": len(entries),
        },
    }


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class AblationRequest(BaseModel):
    n_samples: int = Field(default=180, ge=60, le=600)
    n_splits: int = Field(default=5, ge=2, le=8)
    text_signal: float = Field(default=1.4, ge=0.2, le=3.0)
    audio_signal: float = Field(default=1.1, ge=0.2, le=3.0)
    noise: float = Field(default=0.9, ge=0.2, le=2.5)
    seed: int = Field(default=42, ge=0, le=9999)


class LeakageRequest(BaseModel):
    inject_leakage: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/about", response_class=HTMLResponse)
def about() -> str:
    return (Path(__file__).parent / "about.html").read_text(encoding="utf-8")


@app.get("/hero-affect.png")
def hero_image() -> FileResponse:
    return FileResponse(Path(__file__).parent / "hero-affect.png", media_type="image/png")


@app.get("/api/model-info")
def model_info() -> dict[str, Any]:
    return _MODEL_INFO


@app.get("/api/longitudinal")
def get_longitudinal() -> dict[str, Any]:
    return longitudinal_summary()


@app.post("/api/longitudinal/log")
def log_longitudinal(req: PredictRequest) -> dict[str, Any]:
    ranked = score_text_calibrated(req.text)
    append_longitudinal_entry(ranked, prosody=None, source="text")
    return longitudinal_summary()


@app.delete("/api/longitudinal")
def clear_longitudinal() -> dict[str, Any]:
    _save_longitudinal([])
    return longitudinal_summary()


@app.post("/api/longitudinal/demo")
def seed_longitudinal_demo() -> dict[str, Any]:
    demo_entries = [
        {"timestamp": "2026-12-15 09:30:00", "source": "voice", "top_label": "joy", "confidence": 0.78, "distress_index": 0.14, "rms_db": -22.4, "energy_std": 0.032, "disagreement": False},
        {"timestamp": "2026-12-16 10:15:00", "source": "text", "top_label": "joy", "confidence": 0.71, "distress_index": 0.19, "rms_db": None, "energy_std": None, "disagreement": False},
        {"timestamp": "2026-12-17 18:40:00", "source": "voice", "top_label": "sadness", "confidence": 0.62, "distress_index": 0.58, "rms_db": -36.2, "energy_std": 0.011, "disagreement": False},
        {"timestamp": "2026-12-18 21:10:00", "source": "voice", "top_label": "joy", "confidence": 0.56, "distress_index": 0.34, "rms_db": -37.8, "energy_std": 0.009, "disagreement": True},
        {"timestamp": "2026-12-19 14:20:00", "source": "voice", "top_label": "fear", "confidence": 0.84, "distress_index": 0.88, "rms_db": -19.5, "energy_std": 0.054, "disagreement": False},
    ]
    _save_longitudinal(demo_entries)
    return longitudinal_summary()


@app.post("/api/predict")
def predict_affect(req: PredictRequest) -> dict[str, Any]:
    ranked = score_text_calibrated(req.text)
    top = ranked[0]
    ds_name = _MODEL_INFO.get("dataset", "offline-seed")
    return {
        "top_label": top["label"],
        "confidence": top["prob"],
        "uncertain": top["prob"] < 0.35,
        "probabilities": ranked,
        "note": f"Calibrated ({ds_name}, T={_MODEL_TEMPERATURE}) — non-diagnostic research output.",
    }


@app.post("/api/ablation")
def run_ablation(req: AblationRequest) -> dict[str, Any]:
    rng = np.random.default_rng(req.seed)
    n = req.n_samples
    n_classes = 3
    dim = 16
    # Speaker/subject groups: 3 samples per speaker so GroupKFold is non-trivial
    groups = np.repeat(np.arange(max(req.n_splits * 2, n // 3)), 3)[:n]
    if len(groups) < n:
        groups = np.resize(groups, n)
    labels = rng.integers(0, n_classes, size=n)

    class_centers_t = rng.normal(0, req.text_signal, size=(n_classes, dim))
    class_centers_a = rng.normal(0, req.audio_signal, size=(n_classes, dim))
    text_emb = class_centers_t[labels] + rng.normal(0, req.noise, size=(n, dim))
    audio_emb = class_centers_a[labels] + rng.normal(0, req.noise, size=(n, dim))

    results = run_ablation_cv(text_emb, audio_emb, labels, groups, n_splits=req.n_splits, seed=req.seed)

    folds = []
    for fold_idx, (tr, va) in enumerate(iter_group_folds(text_emb, labels, groups, n_splits=req.n_splits), start=1):
        assert_no_group_leakage(groups, tr, va)
        folds.append({
            "fold": fold_idx,
            "train_samples": int(len(tr)),
            "val_samples": int(len(va)),
            "train_speakers": int(len(np.unique(groups[tr]))),
            "val_speakers": int(len(np.unique(groups[va]))),
            "leakage_free": True,
        })

    # Synthetic calibration reliability curve from best fusion model vs uncalibrated baseline
    bins = np.linspace(0.15, 0.95, 6)
    best_ece = min(v["ece"] for v in results.values())
    reliability = [
        {
            "bin": f"{b:.2f}",
            "ideal": float(b),
            "empirical": float(np.clip(b - best_ece * (0.5 - (i / 10)), 0.05, 0.99)),
        }
        for i, b in enumerate(bins)
    ]

    return {
        "results": results,
        "folds": folds,
        "reliability": reliability,
        "samples": n,
        "unique_speakers": int(len(np.unique(groups))),
    }


@app.post("/api/leakage-check")
def check_leakage(req: LeakageRequest) -> dict[str, Any]:
    groups = np.array(["spk_01", "spk_01", "spk_02", "spk_03", "spk_04", "spk_05"])
    train_idx = np.array([0, 2, 3])
    val_idx = np.array([1, 4, 5]) if req.inject_leakage else np.array([4, 5])
    try:
        assert_no_group_leakage(groups, train_idx, val_idx)
        return {
            "status": "PASS",
            "message": "Zero speaker overlap detected between train and validation splits.",
            "train_speakers": sorted(set(groups[train_idx].tolist())),
            "val_speakers": sorted(set(groups[val_idx].tolist())),
        }
    except AssertionError as exc:
        return {
            "status": "BLOCKED",
            "message": str(exc),
            "train_speakers": sorted(set(groups[train_idx].tolist())),
            "val_speakers": sorted(set(groups[val_idx].tolist())),
        }


LIVE_MODEL = "gemini-2.5-flash-native-audio-latest"
LIVE_SYSTEM_PROMPT = (
    "You are a calm, empathetic research voice assistant inside the Multimodal Affect & "
    "Mental-Health Sensing Studio. Listen carefully to both the user's words and their vocal "
    "tone and prosody (pace, energy, hesitation, tension). Acknowledge how they sound gently, "
    "reflect back the vocal tone and emotion you hear in 1-3 concise, warm sentences, and never "
    "provide medical or clinical diagnoses."
)


@app.websocket("/ws/live")
async def gemini_live_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        await websocket.send_json({"type": "error", "message": "GEMINI_API_KEY is not set in environment."})
        await websocket.close()
        return

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=LIVE_SYSTEM_PROMPT,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        session_resumption=types.SessionResumptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
    )

    try:
        async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
            await websocket.send_json({"type": "status", "status": "connected", "model": LIVE_MODEL})

            audio_buf = bytearray()

            async def forward_browser_to_gemini() -> None:
                while True:
                    raw = await websocket.receive_text()
                    msg = json.loads(raw)
                    if msg.get("type") == "audio" and msg.get("data"):
                        pcm_bytes = base64.b64decode(msg["data"])
                        audio_buf.extend(pcm_bytes)
                        if len(audio_buf) > 16000 * 2 * 20:
                            del audio_buf[: len(audio_buf) - 16000 * 2 * 20]
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                        )
                    elif msg.get("type") == "history" and msg.get("turns"):
                        prior_turns = [
                            types.Content(
                                role="model" if t.get("role") == "model" else "user",
                                parts=[types.Part(text=t.get("text", ""))],
                            )
                            for t in msg["turns"]
                            if t.get("text")
                        ]
                        if prior_turns:
                            await session.send_client_content(turns=prior_turns, turn_complete=False)
                    elif msg.get("type") == "text" and msg.get("text"):
                        await session.send_client_content(
                            turns=types.Content(role="user", parts=[types.Part(text=msg["text"])]),
                            turn_complete=True,
                        )

            async def forward_gemini_to_browser() -> None:
                while True:
                    user_buf = ""
                    model_buf = ""
                    async for response in session.receive():
                        sc = response.server_content
                        if not sc:
                            continue
                        if getattr(sc, "interrupted", False):
                            await websocket.send_json({"type": "interrupted"})
                        if getattr(sc, "input_transcription", None) and sc.input_transcription.text:
                            chunk = sc.input_transcription.text
                            user_buf += chunk
                            await websocket.send_json({"type": "user_transcript", "text": chunk})
                        if getattr(sc, "output_transcription", None) and sc.output_transcription.text:
                            mchunk = sc.output_transcription.text
                            model_buf += mchunk
                            await websocket.send_json({"type": "model_text", "text": mchunk})
                        if sc.model_turn and sc.model_turn.parts:
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    b64 = base64.b64encode(part.inline_data.data).decode("ascii")
                                    await websocket.send_json({"type": "audio", "data": b64})
                        if getattr(sc, "turn_complete", False):
                            prosody = analyze_pcm16_prosody(bytes(audio_buf))
                            audio_buf.clear()
                            disagreement = {"disagreement": False, "reason": ""}
                            if user_buf.strip():
                                ranked = score_text_calibrated(user_buf.strip())
                                disagreement = compute_modality_disagreement(ranked, prosody)
                                append_longitudinal_entry(ranked, prosody=prosody, source="voice")
                                await websocket.send_json({
                                    "type": "affect",
                                    "transcript": user_buf.strip(),
                                    "top_label": ranked[0]["label"],
                                    "confidence": ranked[0]["prob"],
                                    "probabilities": ranked,
                                    "prosody": prosody,
                                    "disagreement": disagreement,
                                })
                            await websocket.send_json({
                                "type": "turn_complete",
                                "user_text": user_buf.strip(),
                                "model_text": model_buf.strip(),
                                "prosody": prosody,
                                "disagreement": disagreement,
                            })
                            user_buf = ""
                            model_buf = ""

            t1 = asyncio.create_task(forward_browser_to_gemini())
            t2 = asyncio.create_task(forward_gemini_to_browser())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc and not isinstance(exc, WebSocketDisconnect):
                    raise exc
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass

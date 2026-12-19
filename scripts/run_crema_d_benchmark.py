"""Speaker-disjoint wav2vec2 benchmark on CREMA-D (91 speakers)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from affect_sensing.audio_encoder import extract_audio_embeddings  # noqa: E402
from affect_sensing.fusion import _fit_predict_gbdt  # noqa: E402
from affect_sensing.metrics import compute_classification_metrics, fit_temperature_scaling, apply_temperature_scaling  # noqa: E402
from affect_sensing.splits import assert_no_group_leakage, iter_group_folds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run speaker-disjoint wav2vec2 benchmark on CREMA-D.")
    parser.add_argument("--dataset", default="AbstractTTS/CREMA-D")
    parser.add_argument("--max-samples", type=int, default=1500)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--model", default="facebook/wav2vec2-base")
    args = parser.parse_args()

    ds = load_dataset(args.dataset, split="train")
    if args.max_samples and args.max_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(args.max_samples))

    waveforms = [np.asarray(x["array"], dtype=np.float32) for x in ds["audio"]]
    sample_rate = int(ds[0]["audio"]["sampling_rate"])
    labels_raw = list(ds["emotion"]) if "emotion" in ds.column_names else list(ds["label"])
    uniq = sorted(set(labels_raw))
    label_to_id = {lbl: idx for idx, lbl in enumerate(uniq)}
    labels = np.asarray([label_to_id[lbl] for lbl in labels_raw], dtype=int)

    if "speaker_id" in ds.column_names:
        groups = np.asarray(ds["speaker_id"])
    elif "file" in ds.column_names:
        groups = np.asarray([str(f).split("_")[0] for f in ds["file"]])
    else:
        groups = np.arange(len(labels)) // 5

    emb = extract_audio_embeddings(waveforms, sampling_rate=sample_rate, model_name=args.model)
    n_classes = len(uniq)
    oof_logreg = np.zeros((len(labels), n_classes), dtype=float)
    oof_xgb = np.zeros((len(labels), n_classes), dtype=float)

    for tr, va in iter_group_folds(emb, labels, groups, n_splits=args.n_splits):
        assert_no_group_leakage(groups, tr, va)
        lr = LogisticRegression(max_iter=1000, random_state=42)
        lr.fit(emb[tr], labels[tr])
        oof_logreg[va] = lr.predict_proba(emb[va])

        oof_xgb[va] = _fit_predict_gbdt(
            emb[tr],
            labels[tr],
            emb[va],
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            n_classes=n_classes,
            seed=42,
        )

    t_xgb, _ = fit_temperature_scaling(labels, oof_xgb)
    results = {
        "dataset": args.dataset,
        "samples": int(len(labels)),
        "unique_speakers": int(len(np.unique(groups))),
        "logreg": compute_classification_metrics(labels, oof_logreg),
        "xgb_raw": compute_classification_metrics(labels, oof_xgb),
        "xgb_calibrated": compute_classification_metrics(labels, apply_temperature_scaling(oof_xgb, t_xgb)),
        "temperature": round(t_xgb, 3),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .features import FEATURE_COLUMNS, build_features, summarize_risk
from .model import SolarFlareTemporalModel
from .preprocessing import load_any, align_xray_series


CLASS_NAMES = ["Quiet", "C-Class", "M-Class", "X-Class"]


def predict_with_model(features, model_path: str | Path | None = None, window_size: int = 120) -> dict:
    if features.empty or len(features) < 3:
        return summarize_risk(features)
    if model_path is None or not Path(model_path).exists():
        return summarize_risk(features)

    values = features[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True) + 1e-6
    window = (values[-min(window_size, len(values)) :] - mean) / std
    if len(window) < window_size:
        pad = np.repeat(window[:1], window_size - len(window), axis=0)
        window = np.vstack([pad, window])

    model = SolarFlareTemporalModel(input_size=len(FEATURE_COLUMNS))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(window[None, :, :], dtype=torch.float32))
        probs = torch.softmax(out["class_logits"], dim=-1).numpy()[0]
    likely_idx = int(np.argmax(probs))
    occurrence = float(out["occurrence"].item() * 100)
    return {
        "risk": "High Risk" if occurrence >= 68 else "Moderate Risk" if occurrence >= 38 else "Low Risk",
        "occurrence_probability": round(occurrence, 1),
        "likely_class": CLASS_NAMES[likely_idx],
        "confidence": round(float(probs[likely_idx] * 100), 1),
        "time_window": f"{max(0, int(out['time_to_flare'].item()))}-{max(1, int(out['time_to_flare'].item()) + 2)} min",
        "class_probabilities": {"C": round(float(probs[1] * 100), 1), "M": round(float(probs[2] * 100), 1), "X": round(float(probs[3] * 100), 1)},
    }


def infer_file(input_path: str | Path, model_path: str | Path | None = None) -> dict:
    aligned = align_xray_series(load_any(input_path))
    features = build_features(aligned)
    return predict_with_model(features, model_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    print(infer_file(args.input, args.model))


if __name__ == "__main__":
    main()


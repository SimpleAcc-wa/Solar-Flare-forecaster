from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

from .dataset import XrayWindowDataset
from .features import FEATURE_COLUMNS, build_features
from .model import SolarFlareTemporalModel
from .preprocessing import align_xray_series, load_any


def train(config_path: str | Path) -> Path:
    config = yaml.safe_load(Path(config_path).read_text())
    inputs = [Path(p) for p in config["data"].get("train_files", [])]
    series = []
    for path in inputs:
        if path.exists():
            series.extend(load_any(path))
    if not series:
        raise ValueError("No training files found. Add paths under data.train_files in configs/config.yaml.")

    features = build_features(align_xray_series(series))
    dataset = XrayWindowDataset(features, window_size=int(config["model"].get("window_size", 120)))
    if len(dataset) == 0:
        raise ValueError("Not enough time points to train. Upload longer lightcurves or lower window_size.")

    loader = DataLoader(dataset, batch_size=int(config["training"].get("batch_size", 16)), shuffle=True)
    model = SolarFlareTemporalModel(input_size=len(FEATURE_COLUMNS), hidden_size=int(config["model"].get("hidden_size", 64)))
    optim = torch.optim.AdamW(model.parameters(), lr=float(config["training"].get("learning_rate", 0.001)))
    bce = nn.BCELoss()
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    for _ in range(int(config["training"].get("epochs", 3))):
        model.train()
        for x, y in loader:
            out = model(x)
            loss = bce(out["occurrence"], y["occurrence"]) + ce(out["class_logits"], y["class"]) + 0.001 * mse(
                out["time_to_flare"], y["time_to_flare"]
            )
            optim.zero_grad()
            loss.backward()
            optim.step()

    output = Path(config["training"].get("output_model", "models/flare_model.pt"))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    print(f"Saved model to {train(args.config)}")


if __name__ == "__main__":
    main()

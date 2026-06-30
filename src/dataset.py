from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import FEATURE_COLUMNS, make_physics_labels


class XrayWindowDataset(Dataset):
    def __init__(self, feature_frame, window_size: int = 120):
        labeled = make_physics_labels(feature_frame)
        self.window_size = window_size
        values = labeled[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        mean = values.mean(axis=0, keepdims=True)
        std = values.std(axis=0, keepdims=True) + 1e-6
        self.values = (values - mean) / std
        self.occ = labeled["flare_occurrence"].to_numpy(dtype=np.float32)
        self.cls = labeled["flare_class"].to_numpy(dtype=np.int64)
        self.ttf = labeled["time_to_flare_min"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return max(0, len(self.values) - self.window_size)

    def __getitem__(self, idx: int):
        end = idx + self.window_size
        x = torch.tensor(self.values[idx:end], dtype=torch.float32)
        y_occ = torch.tensor(self.occ[end - 1], dtype=torch.float32)
        y_cls = torch.tensor(self.cls[end - 1], dtype=torch.long)
        y_ttf = torch.tensor(self.ttf[end - 1], dtype=torch.float32)
        return x, {"occurrence": y_occ, "class": y_cls, "time_to_flare": y_ttf}


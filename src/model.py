from __future__ import annotations

import torch
from torch import nn


class SolarFlareTemporalModel(nn.Module):
    """Compact attention-based time-series model inspired by temporal fusion blocks."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_classes: int = 4):
        super().__init__()
        self.proj = nn.Linear(input_size, hidden_size)
        self.encoder = nn.GRU(hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.attn = nn.MultiheadAttention(hidden_size * 2, num_heads=4, batch_first=True)
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.shared = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.ReLU(), nn.Dropout(0.1))
        self.occurrence = nn.Linear(hidden_size, 1)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.time_to_flare = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = torch.relu(self.proj(x))
        encoded, _ = self.encoder(z)
        attended, _ = self.attn(encoded, encoded, encoded)
        pooled = self.norm(encoded + attended).mean(dim=1)
        shared = self.shared(pooled)
        return {
            "occurrence": torch.sigmoid(self.occurrence(shared)).squeeze(-1),
            "class_logits": self.classifier(shared),
            "time_to_flare": torch.relu(self.time_to_flare(shared)).squeeze(-1),
        }


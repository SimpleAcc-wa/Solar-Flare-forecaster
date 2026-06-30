import torch

from src.features import FEATURE_COLUMNS
from src.model import SolarFlareTemporalModel


def test_model_outputs_valid_shapes():
    model = SolarFlareTemporalModel(input_size=len(FEATURE_COLUMNS))
    out = model(torch.zeros(2, 12, len(FEATURE_COLUMNS)))
    assert out["occurrence"].shape == (2,)
    assert out["class_logits"].shape == (2, 4)
    assert out["time_to_flare"].shape == (2,)


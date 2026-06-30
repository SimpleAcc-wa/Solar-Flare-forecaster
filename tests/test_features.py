import pandas as pd

from src.features import build_features, summarize_risk


def test_features_handle_missing_channels():
    aligned = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=5, freq="min"), "soft_xray": [1, 2, 3, 5, 8]})
    features = build_features(aligned)
    assert "hard_xray" in features
    assert features["hard_xray"].isna().sum() == 0
    summary = summarize_risk(features)
    assert 0 <= summary["occurrence_probability"] <= 100


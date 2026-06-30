from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import build_features, summarize_risk
from src.dataset import XrayWindowDataset
from src.model import SolarFlareTemporalModel
from src.inference import predict_with_model
from src.preprocessing import load_uploaded_files


st.set_page_config(page_title="SuryaRakshak", page_icon="S", layout="wide")

st.markdown(
    """
    <style>
    .stApp {background:#06101d;color:#eaf2ff}
    section[data-testid="stSidebar"] {background:#071827}
    .metric-card {border:1px solid #24435f;border-radius:8px;padding:18px;background:#081522;min-height:132px}
    .metric-card h4 {margin:0 0 8px 0;color:#eaf2ff}
    .big {font-size:34px;font-weight:800;color:#ff9f1c}
    .good {color:#48d06d}.warn {color:#ffbf2e}.bad {color:#ff5757}
    .small {color:#a9bbce;font-size:14px}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("SURYA-RAKSHAK")
    st.caption("AI-powered solar flare early warning demo")
    mode = st.radio("Model mode", ["Demo heuristic", "Train lightweight model", "Run inference"], index=0)
    model_file = st.file_uploader("Optional trained model (.pt)", type=["pt"]) if mode == "Run inference" else None
    st.divider()
    st.caption("Data sources")
    st.success("SoLEXS soft X-ray")
    st.success("HEL1OS hard X-ray")

st.title("SuryaRakshak Solar Flare Monitor")
st.caption("Upload SoLEXS and HEL1OS ZIP/FITS files. Predictions are experimental and require scientific validation before operational use.")

uploads = st.file_uploader(
    "Upload SoLEXS / HEL1OS data",
    type=["zip", "fits", "fit", "gz", "csv", "h5", "hdf5"],
    accept_multiple_files=True,
)

if not uploads:
    st.info("Upload one or more sample files to generate X-ray curves and flare probabilities.")
    st.stop()

try:
    aligned = load_uploaded_files(uploads)
    features = build_features(aligned)
except Exception as exc:
    st.error(f"Could not read the uploaded files: {exc}")
    st.stop()

summary = summarize_risk(features)
if mode == "Train lightweight model":
    if len(features) < 30:
        st.warning("Upload a longer lightcurve for training. Showing heuristic prediction for now.")
    elif st.button("Train on uploaded data"):
        with st.spinner("Training compact temporal model..."):
            window = min(120, max(10, len(features) // 3))
            dataset = XrayWindowDataset(features, window_size=window)
            loader = DataLoader(dataset, batch_size=8, shuffle=True)
            model = SolarFlareTemporalModel(input_size=len(features.columns) - 1)
            opt = torch.optim.AdamW(model.parameters(), lr=0.001)
            bce, ce, mse = nn.BCELoss(), nn.CrossEntropyLoss(), nn.MSELoss()
            for _ in range(2):
                for x, y in loader:
                    out = model(x)
                    loss = bce(out["occurrence"], y["occurrence"]) + ce(out["class_logits"], y["class"]) + 0.001 * mse(out["time_to_flare"], y["time_to_flare"])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            trained_path = ROOT / "models" / "flare_model.pt"
            trained_path.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), trained_path)
            summary = predict_with_model(features, trained_path, window_size=window)
        st.success("Trained model saved to models/flare_model.pt")
if mode == "Run inference" and model_file is not None:
    model_path = ROOT / "models" / "_uploaded_model.pt"
    model_path.parent.mkdir(exist_ok=True)
    model_path.write_bytes(model_file.getvalue())
    summary = predict_with_model(features, model_path)

c1, c2, c3, c4 = st.columns(4)
cards = [
    ("Solar Health Index", f"{int(summary['occurrence_probability'])}/100", summary["risk"]),
    ("Current Status", summary["risk"], "Active region estimate"),
    ("Next Risk Window", summary["time_window"], "Most probable occurrence"),
    ("AI Confidence", f"{summary['confidence']}%", summary["likely_class"]),
]
for col, (title, value, sub) in zip((c1, c2, c3, c4), cards):
    col.markdown(f"<div class='metric-card'><h4>{title}</h4><div class='big'>{value}</div><div class='small'>{sub}</div></div>", unsafe_allow_html=True)

left, right = st.columns([2.2, 1])
with left:
    fig = go.Figure()
    if "soft_xray" in aligned:
        fig.add_trace(go.Scatter(x=aligned["timestamp"], y=aligned["soft_xray"], name="SoLEXS soft X-ray", line=dict(color="#b85cff")))
    if "hard_xray" in aligned:
        fig.add_trace(go.Scatter(x=aligned["timestamp"], y=aligned["hard_xray"], name="HEL1OS hard X-ray", line=dict(color="#22d3ee")))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#081522",
        plot_bgcolor="#081522",
        height=520,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title="Time UTC",
        yaxis_title="Count rate / normalized flux",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Flare Probabilities")
    probs = summary["class_probabilities"]
    for label in ["X", "M", "C"]:
        st.write(f"{label}-Class Flare")
        st.progress(int(probs[label]))
        st.caption(f"{probs[label]}%")
    st.divider()
    st.subheader("Prediction Summary")
    st.metric("Most likely flare", summary["likely_class"])
    st.metric("Occurrence probability", f"{summary['occurrence_probability']}%")

st.download_button("Download processed CSV", data=features.to_csv(index=False), file_name="processed_xray_features.csv", mime="text/csv")

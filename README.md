# SuryaRakshak Solar Flare Predictor

Streamlit app for reading SoLEXS and HEL1OS X-ray lightcurves, plotting soft/hard X-ray curves, and producing experimental flare-risk predictions.

## Run Locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open the shown local URL in Chrome.

## Train / Infer

Add local training files to `configs/config.yaml`, then run:

```bash
python -m src.train --config configs/config.yaml
python -m src.inference --input path/to/file.zip --model models/flare_model.pt
```

## Deploy Publicly On Streamlit Cloud

1. Push this folder to a GitHub repository.
2. Open Streamlit Community Cloud.
3. Click `Create app`.
4. Select the GitHub repository, branch, and `dashboard/app.py`.
5. Deploy and share the generated public URL.

## Supported Data

- SoLEXS ZIP/FITS lightcurves: `.lc.gz` tables with `TIME` and `COUNTS`.
- HEL1OS ZIP/FITS lightcurves: `lightcurve_czt*.fits` and `lightcurve_cdte*.fits` with `ISOT`/`MJD`, `CTR`, and `STAT_ERR`.
- CSV/HDF5 tables with a time column and value/count/flux column.

Predictions are experimental. They are physics-inspired and machine-learning-ready, but not validated operational warnings.


from __future__ import annotations

import gzip
import io
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time


@dataclass
class XraySeries:
    source: str
    channel: str
    energy_band: str
    frame: pd.DataFrame


SUPPORTED_SUFFIXES = (".zip", ".fits", ".fit", ".fits.gz", ".lc.gz", ".csv", ".h5", ".hdf5")


def load_uploaded_files(files: Iterable[BinaryIO | str | Path]) -> pd.DataFrame:
    """Load uploaded SoLEXS/HEL1OS files and return aligned soft/hard readings."""
    series: list[XraySeries] = []
    for file_obj in files:
        series.extend(load_any(file_obj))
    return align_xray_series(series)


def load_any(file_obj: BinaryIO | str | Path) -> list[XraySeries]:
    name = _display_name(file_obj)
    lower = name.lower()
    data = _read_bytes(file_obj)
    if lower.endswith(".zip"):
        return _load_zip(data, name)
    if lower.endswith((".fits", ".fit", ".fits.gz", ".lc.gz")):
        return _load_fits_bytes(data, name)
    if lower.endswith(".csv"):
        return [_load_csv(data, name)]
    if lower.endswith((".h5", ".hdf5")):
        return [_load_hdf(data, name)]
    raise ValueError(f"Unsupported file type: {name}")


def align_xray_series(series: list[XraySeries], cadence: str = "60s") -> pd.DataFrame:
    if not series:
        return pd.DataFrame(columns=["timestamp", "soft_xray", "hard_xray"])

    soft_frames = [s.frame for s in series if s.channel == "soft"]
    hard_frames = [s.frame for s in series if s.channel == "hard"]
    soft = _combine_channel(soft_frames, "soft_xray", cadence)
    hard = _combine_channel(hard_frames, "hard_xray", cadence)

    if soft.empty and hard.empty:
        return pd.DataFrame(columns=["timestamp", "soft_xray", "hard_xray"])
    if soft.empty:
        aligned = hard
        aligned["soft_xray"] = np.nan
    elif hard.empty:
        aligned = soft
        aligned["hard_xray"] = np.nan
    else:
        aligned = pd.merge(soft, hard, on="timestamp", how="outer").sort_values("timestamp")

    for col in ("soft_xray", "hard_xray"):
        if col in aligned:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
    return aligned.reset_index(drop=True)


def _load_zip(data: bytes, name: str) -> list[XraySeries]:
    found: list[XraySeries] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            item = info.filename.lower()
            if item.endswith((".fits", ".fit", ".fits.gz", ".lc.gz")):
                found.extend(_load_fits_bytes(zf.read(info), info.filename))
            elif item.endswith(".csv"):
                found.append(_load_csv(zf.read(info), info.filename))
    if not found:
        raise ValueError(f"No readable FITS or CSV lightcurves found inside {name}")
    return found


def _load_fits_bytes(data: bytes, name: str) -> list[XraySeries]:
    if name.lower().endswith((".gz", ".lc.gz", ".fits.gz")):
        try:
            data = gzip.decompress(data)
        except OSError:
            pass

    series: list[XraySeries] = []
    with fits.open(io.BytesIO(data), memmap=False) as hdul:
        for hdu in hdul[1:]:
            if not hasattr(hdu, "columns") or hdu.data is None:
                continue
            names = {c.upper(): c for c in hdu.columns.names}
            extname = str(hdu.header.get("EXTNAME", "")).upper()
            if {"TIME", "COUNTS"}.issubset(names) and "SOLEX" in (name.upper() + extname):
                frame = _solexs_frame(hdu, names)
                series.append(XraySeries("SoLEXS", "soft", "1-30 keV", frame))
            elif "CTR" in names and ("MJD" in names or "ISOT" in names):
                frame = _hel1os_frame(hdu, names)
                band = _energy_band_from_extname(extname)
                series.append(XraySeries("HEL1OS", "hard", band, frame))
    return series


def _solexs_frame(hdu, names: dict[str, str]) -> pd.DataFrame:
    time_values = np.asarray(hdu.data[names["TIME"]], dtype=float)
    counts = np.asarray(hdu.data[names["COUNTS"]], dtype=float)
    mjdref = float(hdu.header.get("MJDREFI", 0)) + float(hdu.header.get("MJDREFF", 0))
    timestamps = Time(mjdref + time_values / 86400.0, format="mjd").to_datetime()
    return pd.DataFrame({"timestamp": pd.to_datetime(timestamps, utc=True), "value": counts})


def _hel1os_frame(hdu, names: dict[str, str]) -> pd.DataFrame:
    ctr = np.asarray(hdu.data[names["CTR"]], dtype=float)
    if "ISOT" in names:
        isot = [v.decode("utf-8", "ignore").strip() if isinstance(v, bytes) else str(v).strip() for v in hdu.data[names["ISOT"]]]
        timestamps = pd.to_datetime(isot, utc=True, errors="coerce")
    else:
        mjd = np.asarray(hdu.data[names["MJD"]], dtype=float)
        timestamps = pd.to_datetime(Time(mjd, format="mjd").to_datetime(), utc=True)
    return pd.DataFrame({"timestamp": timestamps, "value": ctr})


def _load_csv(data: bytes, name: str) -> XraySeries:
    df = pd.read_csv(io.BytesIO(data))
    return _generic_table(df, name)


def _load_hdf(data: bytes, name: str) -> XraySeries:
    with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
        tmp.write(data)
        tmp.flush()
        df = pd.read_hdf(tmp.name)
    return _generic_table(df, name)


def _generic_table(df: pd.DataFrame, name: str) -> XraySeries:
    cols = {c.lower(): c for c in df.columns}
    time_col = next((cols[c] for c in ("timestamp", "time", "isot", "datetime", "date") if c in cols), None)
    value_col = next((cols[c] for c in ("soft_xray", "hard_xray", "counts", "ctr", "value", "flux") if c in cols), None)
    if time_col is None or value_col is None:
        raise ValueError(f"{name} must contain a time column and a value/count/flux column")
    channel = "hard" if any(k in name.lower() for k in ("hel1os", "hard", "czt", "cdte")) else "soft"
    frame = pd.DataFrame(
        {"timestamp": pd.to_datetime(df[time_col], utc=True, errors="coerce"), "value": pd.to_numeric(df[value_col], errors="coerce")}
    )
    return XraySeries("CSV/HDF5", channel, "provided", frame)


def _combine_channel(frames: list[pd.DataFrame], output_col: str, cadence: str) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=["timestamp", output_col])
    parts = []
    for frame in frames:
        clean = frame.dropna(subset=["timestamp", "value"]).copy()
        if clean.empty:
            continue
        clean = clean.set_index("timestamp").sort_index()
        parts.append(clean["value"].resample(cadence).mean())
    if not parts:
        return pd.DataFrame(columns=["timestamp", output_col])
    combined = pd.concat(parts, axis=1).mean(axis=1, skipna=True).rename(output_col)
    return combined.reset_index()


def _energy_band_from_extname(extname: str) -> str:
    if "TO_" in extname and "KEV" in extname:
        return extname.split("BAND_", 1)[-1].replace("_", " ").lower()
    return "hard X-ray"


def _read_bytes(file_obj: BinaryIO | str | Path) -> bytes:
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj).read_bytes()
    if hasattr(file_obj, "getvalue"):
        return file_obj.getvalue()
    return file_obj.read()


def _display_name(file_obj: BinaryIO | str | Path) -> str:
    if isinstance(file_obj, (str, Path)):
        return Path(file_obj).name
    return getattr(file_obj, "name", "uploaded_file")

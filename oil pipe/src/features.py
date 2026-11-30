"""Preprocessing (fit on TRAIN only) and feature engineering."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from .cleaning import OutlierHandler
from .data_loader import ALL_EXPECTED, META_COLUMNS
from .utils import CleaningLog

log = logging.getLogger("pipeline")
EPS = 1e-6


def derive_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features computed per row (on imputed numeric data)."""
    d = df.copy()
    has = set(d.columns)
    if {"pressure_in", "pressure_out"} <= has:
        d["pressure_drop"] = d["pressure_in"] - d["pressure_out"]
        d["pressure_ratio"] = d["pressure_out"] / (d["pressure_in"].abs() + EPS)
    if {"flow_in", "flow_out"} <= has:
        d["flow_imbalance"] = d["flow_in"] - d["flow_out"]
        d["flow_imbalance_ratio"] = d["flow_imbalance"] / (d["flow_in"].abs() + EPS)
    if {"humidity", "salinity_or_chloride"} <= has:
        d["corrosion_exposure"] = d["humidity"] * d["salinity_or_chloride"]
        if "ambient_temperature" in has:
            d["corrosion_exposure"] = d["corrosion_exposure"] * (1 + d["ambient_temperature"].clip(lower=0) / 50.0)
    if {"wall_thickness_loss", "pipe_age"} <= has:
        d["wall_loss_rate"] = d["wall_thickness_loss"] / (d["pipe_age"].abs() + 1.0)
    if "corrosion_exposure" in d.columns and "pipe_age" in has:
        d["exposure_x_age"] = d["corrosion_exposure"] * d["pipe_age"]
    return d


class Preprocessor:
    """Outlier handling -> imputation -> derived features -> one-hot. Everything is fitted on TRAIN rows."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.dropped_cols: dict[str, str] = {}
        self.categories: dict[str, list[str]] = {}
        self.cat_mode: dict[str, str] = {}
        self.imputer: SimpleImputer | None = None
        self.outliers: OutlierHandler | None = None
        self.channel_names: list[str] = []

    # ---- fit -------------------------------------------------------------
    @property
    def required_columns(self) -> list[str]:
        return self.numeric_cols + self.categorical_cols

    def fit(self, train: pd.DataFrame, clog: CleaningLog | None = None) -> "Preprocessor":
        c = self.cfg["cleaning"]
        cand = [x for x in ALL_EXPECTED if x in train.columns and x not in META_COLUMNS]
        for col in cand:
            s = train[col]
            nn = s.notna().sum()
            if nn == 0 or s.isna().mean() > c["max_missing_col_fraction"]:
                self.dropped_cols[col] = f"{s.isna().mean():.0%} missing in train"
                continue
            num = pd.to_numeric(s, errors="coerce")
            if num.notna().sum() >= 0.9 * nn:
                self.numeric_cols.append(col)
            else:
                self.categorical_cols.append(col)
                vals = s.dropna().astype(str).str.strip()
                self.categories[col] = sorted(vals.unique())
                self.cat_mode[col] = vals.mode().iloc[0]
        if clog is not None and self.dropped_cols:
            clog.add("columns dropped (too many missing values in TRAIN)", list(self.dropped_cols), 0,
                     "; ".join(f"{k}: {v}" for k, v in self.dropped_cols.items()))
        if not self.numeric_cols:
            raise ValueError("No usable numeric feature columns were found in the training data.")
        num_df = train[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        oc = c["outliers"]
        self.outliers = OutlierHandler(oc["method"], oc["iqr_k"], oc["zscore_threshold"], oc["action"])
        self.outliers.fit(num_df, self.numeric_cols)
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer.fit(self.outliers.transform(num_df))
        self.channel_names = list(self.transform_rows(train.head(5)).columns)
        return self

    # ---- transform ---------------------------------------------------------
    def transform_rows(self, df: pd.DataFrame, clog: CleaningLog | None = None, split: str = "",
                       strict_categories: bool = False) -> pd.DataFrame:
        """Row-level channels: imputed numerics + derived + one-hot categoricals."""
        num = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        n_missing = num.isna().sum()
        if clog is not None and n_missing.sum() > 0:
            clog.add(f"missing values imputed with TRAIN medians (split={split})",
                     [k for k, v in n_missing.items() if v], int(n_missing.sum()),
                     "; ".join(f"{k}={int(v)}" for k, v in n_missing.items() if v))
        num = self.outliers.transform(num, clog, split)
        imputed = pd.DataFrame(self.imputer.transform(num), columns=self.numeric_cols, index=df.index)
        out = derive_row_features(imputed)
        for col in self.categorical_cols:
            vals = df[col].astype("object").where(df[col].notna(), None)
            vals = vals.map(lambda v: self.cat_mode[col] if v is None else str(v).strip())
            unseen = sorted(set(vals) - set(self.categories[col]))
            if unseen:
                if strict_categories:
                    raise ValueError(f"Unseen category in '{col}': {unseen}. Known: {self.categories[col]}")
                if clog is not None:
                    clog.warn(f"{col}: unseen categories {unseen} in split={split}; encoded as all zeros.")
            for cat in self.categories[col]:
                out[f"{col}={cat}"] = (vals == cat).astype(float).to_numpy()
        return out


# ---------------------------------------------------------------------------
# Window-level engineered features
# ---------------------------------------------------------------------------
def _slope(x: np.ndarray) -> np.ndarray:
    t = np.arange(x.shape[1], dtype=np.float64)
    t -= t.mean()
    return (x * t[None, :, None]).sum(axis=1) / (t @ t + EPS)


def window_features(X: np.ndarray, channel_names: list[str], cfg: dict) -> tuple[np.ndarray, list[str]]:
    """(n, W, C) -> (n, F): mean/std/min/max/slope/RMS/kurtosis per time-varying channel, FFT band
    energies for vibration/acoustic, and a blockage signal. Static channels get their mean only."""
    fc = cfg["features"]
    static = set(fc["static_columns"])
    feats, names = [], []
    X = X.astype(np.float64)
    idx = {n: i for i, n in enumerate(channel_names)}
    for i, ch in enumerate(channel_names):
        x = X[:, :, i:i + 1]
        is_static = ch.split("=")[0] in static
        mean = x.mean(axis=1)
        feats.append(mean); names.append(f"{ch}__mean")
        if is_static:
            continue
        std = x.std(axis=1)
        dev = x - mean[:, None, :]
        m2 = (dev ** 2).mean(axis=1)
        m4 = (dev ** 4).mean(axis=1)
        kurt = m4 / (m2 ** 2 + EPS) - 3.0
        for arr, nm in [(std, "std"), (x.min(axis=1), "min"), (x.max(axis=1), "max"), (_slope(x), "slope"),
                        (np.sqrt((x ** 2).mean(axis=1)), "rms"), (kurt, "kurtosis")]:
            feats.append(arr); names.append(f"{ch}__{nm}")
        if ch in fc["fft_columns"]:
            spec = np.abs(np.fft.rfft(dev[:, :, 0], axis=1))[:, 1:] ** 2
            bands = np.array_split(np.arange(spec.shape[1]), max(int(fc["fft_bands"]), 1))
            for b, ids in enumerate(bands):
                if len(ids):
                    feats.append(spec[:, ids].mean(axis=1, keepdims=True)); names.append(f"{ch}__fft_band{b + 1}")
            feats.append((spec.argmax(axis=1) + 1)[:, None].astype(float)); names.append(f"{ch}__dominant_bin")
    if "pressure_in" in idx and "flow_out" in idx:  # rising upstream pressure + falling downstream flow
        sp = _slope(X[:, :, idx["pressure_in"]:idx["pressure_in"] + 1])
        sf = _slope(X[:, :, idx["flow_out"]:idx["flow_out"] + 1])
        feats.append(np.maximum(sp, 0) * np.maximum(-sf, 0)); names.append("blockage_signal")
    F = np.concatenate(feats, axis=1)
    return np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), names

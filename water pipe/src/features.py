"""Row-level hydraulic features, train-fitted encoder/imputer, window-level engineered features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import NUMERIC_COLS, STATIC_COLS

EPS = 1e-6
SIGNAL_COLS = ["vibration", "acoustic"]


def add_row_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Deterministic (no fitting) derived columns. Standard units are assumed."""
    df = df.copy()
    if {"pressure_in", "pressure_out"} <= set(df.columns):
        df["dp"] = df["pressure_in"] - df["pressure_out"]
    if {"flow_in", "flow_out"} <= set(df.columns):
        df["dq"] = df["flow_in"] - df["flow_out"]                      # inlet/outlet imbalance (non-revenue water)
        df["dq_pct"] = df["dq"] / (df["flow_in"].abs() + EPS)
    if "dp" in df.columns and "flow_in" in df.columns:
        df["headloss_per_flow2"] = df["dp"] / (df["flow_in"] ** 2 + EPS)  # rises when blocked (falling C factor)
    flow_col = "flow_in" if "flow_in" in df.columns else ("flow_out" if "flow_out" in df.columns else None)
    if flow_col and "diameter" in df.columns:            # diameter in mm
        area = np.pi * (df["diameter"] / 1000.0) ** 2 / 4.0
        df["velocity_ms"] = (df[flow_col] / 3600.0) / (area + EPS)
    if "turbidity" in df.columns and flow_col:
        df["turbidity_x_lowflow"] = df["turbidity"] / (df[flow_col].abs() + 1.0)
    if cfg["windowing"].get("time_of_day", True) and "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        h = ts.dt.hour + ts.dt.minute / 60.0
        df["hour_sin"] = np.sin(2 * np.pi * h / 24)
        df["hour_cos"] = np.cos(2 * np.pi * h / 24)
        a, b = cfg["windowing"]["night_hours"]
        df["night_flag"] = ((ts.dt.hour >= a) & (ts.dt.hour < b)).astype(float)
    return df


DERIVED = ["dp", "dq", "dq_pct", "headloss_per_flow2", "velocity_ms", "turbidity_x_lowflow",
           "hour_sin", "hour_cos", "night_flag"]


def raw_input_columns(df: pd.DataFrame, cfg: dict | None = None) -> list[str]:
    """Raw columns a caller must supply to predict() (what the encoder is built from)."""
    exclude = set((cfg or {}).get("features", {}).get("exclude_features", []))
    cols = [c for c in NUMERIC_COLS + ["pipe_material"] if c in df.columns and c not in exclude]
    return cols


class RowEncoder:
    """Numeric + one-hot encoding with TRAIN-only medians/categories. Tracks imputed cells."""

    def fit(self, df: pd.DataFrame, raw_cols: list[str], cfg: dict | None = None):
        self.raw_cols = list(raw_cols)
        exclude = set((cfg or {}).get("features", {}).get("exclude_features", []))
        cand = [c for c in self.raw_cols + DERIVED if c in df.columns and c not in exclude]
        self.cat_cols = [c for c in cand if not pd.api.types.is_numeric_dtype(df[c])]
        self.num_cols = [c for c in cand if c not in self.cat_cols and df[c].notna().any()]
        self.medians = {c: float(df[c].median()) for c in self.num_cols}
        self.categories = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in self.cat_cols}
        self.feature_names = list(self.num_cols) + [f"{c}={v}" for c in self.cat_cols for v in self.categories[c]]
        self.static_names = [n for n in self.feature_names if n.split("=")[0] in STATIC_COLS]
        return self

    def transform(self, df: pd.DataFrame, return_mask: bool = False):
        parts, masks = [], []
        for c in self.num_cols:
            v = df[c].astype(float).values if c in df.columns else np.full(len(df), np.nan)
            m = np.isnan(v)
            parts.append(np.where(m, self.medians[c], v)[:, None])
            masks.append(m[:, None])
        for c in self.cat_cols:
            s = df[c].astype(object) if c in df.columns else pd.Series([np.nan] * len(df), index=df.index)
            miss = s.isna().values
            for v in self.categories[c]:
                parts.append((s.astype(str).values == v).astype(float)[:, None])
                masks.append(miss[:, None])
        X = np.hstack(parts).astype(np.float32) if parts else np.zeros((len(df), 0), np.float32)
        if return_mask:
            return X, np.hstack(masks) if masks else np.zeros_like(X, dtype=bool)
        return X


def gather_windows(X_rows: np.ndarray, starts: np.ndarray, W: int) -> np.ndarray:
    idx = starts[:, None] + np.arange(W)[None, :]
    return X_rows[idx]                       # (N, W, F)


def window_features(seq: np.ndarray, names: list[str], cfg: dict) -> tuple[np.ndarray, list[str]]:
    """Engineered window-level features for RF / XGBoost from (N, W, F)."""
    N, W, F = seq.shape
    feats, fn = [], []
    t = np.arange(W) - (W - 1) / 2
    for j, n in enumerate(names):
        x = seq[:, :, j]
        base = n.split("=")[0]
        if base in STATIC_COLS or n.startswith(("pipe_material=",)):
            feats.append(x[:, -1:]); fn.append(f"{n}__last"); continue
        mu, sd = x.mean(1), x.std(1)
        feats += [mu[:, None], sd[:, None], x.min(1)[:, None], x.max(1)[:, None], x[:, -1:] ]
        fn += [f"{n}__mean", f"{n}__std", f"{n}__min", f"{n}__max", f"{n}__last"]
        slope = ((x - mu[:, None]) * t[None, :]).sum(1) / (t ** 2).sum()
        feats.append(slope[:, None]); fn.append(f"{n}__slope")
        if base in SIGNAL_COLS:
            xc = x - mu[:, None]
            rms = np.sqrt((xc ** 2).mean(1) + 1e-12)
            kurt = (xc ** 4).mean(1) / ((xc ** 2).mean(1) ** 2 + 1e-12) - 3
            feats += [rms[:, None], kurt[:, None]]; fn += [f"{n}__rms", f"{n}__kurtosis"]
            if W >= 8:
                P = np.abs(np.fft.rfft(xc, axis=1)) ** 2
                nb = int(cfg["features"].get("fft_bands", 3))
                edges = np.linspace(1, P.shape[1], nb + 1).astype(int)
                for b in range(nb):
                    feats.append(P[:, edges[b]:max(edges[b + 1], edges[b] + 1)].sum(1)[:, None])
                    fn.append(f"{n}__fft_band{b}")
    if "night_flag" in names and "flow_in" in names:
        night = seq[:, :, names.index("night_flag")] > 0.5
        flow = seq[:, :, names.index("flow_in")]
        nf = np.where(night, flow, np.inf).min(1)
        nf = np.where(np.isinf(nf), flow.min(1), nf)          # no night rows in window -> window minimum
        feats.append(nf[:, None]); fn.append("min_night_flow")
    return np.hstack(feats).astype(np.float32), fn

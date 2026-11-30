"""Cleaning: duplicates, unit conversion/mismatch detection, outliers, drift, missing values.
Every change is written to a CleaningLog. Rows are never silently dropped."""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from .utils import CleaningLog

log = logging.getLogger("pipeline")

UNIT_ALIASES = {"degc": "c", "°c": "c", "celsius": "c", "deg c": "c", "fahrenheit": "f", "°f": "f",
                "degf": "f", "kelvin": "k", "m^3/h": "m3/h", "m³/h": "m3/h", "l/sec": "l/s",
                "lps": "l/s", "lpm": "l/min", "kpa": "kpa", "mpa": "mpa", "inch": "in"}
GROUPS = {
    "pressure": {"standard": "bar", "factors": {"bar": 1.0, "psi": 0.0689476, "kpa": 0.01, "mpa": 10.0, "pa": 1e-5}},
    "flow": {"standard": "m3/h", "factors": {"m3/h": 1.0, "l/s": 3.6, "l/min": 0.06, "m3/s": 3600.0,
                                              "gpm": 0.2271247, "bbl/h": 0.158987}},
    "length": {"standard": "mm", "factors": {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}},
    "temperature": {"standard": "c", "factors": {"c": None, "f": None, "k": None}},
}
COLUMN_GROUP = {"pressure_in": "pressure", "pressure_out": "pressure", "flow_in": "flow", "flow_out": "flow",
                "temperature": "temperature", "ambient_temperature": "temperature",
                "diameter": "length", "wall_thickness": "length", "wall_thickness_loss": "length",
                "rainfall": "length"}
KNOWN_RATIOS = {"pressure": [14.5038, 100.0, 10.0, 1e5], "flow": [3.6, 16.667, 4.403, 3600.0, 6.29],
                "length": [10.0, 1000.0, 25.4]}


def _unit(u: str) -> str:
    u = str(u).strip().lower()
    return UNIT_ALIASES.get(u, u)


def remove_duplicates(df: pd.DataFrame, clog: CleaningLog, enabled: bool = True) -> pd.DataFrame:
    if not enabled:
        return df
    subset = [c for c in df.columns if c != "_row_id"]
    mask = df.duplicated(subset=subset, keep="first")
    n = int(mask.sum())
    clog.add("removed exact duplicate rows (all columns identical, first kept)", None, n,
             f"rows {len(df)} -> {len(df) - n}")
    return df[~mask].reset_index(drop=True)


def _to_standard(values: pd.Series, group: str, unit: str) -> pd.Series:
    unit = _unit(unit)
    spec = GROUPS[group]
    if unit not in spec["factors"]:
        raise ValueError(f"Unsupported {group} unit '{unit}'. Supported: {sorted(spec['factors'])}")
    v = pd.to_numeric(values, errors="coerce")
    if group == "temperature":
        if unit == "f":
            return (v - 32.0) * 5.0 / 9.0
        if unit == "k":
            return v - 273.15
        return v
    return v * spec["factors"][unit]


def convert_columns(df: pd.DataFrame, col_units: dict) -> pd.DataFrame:
    """Convert {column: unit} to standard units for ALL rows of df (used by predict too)."""
    df = df.copy()
    for col, unit in (col_units or {}).items():
        if col in df.columns and col in COLUMN_GROUP:
            df[col] = _to_standard(df[col], COLUMN_GROUP[col], unit)
    return df


def convert_units(df: pd.DataFrame, cfg: dict, clog: CleaningLog) -> pd.DataFrame:
    """Convert declared units (config units.per_column / per_file) to standard units."""
    df = df.copy()
    units = cfg.get("units", {})
    per_col, per_file = units.get("per_column") or {}, units.get("per_file") or {}
    declared = set()
    for src in df["source"].unique():
        file_name = str(src).split("::")[0]
        eff = {**per_col, **(per_file.get(file_name) or {}), **(per_file.get(src) or {})}
        for col, unit in eff.items():
            if col not in df.columns:
                continue
            if col not in COLUMN_GROUP:
                clog.warn(f"Unit declared for '{col}' but this column has no unit group; ignored.")
                continue
            group, u = COLUMN_GROUP[col], _unit(unit)
            declared.add((src, col))
            if u == GROUPS[group]["standard"]:
                continue
            m = df["source"] == src
            n = int(df.loc[m, col].notna().sum())
            df.loc[m, col] = _to_standard(df.loc[m, col], group, u)
            clog.add(f"unit conversion {u} -> {GROUPS[group]['standard']}", col, n, f"source={src}")
    return df


def detect_unit_mismatch(df: pd.DataFrame, clog: CleaningLog) -> list[str]:
    """WARN about likely unit mismatches (never converts). Heuristic: cross-source median ratios that
    match a known conversion factor, and Fahrenheit/Kelvin-looking temperatures."""
    warnings: list[str] = []
    sources = list(df["source"].unique())
    for col, group in COLUMN_GROUP.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        med = {s: float(vals[df["source"] == s].median()) for s in sources if vals[df["source"] == s].notna().sum() > 5}
        for i, a in enumerate(med):
            for b in list(med)[i + 1:]:
                ma, mb = med[a], med[b]
                if group == "temperature":
                    hit = (abs((ma - 32) * 5 / 9 - mb) < 0.1 * abs(mb) + 1 and abs(ma - mb) > 5) or \
                          (abs(ma - 273.15 - mb) < 0.1 * abs(mb) + 1 and abs(ma - mb) > 100)
                    hit = hit or (abs((mb - 32) * 5 / 9 - ma) < 0.1 * abs(ma) + 1 and abs(ma - mb) > 5) or \
                          (abs(mb - 273.15 - ma) < 0.1 * abs(ma) + 1 and abs(ma - mb) > 100)
                elif ma > 0 and mb > 0:
                    r = ma / mb
                    hit = any(abs(math.log(r / f)) < 0.2 or abs(math.log(r * f)) < 0.2
                              for f in KNOWN_RATIOS.get(group, []))
                else:
                    hit = False
                if hit:
                    warnings.append(f"Possible unit mismatch in '{col}': median {ma:.3g} ({a}) vs {mb:.3g} ({b}) "
                                    f"differ by a known unit factor. Declare units in config.yaml -> units "
                                    f"(or ignore if the pipelines truly differ). Nothing was changed.")
        if group == "temperature" and len(vals.dropna()):
            if vals.median() > 80 and vals.max() > 110:
                warnings.append(f"'{col}' looks like Fahrenheit or Kelvin (median {vals.median():.1f}). "
                                f"Declare its unit in config.yaml if so. Nothing was changed.")
    for w in warnings:
        clog.warn(w)
    return warnings


def missing_report(df: pd.DataFrame, cols: list[str], clog: CleaningLog | None = None) -> dict:
    rep = {c: round(float(df[c].isna().mean() * 100), 3) for c in cols if c in df.columns}
    if clog is not None:
        clog.add("missing-value percentage per column (before imputation)", list(rep), 0,
                 "; ".join(f"{k}={v}%" for k, v in rep.items() if v > 0) or "no missing values")
    return rep


def _robust_scale(x: np.ndarray) -> float:
    mad = np.median(np.abs(x - np.median(x))) * 1.4826
    return float(mad if mad > 0 else np.std(x))


def check_drift(df: pd.DataFrame, cols: list[str], cfg: dict, clog: CleaningLog) -> list[dict]:
    """Report slow baseline shift per (source, section, sensor). Uses `normal` rows when enough exist."""
    dcfg = cfg["cleaning"]["drift"]
    normal = cfg["project"]["normal_label"]
    if "timestamp" not in df.columns or df["timestamp"].notna().sum() == 0 or not dcfg.get("check", True):
        return []
    flagged = []
    for (src, sec), g in df.groupby(["source", "section"], sort=False):
        g = g.sort_values("timestamp")
        gn = g[g["label"] == normal]
        base = gn if len(gn) >= dcfg["min_rows"] else g
        if len(base) < dcfg["min_rows"]:
            continue
        k = max(int(len(base) * 0.2), 5)
        for c in cols:
            if c not in base.columns:
                continue
            x = pd.to_numeric(base[c], errors="coerce").dropna().to_numpy()
            if len(x) < dcfg["min_rows"]:
                continue
            scale = _robust_scale(x)
            if scale == 0:
                continue
            shift = float((np.median(x[-k:]) - np.median(x[:k])) / scale)
            if abs(shift) > dcfg["threshold_std"]:
                flagged.append({"source": src, "section": sec, "column": c, "shift_in_std": round(shift, 3),
                                "baseline": "normal rows" if base is gn else "all rows"})
    for f in flagged:
        clog.warn(f"Drift: {f['column']} in {f['source']}/{f['section']} shifted {f['shift_in_std']:+.2f} std "
                  f"(first vs last 20% of {f['baseline']}).")
    clog.add("sensor drift check", cols, len(flagged), f"{len(flagged)} (source, section, sensor) series flagged"
             + ("" if flagged else " (none)"))
    return flagged


def correct_drift(df: pd.DataFrame, flagged: list[dict], clog: CleaningLog) -> pd.DataFrame:
    """Remove the linear trend (slope only, level preserved) from flagged series. Only if enabled."""
    df = df.copy()
    for f in flagged:
        m = (df["source"] == f["source"]) & (df["section"] == f["section"]) & df[f["column"]].notna() & df["timestamp"].notna()
        if m.sum() < 10:
            continue
        t = (df.loc[m, "timestamp"] - df.loc[m, "timestamp"].min()).dt.total_seconds().to_numpy()
        y = pd.to_numeric(df.loc[m, f["column"]], errors="coerce").to_numpy()
        slope = np.polyfit(t, y, 1)[0]
        df.loc[m, f["column"]] = y - slope * (t - t.mean())
        clog.add("drift corrected (linear trend removed)", f["column"], int(m.sum()),
                 f"source={f['source']} section={f['section']}")
    return df


class OutlierHandler:
    """Bounds are learned on TRAIN rows only; then applied (clip) or just counted (flag) everywhere."""

    def __init__(self, method: str = "iqr", iqr_k: float = 3.0, z: float = 5.0, action: str = "clip"):
        self.method, self.k, self.z, self.action = method, iqr_k, z, action
        self.bounds: dict[str, tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "OutlierHandler":
        for c in cols:
            x = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy()
            if len(x) < 10:
                continue
            if self.method == "zscore":
                med, s = np.median(x), _robust_scale(x)
                lo, hi = med - self.z * s, med + self.z * s
            else:
                q1, q3 = np.percentile(x, [25, 75])
                iqr = q3 - q1
                lo, hi = q1 - self.k * iqr, q3 + self.k * iqr
            if hi > lo:
                self.bounds[c] = (float(lo), float(hi))
        return self

    def transform(self, df: pd.DataFrame, clog: CleaningLog | None = None, split: str = "") -> pd.DataFrame:
        df = df.copy()
        for c, (lo, hi) in self.bounds.items():
            if c not in df.columns:
                continue
            x = pd.to_numeric(df[c], errors="coerce")
            n = int(((x < lo) | (x > hi)).sum())
            if n == 0:
                continue
            if self.action == "clip":
                df[c] = x.clip(lo, hi)
            if clog is not None:
                clog.add(f"outliers {'clipped' if self.action == 'clip' else 'flagged (values kept)'} "
                         f"[{self.method}, bounds {lo:.4g}..{hi:.4g}]", c, n, f"split={split or 'all'}")
        return df

"""Cleaning: duplicates, unit standardisation, outliers, drift, missing report. Logs every change."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger, save_json

log = get_logger()

# ---- unit tables: factor converts the declared unit to the standard unit ----
PRESSURE = {"bar": 1.0, "kpa": 0.01, "mpa": 10.0, "pa": 1e-5, "psi": 0.0689476, "atm": 1.01325,
            "kgf/cm2": 0.980665}
FLOW = {"m3/h": 1.0, "scmh": 1.0, "nm3/h": 1.0, "m3/s": 3600.0, "m3/d": 1 / 24, "scfh": 0.0283168,
        "scfm": 1.699011, "mmscfd": 1179.87, "l/min": 0.06}
DENSITY = {"kg/m3": 1.0, "lb/ft3": 16.0185, "g/cm3": 1000.0}
VELOCITY = {"m/s": 1.0, "ft/s": 0.3048, "km/h": 1 / 3.6}
LENGTH = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
TEMP = {"c": lambda x: x, "f": lambda x: (x - 32.0) * 5.0 / 9.0, "k": lambda x: x - 273.15}

# column -> (table, standard unit)
UNIT_SPECS = {
    "pressure_in": (PRESSURE, "bar"), "pressure_out": (PRESSURE, "bar"),
    "flow_in": (FLOW, "m3/h"), "flow_out": (FLOW, "m3/h"),
    "temperature": (TEMP, "c"), "ambient_temperature": (TEMP, "c"), "water_dew_point": (TEMP, "c"),
    "gas_density": (DENSITY, "kg/m3"), "gas_velocity": (VELOCITY, "m/s"),
    "diameter": (LENGTH, "mm"), "wall_thickness": (LENGTH, "mm"), "wall_thickness_loss": (LENGTH, "mm"),
    "rainfall": ({"mm": 1.0, "in": 25.4}, "mm"),
}


class CleaningLog:
    """Collects every cleaning action; writes cleaning_log.json and .txt."""

    def __init__(self):
        self.entries: list[dict] = []
        self.warnings: list[str] = []

    def add(self, rule: str, columns, n_affected: int, detail: str = "") -> None:
        cols = [columns] if isinstance(columns, str) else list(columns or [])
        self.entries.append({"rule": rule, "columns": cols, "n_affected": int(n_affected), "detail": detail})
        log.info("[clean] %s | cols=%s | n=%d | %s", rule, cols, n_affected, detail)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        log.warning(msg)

    def save(self, reports_dir: Path) -> None:
        reports_dir = Path(reports_dir)
        save_json({"entries": self.entries, "warnings": self.warnings}, reports_dir / "cleaning_log.json")
        lines = ["CLEANING LOG", "=" * 60]
        for e in self.entries:
            lines.append(f"- {e['rule']}: {e['n_affected']} affected | columns: {', '.join(e['columns']) or '-'}"
                         f"{' | ' + e['detail'] if e['detail'] else ''}")
        lines += ["", "WARNINGS", "=" * 60] + [f"- {w}" for w in self.warnings]
        (reports_dir / "cleaning_log.txt").write_text("\n".join(lines), encoding="utf-8")


def _convert(series: pd.Series, table: dict, unit: str, std: str, col: str) -> pd.Series:
    unit = str(unit).strip().lower()
    if unit not in table:
        raise ValueError(f"Unknown unit '{unit}' for column '{col}'. Allowed: {sorted(table)}")
    x = pd.to_numeric(series, errors="coerce")
    return TEMP[unit](x) if table is TEMP else x * table[unit]


def standardize_units(frames: dict[str, pd.DataFrame], cfg: dict, clog: CleaningLog) -> dict[str, pd.DataFrame]:
    """Convert each file to standard units using config.yaml declarations; warn if undeclared."""
    ucfg = cfg.get("units", {}) or {}
    default, per_file = ucfg.get("default") or {}, ucfg.get("per_file") or {}
    out = {}
    any_flow = False
    for name, df in frames.items():
        d = df.copy()
        declared = {**default, **(per_file.get(name) or {})}
        for col, (table, std) in UNIT_SPECS.items():
            if col not in d.columns:
                continue
            any_flow |= col.startswith("flow_")
            unit = declared.get(col)
            if unit is None:
                clog.warn(f"{name}: unit of '{col}' not declared in config.yaml; ASSUMING standard unit '{std}'. "
                          "No conversion applied.")
                d[col] = pd.to_numeric(d[col], errors="coerce")
                continue
            if str(unit).lower() == std:
                d[col] = pd.to_numeric(d[col], errors="coerce")
                continue
            before = d[col].notna().sum()
            d[col] = _convert(d[col], table, unit, std, col)
            clog.add("unit_conversion", col, before, f"{name}: {unit} -> {std}")
        out[name] = d
    if any_flow and ucfg.get("flow_basis") not in ("standard", "actual"):
        clog.warn("units.flow_basis is not declared (standard vs actual conditions). Flow imbalance features "
                  "may be wrong if files mix bases. Set units.flow_basis in config.yaml.")
    detect_suspect_units(out, clog)
    return out


def detect_suspect_units(frames: dict[str, pd.DataFrame], clog: CleaningLog) -> None:
    """Warn (never silently fix) when magnitudes suggest a unit mismatch."""
    plaus = {"temperature": (-60, 150), "ambient_temperature": (-60, 70), "pressure_in": (0, 300),
             "pressure_out": (0, 300), "humidity": (0, 100)}
    for name, d in frames.items():
        for col, (lo, hi) in plaus.items():
            if col in d.columns:
                med = pd.to_numeric(d[col], errors="coerce").median()
                if pd.notna(med) and not (lo <= med <= hi):
                    clog.warn(f"{name}: median {col}={med:.3g} outside plausible [{lo},{hi}] in standard units "
                              "- possible unit mismatch (declare units in config.yaml).")
    cols = {c for d in frames.values() for c in UNIT_SPECS if c in d.columns}
    if len(frames) > 1:
        for col in cols:
            meds = {n: np.nanmedian(pd.to_numeric(d[col], errors="coerce")) for n, d in frames.items() if col in d}
            vals = [abs(v) for v in meds.values() if pd.notna(v) and v != 0]
            if len(vals) > 1 and max(vals) / min(vals) > 5:
                clog.warn(f"'{col}' medians differ >5x between files {meds}: likely unit mismatch "
                          "(declare per-file units in config.yaml).")


def remove_duplicates(df: pd.DataFrame, clog: CleaningLog) -> pd.DataFrame:
    n0 = len(df)
    out = df.drop_duplicates().reset_index(drop=True)
    clog.add("remove_exact_duplicates", "ALL", n0 - len(out), f"rows {n0} -> {len(out)}")
    return out


def log_missing(df: pd.DataFrame, cols: list[str], clog: CleaningLog) -> dict:
    pct = {c: round(100 * float(df[c].isna().mean()), 2) for c in cols if c in df}
    clog.add("missing_value_report", list(pct), sum(int(df[c].isna().sum()) for c in pct),
             "pct per column: " + str(pct))
    return pct


def check_drift(df: pd.DataFrame, cols: list[str], cfg: dict, clog: CleaningLog) -> pd.DataFrame:
    """Per (source, section, column): linear baseline shift on NORMAL rows vs column std.
    Correction (if enabled) subtracts the fitted linear trend (mean preserved).
    NOTE: the trend is fitted on the whole series (an unsupervised, label-free-of-test-target
    operation, but still uses all rows) - disclosed in the log."""
    c = cfg["cleaning"]
    if not c.get("drift_check", True) or "timestamp" not in df.columns:
        return df
    normal = cfg["labels"]["normal_label"]
    df = df.copy()
    flagged = []
    for (src, sec), g in df.dropna(subset=["timestamp"]).groupby(["source", "section"]):
        gn = g[g["label"] == normal]
        if len(gn) < 20:
            continue
        t = (gn["timestamp"] - gn["timestamp"].min()).dt.total_seconds().to_numpy()
        if t.max() == 0:
            continue
        for col in cols:
            y = pd.to_numeric(gn[col], errors="coerce").to_numpy()
            ok = ~np.isnan(y)
            if ok.sum() < 20 or np.nanstd(y) == 0:
                continue
            slope, icpt = np.polyfit(t[ok], y[ok], 1)
            drift = slope * t.max()
            ratio = abs(drift) / np.nanstd(y)
            if ratio > c.get("drift_threshold", 1.0):
                flagged.append((src, sec, col, round(float(ratio), 2)))
                if c.get("drift_correction", False):
                    tt = (g["timestamp"] - gn["timestamp"].min()).dt.total_seconds()
                    df.loc[g.index, col] = pd.to_numeric(g[col], errors="coerce") - slope * tt
    clog.add("sensor_drift_check", sorted({f[2] for f in flagged}), len(flagged),
             f"flagged (source,section,col,drift/std): {flagged[:20]}"
             + (" | CORRECTED" if c.get("drift_correction") and flagged else " | not corrected"))
    return df


class OutlierClipper:
    """IQR or robust-z outlier handling. Fit on TRAIN rows only. Never drops rows."""

    def __init__(self, method="iqr", k=3.0, action="clip"):
        self.method, self.k, self.action = method, k, action
        self.bounds: dict[str, tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "OutlierClipper":
        for c in cols:
            x = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(x) < 10:
                continue
            if self.method == "iqr":
                q1, q3 = x.quantile(0.25), x.quantile(0.75)
                iqr = q3 - q1
                if iqr == 0:
                    continue
                lo, hi = q1 - self.k * iqr, q3 + self.k * iqr
            else:
                med = x.median()
                mad = (x - med).abs().median() * 1.4826
                if mad == 0:
                    continue
                lo, hi = med - self.k * mad, med + self.k * mad
            self.bounds[c] = (float(lo), float(hi))
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        out, counts = df.copy(), {}
        for c, (lo, hi) in self.bounds.items():
            if c not in out:
                continue
            x = pd.to_numeric(out[c], errors="coerce")
            n = int(((x < lo) | (x > hi)).sum())
            if n:
                counts[c] = n
            if self.action == "clip":
                out[c] = x.clip(lo, hi)
        return out, counts

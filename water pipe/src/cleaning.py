"""Cleaning with a full log: duplicates, units, outliers, drift, missing-value report, dataset shift.
Imputation itself is done later, fitted on the TRAIN split only (see features.RowEncoder)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import NUMERIC_COLS

LOG = logging.getLogger("water_pipeline")

# factor to standard unit (bar, m3h, mm); temperature handled separately
UNIT_DIM = {"pressure_in": "pressure", "pressure_out": "pressure", "flow_in": "flow", "flow_out": "flow",
            "temperature": "temp", "ambient_temperature": "temp", "turbidity": "turbidity",
            "diameter": "length", "wall_thickness": "length"}
FACTORS = {
    "pressure": {"bar": 1.0, "kpa": 0.01, "mpa": 10.0, "psi": 0.0689476, "mh2o": 0.0980665, "m": 0.0980665,
                 "kgcm2": 0.980665, "pa": 1e-5},
    "flow": {"m3h": 1.0, "m3/h": 1.0, "ls": 3.6, "l/s": 3.6, "lps": 3.6, "lmin": 0.06, "mld": 1000 / 24,
             "gpm": 0.2271247, "m3s": 3600.0},
    "turbidity": {"ntu": 1.0, "fnu": 1.0},
    "length": {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4},
}
STANDARD = {"pressure": "bar", "flow": "m3h", "temp": "c", "turbidity": "ntu", "length": "mm"}


class CleaningLog:
    def __init__(self):
        self.entries: list[dict] = []

    def add(self, rule: str, columns, affected: int, detail: str = "", level: str = "change"):
        e = {"rule": rule, "columns": list(columns) if not isinstance(columns, str) else [columns],
             "affected": int(affected), "detail": detail, "level": level}
        self.entries.append(e)
        LOG.info("[clean] %s | %s | affected=%s | %s", rule, e["columns"], affected, detail)

    def save(self, reports_dir: Path):
        reports_dir.mkdir(parents=True, exist_ok=True)
        with open(reports_dir / "cleaning_log.json", "w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)
        with open(reports_dir / "cleaning_log.txt", "w", encoding="utf-8") as f:
            for i, e in enumerate(self.entries, 1):
                f.write(f"{i}. [{e['level'].upper()}] {e['rule']}\n   columns: {', '.join(e['columns']) or '-'}\n"
                        f"   rows/values affected: {e['affected']}\n   {e['detail']}\n\n")


def convert_value(x, dim: str, unit: str):
    unit = unit.strip().lower()
    if dim == "temp":
        if unit in ("c", "celsius"):
            return x
        if unit in ("f", "fahrenheit"):
            return (x - 32.0) * 5.0 / 9.0
        if unit in ("k", "kelvin"):
            return x - 273.15
        raise ValueError(f"Unknown temperature unit '{unit}'")
    table = FACTORS[dim]
    if unit not in table:
        raise ValueError(f"Unknown {dim} unit '{unit}'. Known: {sorted(table)}")
    return x * table[unit]


def convert_units(df: pd.DataFrame, cfg: dict, log: CleaningLog, units_override: dict | None = None,
                  per_file: dict | None = None) -> pd.DataFrame:
    """Convert declared units to the standard ones. Declared per column (default) and/or per file."""
    default = units_override if units_override is not None else (cfg.get("units", {}).get("default") or {})
    per_file = per_file if per_file is not None else (cfg.get("units", {}).get("per_file") or {})
    for col, dim in UNIT_DIM.items():
        if col not in df.columns:
            continue
        n_changed = 0
        files = df["_file"] if "_file" in df.columns else pd.Series("", index=df.index)
        unit_per_row = files.map(lambda f: (per_file.get(f, {}) or {}).get(col, default.get(col)))
        for unit in unit_per_row.dropna().unique():
            if unit.strip().lower() == STANDARD[dim]:
                continue
            m = (unit_per_row == unit) & df[col].notna()
            df.loc[m, col] = convert_value(df.loc[m, col], dim, unit)
            n_changed += int(m.sum())
            log.add("unit_conversion", col, int(m.sum()), f"{unit} -> {STANDARD[dim]}")
    return df


def warn_undeclared_units(df: pd.DataFrame, cfg: dict, log: CleaningLog) -> None:
    """Heuristic only: warn, never convert silently."""
    default = cfg.get("units", {}).get("default") or {}
    per_file = cfg.get("units", {}).get("per_file") or {}
    limits = {"pressure_in": (0.2, 25), "pressure_out": (0.0, 25), "flow_in": (0, 5000), "flow_out": (0, 5000),
              "temperature": (0, 45), "ambient_temperature": (-20, 50), "turbidity": (0, 1000)}
    for col, (lo, hi) in limits.items():
        if col not in df.columns or "_file" not in df.columns:
            continue
        for f, g in df.groupby("_file"):
            declared = (per_file.get(f, {}) or {}).get(col, default.get(col))
            med = g[col].median()
            if declared is None and pd.notna(med) and not (lo <= med <= hi):
                log.add("unit_warning", col, int(g[col].notna().sum()),
                        f"{f}: median {med:.3g} outside the plausible range for standard units "
                        f"[{lo},{hi}]. Possible unit mismatch (psi/kPa/gpm/F?). Declare it in config.yaml -> units.",
                        level="warning")
    if df["source"].nunique() > 1:
        for col in [c for c in UNIT_DIM if c in df.columns]:
            med = df.groupby("source")[col].median().abs().replace(0, np.nan).dropna()
            if len(med) > 1 and med.max() / med.min() > 8:
                log.add("unit_warning", col, 0, f"Source medians differ by >8x ({med.round(3).to_dict()}). "
                        f"Check units or dataset shift.", level="warning")


def remove_duplicates(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    subset = [c for c in df.columns if c != "_file"]
    n = int(df.duplicated(subset=subset).sum())
    log.add("remove_exact_duplicates", [], n, f"{n} exact duplicate rows removed (of {len(df)})")
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def handle_outliers(df: pd.DataFrame, cfg: dict, log: CleaningLog) -> pd.DataFrame:
    """Default = FLAG only (water hammer transients look like outliers). Never drops rows."""
    c = cfg["cleaning"]
    method, k, action = c["outlier_method"], float(c["outlier_threshold"]), c["outlier_action"]
    cols = [x for x in NUMERIC_COLS if x in df.columns and df[x].dtype.kind == "f"
            and x not in ("pump_status", "valve_status")]
    total_flag = np.zeros(len(df), dtype=int)
    for col in cols:
        lo = pd.Series(np.nan, index=df.index)
        hi = pd.Series(np.nan, index=df.index)
        for _, idx in df.groupby("source").groups.items():
            x = df.loc[idx, col].dropna()
            if len(x) < 20:
                continue
            if method == "iqr":
                q1, q3 = x.quantile(.25), x.quantile(.75)
                a, b = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            else:
                med = x.median()
                mad = 1.4826 * (x - med).abs().median()
                if mad == 0:
                    continue
                a, b = med - k * mad, med + k * mad
            lo.loc[idx], hi.loc[idx] = a, b
        out = (df[col] < lo) | (df[col] > hi)
        n = int(out.sum())
        if n:
            total_flag += out.values.astype(int)
            if action == "clip":
                df[col] = df[col].clip(lower=lo, upper=hi)
            log.add("outliers_" + action, col, n, f"{method} threshold={k}; "
                    + ("values clipped" if action == "clip" else "values flagged only (kept unchanged)"))
    df["n_outlier_cols"] = total_flag
    return df


def check_drift(df: pd.DataFrame, cfg: dict, log: CleaningLog) -> pd.DataFrame:
    """Linear drift of 'normal' data per (source, section, sensor). Report; correct only if enabled."""
    c = cfg["cleaning"]
    if not c.get("drift_check", True) or "timestamp" not in df.columns:
        return df
    normal = cfg.get("normal_label", "normal")
    keys = ["source"] + (["section"] if "section" in df.columns else [])
    for key, g in df.dropna(subset=["timestamp"]).groupby(keys):
        gn = g[g["label"] == normal].sort_values("timestamp")
        for col in c.get("drift_columns", []):
            if col not in df.columns:
                continue
            x = gn[["timestamp", col]].dropna()
            if len(x) < 50:
                continue
            t = (x["timestamp"] - x["timestamp"].iloc[0]).dt.total_seconds().values
            if t[-1] <= 0 or x[col].std() == 0:
                continue
            slope, _ = np.polyfit(t, x[col].values, 1)
            shift = slope * t[-1]
            ratio = abs(shift) / x[col].std()
            if ratio >= c["drift_threshold"]:
                corrected = c.get("drift_correct", False)
                if corrected:
                    gi = g.index
                    t0 = x["timestamp"].iloc[0]
                    tt = (df.loc[gi, "timestamp"] - t0).dt.total_seconds()
                    df.loc[gi, col] = df.loc[gi, col] - slope * tt
                log.add("sensor_drift_" + ("corrected" if corrected else "detected"), col, len(g),
                        f"{key}: linear shift {shift:.3g} over the period = {ratio:.2f} x std of normal data"
                        + ("" if corrected else " (NOT corrected; set cleaning.drift_correct: true)"),
                        level="change" if corrected else "warning")
    return df


def report_missing(df: pd.DataFrame, log: CleaningLog) -> dict:
    cols = [c for c in NUMERIC_COLS + ["pipe_material"] if c in df.columns]
    pct = (df[cols].isna().mean() * 100).round(2)
    log.add("missing_value_report", [c for c in cols if pct[c] > 0],
            int(df[cols].isna().sum().sum()),
            "missing %: " + ", ".join(f"{c}={pct[c]}" for c in cols if pct[c] > 0)
            + ". Imputation is fitted on the TRAIN split only.", level="info")
    return pct.to_dict()


def source_shift_check(df: pd.DataFrame, cfg: dict, log: CleaningLog, seed: int = 0) -> None:
    """If a quick classifier predicts the SOURCE from sensor values far better than chance, warn."""
    if df["source"].nunique() < 2:
        return
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    cols = [c for c in NUMERIC_COLS if c in df.columns and df[c].dtype.kind == "f" and df[c].notna().mean() > .5]
    if not cols:
        return
    sub = df.sample(min(len(df), 5000), random_state=seed)
    X = sub[cols].fillna(sub[cols].median())
    y = sub["source"]
    if y.value_counts().min() < 5:
        return
    acc = cross_val_score(RandomForestClassifier(100, max_depth=6, random_state=seed, n_jobs=-1), X, y,
                          cv=3).mean()
    chance = y.value_counts(normalize=True).max()
    if acc > max(0.9, chance + 0.2):
        log.add("dataset_shift_warning", cols, 0,
                f"Source can be predicted from sensor values with CV accuracy {acc:.2f} (majority baseline "
                f"{chance:.2f}). Sources differ systematically; if faults map to sources, the model may "
                f"learn the source instead of the fault.", level="warning")


def clean(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, CleaningLog, dict]:
    log = CleaningLog()
    n0 = len(df)
    log.add("rows_before_cleaning", [], n0, f"{n0} rows", level="info")
    if cfg["cleaning"].get("remove_duplicates", True):
        df = remove_duplicates(df, log)
    warn_undeclared_units(df, cfg, log)
    df = convert_units(df, cfg, log)
    df = handle_outliers(df, cfg, log)
    df = check_drift(df, cfg, log)
    missing = report_missing(df, log)
    source_shift_check(df, cfg, log, cfg.get("seed", 0))
    log.add("rows_after_cleaning", [], len(df), f"{len(df)} rows (no rows are ever dropped except duplicates)",
            level="info")
    return df, log, {"rows_before": n0, "rows_after": len(df), "missing_pct": missing}

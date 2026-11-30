"""Load, map, validate and merge real data files (CSV / XLSX). Never fabricates data."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import file_hash, resolve_path

LOG = logging.getLogger("water_pipeline")

IDENTITY_COLS = ["timestamp", "section", "label"]
SENSOR_NUMERIC = ["pressure_in", "pressure_out", "flow_in", "flow_out", "temperature", "vibration",
                  "acoustic", "pump_status", "valve_status"]
QUALITY_NUMERIC = ["turbidity", "ph", "chlorine_residual", "conductivity_or_tds",
                   "dissolved_oxygen", "iron_or_colour"]
ENV_NUMERIC = ["soil_moisture", "soil_resistivity", "soil_ph", "ambient_temperature", "rainfall",
               "groundwater_level", "wall_thickness_loss", "coating_condition"]
PIPE_NUMERIC = ["pipe_age", "diameter", "wall_thickness", "burial_depth"]
CATEGORICAL_CANDIDATES = ["pipe_material", "coating_condition", "pump_status", "valve_status"]
NUMERIC_COLS = SENSOR_NUMERIC + QUALITY_NUMERIC + ENV_NUMERIC + PIPE_NUMERIC
ALL_EXPECTED = IDENTITY_COLS + NUMERIC_COLS + ["pipe_material"]
STATIC_COLS = ["pipe_age", "diameter", "wall_thickness", "burial_depth", "pipe_material", "soil_resistivity"]


def _list_files(data_dir: Path) -> list[Path]:
    files = [p for p in sorted(data_dir.glob("*"))
             if p.suffix.lower() in (".csv", ".xlsx", ".xls") and p.name.lower() != "template.csv"]
    return files


def _read_one(path: Path, cfg: dict) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=cfg.get("data", {}).get("excel_sheet", 0))


def apply_column_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """mapping is {canonical: user_name}; matching of user names is case/space-insensitive."""
    inv = {str(v).strip().lower(): k for k, v in (mapping or {}).items()}
    rename = {}
    for c in df.columns:
        key = str(c).strip().lower()
        if key in inv:
            rename[c] = inv[key]
        else:
            rename[c] = key.replace(" ", "_")
    return df.rename(columns=rename)


def normalise_labels(s: pd.Series, label_map: dict) -> pd.Series:
    lm = {str(k).strip().lower(): str(v).strip().lower() for k, v in (label_map or {}).items()}
    s = s.astype(str).str.strip().str.lower()
    return s.map(lambda x: lm.get(x, x))


def coerce_types(df: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Numeric columns -> float; candidate categorical columns kept as text if not numeric."""
    types, coerced = {}, {}
    for c in NUMERIC_COLS + ["pipe_material"]:
        if c not in df.columns:
            continue
        if c == "pipe_material":
            df[c] = df[c].astype("string").str.strip().str.lower().astype(object)
            df.loc[df[c].isna(), c] = np.nan
            types[c] = "categorical"
            continue
        before = df[c].notna().sum()
        num = pd.to_numeric(df[c], errors="coerce")
        lost = int(before - num.notna().sum())
        if c in CATEGORICAL_CANDIDATES and before > 0 and lost > 0.05 * before:
            df[c] = df[c].astype("string").str.strip().str.lower().astype(object)
            types[c] = "categorical"
        else:
            df[c] = num.astype(float)
            types[c] = "numeric"
            if lost:
                coerced[c] = lost
    report["column_types"] = types
    report["values_coerced_to_nan"] = coerced
    if coerced:
        LOG.warning("Non-numeric values turned into NaN: %s", coerced)
    return df


def load_data(cfg: dict) -> tuple[pd.DataFrame | None, dict]:
    """Return (merged dataframe or None if no real data, report dict)."""
    data_dir = resolve_path(cfg, "data_dir")
    data_dir.mkdir(parents=True, exist_ok=True)
    files = _list_files(data_dir)
    report: dict = {"files": [], "columns_found": [], "columns_missing": []}
    frames = []
    for p in files:
        try:
            raw = _read_one(p, cfg)
        except Exception as e:  # noqa: BLE001
            LOG.error("Could not read %s: %s", p.name, e)
            continue
        if len(raw) == 0:
            LOG.warning("%s has a header but no rows - ignored", p.name)
            continue
        df = apply_column_mapping(raw, cfg.get("column_mapping"))
        found = [c for c in ALL_EXPECTED if c in df.columns]
        missing = [c for c in ALL_EXPECTED if c not in df.columns]
        src = (cfg.get("source_map") or {}).get(p.name, p.stem)
        if "source" not in df.columns:
            df["source"] = src
        df["_file"] = p.name
        report["files"].append({"name": p.name, "rows": int(len(df)), "sha256": file_hash(p),
                                "columns_found": found, "columns_missing": missing})
        frames.append(df)
    if not frames:
        return None, report
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "label" not in df.columns:
        raise ValueError("No 'label' column found. Add it, or map it in config.yaml -> column_mapping.")
    df["label"] = normalise_labels(df["label"], cfg.get("label_map"))
    if "section" in df.columns:
        df["section"] = df["section"].astype(str).str.strip().str.upper()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        bad = int(df["timestamp"].isna().sum())
        if bad:
            LOG.warning("%d rows have unparseable timestamps (kept, but cannot be windowed)", bad)
    df = coerce_types(df, report)
    report["columns_found"] = [c for c in ALL_EXPECTED if c in df.columns]
    report["columns_missing"] = [c for c in ALL_EXPECTED if c not in df.columns]
    LOG.info("Loaded %d rows from %d file(s). Columns found: %s", len(df), len(frames), report["columns_found"])
    LOG.warning("Columns NOT found (ignored): %s", report["columns_missing"])
    return df, report


def inspect_raw(df: pd.DataFrame, cfg: dict) -> dict:
    """Summary shown BEFORE training: shape, classes, missing, duplicates, gaps, small classes."""
    normal = cfg.get("normal_label", "normal")
    s: dict = {"shape": list(df.shape)}
    s["class_counts_label"] = df["label"].value_counts().to_dict()
    if "section" in df.columns:
        s["class_counts_section"] = df["section"].value_counts().to_dict()
        s["label_by_section"] = pd.crosstab(df["section"], df["label"]).to_dict()
    s["rows_per_source"] = df["source"].value_counts().to_dict()
    s["label_by_source"] = pd.crosstab(df["source"], df["label"]).to_dict()
    feature_cols = [c for c in NUMERIC_COLS + ["pipe_material"] if c in df.columns]
    s["missing_pct"] = (df[feature_cols].isna().mean() * 100).round(2).to_dict()
    s["exact_duplicate_rows"] = int(df.drop(columns=["_file"], errors="ignore").duplicated().sum())
    mn = cfg.get("data", {}).get("min_samples_per_class", 30)
    s["classes_below_min_samples"] = {k: int(v) for k, v in s["class_counts_label"].items() if v < mn}
    if "section" in df.columns:
        s["sections_below_min_samples"] = {k: int(v) for k, v in s["class_counts_section"].items() if v < mn}
    if normal not in s["class_counts_label"]:
        s.setdefault("warnings", []).append(f"No rows labelled '{normal}' - cannot compute false-alarm rate.")
    if "timestamp" in df.columns and df["timestamp"].notna().any():
        gaps = {}
        keys = ["source"] + (["section"] if "section" in df.columns else [])
        max_gap = cfg["windowing"]["max_gap_seconds"]
        for k, g in df.dropna(subset=["timestamp"]).sort_values("timestamp").groupby(keys):
            d = g["timestamp"].diff().dt.total_seconds().dropna()
            if len(d):
                gaps[str(k)] = {"median_interval_s": float(d.median()), "gaps_over_max": int((d > max_gap).sum())}
        s["timestamp_gaps"] = gaps
    # label confounded with source -> dataset-shift risk
    lbs = pd.crosstab(df["source"], df["label"])
    only_one = [lab for lab in lbs.columns if (lbs[lab] > 0).sum() == 1]
    if df["source"].nunique() > 1 and only_one:
        s.setdefault("warnings", []).append(
            f"DATASET-SHIFT RISK: label(s) {only_one} occur in only ONE source. The model may learn the "
            f"network/source instead of the fault. Interpret results with care.")
    for w in s.get("warnings", []):
        LOG.warning(w)
    return s

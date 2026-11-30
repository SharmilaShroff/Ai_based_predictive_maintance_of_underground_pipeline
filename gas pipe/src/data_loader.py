"""Load / validate / merge real data files (CSV, XLSX). Never generates data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger, path_for

log = get_logger()

ID_COLUMNS = [
    "timestamp", "section", "label", "leak", "severity", "inspection_priority",
    "source_file", "area", "sensor_id", "latitude", "longitude",
    "gas_release_volume_mscf", "estimated_damage_cost_usd", "ignite_fire_hazard"
]
NUMERIC_COLUMNS = [
    "pressure_in", "pressure_out", "flow_in", "flow_out", "temperature", "vibration", "acoustic",
    "methane", "co2", "h2s", "moisture_content", "water_dew_point", "gas_density", "gas_velocity",
    "humidity", "ambient_temperature", "rainfall", "salinity_or_chloride", "wall_thickness_loss",
    "soil_resistivity", "pipe_age", "diameter", "wall_thickness", "wall_loss_pct",
    "pressure_sensor_1", "pressure_sensor_2", "accel_magnitude_g", "accel_x_g", "accel_y_g", "accel_z_g",
    "burial_depth_m", "capacity_utilization_pct"
]
CATEGORICAL_COLUMNS = ["compressor_status", "coating_condition", "pipe_material"]
BASE_FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
IGNORED_FILES = {"readme.md", "template.csv"}


class NoDataError(RuntimeError):
    """Raised when data/ holds no real data (only README/template)."""


def _norm(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


def list_data_files(data_dir: Path) -> list[Path]:
    files = [p for p in sorted(Path(data_dir).glob("*"))
             if p.suffix.lower() in (".csv", ".xlsx") and p.name.lower() not in IGNORED_FILES]
    return files


def read_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        try:
            return pd.read_csv(path)
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin1")
    sheets = pd.read_excel(path, sheet_name=None)  # all sheets
    return pd.concat(sheets.values(), ignore_index=True) if sheets else pd.DataFrame()


def apply_column_mapping(df: pd.DataFrame, mapping: dict | None) -> pd.DataFrame:
    """Rename user columns to standard names. mapping = {standard: user_name}."""
    mapping = mapping or {}
    rename, norm_cols = {}, {_norm(c): c for c in df.columns}
    known = set(ID_COLUMNS + BASE_FEATURE_COLUMNS + ["source"])
    for std, user in mapping.items():
        if user in df.columns:
            rename[user] = std
        elif _norm(user) in norm_cols:
            rename[norm_cols[_norm(user)]] = std
        else:
            log.warning("config column mapping %s -> %r not found in file", std, user)
    for c in df.columns:  # auto-match standard names ignoring case/spaces
        if c not in rename and _norm(c) in known and c != _norm(c):
            rename[c] = _norm(c)
    return df.rename(columns=rename)


def load_frames(cfg: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Return ({file_name: mapped DataFrame}, report). Raises NoDataError if no real rows."""
    data_dir = path_for(cfg, "data_dir")
    frames, report = {}, {"files": {}, "data_dir": str(data_dir)}
    for p in list_data_files(data_dir):
        try:
            df = read_file(p)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Could not read {p.name}: {e}") from e
        if len(df) == 0:
            log.warning("%s has a header but no rows - ignored", p.name)
            continue
        df = apply_column_mapping(df, cfg.get("columns"))
        found = [c for c in ID_COLUMNS + BASE_FEATURE_COLUMNS if c in df.columns]
        missing = [c for c in ID_COLUMNS + BASE_FEATURE_COLUMNS if c not in df.columns]
        report["files"][p.name] = {"rows": len(df), "found": found, "missing": missing}
        frames[p.name] = df
    if not frames:
        raise NoDataError(
            f"No real data found in '{data_dir}'. Only README.md/template.csv are present.\n"
            "Add your real .csv/.xlsx files to data/ (see data/README.md), set column names in "
            "config.yaml -> columns, declare units in config.yaml -> units, then re-run.")
    return frames, report


def merge_frames(frames: dict[str, pd.DataFrame], cfg: dict, clog=None) -> pd.DataFrame:
    """Concatenate files, add `source`, normalise labels/sections/timestamps."""
    parts = []
    for name, df in frames.items():
        d = df.copy()
        if "source" not in d.columns:
            d["source"] = Path(name).stem
        parts.append(d)
    df = pd.concat(parts, ignore_index=True, sort=False)

    if "label" not in df.columns:
        raise ValueError("Required column 'label' (fault type) was not found in any file. "
                         "Map it in config.yaml -> columns.")
    aliases = {_norm(k): v for k, v in (cfg.get("labels", {}).get("aliases") or {}).items()}
    lab = df["label"].astype(str).map(_norm)
    df["label"] = lab.map(lambda x: aliases.get(x, x))
    if "section" not in df.columns:
        log.warning("No 'section' column: section task will be skipped (single section 'ALL').")
        df["section"] = "ALL"
    df["section"] = df["section"].astype(str).str.strip().str.upper()
    df["source"] = df["source"].astype(str)

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        n_bad = int(ts.isna().sum())
        if n_bad:
            msg = f"{n_bad} unparseable/missing timestamps (rows kept but cannot be windowed)"
            log.warning(msg)
            if clog is not None:
                clog.warn(msg)
        df["timestamp"] = ts
    shift_warnings(df, clog)
    return df


def shift_warnings(df: pd.DataFrame, clog=None) -> list[str]:
    """Warn about dataset-shift risk when several sources exist."""
    warns = []
    n_src = df["source"].nunique()
    if n_src > 1:
        ct = pd.crosstab(df["label"], df["source"])
        only_one = [lab for lab, row in ct.iterrows() if (row > 0).sum() == 1]
        warns.append(
            f"DATASET-SHIFT RISK: {n_src} sources merged. Labels found in only ONE source: "
            f"{only_one or 'none'}. A model can learn the source (sensor type, units, sampling) "
            "instead of the fault. 'source' is excluded from model features, but check "
            "reports/data_summary.txt (source-separability probe).")
    for w in warns:
        log.warning(w)
        if clog is not None:
            clog.warn(w)
    return warns


def finalize_order(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by (source, section, timestamp), reset index, add per-group position `_pos`."""
    sort_cols = ["source", "section"] + (["timestamp"] if "timestamp" in df.columns else [])
    df = df.sort_values(sort_cols, kind="stable").reset_index(drop=True)
    df["_pos"] = df.groupby(["source", "section"]).cumcount()
    return df


def has_timeseries(df: pd.DataFrame) -> bool:
    return "timestamp" in df.columns and df["timestamp"].notna().any()


def inspect_summary(df: pd.DataFrame, cfg: dict, load_report: dict) -> dict:
    """Pre-training summary: shape, columns, class counts, missing, duplicates, gaps, shift."""
    s: dict = {"shape": list(df.shape), "files": load_report.get("files", {})}
    present = [c for c in BASE_FEATURE_COLUMNS if c in df.columns]
    s["columns_found"] = present
    s["columns_missing"] = [c for c in BASE_FEATURE_COLUMNS if c not in df.columns]
    s["class_counts_label"] = df["label"].value_counts().to_dict()
    s["class_counts_section"] = df["section"].value_counts().to_dict()
    s["label_by_section"] = pd.crosstab(df["section"], df["label"]).to_dict()
    s["label_by_source"] = pd.crosstab(df["source"], df["label"]).to_dict()
    mc = cfg["split"].get("min_class_samples", 30)
    s["classes_too_few_samples"] = [k for k, v in s["class_counts_label"].items() if v < mc]
    s["missing_pct"] = {c: round(100 * float(df[c].isna().mean()), 2) for c in present}
    s["duplicate_rows"] = int(df.drop(columns=["_pos"], errors="ignore").duplicated().sum())
    s["time_series"] = bool(has_timeseries(df))
    if s["time_series"]:
        gaps = {}
        maxgap = cfg["windowing"]["max_gap_seconds"]
        for (src, sec), g in df.dropna(subset=["timestamp"]).groupby(["source", "section"]):
            dt = g["timestamp"].sort_values().diff().dt.total_seconds().dropna()
            if len(dt):
                gaps[f"{src}/{sec}"] = {"median_dt_s": float(dt.median()), "max_dt_s": float(dt.max()),
                                        "n_gaps_over_max": int((dt > maxgap).sum())}
        s["timestamp_gaps"] = gaps
    s["source_probe"] = source_probe(df, present)
    s["warnings"] = []
    if s["classes_too_few_samples"]:
        s["warnings"].append(f"Classes with < {mc} samples: {s['classes_too_few_samples']}")
    if s["source_probe"].get("accuracy", 0) > 0.9:
        s["warnings"].append("Source is predictable from sensor features (>90%): strong dataset-shift risk.")
    return s


def source_probe(df: pd.DataFrame, cols: list[str]) -> dict:
    """Can a quick RF tell which file a row came from? High accuracy => dataset shift risk."""
    if df["source"].nunique() < 2:
        return {"note": "single source"}
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import cross_val_score
        X = df[[c for c in cols if c in NUMERIC_COLUMNS]].apply(pd.to_numeric, errors="coerce")
        X = X.dropna(axis=1, how="all")
        if X.shape[1] == 0:
            return {"note": "no numeric columns"}
        X = X.fillna(X.median())
        if len(X) > 5000:
            idx = X.sample(5000, random_state=0).index
            X, y = X.loc[idx], df.loc[idx, "source"]
        else:
            y = df["source"]
        if y.value_counts().min() < 3:
            return {"note": "a source has <3 rows"}
        acc = cross_val_score(RandomForestClassifier(100, random_state=0, n_jobs=-1), X, y, cv=3).mean()
        return {"accuracy": float(acc), "n_sources": int(y.nunique())}
    except Exception as e:  # noqa: BLE001
        return {"note": f"probe failed: {e}"}


def summary_text(s: dict) -> str:
    L = ["=== DATA SUMMARY ===", f"shape: {s['shape']}  time_series: {s['time_series']}",
         f"columns found: {s['columns_found']}", f"columns missing: {s['columns_missing']}",
         f"label counts: {s['class_counts_label']}", f"section counts: {s['class_counts_section']}",
         f"duplicate rows: {s['duplicate_rows']}", "missing % per column:"]
    L += [f"  {k}: {v}%" for k, v in s["missing_pct"].items()]
    L.append(f"source probe: {s['source_probe']}")
    if s.get("timestamp_gaps"):
        L.append("timestamp gaps per group: " + str(s["timestamp_gaps"]))
    L += ["WARNINGS:"] + [f"  - {w}" for w in s["warnings"]] if s["warnings"] else ["no warnings"]
    return "\n".join(L)

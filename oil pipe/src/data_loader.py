"""Load, map, validate and merge real data files from data/ (CSV / XLSX)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import CleaningLog, resolve_dir, sha256_file

log = logging.getLogger("pipeline")

EXPECTED_COLUMNS = {
    "meta": ["timestamp", "section", "label"],
    "operating": ["pressure_in", "pressure_out", "flow_in", "flow_out", "temperature",
                  "vibration", "acoustic"],
    "atmosphere_corrosion": ["humidity", "ambient_temperature", "rainfall",
                             "salinity_or_chloride", "wall_thickness_loss", "coating_condition"],
    "pipe_info": ["pipe_age", "pipe_material", "diameter", "wall_thickness"],
}
ALL_EXPECTED = [c for group in EXPECTED_COLUMNS.values() for c in group]
META_COLUMNS = ["timestamp", "section", "label", "source", "_row_id"]
IGNORED_FILES = {"template.csv", "readme.md"}
SUPPORTED_SUFFIXES = {".csv", ".xlsx"}


@dataclass
class LoadResult:
    df: pd.DataFrame
    files: list = field(default_factory=list)
    columns_found: list = field(default_factory=list)
    columns_missing: list = field(default_factory=list)
    has_data: bool = False
    message: str = ""


def _norm(name) -> str:
    return re.sub(r"\s+", " ", str(name).strip()).lower()


def build_rename_map(columns, mapping: dict | None) -> dict:
    """Return {original_column: canonical_name}. `mapping` is canonical -> user column name.
    Canonical names that already appear (case-insensitive, spaces -> underscores) are kept."""
    user_to_canon = {_norm(v): k for k, v in (mapping or {}).items() if v}
    canon_set = set(ALL_EXPECTED) | {"source"}
    rename, used = {}, set()
    for col in columns:
        n = _norm(col)
        canon = user_to_canon.get(n) or (n.replace(" ", "_") if n.replace(" ", "_") in canon_set else None)
        if canon and canon not in used:
            rename[col] = canon
            used.add(canon)
    return rename


def list_data_files(data_dir: Path) -> list[Path]:
    files = []
    for p in sorted(Path(data_dir).glob("*")):
        if p.name.lower() in IGNORED_FILES or p.name.startswith(("~$", ".")):
            continue
        if p.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(p)
    return files


def read_table(path: Path) -> dict[str, pd.DataFrame]:
    """Return {sheet_or_file_name: DataFrame}."""
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if df.shape[1] == 1:  # maybe ; or tab separated
            df = pd.read_csv(path, sep=None, engine="python")
        return {path.name: df}
    sheets = pd.read_excel(path, sheet_name=None)
    non_empty = {k: v for k, v in sheets.items() if len(v) > 0}
    if len(non_empty) <= 1:
        return {path.name: next(iter(non_empty.values()))} if non_empty else {}
    return {f"{path.name}::{k}": v for k, v in non_empty.items()}


def normalise_values(df: pd.DataFrame, cfg: dict, clog: CleaningLog) -> pd.DataFrame:
    """Normalise label/section text, parse timestamps."""
    aliases = {_norm(k).replace(" ", "_"): v for k, v in (cfg.get("labels", {}).get("aliases") or {}).items()}
    if "label" in df.columns:
        lab = df["label"].astype("object").where(df["label"].notna(), None)
        lab = lab.map(lambda x: None if x is None else re.sub(r"\s+", "_", str(x).strip().lower()))
        lab = lab.map(lambda x: aliases.get(x, x) if x is not None else None)
        df["label"] = lab
    if "section" in df.columns:
        sec = df["section"].astype("object").where(df["section"].notna(), None)
        df["section"] = sec.map(lambda x: None if x is None or str(x).strip() == "" else str(x).strip().upper())
    if "timestamp" in df.columns:
        ts = df["timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            parsed = pd.to_datetime(ts, unit="s", errors="coerce")
            clog.add("timestamp parsed as seconds since epoch (numeric column)", "timestamp", len(ts))
        else:
            parsed = pd.to_datetime(ts, errors="coerce")
        n_bad = int(parsed.isna().sum() - ts.isna().sum())
        if n_bad > 0:
            clog.warn(f"{n_bad} timestamp values could not be parsed (set to NaT).")
        df["timestamp"] = parsed
    return df


def load_data(cfg: dict, clog: CleaningLog | None = None) -> LoadResult:
    """Load every supported file in data_dir, apply column mapping, add `source`, merge."""
    clog = clog or CleaningLog()
    data_dir = resolve_dir(cfg, "data_dir")
    files = list_data_files(data_dir)
    if not files:
        return LoadResult(pd.DataFrame(), has_data=False,
                          message=f"No data files found in {data_dir} (only template/README present).")
    glob_map = cfg.get("columns", {}).get("mapping") or {}
    per_file = cfg.get("columns", {}).get("per_file") or {}
    frames, file_reports = [], []
    for path in files:
        mapping = {**glob_map, **(per_file.get(path.name) or {})}
        for name, raw in read_table(path).items():
            raw = raw.copy()
            raw.columns = [str(c).strip() for c in raw.columns]
            rename = build_rename_map(raw.columns, mapping)
            df = raw.rename(columns=rename)
            df = df.loc[:, ~df.columns.duplicated()]
            df["source"] = name
            found = [c for c in ALL_EXPECTED if c in df.columns]
            missing = [c for c in ALL_EXPECTED if c not in df.columns]
            unmapped = [c for c in raw.columns if c not in rename]
            file_reports.append({"file": name, "sha256": sha256_file(path), "rows": len(df),
                                 "columns_found": found, "columns_missing": missing,
                                 "unmapped_columns_ignored": unmapped})
            log.info("Loaded %s: %d rows, found %d/%d expected columns", name, len(df), len(found), len(ALL_EXPECTED))
            if missing:
                log.info("  missing in %s: %s", name, ", ".join(missing))
            if unmapped:
                log.info("  unmapped (ignored) in %s: %s", name, ", ".join(map(str, unmapped)))
            frames.append(df)
    df = pd.concat(frames, ignore_index=True, sort=False)
    if "label" not in df.columns:
        return LoadResult(df, files=file_reports, has_data=False,
                          message="Data files were found but no `label` column could be identified. "
                                  "Map it in config.yaml -> columns.mapping.")
    df = normalise_values(df, cfg, clog)
    n_nolabel = int(df["label"].isna().sum())
    if n_nolabel:
        df = df[df["label"].notna()].copy()
        clog.add("dropped rows with missing label (cannot be used for supervised training)", "label", n_nolabel)
    if "section" not in df.columns:
        clog.warn("No `section` column: the section-localisation task will be skipped.")
        df["section"] = "unknown"
    else:
        n_ns = int(df["section"].isna().sum())
        if n_ns:
            clog.add("missing section filled with 'unknown'", "section", n_ns)
            df["section"] = df["section"].fillna("unknown")
    df = df.reset_index(drop=True)
    df["_row_id"] = np.arange(len(df))
    found = [c for c in ALL_EXPECTED if c in df.columns]
    missing = [c for c in ALL_EXPECTED if c not in df.columns]
    clog.add("rows loaded from data files", None, len(df), f"{len(file_reports)} table(s)")
    return LoadResult(df, files=file_reports, columns_found=found, columns_missing=missing,
                      has_data=len(df) > 0, message="ok")


NO_DATA_HELP = """
==============================  NO REAL DATA FOUND  ==============================
{why}

What I need from you (nothing was trained, no data was invented):
  1. Put your real .csv / .xlsx file(s) inside:  {data_dir}
  2. Each file needs at least a `label` column (normal, atmospheric_corrosion,
     blockage, leakage, damage). Recommended: `section` and `timestamp`, plus any
     of the sensor / environment / pipe columns listed in data/README.md.
  3. If your column names differ, map them in config.yaml -> columns.mapping.
  4. If units differ (psi, L/s, Fahrenheit ...), declare them in config.yaml -> units.
  5. Then run:  python -m src.train --inspect     (summary + cleaning log, no training)
                python -m src.train               (full pipeline)
==================================================================================
"""

"""Pre-training data inspection: shape, columns, units, class counts, missing values, timestamp gaps,
small classes and dataset-shift signals. Shown to the user BEFORE training."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

from .data_loader import ALL_EXPECTED, META_COLUMNS
from .cleaning import COLUMN_GROUP, GROUPS


def source_shift_check(df: pd.DataFrame, normal_label: str, numeric_cols: list[str]) -> dict:
    """How well can the SOURCE be predicted from sensor values? High accuracy on `normal` rows means the
    files differ systematically, so a model may learn the source instead of the fault."""
    out = {"sources": int(df["source"].nunique())}
    if out["sources"] < 2 or not numeric_cols:
        return out
    base = df[df["label"] == normal_label]
    if base["source"].value_counts().min() < 20:
        base, out["basis"] = df, "all rows (too few normal rows per source)"
    else:
        out["basis"] = "normal rows only"
    base = base.sample(min(len(base), 20000), random_state=0)
    X = base[numeric_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).fillna(0)
    y = base["source"]
    cv = int(min(3, y.value_counts().min()))
    if cv < 2:
        return out
    acc = cross_val_score(RandomForestClassifier(100, random_state=0, n_jobs=-1, class_weight="balanced"), X, y,
                          cv=cv, scoring="balanced_accuracy").mean()
    out["source_prediction_balanced_accuracy"] = float(acc)
    out["chance"] = 1.0 / out["sources"]
    return out


def build_summary(df: pd.DataFrame, load, cfg: dict, has_time: bool, clog) -> dict:
    normal = cfg["project"]["normal_label"]
    num_cols = [c for c in ALL_EXPECTED if c in df.columns and c not in META_COLUMNS
                and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 0.9 * max(df[c].notna().sum(), 1)]
    s: dict = {"rows_after_loading_and_dedup": len(df), "files": load.files,
               "columns_found": load.columns_found, "columns_missing": load.columns_missing,
               "mode": "time-series (windowed)" if has_time else "static tabular (no windowing)"}
    s["class_counts_fault"] = df["label"].value_counts().to_dict()
    s["class_counts_section"] = df["section"].value_counts().to_dict()
    s["fault_by_section"] = pd.crosstab(df["label"], df["section"]).to_dict()
    s["fault_by_source"] = pd.crosstab(df["label"], df["source"]).to_dict()
    s["missing_pct"] = {c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns if c not in ("_row_id",)}
    minc = cfg["labels"]["min_class_samples"]
    s["small_classes"] = {k: v for k, v in s["class_counts_fault"].items() if v < minc}
    s["small_sections"] = {k: v for k, v in s["class_counts_section"].items() if v < minc and k != "unknown"}
    units = {}
    for col, grp in COLUMN_GROUP.items():
        if col in df.columns:
            units[col] = f"standard ({GROUPS[grp]['standard']}) after declared conversions"
    s["unit_standard"] = units
    warn: list[str] = []
    if s["small_classes"]:
        warn.append(f"Fault classes with fewer than {minc} samples: {s['small_classes']}")
    if s["small_sections"]:
        warn.append(f"Sections with fewer than {minc} samples: {s['small_sections']}")
    if normal not in s["class_counts_fault"]:
        warn.append(f"No '{normal}' rows present: false-alarm rate on normal operation cannot be computed.")
    # timestamp gaps
    if has_time:
        mg = cfg["windowing"].get("max_gap_seconds")
        gaps = {}
        for (src, sec), g in df.groupby(["source", "section"]):
            dt = g.sort_values("timestamp")["timestamp"].diff().dt.total_seconds().dropna()
            if len(dt):
                gaps[f"{src}/{sec}"] = {"median_step_s": float(dt.median()), "max_gap_s": float(dt.max()),
                                        "gaps_over_max": int((dt > mg).sum()) if mg else 0}
        s["timestamp_gaps"] = gaps
        if mg and any(v["gaps_over_max"] for v in gaps.values()):
            warn.append("Some series contain time gaps above windowing.max_gap_seconds; windows will not cross them.")
        if df["timestamp"].isna().any():
            warn.append(f"{int(df['timestamp'].isna().sum())} rows have no valid timestamp.")
    # dataset shift
    n_src = df["source"].nunique()
    if n_src > 1:
        ct = pd.crosstab(df["label"], df["source"])
        only_one = [lab for lab, row in ct.iterrows() if (row > 0).sum() == 1]
        if only_one:
            warn.append("DATASET-SHIFT RISK: these labels occur in only ONE source file: "
                        f"{only_one}. A model can reach a high score by recognising the file (sensor ranges, "
                        "sampling, units) instead of the fault. Treat the results with caution.")
        shift = source_shift_check(df, normal, num_cols)
        s["source_shift"] = shift
        acc = shift.get("source_prediction_balanced_accuracy")
        if acc is not None and acc > max(0.85, shift["chance"] + 0.3):
            warn.append(f"DATASET-SHIFT RISK: the source file can be predicted from sensor values with "
                        f"balanced accuracy {acc:.2f} (chance {shift['chance']:.2f}, {shift['basis']}).")
    s["warnings"] = warn + clog.warnings
    return s


def render_text(s: dict) -> str:
    L = ["DATA SUMMARY (before training)", "=" * 60,
         f"Rows (after dedup): {s['rows_after_loading_and_dedup']}", f"Mode: {s['mode']}",
         f"Files: {[f['file'] + ' (' + str(f['rows']) + ' rows)' for f in s['files']]}",
         f"Columns found: {s['columns_found']}", f"Columns MISSING: {s['columns_missing']}", "",
         f"Fault class counts: {s['class_counts_fault']}", f"Section counts: {s['class_counts_section']}", "",
         "Missing % (only columns with missing values): " + str({k: v for k, v in s["missing_pct"].items() if v > 0}), ""]
    if "timestamp_gaps" in s:
        L.append(f"Timestamp gaps: {s['timestamp_gaps']}")
    L += ["", "WARNINGS", "-" * 60] + ([f" - {w}" for w in s["warnings"]] or [" (none)"])
    return "\n".join(L)

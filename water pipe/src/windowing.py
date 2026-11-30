"""Sliding windows per (source, section) series. Never crosses gaps, sections or sources."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

LOG = logging.getLogger("water_pipeline")


def windowing_enabled(df: pd.DataFrame, cfg: dict) -> bool:
    mode = cfg["windowing"].get("enabled", "auto")
    has_ts = "timestamp" in df.columns and df["timestamp"].notna().any()
    if mode is True or str(mode).lower() == "true":
        if not has_ts:
            raise ValueError("windowing.enabled=true but no usable timestamp column.")
        return True
    if mode is False or str(mode).lower() == "false":
        return False
    return has_ts


def sort_and_segment(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Sort by source/section/timestamp, assign contiguous 'segment' ids (broken by gaps)."""
    keys = ["source"] + (["section"] if "section" in df.columns else [])
    df = df.dropna(subset=["timestamp"]).sort_values(keys + ["timestamp"], kind="stable").reset_index(drop=True)
    max_gap = float(cfg["windowing"]["max_gap_seconds"])
    new_series = (df[keys] != df[keys].shift()).any(axis=1)
    gap = df["timestamp"].diff().dt.total_seconds() > max_gap
    df["segment"] = (new_series | gap).cumsum().astype(int) - 1
    return df


def make_windows(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """df must come from sort_and_segment. Returns window index table + report."""
    w = cfg["windowing"]
    W, S = int(w["window_size"]), int(w["stride"])
    strat, purity_thr, action = w["label_strategy"], float(w["purity_threshold"]), w["purity_action"]
    normal = cfg.get("normal_label", "normal")
    labels = df["label"].values
    classes = sorted(set(labels))
    code = {c: i for i, c in enumerate(classes)}
    codes = np.array([code[x] for x in labels])
    normal_code = code.get(normal, -1)
    rows, short_segments = [], 0
    for seg, g in df.groupby("segment"):
        pos = g.index.values
        if len(pos) < W:
            short_segments += 1
            continue
        for s in range(0, len(pos) - W + 1, S):
            a, b = pos[s], pos[s] + W
            c = codes[a:b]
            counts = np.bincount(c, minlength=len(classes))
            if strat == "last":
                lab = c[-1]
            elif strat == "any_fault":
                fc = counts.copy()
                if normal_code >= 0:
                    fc[normal_code] = 0
                lab = fc.argmax() if fc.sum() > 0 else normal_code
            else:
                lab = counts.argmax()
            rows.append((a, b, seg, df.at[a, "source"], df.at[a, "section"] if "section" in df.columns else "NA",
                         classes[lab], counts.max() / W))
    wins = pd.DataFrame(rows, columns=["start", "end", "segment", "source", "section", "label", "purity"])
    wins["low_purity"] = wins["purity"] < purity_thr
    rep = {"window_size": W, "stride": S, "label_strategy": strat, "n_windows": int(len(wins)),
           "segments_too_short": short_segments, "low_purity_windows": int(wins["low_purity"].sum()),
           "purity_action": action}
    if action == "drop":
        wins = wins[~wins["low_purity"]].reset_index(drop=True)
        rep["n_windows_after_drop"] = int(len(wins))
    LOG.info("Windowing: %s", rep)
    if wins.empty:
        raise ValueError("No windows could be built: check window_size/max_gap_seconds vs your data.")
    return wins, rep

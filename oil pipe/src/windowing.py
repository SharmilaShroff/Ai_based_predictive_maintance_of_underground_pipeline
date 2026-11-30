"""Sliding-window construction for time-series data."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger("pipeline")


@dataclass
class WindowResult:
    X: np.ndarray                      # (n_windows, window_size, n_channels)
    meta: pd.DataFrame                 # label, section, source, block_id, split, start/end row ids, purity, flag
    stats: dict = field(default_factory=dict)


def window_label(codes: np.ndarray, strategy: str, normal_code: int | None) -> int:
    """Label code of one window of per-row label codes."""
    if strategy == "last":
        return int(codes[-1])
    counts = np.bincount(codes)
    if strategy == "any_fault":
        if normal_code is not None:
            fault_counts = counts.copy()
            if normal_code < len(fault_counts):
                fault_counts[normal_code] = 0
            if fault_counts.sum() > 0:
                return int(fault_counts.argmax())
        return int(counts.argmax())
    if strategy == "majority":
        return int(counts.argmax())
    raise ValueError(f"Unknown label_strategy '{strategy}' (use last | majority | any_fault)")


def build_windows(channels: pd.DataFrame, meta: pd.DataFrame, wcfg: dict, normal_label: str) -> WindowResult:
    """Build windows inside each block (never across blocks, sections, sources or large time gaps).

    channels : numeric DataFrame (row-aligned with meta)
    meta     : columns label, section, source, block_id, split, _row_id, timestamp (optional)
    """
    W, stride = int(wcfg["window_size"]), int(wcfg["stride"])
    strategy, purity_thr = wcfg["label_strategy"], float(wcfg["purity_threshold"])
    action, max_gap = wcfg["impure_action"], wcfg.get("max_gap_seconds")
    labels = meta["label"].astype(str).to_numpy()
    classes, codes_all = np.unique(labels, return_inverse=True)
    normal_code = int(np.where(classes == normal_label)[0][0]) if normal_label in classes else None
    has_ts = "timestamp" in meta.columns and meta["timestamp"].notna().any()

    Xs, rows = [], []
    stats = {"windows_built": 0, "dropped_impure": 0, "flagged_impure": 0, "dropped_gap": 0,
             "blocks_too_short": 0, "window_size": W, "stride": stride, "label_strategy": strategy}
    order_key = ["block_id", "timestamp", "_row_id"] if has_ts else ["block_id", "_row_id"]
    m = meta.assign(_pos=np.arange(len(meta)), _code=codes_all).sort_values(order_key, na_position="last")
    values = channels.to_numpy(dtype=np.float32)
    for block_id, g in m.groupby("block_id", sort=False):
        n = len(g)
        if n < W:
            stats["blocks_too_short"] += 1
            continue
        pos = g["_pos"].to_numpy()
        codes = g["_code"].to_numpy()
        gap_bad = np.zeros(n, dtype=bool)
        if has_ts and max_gap:
            dt = g["timestamp"].diff().dt.total_seconds().to_numpy()
            gap_bad = np.nan_to_num(dt, nan=0.0) > max_gap
        for s in range(0, n - W + 1, stride):
            if gap_bad[s + 1:s + W].any():
                stats["dropped_gap"] += 1
                continue
            wc = codes[s:s + W]
            lab = window_label(wc, strategy, normal_code)
            purity = float((wc == lab).mean())
            impure = purity < purity_thr
            if impure and action == "drop":
                stats["dropped_impure"] += 1
                continue
            if impure:
                stats["flagged_impure"] += 1
            first = g.iloc[s]
            Xs.append(values[pos[s:s + W]])
            rows.append({"label": classes[lab], "section": first["section"], "source": first["source"],
                         "block_id": block_id, "split": first["split"], "start_row_id": int(first["_row_id"]),
                         "end_row_id": int(g.iloc[s + W - 1]["_row_id"]), "purity": purity, "impure": impure})
    stats["windows_built"] = len(Xs)
    X = np.stack(Xs) if Xs else np.empty((0, W, values.shape[1]), dtype=np.float32)
    log.info("Windowing: %s", stats)
    return WindowResult(X, pd.DataFrame(rows), stats)

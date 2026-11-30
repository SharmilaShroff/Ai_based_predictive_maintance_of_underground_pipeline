"""Sliding windows over per-(source, section) time series."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .utils import get_logger

log = get_logger()


@dataclass
class WindowSet:
    X: np.ndarray                    # (n, window, n_features) float32
    y_fault: np.ndarray              # str labels
    y_section: np.ndarray
    meta: pd.DataFrame               # source, section, start_idx, end_idx, purity
    report: dict = field(default_factory=dict)
    y_leak: np.ndarray | None = None
    y_severity: np.ndarray | None = None
    y_priority: np.ndarray | None = None

    def __len__(self):
        return len(self.X)


def static_windows(df: pd.DataFrame, feature_cols: list[str]) -> WindowSet:
    """No timestamp: every row is one sample, window length 1."""
    X = df[feature_cols].to_numpy(np.float32)[:, None, :]
    meta_dict = {"source": df["source"].values if "source" in df.columns else "input",
                 "section": df["section"].values if "section" in df.columns else "unknown",
                 "start_idx": df.index.values, "end_idx": df.index.values, "purity": 1.0}
    for col in ["leak", "severity", "inspection_priority"]:
        if col in df.columns:
            meta_dict[col] = df[col].values
    meta = pd.DataFrame(meta_dict)
    y_leak = df["leak"].values.astype(str) if "leak" in df.columns else None
    y_severity = df["severity"].values.astype(str) if "severity" in df.columns else None
    y_priority = df["inspection_priority"].values.astype(str) if "inspection_priority" in df.columns else None
    return WindowSet(X, df["label"].values.astype(str), df["section"].values.astype(str), meta,
                     {"mode": "static", "n_windows": len(df)},
                     y_leak=y_leak, y_severity=y_severity, y_priority=y_priority)


def build_windows(df: pd.DataFrame, feature_cols: list[str], wcfg: dict, normal_label: str = "normal") -> WindowSet:
    """Build windows. Never crosses sections/sources, time gaps > max_gap, or non-consecutive rows
    (`_pos` must increase by 1, so rows removed by the split can never be bridged)."""
    W, S = int(wcfg["window_size"]), int(wcfg["stride"])
    strategy, thr = wcfg["label_strategy"], float(wcfg["purity_threshold"])
    max_gap = float(wcfg["max_gap_seconds"])
    classes = np.array(sorted(df["label"].unique())) if len(df) else np.array([normal_label])
    code = {c: i for i, c in enumerate(classes)}
    normal_code = code.get(normal_label, -1)
    Xs, yf, ys, metas = [], [], [], []
    rep = {"mode": "windowed", "window_size": W, "stride": S, "strategy": strategy, "n_rows": len(df),
           "rows_in_too_short_segments": 0, "n_candidate_windows": 0, "n_impure": 0, "n_dropped_impure": 0,
           "n_segment_breaks_gap": 0, "n_segment_breaks_nonconsecutive": 0}
    d = df.dropna(subset=["timestamp"])
    rep["rows_dropped_no_timestamp"] = len(df) - len(d)
    for (src, sec), g in d.groupby(["source", "section"], sort=False):
        g = g.sort_values(["_pos"], kind="stable")
        t = g["timestamp"].to_numpy().astype("datetime64[ns]")
        dt = np.diff(t).astype("timedelta64[ns]").astype(np.int64) / 1e9
        pos_break = np.diff(g["_pos"].to_numpy()) != 1
        gap_break = dt > max_gap
        rep["n_segment_breaks_gap"] += int(gap_break.sum())
        rep["n_segment_breaks_nonconsecutive"] += int((pos_break & ~gap_break).sum())
        breaks = np.where(gap_break | pos_break)[0] + 1
        arr = g[feature_cols].to_numpy(np.float32)
        lab = g["label"].map(code).to_numpy()
        idx = g.index.to_numpy()
        for seg in np.split(np.arange(len(g)), breaks):
            if len(seg) < W:
                rep["rows_in_too_short_segments"] += len(seg)
                continue
            a, l, ix = arr[seg], lab[seg], idx[seg]
            win = sliding_window_view(a, W, axis=0).transpose(0, 2, 1)[::S]      # (m, W, F)
            onehot = (l[:, None] == np.arange(len(classes))[None, :]).astype(np.int32)
            cs = np.vstack([np.zeros((1, len(classes)), np.int32), np.cumsum(onehot, 0)])
            counts = (cs[W:] - cs[:-W])[::S]                                       # (m, C)
            if strategy == "last":
                chosen = l[W - 1:][::S]
            elif strategy == "any_fault":
                fc = counts.copy()
                if normal_code >= 0:
                    fc[:, normal_code] = 0
                has = fc.sum(1) > 0
                chosen = np.where(has, fc.argmax(1), normal_code if normal_code >= 0 else counts.argmax(1))
            else:
                chosen = counts.argmax(1)
            purity = counts[np.arange(len(chosen)), chosen] / W
            impure = purity < thr
            rep["n_candidate_windows"] += len(chosen)
            rep["n_impure"] += int(impure.sum())
            keep = ~impure if (wcfg.get("drop_impure", True) and strategy != "any_fault") else np.ones(len(chosen), bool)
            rep["n_dropped_impure"] += int((~keep).sum())
            starts = ix[np.arange(0, len(ix) - W + 1, S)]
            ends = ix[np.arange(W - 1, len(ix), S)]
            Xs.append(win[keep])
            yf.append(classes[chosen[keep]])
            ys.append(np.full(int(keep.sum()), sec))
            metas.append(pd.DataFrame({"source": src, "section": sec, "start_idx": starts[keep],
                                       "end_idx": ends[keep], "purity": purity[keep]}))
    if not Xs:
        return WindowSet(np.zeros((0, W, len(feature_cols)), np.float32), np.array([], str), np.array([], str),
                         pd.DataFrame(columns=["source", "section", "start_idx", "end_idx", "purity"]), rep)
    rep["n_windows"] = int(sum(len(x) for x in Xs))
    return WindowSet(np.concatenate(Xs).astype(np.float32), np.concatenate(yf), np.concatenate(ys),
                     pd.concat(metas, ignore_index=True), rep)

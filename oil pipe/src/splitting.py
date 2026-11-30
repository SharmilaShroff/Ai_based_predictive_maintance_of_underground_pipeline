"""Leakage-safe train/val/test splitting (whole blocks / rows are assigned, never windows)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import to_jsonable

log = logging.getLogger("pipeline")
SPLITS = ("train", "val", "test")


def assign_groups(group_labels: pd.Series, fractions: dict, seed: int) -> dict:
    """Stratified assignment of groups (blocks or single rows) to splits.
    `group_labels`: index = group id, value = label used for stratification."""
    rng = np.random.RandomState(seed)
    out: dict = {}
    for label, ids in group_labels.groupby(group_labels, sort=True):
        ids = np.array(ids.index)
        rng.shuffle(ids)
        n = len(ids)
        n_val, n_test = int(round(n * fractions["val"])), int(round(n * fractions["test"]))
        if n >= 3:
            n_val, n_test = max(n_val, 1), max(n_test, 1)
        elif n == 2:
            n_val, n_test = 0, 1
        else:
            n_val = n_test = 0
        if n - n_val - n_test < 1 and n >= 3:
            n_val = n_test = 1
        if n < 3:
            log.warning("Class '%s' has only %d group(s): cannot be present in all splits.", label, n)
        for i, g in enumerate(ids):
            out[g] = "train" if i < n - n_val - n_test else ("val" if i < n - n_test else "test")
    return out


def make_blocks(df: pd.DataFrame, has_time: bool, block_rows: int, max_gap: float | None) -> pd.Series:
    """Block id per row. Static data: each row is its own block. Time series: contiguous chunks of
    `block_rows` rows inside each (source, section), also cut at time gaps > max_gap."""
    if not has_time:
        return pd.Series(df["_row_id"].to_numpy(), index=df.index, name="block_id")
    block = pd.Series(-1, index=df.index, name="block_id")
    next_id = 0
    for _, g in df.groupby(["source", "section"], sort=False):
        g = g.sort_values(["timestamp", "_row_id"], na_position="last")
        seg = np.zeros(len(g), dtype=int)
        if max_gap:
            dt = g["timestamp"].diff().dt.total_seconds().to_numpy()
            seg = np.cumsum(np.nan_to_num(dt, nan=0.0) > max_gap)
        pos = np.arange(len(g))
        seg_start = pd.Series(pos).groupby(seg).transform("min").to_numpy()
        key = seg * (len(g) + 1) + (pos - seg_start) // block_rows
        codes = pd.factorize(key)[0]
        block.loc[g.index] = codes + next_id
        next_id += int(codes.max()) + 1
    return block


def split_rows(df: pd.DataFrame, cfg: dict, has_time: bool, seed: int) -> pd.DataFrame:
    """Adds `block_id` and `split` columns."""
    w = cfg["windowing"]
    block_rows = cfg["split"].get("block_rows") or 10 * int(w["window_size"])
    df = df.copy()
    df["block_id"] = make_blocks(df, has_time, block_rows, w.get("max_gap_seconds")).to_numpy()
    block_label = df.groupby("block_id")["label"].agg(lambda s: s.value_counts().idxmax())
    mapping = assign_groups(block_label, cfg["split"], seed)
    df["split"] = df["block_id"].map(mapping)
    return df


def save_split(df: pd.DataFrame, path: str | Path, mode: str) -> None:
    payload = {"mode": mode,
               "rows": {"row_id": df["_row_id"].tolist(), "block_id": df["block_id"].tolist(),
                        "split": df["split"].tolist()},
               "train_row_ids": df.loc[df["split"] == "train", "_row_id"].tolist(),
               "val_row_ids": df.loc[df["split"] == "val", "_row_id"].tolist(),
               "test_row_ids": df.loc[df["split"] == "test", "_row_id"].tolist()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_jsonable(payload)), encoding="utf-8")


def apply_saved_split(df: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    saved = json.loads(Path(path).read_text(encoding="utf-8"))["rows"]
    tab = pd.DataFrame(saved).set_index("row_id")
    df = df.copy()
    missing = set(df["_row_id"]) - set(tab.index)
    if missing:
        raise ValueError(f"Saved split does not cover {len(missing)} rows: data changed since the split was saved. "
                         f"Re-run without --reuse-split.")
    df["block_id"] = df["_row_id"].map(tab["block_id"]).to_numpy()
    df["split"] = df["_row_id"].map(tab["split"]).to_numpy()
    return df


def assert_no_overlap(df: pd.DataFrame) -> None:
    """Sanity check: a block must live in exactly one split."""
    n = df.groupby("block_id")["split"].nunique()
    if (n > 1).any():
        raise AssertionError("Leakage: a block appears in more than one split.")

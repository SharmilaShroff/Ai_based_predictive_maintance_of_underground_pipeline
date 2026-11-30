"""Leakage-safe train/val/test split at ROW level (windows are built afterwards, inside each partition)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import has_timeseries
from .utils import get_logger, file_hash  # noqa: F401

log = get_logger()
PARTS = ["train", "val", "test"]


def _targets(cfg):
    s = cfg["split"]
    t = np.array([s["train"], s["val"], s["test"]], float)
    return t / t.sum()


def _greedy_assign(blocks: list[np.ndarray], targets: np.ndarray, rng) -> list[int]:
    """Assign blocks to partitions by largest row deficit (blocks pre-shuffled)."""
    total = sum(len(b) for b in blocks)
    got = np.zeros(3)
    out = []
    order = rng.permutation(len(blocks))
    res = {}
    for n, i in enumerate(order):
        deficit = targets * total - got
        # with >=3 blocks, make sure each partition receives at least one block
        p = n if (len(blocks) >= 3 and n < 3) else int(np.argmax(deficit))
        res[i] = p
        got[p] += len(blocks[i])
    return [res[i] for i in range(len(blocks))]


def make_split(df: pd.DataFrame, cfg: dict, seed: int) -> dict:
    s = cfg["split"]
    method = s["method"]
    if method == "auto":
        method = "run_blocks" if has_timeseries(df) else "stratified"
    rng = np.random.default_rng(seed)
    targets = _targets(cfg)
    parts = {p: [] for p in PARTS}

    if method == "stratified":
        from sklearn.model_selection import train_test_split
        idx = df.index.to_numpy()
        y = df["label"].to_numpy()
        strat = y if pd.Series(y).value_counts().min() >= 3 else None
        if strat is None:
            log.warning("A class has <3 rows: stratified split not possible, using random split.")
        tr, rest = train_test_split(idx, test_size=1 - targets[0], stratify=strat, random_state=seed)
        yr = df.loc[rest, "label"].to_numpy()
        strat2 = yr if (strat is not None and pd.Series(yr).value_counts().min() >= 2) else None
        va, te = train_test_split(rest, test_size=targets[2] / (targets[1] + targets[2]),
                                  stratify=strat2, random_state=seed)
        parts = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}

    elif method == "chronological":
        for _, g in df.groupby(["source", "section"]):
            ix = g.sort_values("_pos").index.to_numpy()
            a, b = int(len(ix) * targets[0]), int(len(ix) * (targets[0] + targets[1]))
            parts["train"] += ix[:a].tolist(); parts["val"] += ix[a:b].tolist(); parts["test"] += ix[b:].tolist()

    elif method == "group":
        col = s.get("group_column")
        if not col or col not in df.columns:
            raise ValueError("split.method=group needs split.group_column present in the data.")
        groups = [g.index.to_numpy() for _, g in df.groupby(col)]
        for ix, p in zip(groups, _greedy_assign(groups, targets, rng)):
            parts[PARTS[p]] += ix.tolist()

    elif method == "run_blocks":
        bs = int(s["block_size"])
        by_label: dict[str, list[np.ndarray]] = {}
        for _, g in df.groupby(["source", "section"]):
            g = g.sort_values("_pos")
            lab = g["label"].to_numpy()
            ix = g.index.to_numpy()
            cuts = np.where(lab[1:] != lab[:-1])[0] + 1
            for run in np.split(np.arange(len(g)), cuts):
                for k in range(0, len(run), bs):
                    blk = ix[run[k:k + bs]]
                    by_label.setdefault(lab[run[0]], []).append(blk)
        for label, blocks in by_label.items():
            if len(blocks) < 3:
                log.warning("Class '%s' has only %d contiguous block(s): cannot appear in all of train/val/test. "
                            "Lower split.block_size or add data.", label, len(blocks))
            for blk, p in zip(blocks, _greedy_assign(blocks, targets, rng)):
                parts[PARTS[p]] += blk.tolist()
    else:
        raise ValueError(f"Unknown split.method '{method}'")

    parts = {k: sorted(v) for k, v in parts.items()}
    check_split(df, parts)
    return {"method": method, "seed": seed, "n_rows": int(len(df)), **parts}


def check_split(df: pd.DataFrame, parts: dict) -> None:
    sets = {k: set(v) for k, v in parts.items() if k in PARTS}
    for a in PARTS:
        for b in PARTS:
            if a < b and sets[a] & sets[b]:
                raise AssertionError(f"LEAKAGE: rows shared between {a} and {b}")
    for p in PARTS:
        counts = df.loc[parts[p], "label"].value_counts().to_dict()
        log.info("split %-5s rows=%d labels=%s", p, len(parts[p]), counts)
    labels = set(df["label"])
    for p in PARTS:
        miss = labels - set(df.loc[parts[p], "label"])
        if miss:
            log.warning("Partition '%s' has NO rows for classes %s - metrics for them are undefined.", p, sorted(miss))

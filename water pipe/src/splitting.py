"""Leak-free train/val/test split with purge of overlapping windows; save / reload indices."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, StratifiedShuffleSplit

LOG = logging.getLogger("water_pipeline")


def _assign_folds(y, groups, cfg, seed):
    sp = cfg["split"]
    K = int(sp.get("n_folds", 20))
    n_groups = len(np.unique(groups))
    K = max(3, min(K, n_groups))
    n_test = max(1, round(sp["test"] * K))
    n_val = max(1, round(sp["val"] * K))
    try:
        fold = np.full(len(y), -1)
        skf = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=seed)
        for f, (_, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
            fold[te] = f
        order = np.random.RandomState(seed).permutation(K)
        test_f, val_f = set(order[:n_test]), set(order[n_test:n_test + n_val])
        split = np.where(np.isin(fold, list(test_f)), 2, np.where(np.isin(fold, list(val_f)), 1, 0))
        return split
    except Exception as e:  # noqa: BLE001
        LOG.warning("StratifiedGroupKFold failed (%s); falling back to GroupShuffleSplit (NOT stratified).", e)
        gss = GroupShuffleSplit(1, test_size=sp["test"], random_state=seed)
        tr, te = next(gss.split(np.zeros(len(y)), y, groups))
        gss2 = GroupShuffleSplit(1, test_size=sp["val"] / (1 - sp["test"]), random_state=seed)
        tr2, va2 = next(gss2.split(np.zeros(len(tr)), y[tr], groups[tr]))
        split = np.zeros(len(y), int)
        split[te] = 2
        split[tr[va2]] = 1
        return split


def _covered(n_rows, starts, ends):
    d = np.zeros(n_rows + 1, int)
    np.add.at(d, starts, 1)
    np.add.at(d, ends, -1)
    return np.cumsum(d)[:n_rows] > 0


def split_windows(wins: pd.DataFrame, n_rows: int, cfg: dict, seed: int) -> dict:
    """Groups = (segment, block of rows). Windows overlapping a later split are purged from earlier ones."""
    block = int(cfg["split"].get("block_rows", 300))
    groups = (wins["segment"].values.astype(np.int64) * 1_000_000 + wins["start"].values // block)
    y = wins["label"].values
    split = _assign_folds(y, groups, cfg, seed)
    starts, ends = wins["start"].values, wins["end"].values
    purged = 0
    for later, earlier in ((2, [0, 1]), (1, [0])):
        cov = _covered(n_rows, starts[split == later], ends[split == later])
        cs = np.concatenate([[0], np.cumsum(cov)])
        overlap = (cs[ends] - cs[starts]) > 0
        kill = overlap & np.isin(split, earlier)
        purged += int(kill.sum())
        split[kill] = -1
    LOG.info("Purged %d windows overlapping a later split (leakage guard).", purged)
    return {"train": np.where(split == 0)[0], "val": np.where(split == 1)[0],
            "test": np.where(split == 2)[0], "purged": purged}


def split_tabular(y: np.ndarray, cfg: dict, seed: int, groups: np.ndarray | None = None) -> dict:
    sp = cfg["split"]
    if groups is not None:
        split = _assign_folds(y, groups, cfg, seed)
        return {"train": np.where(split == 0)[0], "val": np.where(split == 1)[0],
                "test": np.where(split == 2)[0], "purged": 0}
    LOG.warning("Tabular mode without group_column: random stratified split. Near-duplicate rows (same run) "
                "may land in both train and test and inflate scores. Set split.group_column if you have a run id.")
    idx = np.arange(len(y))
    try:
        s1 = StratifiedShuffleSplit(1, test_size=sp["test"], random_state=seed)
        tr, te = next(s1.split(idx, y))
        s2 = StratifiedShuffleSplit(1, test_size=sp["val"] / (1 - sp["test"]), random_state=seed)
        a, b = next(s2.split(tr, y[tr]))
        return {"train": tr[a], "val": tr[b], "test": te, "purged": 0}
    except ValueError as e:
        LOG.warning("Stratified split failed (%s); using unstratified random split.", e)
        rng = np.random.RandomState(seed)
        p = rng.permutation(len(y))
        n_te, n_va = int(sp["test"] * len(y)), int(sp["val"] * len(y))
        return {"train": p[n_te + n_va:], "val": p[n_te:n_te + n_va], "test": p[:n_te], "purged": 0}


def save_split(sp: dict, path: Path, n_items: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"n_items": n_items, **{k: [int(i) for i in v] for k, v in sp.items() if k != "purged"},
                   "purged": int(sp.get("purged", 0))}, f)


def load_split(path: Path, n_items: int) -> dict:
    with open(path) as f:
        d = json.load(f)
    if d["n_items"] != n_items:
        raise ValueError(f"Saved split has {d['n_items']} items but current data gives {n_items}. "
                         f"Data/config changed - cannot reuse the split.")
    return {k: np.array(d[k], dtype=int) for k in ("train", "val", "test")} | {"purged": d.get("purged", 0)}

"""Shared helpers: config loading, logging, seeding, hashing, cleaning log."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

log = logging.getLogger("pipeline")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Load config.yaml. A custom file is merged on top of the default one."""
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if path and Path(path).resolve() != DEFAULT_CONFIG_PATH.resolve():
        with open(path, "r", encoding="utf-8") as fh:
            cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})
    return cfg


def resolve_dir(cfg: dict, key: str, create: bool = False) -> Path:
    """Resolve cfg['project'][key] (relative to project root) to an absolute path."""
    p = Path(cfg["project"][key])
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)


def seed_everything(seed: int) -> None:
    """Fix python, numpy and (if installed) torch seeds. XGBoost/sklearn get seeds explicitly."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions() -> dict:
    import importlib
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "imblearn",
                 "optuna", "shap", "matplotlib", "yaml", "openpyxl", "joblib"]:
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:  # not installed
            out[name] = None
    return out


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas objects to plain JSON types."""
    import pandas as pd
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if np.isnan(f) or np.isinf(f) else f
    if isinstance(obj, float):
        return None if np.isnan(obj) or np.isinf(obj) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(obj), fh, indent=2)


class CleaningLog:
    """Collects every data change so it can be quoted in a report."""

    def __init__(self) -> None:
        self.entries: list[dict] = []
        self.warnings: list[str] = []

    def add(self, rule: str, columns: list[str] | str | None = None, n_affected: int = 0,
            detail: str = "") -> None:
        cols = [columns] if isinstance(columns, str) else list(columns or [])
        entry = {"rule": rule, "columns": cols, "n_affected": int(n_affected), "detail": detail}
        self.entries.append(entry)
        log.info("[clean] %s | cols=%s | affected=%d | %s", rule, cols, n_affected, detail)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        log.warning(message)

    def save(self, json_path: str | Path, txt_path: str | Path) -> None:
        write_json(json_path, {"entries": self.entries, "warnings": self.warnings})
        lines = ["CLEANING LOG", "=" * 60]
        for i, e in enumerate(self.entries, 1):
            lines.append(f"{i:>3}. {e['rule']}  (values/rows affected: {e['n_affected']})")
            if e["columns"]:
                lines.append(f"     columns: {', '.join(e['columns'])}")
            if e["detail"]:
                lines.append(f"     {e['detail']}")
        lines += ["", "WARNINGS", "=" * 60]
        lines += [f" - {w}" for w in self.warnings] or [" (none)"]
        Path(txt_path).parent.mkdir(parents=True, exist_ok=True)
        Path(txt_path).write_text("\n".join(lines) + "\n", encoding="utf-8")

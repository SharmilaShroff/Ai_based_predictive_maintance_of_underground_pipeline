"""Shared helpers: config loading, seeding, hashing, logging, JSON-safe conversion."""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import random
import sys
from pathlib import Path

import numpy as np
import yaml

LOG = logging.getLogger("water_pipeline")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "config.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["_config_path"] = str(p)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] relative to the project root (no hardcoded paths)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else project_root() / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_logging(reports_dir: Path | None = None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(reports_dir / "run.log", mode="w", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=handlers, force=True)


def to_jsonable(obj):
    """Recursively convert numpy/pandas objects so json.dump never fails."""
    import pandas as pd
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (np.isnan(f) or np.isinf(f)) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2)


def lib_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ["numpy", "pandas", "sklearn", "xgboost", "torch", "imblearn", "optuna", "shap",
                 "matplotlib", "yaml", "openpyxl"]:
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            out[name] = "not installed"
    return out

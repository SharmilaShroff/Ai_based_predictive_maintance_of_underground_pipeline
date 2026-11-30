"""Shared helpers: config, logging, seeds, hashing, JSON."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def get_logger(name: str = "pipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Load config.yaml (default: project root)."""
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(p)
    return cfg


def path_for(cfg: dict, key: str, create: bool = False) -> Path:
    """Resolve cfg['paths'][key] relative to the project root."""
    p = Path(cfg["paths"][key])
    p = p if p.is_absolute() else ROOT / p
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:  # torch optional for data-only steps/tests
        pass


def file_hash(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lib_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for lib in ["numpy", "pandas", "scikit-learn", "xgboost", "torch", "imbalanced-learn",
                "optuna", "shap", "matplotlib", "PyYAML", "openpyxl"]:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path,)):
        return str(o)
    if hasattr(o, "isoformat"):
        return o.isoformat()
    return str(o)


def to_jsonable(obj):
    return json.loads(json.dumps(obj, default=_json_default))


def save_json(obj, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | os.PathLike):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

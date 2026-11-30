"""TINY HAND-MADE TEST FIXTURES - NOT TRAINING DATA.
Deterministic formulas (no randomness) used ONLY to check that the code runs.
Never written to data/, never used for training, never in any reported metric."""
import numpy as np
import pandas as pd

from src.utils import load_config


def tiny_cfg(tmp_path=None):
    cfg = load_config()
    cfg["windowing"].update(window_size=10, stride=5, max_gap_seconds=120)
    cfg["split"].update(block_rows=40, n_folds=5)
    if tmp_path is not None:
        cfg["paths"]["data_dir"] = str(tmp_path / "data")
        cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
        cfg["paths"]["models_dir"] = str(tmp_path / "models")
    return cfg


def tiny_timeseries(n=600, sections=("AB", "BC")) -> pd.DataFrame:
    frames = []
    for si, sec in enumerate(sections):
        t = pd.date_range("2024-01-01", periods=n, freq="min")
        i = np.arange(n)
        label = np.array(["normal", "leakage", "normal", "damage", "blockage", "normal"])[(i // 100) % 6]
        df = pd.DataFrame({
            "timestamp": t, "section": sec, "label": label, "source": "fixture", "_file": "fixture.csv",
            "pressure_in": 4.0 + 0.1 * np.sin(i / 7.0) - 0.5 * (label == "leakage"),
            "pressure_out": 3.6 + 0.1 * np.cos(i / 5.0) - 0.8 * (label == "leakage"),
            "flow_in": 100 + 5 * np.sin(i / 11.0) + 20 * (label == "damage"),
            "flow_out": 98 + 5 * np.sin(i / 11.0) - 30 * (label == "blockage"),
            "vibration": 0.1 + 0.02 * np.sin(i * 1.3) + 0.2 * (label == "damage"),
            "pipe_age": 20.0 + 5 * si, "pipe_material": ["cast iron", "pvc"][si], "diameter": 300.0,
        })
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def tiny_tabular(n=80) -> pd.DataFrame:
    i = np.arange(n)
    label = np.where(i % 4 == 0, "leakage", "normal")
    return pd.DataFrame({
        "label": label, "section": np.where(i % 2 == 0, "AB", "BC"),
        "pressure_in": 4.0 + 0.1 * (i % 5) - 0.6 * (label == "leakage"),
        "pressure_out": 3.5 + 0.1 * (i % 3) - 0.9 * (label == "leakage"),
        "flow_in": 100.0 + (i % 7), "flow_out": 98.0 + (i % 7) - 12 * (label == "leakage"),
        "pipe_material": np.where(i % 3 == 0, "pvc", "cast iron"),
    })

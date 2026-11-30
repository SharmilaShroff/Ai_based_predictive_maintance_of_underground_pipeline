"""TEST FIXTURE ONLY - NOT TRAINING DATA.

Tiny, hand-made, deterministic tables used to check that the CODE RUNS (loading, mapping, cleaning, windowing,
splitting, features, predict format and errors). They are created inside tests (usually under pytest's tmp_path),
are never written to data/, never used by src.train on the real data, and never appear in any reported metric.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_CYCLE = ["normal", "leakage", "normal", "blockage", "damage", "normal"]


def tiny_timeseries(n_per_section: int = 600, sections=("AB", "BC"), seg: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    frames = []
    for si, sec in enumerate(sections):
        t = pd.date_range("2024-01-01", periods=n_per_section, freq="60s")
        lab = [LABEL_CYCLE[(i // seg + si) % len(LABEL_CYCLE)] for i in range(n_per_section)]
        lab = np.array(lab)
        p_in = 50 + rng.randn(n_per_section) * 0.3 + (lab == "blockage") * 6
        p_out = p_in - 2 - (lab == "leakage") * 5 + rng.randn(n_per_section) * 0.3
        f_in = 100 + rng.randn(n_per_section)
        f_out = f_in - (lab == "leakage") * 8 - (lab == "blockage") * 15 + rng.randn(n_per_section) * 0.5
        frames.append(pd.DataFrame({
            "timestamp": t, "section": sec, "label": lab, "pressure_in": p_in, "pressure_out": p_out,
            "flow_in": f_in, "flow_out": f_out, "temperature": 30 + rng.randn(n_per_section),
            "vibration": 0.1 + (lab == "damage") * rng.rand(n_per_section) + rng.rand(n_per_section) * 0.05,
            "acoustic": 20 + (lab == "damage") * 10 + rng.randn(n_per_section),
            "humidity": 60 + rng.randn(n_per_section), "pipe_age": 10 + si, "pipe_material": "steel" if si == 0 else "pvc",
        }))
    return pd.concat(frames, ignore_index=True)


def tiny_static(n: int = 240, seed: int = 1) -> pd.DataFrame:
    df = tiny_timeseries(n // 2 + 20, seg=20, seed=seed).drop(columns=["timestamp"])
    return df.sample(n, random_state=seed).reset_index(drop=True)

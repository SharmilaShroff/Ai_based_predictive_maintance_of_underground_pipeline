"""Unit tests. They check that the CODE runs and behaves; they say nothing about model quality.

!!! TEST FIXTURE ONLY !!!  make_fixture() builds a tiny, deterministic, hand-made DataFrame INSIDE the test
process. It is NOT training data: it is never written to data/, never used by src.train, and never appears
in any reported metric."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.cleaning import CleaningLog, OutlierClipper, remove_duplicates, standardize_units
from src.data_loader import (NoDataError, apply_column_mapping, finalize_order, load_frames, merge_frames)
from src.evaluate import apply_thresholds, tune_thresholds
from src.features import InputError, Preprocessor, add_row_features, window_features
from src.splitting import make_split
from src.utils import load_config
from src.windowing import build_windows, static_windows


def make_fixture(n=60):  # TEST FIXTURE ONLY - NOT TRAINING DATA
    rows, t0 = [], pd.Timestamp("2024-01-01")
    for sec, base, mat, age in [("AB", 50.0, "steel", 10), ("BC", 48.0, "pe", 20)]:
        k = 0
        for label in ["normal", "leakage", "normal", "blockage"]:
            for i in range(n):
                leak = label == "leakage"
                pin = base + 0.1 * (k % 7)
                fin = 100.0 + (k % 5)
                rows.append({"timestamp": t0 + pd.Timedelta(minutes=k), "section": sec, "label": label,
                             "pressure_in": pin, "pressure_out": pin - 2 - (4 if leak else 0),
                             "flow_in": fin, "flow_out": fin - (10 if leak else 0.5),
                             "temperature": 15 + 0.01 * k, "vibration": 0.1 + 0.01 * (k % 3),
                             "pipe_material": mat, "pipe_age": age})
                k += 1
    return pd.DataFrame(rows)


def cfg():
    c = load_config()
    c["windowing"].update(window_size=10, stride=5, max_gap_seconds=3600)
    c["split"].update(block_size=30)
    return c


def prepared(c=None):
    c = c or cfg()
    df = merge_frames({"fx.csv": make_fixture()}, c)
    return c, finalize_order(df)


# ---------------- data loading / mapping ----------------
def test_no_real_data_stops(tmp_path):
    (tmp_path / "template.csv").write_text("timestamp,section,label\n")
    (tmp_path / "README.md").write_text("x")
    c = cfg(); c["paths"]["data_dir"] = str(tmp_path)
    with pytest.raises(NoDataError):
        load_frames(c)


def test_load_csv_and_mapping(tmp_path):
    pd.DataFrame({"Time": ["2024-01-01"], "Sec": ["ab"], "fault": ["leakage"], "P_in": [50.0]}).to_csv(
        tmp_path / "a.csv", index=False)
    c = cfg(); c["paths"]["data_dir"] = str(tmp_path)
    c["columns"] = {"timestamp": "Time", "section": "Sec", "label": "fault", "pressure_in": "P_in"}
    frames, rep = load_frames(c)
    assert {"timestamp", "section", "label", "pressure_in"} <= set(frames["a.csv"].columns)
    assert "pressure_out" in rep["files"]["a.csv"]["missing"]


# ---------------- cleaning ----------------
def test_duplicates_removed_and_logged():
    df = pd.concat([make_fixture(5), make_fixture(5)], ignore_index=True)
    clog = CleaningLog()
    out = remove_duplicates(df, clog)
    assert len(out) == len(df) // 2 and clog.entries[-1]["n_affected"] == len(df) // 2


def test_unit_conversion_and_undeclared_warning():
    c = cfg(); c["units"] = {"flow_basis": None, "default": {"pressure_in": "psi"}, "per_file": {}}
    clog = CleaningLog()
    out = standardize_units({"f.csv": pd.DataFrame({"pressure_in": [100.0], "pressure_out": [90.0],
                                                     "temperature": [20.0]})}, c, clog)
    assert abs(out["f.csv"]["pressure_in"][0] - 6.89476) < 1e-3
    assert any("pressure_out" in w for w in clog.warnings)          # undeclared -> warned, not guessed
    assert out["f.csv"]["pressure_out"][0] == 90.0


def test_outlier_clip_never_drops_rows():
    df = pd.DataFrame({"x": list(range(100)) + [10_000]})
    cl = OutlierClipper("iqr", 3.0, "clip").fit(df, ["x"])
    out, counts = cl.transform(df)
    assert len(out) == len(df) and counts["x"] == 1 and out["x"].max() < 10_000


# ---------------- windowing ----------------
def test_windows_never_cross_sections_or_gaps():
    c, df = prepared()
    feat = ["pressure_in", "pressure_out"]
    df = df.copy()
    df.loc[df.index[100:], "timestamp"] += pd.Timedelta(days=2)      # inject a big gap inside AB
    ws = build_windows(df, feat, c["windowing"], "normal")
    for _, m in ws.meta.iterrows():
        rows = df.loc[m.start_idx:m.end_idx]
        assert rows["section"].nunique() == 1
        assert rows["timestamp"].diff().dropna().dt.total_seconds().max() <= 3600
    assert ws.X.shape[1:] == (10, 2)


def test_label_strategies_and_purity():
    c, df = prepared()
    feat = ["pressure_in"]
    for strat in ["last", "majority", "any_fault"]:
        w = {**c["windowing"], "label_strategy": strat}
        ws = build_windows(df, feat, w, "normal")
        assert len(ws) > 0
    w = {**c["windowing"], "purity_threshold": 1.0, "drop_impure": True}
    ws = build_windows(df, feat, w, "normal")
    assert (ws.meta["purity"] == 1.0).all()


def test_static_mode_without_timestamp():
    df = make_fixture().drop(columns=["timestamp"])
    df["source"] = "x"
    ws = static_windows(df, ["pressure_in", "flow_in"])
    assert ws.X.shape == (len(df), 1, 2)


# ---------------- splitting (no leakage) ----------------
def test_split_has_no_row_or_window_overlap():
    c, df = prepared()
    sp = make_split(df, c, seed=1)
    assert not (set(sp["train"]) & set(sp["test"])) and not (set(sp["train"]) & set(sp["val"]))
    assert not (set(sp["val"]) & set(sp["test"]))
    assert len(sp["train"]) + len(sp["val"]) + len(sp["test"]) == len(df)
    feat = ["pressure_in"]
    rows = {}
    for p in ["train", "val", "test"]:
        part = df.loc[sp[p]]
        ws = build_windows(part, feat, c["windowing"], "normal")
        rows[p] = set(np.concatenate([np.arange(a, b + 1) for a, b in zip(ws.meta.start_idx, ws.meta.end_idx)])) \
            if len(ws) else set()
    assert not (rows["train"] & rows["test"]) and not (rows["train"] & rows["val"])


def test_split_reproducible():
    c, df = prepared()
    assert make_split(df, c, 7) == make_split(df, c, 7)


# ---------------- features / preprocessing ----------------
def test_feature_building_and_preprocessor_train_only():
    c, df = prepared()
    out = add_row_features(df)
    assert {"pressure_diff", "flow_diff", "dp_per_flow"} <= set(out.columns)
    sp = make_split(df, c, 1)
    prep = Preprocessor(c).fit(df.loc[sp["train"]])
    feat, mask, _ = prep.transform(df.loc[sp["test"]])
    assert not feat.isna().any().any() and list(feat.columns) == prep.feature_cols
    X = np.random.default_rng(0).normal(size=(4, 10, len(prep.feature_cols))).astype(np.float32)  # shape test only
    assert window_features(X, prep.feature_cols).shape[0] == 4


def test_preprocessor_unseen_category_and_missing_column():
    c, df = prepared()
    prep = Preprocessor(c).fit(df)
    bad = df.head(3).copy(); bad["pipe_material"] = "titanium"
    with pytest.raises(InputError, match="Unseen category"):
        prep.transform(bad, strict=True)
    with pytest.raises(InputError, match="Missing required column"):
        prep.transform(df.head(3).drop(columns=["pressure_in"]), strict=True)


# ---------------- thresholds ----------------
def test_thresholds_reach_target_recall_on_val():
    classes = ["blockage", "leakage", "normal"]
    y = np.array([1] * 20 + [2] * 20)
    p = np.zeros((40, 3)); p[:20, 1] = np.linspace(0.2, 0.9, 20); p[:20, 2] = 1 - p[:20, 1]
    p[20:, 2] = 0.9; p[20:, 1] = 0.1
    th = tune_thresholds(y, p, classes, ["leakage"], 0.95)
    assert th["leakage"]["val_recall"] >= 0.95
    pred = apply_thresholds(p, classes, th)
    assert (pred[:20] == 1).mean() >= 0.95


# ---------------- predict output format & errors (RF only; no torch/xgboost needed) ----------------
def _tiny_model(tmp_path):
    import joblib
    from src.models import ClassifierWrapper
    from src.utils import save_json
    c = cfg()
    df = make_fixture().drop(columns=["timestamp"]); df["source"] = "x"
    df = finalize_order(df.assign(label=df["label"]))
    prep = Preprocessor(c).fit(df)
    feat, _, _ = prep.transform(df)
    ws = static_windows(df[["source", "section", "label"]].join(feat), prep.feature_cols)
    classes = sorted(set(ws.y_fault)); y = np.array([classes.index(v) for v in ws.y_fault])
    flat = window_features(ws.X, prep.feature_cols)
    m = ClassifierWrapper("rf", {"n_estimators": 30}, len(classes), 0).fit(flat, y)
    secs = sorted(set(ws.y_section)); ys = np.array([secs.index(v) for v in ws.y_section])
    ms = ClassifierWrapper("rf", {"n_estimators": 30}, len(secs), 0).fit(flat, ys)
    th = tune_thresholds(y, m.predict_proba(flat), classes, ["leakage", "blockage"], 0.95)
    joblib.dump({"model": m, "classes": classes}, tmp_path / "fault_rf.joblib")
    joblib.dump({"model": ms, "classes": secs}, tmp_path / "section_rf.joblib")
    joblib.dump({"prep": prep, "windowed": False, "window_cfg": c["windowing"], "feature_cols": prep.feature_cols,
                 "required_columns": prep.base_cols, "normal_label": "normal", "model_choice": "best"},
                tmp_path / "preprocessor.joblib")
    save_json({"model_version": "test", "run_timestamp": "now", "best": {"fault": "rf", "section": "rf"},
               "thresholds": th, "classes": {}}, tmp_path / "registry.json")
    return df


def test_predict_format_and_errors(tmp_path):
    from src.predict import predict, _CACHE
    _CACHE.clear()
    df = _tiny_model(tmp_path)
    row = df.iloc[[0]].drop(columns=["label"]).copy()
    row.loc[:, "temperature"] = np.nan
    out = predict(row, models_dir=tmp_path)
    json.dumps(out)                                              # JSON-serialisable
    assert {"fault_type", "section", "probabilities", "model", "imputed_values"} <= set(out)
    assert "temperature" in out["imputed_values"]
    with pytest.raises(InputError, match="Missing required"):
        predict(row.drop(columns=["pressure_in"]), models_dir=tmp_path)
    bad = row.copy(); bad["pipe_material"] = "unobtainium"
    with pytest.raises(InputError, match="Unseen category"):
        predict(bad, models_dir=tmp_path)
    bad = row.copy(); bad["pressure_in"] = "abc"
    with pytest.raises(InputError, match="numeric"):
        predict(bad, models_dir=tmp_path)

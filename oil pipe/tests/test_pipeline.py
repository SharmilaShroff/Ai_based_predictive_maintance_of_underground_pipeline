"""Unit tests: the code runs and behaves. Fixtures are tiny hand-made tables (see tests/fixtures.py) and are
NOT training data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import cleaning
from src.data_loader import build_rename_map, load_data
from src.features import Preprocessor, derive_row_features, window_features
from src.predict import Predictor, PredictionInputError
from src.splitting import apply_saved_split, assert_no_overlap, assign_groups, save_split, split_rows
from src.train import build_views, main as train_main
from src.utils import CleaningLog, load_config
from src.windowing import build_windows, window_label
from tests.fixtures import tiny_static, tiny_timeseries


def _cfg(tmp_path: Path, **over) -> dict:
    cfg = load_config()
    cfg["project"].update({"data_dir": str(tmp_path / "data"), "models_dir": str(tmp_path / "models"),
                           "reports_dir": str(tmp_path / "reports")})
    cfg["windowing"].update({"window_size": 10, "stride": 5})
    for k, v in over.items():
        cfg[k].update(v) if isinstance(v, dict) else cfg.__setitem__(k, v)
    (tmp_path / "data").mkdir(exist_ok=True)
    return cfg


# ---------------- data loading / mapping ----------------
def test_template_only_means_no_data(tmp_path):
    cfg = _cfg(tmp_path)
    (tmp_path / "data" / "template.csv").write_text("timestamp,section,label\n")
    res = load_data(cfg)
    assert not res.has_data


def test_loading_csv_and_xlsx_with_mapping(tmp_path):
    cfg = _cfg(tmp_path)
    df = tiny_static(40).rename(columns={"pressure_in": "P_in (bar)", "label": "Fault Class"})
    df.to_csv(tmp_path / "data" / "a.csv", index=False)
    tiny_static(30).to_excel(tmp_path / "data" / "b.xlsx", index=False)
    cfg["columns"]["per_file"] = {"a.csv": {"pressure_in": "P_in (bar)", "label": "Fault Class"}}
    res = load_data(cfg)
    assert res.has_data and set(res.df["source"]) == {"a.csv", "b.xlsx"}
    assert len(res.df) == 70 and "pressure_in" in res.df.columns
    assert "rainfall" in res.columns_missing          # missing columns are reported, not fatal
    assert all("sha256" in f for f in res.files)


def test_rename_map_and_label_alias(tmp_path):
    assert build_rename_map(["Pressure In", "X"], {"label": "X"}) == {"Pressure In": "pressure_in", "X": "label"}
    cfg = _cfg(tmp_path, labels={"aliases": {"leak": "leakage"}})
    pd.DataFrame({"label": ["Leak", " normal "], "pressure_in": [1, 2]}).to_csv(tmp_path / "data" / "c.csv", index=False)
    assert set(load_data(cfg).df["label"]) == {"leakage", "normal"}


# ---------------- cleaning ----------------
def test_duplicates_removed_and_logged():
    df = pd.DataFrame({"label": ["a", "a", "b"], "x": [1, 1, 2], "source": "s", "_row_id": [0, 1, 2]})
    clog = CleaningLog()
    out = cleaning.remove_duplicates(df, clog)
    assert len(out) == 2 and clog.entries[-1]["n_affected"] == 1


def test_unit_conversion_declared_and_mismatch_warned(tmp_path):
    cfg = _cfg(tmp_path, units={"per_file": {"old.csv": {"pressure_in": "psi", "temperature": "f"}}})
    df = pd.DataFrame({"source": ["old.csv"] * 10 + ["new.csv"] * 10,
                       "pressure_in": [145.038] * 10 + [10.0] * 10, "temperature": [212.0] * 10 + [100.0] * 10})
    clog = CleaningLog()
    out = cleaning.convert_units(df, cfg, clog)
    assert np.allclose(out.loc[:9, "pressure_in"], 10.0, atol=1e-3) and np.allclose(out.loc[:9, "temperature"], 100.0)
    undeclared = pd.DataFrame({"source": ["a"] * 10 + ["b"] * 10, "pressure_in": [145.0] * 10 + [10.0] * 10})
    assert cleaning.detect_unit_mismatch(undeclared, CleaningLog())      # warns
    assert undeclared["pressure_in"].iloc[0] == 145.0                    # ...but never converts


def test_outliers_clip_never_drop():
    df = pd.DataFrame({"x": list(np.linspace(0, 1, 100)) + [1000.0]})
    h = cleaning.OutlierHandler(action="clip").fit(df, ["x"])
    out = h.transform(df, CleaningLog())
    assert len(out) == len(df) and out["x"].max() < 100
    assert cleaning.OutlierHandler(action="flag").fit(df, ["x"]).transform(df)["x"].max() == 1000.0


def test_drift_detected_and_correction_optional(tmp_path):
    cfg = _cfg(tmp_path)
    n = 400
    df = pd.DataFrame({"timestamp": pd.date_range("2024", periods=n, freq="60s"), "source": "s", "section": "AB",
                       "label": "normal", "pressure_in": np.linspace(0, 10, n) + np.random.RandomState(0).randn(n) * 0.1})
    clog = CleaningLog()
    flagged = cleaning.check_drift(df, ["pressure_in"], cfg, clog)
    assert flagged and flagged[0]["column"] == "pressure_in"
    fixed = cleaning.correct_drift(df, flagged, clog)
    assert abs(fixed["pressure_in"].iloc[-50:].mean() - fixed["pressure_in"].iloc[:50].mean()) < 1.0


# ---------------- windowing ----------------
def test_label_strategies():
    codes = np.array([0, 0, 1, 1, 1, 2])
    assert window_label(codes, "last", 0) == 2
    assert window_label(codes, "majority", 0) == 1
    assert window_label(np.array([0, 0, 0, 2]), "any_fault", 0) == 2


def _windows(tmp_path, **w):
    cfg = _cfg(tmp_path, windowing=w, split={"block_rows": 150})
    df = tiny_timeseries(200)
    df["source"], df["_row_id"] = "f.csv", np.arange(len(df))
    df = split_rows(df, cfg, True, 0)
    ch = df[["pressure_in", "pressure_out"]]
    return df, build_windows(ch, df[["label", "section", "source", "block_id", "split", "_row_id", "timestamp"]],
                             cfg["windowing"], "normal")


def test_windows_never_cross_sections_or_blocks(tmp_path):
    df, res = _windows(tmp_path)
    assert res.X.shape[1:] == (10, 2) and len(res.X) > 0
    sec = df.set_index("_row_id")["section"]
    blk = df.set_index("_row_id")["block_id"]
    for _, r in res.meta.iterrows():
        assert sec[r.start_row_id] == sec[r.end_row_id] == r.section
        assert blk[r.start_row_id] == blk[r.end_row_id]


def test_windows_do_not_cross_time_gaps(tmp_path):
    cfg = _cfg(tmp_path, windowing={"max_gap_seconds": 120})
    df = tiny_timeseries(60, sections=("AB",))
    df.loc[30:, "timestamp"] += pd.Timedelta(hours=5)       # one big gap after row 29
    df["source"], df["_row_id"] = "f.csv", np.arange(len(df))
    df = split_rows(df, cfg, True, 0)
    res = build_windows(df[["pressure_in"]], df[["label", "section", "source", "block_id", "split", "_row_id", "timestamp"]],
                        cfg["windowing"], "normal")
    for _, r in res.meta.iterrows():
        assert not (r.start_row_id < 30 <= r.end_row_id)


def test_impure_windows_dropped_and_counted(tmp_path):
    _, res = _windows(tmp_path, purity_threshold=1.0, impure_action="drop")
    assert res.stats["dropped_impure"] > 0 and (res.meta["purity"] == 1.0).all()


# ---------------- splitting ----------------
def test_split_has_no_block_leakage_and_all_classes(tmp_path):
    cfg = _cfg(tmp_path)
    df = tiny_timeseries(600)
    df["source"], df["_row_id"] = "f.csv", np.arange(len(df))
    out = split_rows(df, cfg, True, 0)
    assert_no_overlap(out)
    assert set(out["split"]) == {"train", "val", "test"}
    assert out.groupby("block_id")["split"].nunique().max() == 1


def test_assign_groups_stratified_and_static_split():
    s = pd.Series(["a"] * 20 + ["b"] * 10, index=range(30))
    m = assign_groups(s, {"val": 0.15, "test": 0.15}, 0)
    assert {m[i] for i in range(20)} == {"train", "val", "test"}


def test_saved_split_reload(tmp_path):
    cfg = _cfg(tmp_path)
    df = tiny_static(100)
    df["source"], df["_row_id"] = "f.csv", np.arange(len(df))
    out = split_rows(df, cfg, False, 0)
    save_split(out, tmp_path / "s.json", "static_rows")
    again = apply_saved_split(df, tmp_path / "s.json")
    assert (again["split"].values == out["split"].values).all()


# ---------------- features ----------------
def test_derived_and_window_features(tmp_path):
    d = derive_row_features(pd.DataFrame({"pressure_in": [10.0], "pressure_out": [7.0], "flow_in": [5.0], "flow_out": [4.0]}))
    assert d["pressure_drop"].iloc[0] == 3.0 and d["flow_imbalance"].iloc[0] == 1.0
    cfg = _cfg(tmp_path)
    X = np.random.RandomState(0).randn(4, 16, 3)
    F, names = window_features(X, ["vibration", "pressure_in", "flow_out"], cfg)
    assert F.shape == (4, len(names)) and "vibration__fft_band1" in names and np.isfinite(F).all()


def test_preprocessor_fits_on_train_only(tmp_path):
    cfg = _cfg(tmp_path)
    train = pd.DataFrame({"pressure_in": [1.0, 2.0, 3.0] * 10, "pipe_material": ["steel"] * 30})
    test = pd.DataFrame({"pressure_in": [np.nan, 1000.0], "pipe_material": ["steel", "steel"]})
    pre = Preprocessor(cfg).fit(train)
    ch = pre.transform_rows(test)
    assert ch["pressure_in"].iloc[0] == 2.0           # TRAIN median, not influenced by test values
    assert abs(ch["pressure_in"].iloc[1] - 9.0) < 1e-9   # clipped to TRAIN bound Q3 + 3*IQR


# ---------------- end to end + predict ----------------
def _train_tiny(tmp_path, static=False):
    cfg = _cfg(tmp_path, tuning={"n_trials": {"random_forest": 0, "xgboost": 0, "deep": 0}},
               learning_curve={"enabled": False}, deep={"epochs": 3}, imbalance={"smote": False})
    df = tiny_static(300) if static else tiny_timeseries(600)
    df.to_csv(tmp_path / "data" / "fixture_only.csv", index=False)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert train_main(["--config", str(cfg_path), "--no-learning-curves"]) == 0
    return cfg, df


def test_end_to_end_time_series_and_predict(tmp_path):
    cfg, df = _train_tiny(tmp_path)
    rep = tmp_path / "reports"
    for f in ["cleaning_log.json", "cleaning_log.txt", "split_indices.json", "run_log.json", "metrics.json", "final_report.md"]:
        assert (rep / f).exists(), f
    p = Predictor(tmp_path / "models")
    rows = df[df["section"] == "AB"].head(20)
    out = p.predict(rows)
    assert out["status"] == "ok" and out["fault_type"] and "probabilities" in out and out["model_version"]
    json.dumps(out)                                              # JSON serialisable
    assert abs(sum(out["probabilities"]["fault_type"].values()) - 1) < 1e-6
    err = p.predict(rows.head(3)) if False else None
    with pytest.raises(PredictionInputError):
        p.predict(rows.head(3))                                  # not enough rows for a window


def test_predict_errors_and_uncertain_static(tmp_path):
    cfg, df = _train_tiny(tmp_path, static=True)
    p = Predictor(tmp_path / "models")
    row = df.iloc[0].to_dict()
    ok = p.predict(row)
    assert ok["status"] == "ok" and ok["fault_type"] is not None
    bad = dict(row); bad.pop("pressure_in")
    with pytest.raises(PredictionInputError) as e:
        p.predict(bad)
    assert e.value.error_type == "missing_columns" and "pressure_in" in str(e.value)
    bad = dict(row); bad["vibration"] = "abc"
    with pytest.raises(PredictionInputError) as e:
        p.predict(bad)
    assert e.value.error_type == "wrong_dtype"
    bad = dict(row); bad["pipe_material"] = "titanium"
    with pytest.raises(PredictionInputError) as e:
        p.predict(bad)
    assert e.value.error_type == "unseen_category" and "titanium" in str(e.value)
    miss = dict(row); miss["vibration"] = None
    assert p.predict(miss)["imputed_values"][0]["column"] == "vibration"   # imputed + reported
    strict = Predictor(tmp_path / "models", confidence_threshold=1.01)
    u = strict.predict(row)
    assert (u["fault_type"] == "uncertain" or u.get("threshold_alerts")) and (u.get("top2_candidates") or u.get("threshold_alerts"))

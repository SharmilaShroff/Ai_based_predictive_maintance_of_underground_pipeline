"""Unit tests: code runs and behaves. Uses ONLY the hand-made fixtures in tests/fixtures.py."""
import json

import numpy as np
import pandas as pd
import pytest

from src import cleaning, data_loader, evaluate as ev, features as ft, splitting, windowing
from tests.fixtures import tiny_cfg, tiny_tabular, tiny_timeseries


# ---------------- loading & mapping ----------------
def test_loader_returns_none_for_template_only(tmp_path):
    cfg = tiny_cfg(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "template.csv").write_text("label,pressure_in\n")
    df, _ = data_loader.load_data(cfg)
    assert df is None


def test_loader_column_mapping_and_source(tmp_path):
    cfg = tiny_cfg(tmp_path)
    cfg["column_mapping"] = {"pressure_in": "P_inlet", "label": "Fault"}
    (tmp_path / "data").mkdir()
    pd.DataFrame({"P_inlet": [4.0, 4.1], "Fault": ["Normal", "Leak"], "section": ["ab", "ab"]}) \
        .to_csv(tmp_path / "data" / "netA.csv", index=False)
    cfg["label_map"] = {"leak": "leakage"}
    df, rep = data_loader.load_data(cfg)
    assert "pressure_in" in df.columns and list(df["label"]) == ["normal", "leakage"]
    assert df["source"].iloc[0] == "netA" and df["section"].iloc[0] == "AB"
    assert "pressure_out" in rep["columns_missing"]


# ---------------- cleaning ----------------
def test_duplicates_removed_and_logged():
    df = tiny_tabular(10)
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    log = cleaning.CleaningLog()
    out = cleaning.remove_duplicates(df, log)
    assert len(out) == 10 and log.entries[0]["affected"] == 3


def test_unit_conversion_psi_to_bar():
    cfg = tiny_cfg()
    df = pd.DataFrame({"pressure_in": [100.0], "_file": ["a.csv"], "source": ["a"]})
    out = cleaning.convert_units(df, cfg, cleaning.CleaningLog(), units_override={"pressure_in": "psi"}, per_file={})
    assert out["pressure_in"].iloc[0] == pytest.approx(6.89476, rel=1e-4)


def test_undeclared_unit_mismatch_warns_not_converts():
    cfg = tiny_cfg()
    df = pd.DataFrame({"pressure_in": [60.0] * 30, "_file": ["a.csv"] * 30, "source": ["a"] * 30})
    log = cleaning.CleaningLog()
    cleaning.warn_undeclared_units(df, cfg, log)
    assert any(e["rule"] == "unit_warning" for e in log.entries) and df["pressure_in"].iloc[0] == 60.0


def test_outliers_flagged_not_dropped():
    cfg = tiny_cfg()
    df = tiny_timeseries(100, ("AB",))
    df.loc[5, "pressure_in"] = 500.0
    out = cleaning.handle_outliers(df.copy(), cfg, cleaning.CleaningLog())
    assert len(out) == len(df) and out["pressure_in"].iloc[5] == 500.0 and out["n_outlier_cols"].iloc[5] >= 1


# ---------------- windowing ----------------
def test_windows_do_not_cross_sections_or_gaps():
    cfg = tiny_cfg()
    df = tiny_timeseries(60)
    df = df.sort_values(["section", "timestamp"]).reset_index(drop=True)
    gap_idx = df.index[(df["section"] == "AB")][30:]
    df.loc[gap_idx, "timestamp"] += pd.Timedelta(hours=5)          # a big gap inside AB
    df = windowing.sort_and_segment(df, cfg)
    wins, rep = windowing.make_windows(df, cfg)
    for _, w in wins.iterrows():
        rows = df.iloc[w["start"]:w["end"]]
        assert rows["section"].nunique() == 1 and rows["segment"].nunique() == 1


def test_label_strategies():
    cfg = tiny_cfg()
    df = tiny_timeseries(100, ("AB",))
    df["label"] = ["normal"] * 97 + ["leakage"] * 3
    df = windowing.sort_and_segment(df, cfg)
    cfg["windowing"].update(window_size=10, stride=10)
    for strat, last in (("majority", "normal"), ("last", "leakage"), ("any_fault", "leakage")):
        cfg["windowing"]["label_strategy"] = strat
        wins, _ = windowing.make_windows(df, cfg)
        assert wins["label"].iloc[-1] == last


# ---------------- splitting without leakage ----------------
def test_split_has_no_overlapping_windows_across_sets():
    cfg = tiny_cfg()
    df = windowing.sort_and_segment(tiny_timeseries(600), cfg)
    wins, _ = windowing.make_windows(df, cfg)
    sp = splitting.split_windows(wins, len(df), cfg, seed=1)
    def rows(idx):
        s = set()
        for i in idx:
            s.update(range(wins["start"].iloc[i], wins["end"].iloc[i]))
        return s
    tr, va, te = rows(sp["train"]), rows(sp["val"]), rows(sp["test"])
    assert not (tr & te) and not (tr & va) and not (va & te)
    assert len(sp["train"]) and len(sp["test"])


def test_split_save_and_reload(tmp_path):
    sp = {"train": np.array([0, 1]), "val": np.array([2]), "test": np.array([3]), "purged": 0}
    splitting.save_split(sp, tmp_path / "s.json", 4)
    back = splitting.load_split(tmp_path / "s.json", 4)
    assert list(back["test"]) == [3]
    with pytest.raises(ValueError):
        splitting.load_split(tmp_path / "s.json", 5)


# ---------------- features ----------------
def test_row_features_and_window_features():
    cfg = tiny_cfg()
    df = ft.add_row_features(tiny_timeseries(60, ("AB",)), cfg)
    assert {"dp", "dq", "velocity_ms", "night_flag"} <= set(df.columns)
    enc = ft.RowEncoder().fit(df, ft.raw_input_columns(df))
    X = enc.transform(df)
    seq = ft.gather_windows(X, np.array([0, 10]), 10)
    F, names = ft.window_features(seq, enc.feature_names, cfg)
    assert F.shape == (2, len(names)) and not np.isnan(F).any()
    assert any(n.endswith("fft_band0") for n in names) and "min_night_flow" in names


def test_imputer_uses_train_medians_only():
    train = pd.DataFrame({"pressure_in": [1.0, 3.0]})
    enc = ft.RowEncoder().fit(train, ["pressure_in"])
    X, mask = enc.transform(pd.DataFrame({"pressure_in": [np.nan]}), return_mask=True)
    assert X[0, 0] == 2.0 and mask[0, 0]


# ---------------- thresholds ----------------
def test_threshold_reaches_target_recall_on_val():
    classes = ["damage", "leakage", "normal"]
    y = np.array([1] * 10 + [2] * 10)
    P = np.zeros((20, 3)); P[:10, 1] = np.linspace(0.3, 0.9, 10); P[:10, 2] = 0.1; P[10:, 2] = 0.8; P[10:, 1] = 0.05
    th = ev.tune_thresholds(P, y, classes, ["leakage"], 0.95)
    pred = ev.apply_thresholds(P, classes, th)
    assert (pred[:10] == 1).mean() >= 0.95

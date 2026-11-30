"""predict() output format and error handling. The tiny model here is built from a hand-made FIXTURE only to
test the code path; it is not a real model and no metric from it is ever reported."""
import json

import numpy as np
import pytest

from src import features as ft, predict as pr
from src.models import TreeModel
from tests.fixtures import tiny_cfg, tiny_tabular


@pytest.fixture()
def bundle():
    cfg = tiny_cfg()
    df = ft.add_row_features(tiny_tabular(), cfg)
    raw = ft.raw_input_columns(df)
    enc = ft.RowEncoder().fit(df, raw)
    X = enc.transform(df)
    fc, sc = sorted(df["label"].unique()), sorted(df["section"].unique())
    yf = np.array([fc.index(v) for v in df["label"]]); ys = np.array([sc.index(v) for v in df["section"]])
    imb = {"use_smote": False, "use_class_weights": True}
    mf = TreeModel("rf", {"n_estimators": 20}, len(fc), 0, imb, 1).fit(X, yf)
    ms = TreeModel("rf", {"n_estimators": 20}, len(sc), 0, imb, 1).fit(X, ys)
    b = {"version": "test", "run_timestamp": "2024-01-01T00:00:00+00:00", "windowed": False, "window_size": 1,
         "encoder": enc, "raw_columns": raw, "feature_names": enc.feature_names, "thresholds": {"leakage": 0.4},
         "normal_label": "normal", "max_gap_seconds": 600, "needs_timestamp": False,
         "tasks": {"fault": {"strategy": "separate", "model_name": "rf", "classes": fc, "marginal": None, "model": mf},
                   "section": {"strategy": "separate", "model_name": "rf", "classes": sc, "marginal": None, "model": ms}},
         "cfg_snapshot": {k: v for k, v in cfg.items() if not k.startswith("_")}}
    pr.set_bundle(b)
    return b


ROW = {"pressure_in": 3.5, "pressure_out": 2.7, "flow_in": 100.0, "flow_out": 86.0, "pipe_material": "pvc"}


def test_output_format_is_json_serialisable(bundle):
    out = pr.predict(ROW)
    json.dumps(out)
    assert {"fault_type", "section", "probabilities", "model_version", "run_timestamp", "imputed_values"} <= set(out)
    assert abs(sum(out["probabilities"]["fault_type"].values()) - 1) < 1e-4


def test_missing_values_are_imputed_and_reported(bundle):
    out = pr.predict({**ROW, "flow_out": None})
    assert "flow_out" in out["imputed_values"]


def test_missing_column_error(bundle):
    bad = {k: v for k, v in ROW.items() if k != "pressure_in"}
    with pytest.raises(pr.PredictionInputError, match="pressure_in"):
        pr.predict(bad)


def test_wrong_type_error(bundle):
    with pytest.raises(pr.PredictionInputError, match="numeric"):
        pr.predict({**ROW, "flow_in": "abc"})


def test_unseen_category_error(bundle):
    with pytest.raises(pr.PredictionInputError, match="Unseen category"):
        pr.predict({**ROW, "pipe_material": "wood"})


def test_safe_predict_returns_error_dict(bundle):
    assert pr.safe_predict({**ROW, "pipe_material": "wood"})["status"] == "error"


def test_uncertain_when_confidence_high_threshold(bundle, tmp_path, monkeypatch):
    import src.predict as p
    real = p.load_config
    def fake(path="config.yaml"):
        c = real(path); c["predict"]["confidence_threshold"] = 1.01; return c
    monkeypatch.setattr(p, "load_config", fake)
    bundle["thresholds"] = {}
    out = pr.predict({**ROW, "pressure_in": 3.9, "pressure_out": 3.6, "flow_out": 99.0})
    assert out["fault_type"] == "uncertain" and len(out["top2"]) == 2

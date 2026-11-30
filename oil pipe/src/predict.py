"""Inference:  predict(input_row_or_dataframe) -> JSON-serialisable dict.

CLI:  python -m src.predict --input rows.csv
Time-series models need >= window_size consecutive rows (with timestamp); the LAST window is classified.
Static models classify each row (dict -> one result, DataFrame -> list of results)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cleaning import convert_columns
from .data_loader import build_rename_map
from .features import window_features
from .utils import load_config, resolve_dir, to_jsonable


class PredictionInputError(ValueError):
    """Raised for invalid input; carries a machine-readable type and details."""

    def __init__(self, error_type: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.error_type, self.details = error_type, details or {}

    def to_dict(self) -> dict:
        return {"status": "error", "error": {"type": self.error_type, "message": str(self), "details": to_jsonable(self.details)}}


class Predictor:
    def __init__(self, models_dir: str | Path | None = None, confidence_threshold: float | None = None):
        if models_dir is None:
            models_dir = resolve_dir(load_config(), "models_dir")
        self.models_dir = Path(models_dir)
        path = self.models_dir / "bundle.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Train first: python -m src.train")
        self.b = joblib.load(path)
        self.models = {t: joblib.load(self.models_dir / f"{t}__{k}.joblib") for t, k in self.b["best"].items()}
        self.conf = confidence_threshold if confidence_threshold is not None else self.b["cfg"]["predict"]["confidence_threshold"]

    # ------------------------------------------------------------------ input handling
    def _to_frame(self, data) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            df = data.copy()
        elif isinstance(data, pd.Series):
            df = data.to_frame().T
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, (list, tuple)) and data and isinstance(data[0], dict):
            df = pd.DataFrame(list(data))
        else:
            raise PredictionInputError("invalid_input", "Input must be a dict, list of dicts, pandas Series or DataFrame.")
        if df.empty:
            raise PredictionInputError("invalid_input", "Input contains no rows.")
        df.columns = [str(c).strip() for c in df.columns]
        mapping = self.b["cfg"]["columns"].get("mapping") or {}
        return df.rename(columns=build_rename_map(df.columns, mapping))

    def _validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
        pre = self.b["pre"]
        need = list(pre.required_columns) + (["timestamp"] if self.b["mode"] == "window" else [])
        missing = [c for c in need if c not in df.columns]
        if missing:
            raise PredictionInputError("missing_columns", f"Missing required column(s): {missing}.",
                                       {"missing": missing, "required": need, "received": list(df.columns)})
        bad = {}
        for c in pre.numeric_cols:
            conv = pd.to_numeric(df[c], errors="coerce")
            wrong = df[c].notna() & conv.isna()
            if wrong.any():
                bad[c] = [str(v) for v in df.loc[wrong, c].head(3)]
            df[c] = conv
        if bad:
            raise PredictionInputError("wrong_dtype", f"Non-numeric values in numeric column(s): {sorted(bad)}.",
                                       {"examples": bad})
        unseen = {}
        for c in pre.categorical_cols:
            vals = set(df[c].dropna().astype(str).str.strip())
            new = sorted(vals - set(pre.categories[c]))
            if new:
                unseen[c] = {"unseen": new, "allowed": pre.categories[c]}
        if unseen:
            raise PredictionInputError("unseen_category", "Unseen category value(s): " + "; ".join(
                f"{c}={v['unseen']} (allowed: {v['allowed']})" for c, v in unseen.items()), unseen)
        if self.b["mode"] == "window":
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            if df["timestamp"].isna().any():
                raise PredictionInputError("wrong_dtype", "Column 'timestamp' contains unparseable values.")
        df = convert_columns(df, self.b["cfg"]["units_predict"])
        imputed = []
        for c in pre.numeric_cols:
            for r in np.where(df[c].isna().to_numpy())[0]:
                imputed.append({"row": int(r), "column": c,
                                "value": float(pre.imputer.statistics_[pre.numeric_cols.index(c)])})
        return df, imputed

    # ------------------------------------------------------------------ prediction
    def _decide(self, task: str, proba: np.ndarray) -> dict:
        names = self.b["classes"][task]
        top2 = np.argsort(proba)[::-1][:2]
        probs = {n: float(p) for n, p in zip(names, proba)}
        label, alerts = names[int(proba.argmax())], []
        uncertain = False
        thr = self.b["thresholds"] if task == "fault_type" else {}
        if thr:
            ratios = {c: proba[names.index(c)] / t for c, t in thr.items() if c in names}
            best = max(ratios, key=ratios.get) if ratios else None
            if best is not None and ratios[best] >= 1.0:
                label = best
                alerts = [c for c, r in ratios.items() if r >= 1.0]
            else:
                others = [i for i, n in enumerate(names) if n not in thr]
                if others:
                    label = names[others[int(np.argmax(proba[others]))]]
        if not alerts and proba.max() < self.conf:
            uncertain = True
        return {"label": "uncertain" if uncertain else label, "probs": probs, "uncertain": uncertain, "alerts": alerts,
                "top2": [{"class": names[i], "probability": float(proba[i])} for i in top2] if uncertain else None}

    def _features(self, df: pd.DataFrame):
        pre, b = self.b["pre"], self.b
        ch = pre.transform_rows(df, strict_categories=True)
        if b["mode"] == "tabular":
            F = ch.to_numpy(dtype=np.float64)
            return {"feat": F, "seq": F}
        W = int(b["cfg"]["windowing"]["window_size"])
        order = df.sort_values("timestamp").index
        ch = ch.loc[order]
        if len(ch) < W:
            raise PredictionInputError("insufficient_rows", f"Time-series model needs at least {W} consecutive rows; got {len(ch)}.",
                                       {"window_size": W, "rows": len(ch)})
        mg = b["cfg"]["windowing"].get("max_gap_seconds")
        ts = df.loc[order, "timestamp"].iloc[-W:]
        if mg and (ts.diff().dt.total_seconds().dropna() > mg).any():
            raise PredictionInputError("time_gap", f"The last {W} rows contain a time gap larger than max_gap_seconds={mg}.")
        X = ch.to_numpy(dtype=np.float32)[-W:][None, :, :]
        F, _ = window_features(X, b["channel_names"], {"features": b["cfg"]["features"]})
        return {"feat": F, "seq": X}

    def predict(self, data) -> dict | list:
        single = isinstance(data, (dict, pd.Series))
        df = self._to_frame(data)
        df, imputed = self._validate(df)
        views = self._features(df)
        n = len(views["feat"])
        results = []
        for i in range(n):
            out = {"status": "ok", "model_version": self.b["version"], "run_timestamp": self.b["run_timestamp"],
                   "mode": self.b["mode"], "models_used": self.b["best"], "probabilities": {}, "imputed_values": [
                       d for d in imputed if self.b["mode"] == "tabular" and d["row"] == i or self.b["mode"] == "window"]}
            for t in self.b["tasks"]:
                m = self.models[t]
                X = views[self.b["view_of"][m.kind]][i:i + 1]
                d = self._decide(t, m.predict_proba(X)[0])
                out[t] = d["label"]
                out["probabilities"][t] = d["probs"]
                if d["uncertain"]:
                    out.setdefault("uncertain_tasks", []).append(t)
                    out.setdefault("top2_candidates", {})[t] = d["top2"]
                if d["alerts"]:
                    out["threshold_alerts"] = d["alerts"]
            out.setdefault("section", None)
            out["fault_type"] = out.get("fault_type")
            results.append(to_jsonable(out))
        return results[0] if (single or n == 1) else results


_CACHE: dict = {}


def predict(input_row_or_dataframe, models_dir: str | Path | None = None, raise_errors: bool = False):
    """Module-level convenience wrapper. Returns {fault_type, section, probabilities, ...}.
    Invalid input returns {"status": "error", ...} unless raise_errors=True."""
    key = str(models_dir)
    if key not in _CACHE:
        _CACHE[key] = Predictor(models_dir)
    try:
        return _CACHE[key].predict(input_row_or_dataframe)
    except PredictionInputError as exc:
        if raise_errors:
            raise
        return exc.to_dict()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.predict")
    ap.add_argument("--input", required=True, help="CSV or XLSX with the rows to classify")
    ap.add_argument("--models-dir", default=None)
    a = ap.parse_args(argv)
    p = Path(a.input)
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    print(json.dumps(predict(df, a.models_dir), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

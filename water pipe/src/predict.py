"""predict(input) -> {fault_type, section, probabilities, ...}  JSON-serialisable.
CLI:  python -m src.predict --input rows.csv
Time-series models need >= window_size consecutive rows (one section, ascending time) and return ONE prediction
for the last window.  Tabular models return one prediction per row."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import features as ft
from .cleaning import CleaningLog, convert_units
from .data_loader import apply_column_mapping
from .evaluate import apply_thresholds
from .utils import load_config, resolve_path, to_jsonable

_BUNDLE: dict | None = None


class PredictionInputError(ValueError):
    """Raised with a list of specific, human-readable problems."""
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors))


def load_bundle(path: str | Path | None = None, config_path: str = "config.yaml") -> dict:
    global _BUNDLE
    if path is None:
        path = resolve_path(load_config(config_path), "models_dir") / "model_bundle.joblib"
    if not Path(path).exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python -m src.train` first.")
    _BUNDLE = joblib.load(path)
    return _BUNDLE


def set_bundle(bundle: dict) -> None:           # used by tests / APIs that load the bundle themselves
    global _BUNDLE
    _BUNDLE = bundle


def _to_frame(x) -> pd.DataFrame:
    if isinstance(x, pd.DataFrame):
        return x.copy()
    if isinstance(x, dict):
        return pd.DataFrame([x])
    if isinstance(x, (list, tuple)) and x and isinstance(x[0], dict):
        return pd.DataFrame(list(x))
    raise PredictionInputError(["Input must be a dict, a list of dicts or a pandas DataFrame."])


def _validate(df: pd.DataFrame, b: dict, cfg: dict) -> pd.DataFrame:
    enc, errors = b["encoder"], []
    df = apply_column_mapping(df, cfg.get("column_mapping"))
    required = list(b["raw_columns"]) + (["timestamp"] if b["needs_timestamp"] else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise PredictionInputError([f"Missing required column(s): {missing}. Expected: {required}"])
    for c in b["raw_columns"]:
        if c in enc.cat_cols:
            s = df[c].astype("string").str.strip().str.lower().astype(object)
            s[df[c].isna().values] = np.nan
            bad = sorted(set(s.dropna()) - set(enc.categories[c]))
            if bad:
                errors.append(f"Unseen category in '{c}': {bad}. Known categories: {enc.categories[c]}")
            df[c] = s
        else:
            before = df[c].notna()
            num = pd.to_numeric(df[c], errors="coerce")
            badrows = df.index[before & num.isna()].tolist()
            if badrows:
                errors.append(f"Column '{c}' must be numeric; non-numeric value(s) at row(s) {badrows[:5]}: "
                              f"{df.loc[badrows[:3], c].tolist()}")
            df[c] = num.astype(float)
    if b["needs_timestamp"]:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if ts.isna().any():
            errors.append("Column 'timestamp' has unparseable values.")
        df["timestamp"] = ts
    if errors:
        raise PredictionInputError(errors)
    units = cfg.get("predict_input_units") or {}
    if units:
        df = convert_units(df, cfg, CleaningLog(), units_override=units, per_file={})
    return df


def _check_row_physical_ranges(row: pd.Series) -> list[str]:
    w = []
    if "pressure_in" in row and pd.notna(row["pressure_in"]):
        val = float(row["pressure_in"])
        if val < 0.0:
            w.append(f"Negative inlet pressure ({val:.2f} bar): possible vacuum, transient cavitation, or sensor fault.")
        elif val > 25.0:
            w.append(f"Extreme pressure surge ({val:.2f} bar): exceeds standard PN25 distribution pressure rating.")
    if "pressure_out" in row and pd.notna(row["pressure_out"]):
        val = float(row["pressure_out"])
        if val < 0.0:
            w.append(f"Negative outlet pressure ({val:.2f} bar): potential backflow or sensor zero-drift.")
        elif val > 25.0:
            w.append(f"Extreme outlet pressure surge ({val:.2f} bar): exceeds standard PN25 rating.")
    if "flow_in" in row and pd.notna(row["flow_in"]):
        val = float(row["flow_in"])
        if val < 0.0:
            w.append(f"Negative inflow ({val:.2f} m3/h): physical reverse flow or meter reversal.")
    if "temperature" in row and pd.notna(row["temperature"]):
        val = float(row["temperature"])
        if val < -5.0 or val > 55.0:
            w.append(f"Out-of-range water temperature ({val:.1f} C): outside normal municipal limits.")
    if "diameter" in row and pd.notna(row["diameter"]):
        val = float(row["diameter"])
        if val <= 0.0 or val > 3000.0:
            w.append(f"Abnormal pipe diameter ({val:.1f} mm): check pipeline asset records.")
    return w


def _decide(pf: np.ndarray, ps: np.ndarray | None, b: dict, conf: float, section_only_when_fault: bool,
            psev: np.ndarray | None = None, pprio: np.ndarray | None = None,
            row_warnings: list[str] | None = None) -> dict:
    cf = b["tasks"]["fault"]["classes"]
    thr = b["thresholds"]
    normal = b["normal_label"]

    # Check alert threshold firing
    fired = [c for c, t in thr.items() if c in cf and pf[cf.index(c)] >= t]
    best_idx = int(pf.argmax())
    best_class = cf[best_idx]
    best_prob = float(pf[best_idx])

    out = {"alert_triggered": fired, "uncertain": False}
    warnings_list = list(row_warnings or [])

    # If critical physical range violations occurred, flag as uncertain
    has_severe_sensor_fault = any("Negative" in w or "surge" in w for w in warnings_list)

    if has_severe_sensor_fault:
        out.update(fault_type="uncertain", uncertain=True, confidence=best_prob,
                   top2=[{"class": cf[i], "probability": round(float(pf[i]), 4)} for i in np.argsort(pf)[::-1][:2]])
    elif fired:
        # Fired alert gets highest priority
        ratios = {c: pf[cf.index(c)] / thr[c] for c in fired}
        top_alert = max(ratios, key=ratios.get)
        out["fault_type"] = top_alert
        out["confidence"] = round(float(pf[cf.index(top_alert)]), 4)
    elif best_prob >= conf:
        # High confidence prediction (e.g. genuine normal or moderate leak)
        out["fault_type"] = best_class
        out["confidence"] = round(best_prob, 4)
    else:
        # Ambiguous / uncertain signature
        order = np.argsort(pf)[::-1][:2]
        out.update(fault_type="uncertain", uncertain=True, confidence=round(best_prob, 4),
                   top2=[{"class": cf[i], "probability": round(float(pf[i]), 4)} for i in order])

    fault_type = out["fault_type"]
    out["fault_status"] = fault_type

    # Combined leak probability
    leak_idx = cf.index("leakage") if "leakage" in cf else None
    dmg_idx = cf.index("damage") if "damage" in cf else None
    leak_prob = 0.0
    if leak_idx is not None:
        leak_prob += float(pf[leak_idx])
    if dmg_idx is not None:
        leak_prob += float(pf[dmg_idx])
    out["leak_probability"] = round(leak_prob, 4)
    out["probabilities"] = {"fault_type": {c: round(float(p), 4) for c, p in zip(cf, pf)}}

    # Section task
    if ps is not None and "section" in b["tasks"]:
        cs = b["tasks"]["section"]["classes"]
        j = int(ps.argmax())
        out["probabilities"]["section"] = {c: round(float(p), 4) for c, p in zip(cs, ps)}
        if ps[j] < conf:
            out["section"] = "uncertain"
            order = np.argsort(ps)[::-1][:2]
            out["section_top2"] = [{"class": cs[i], "probability": round(float(ps[i]), 4)} for i in order]
        elif section_only_when_fault and fault_type == normal:
            out["section"] = None
        else:
            out["section"] = cs[j]
    else:
        out["section"] = None

    # Severity task
    if psev is not None and "severity" in b["tasks"]:
        csev = b["tasks"]["severity"]["classes"]
        k = int(psev.argmax())
        out["probabilities"]["leak_severity"] = {c: round(float(p), 4) for c, p in zip(csev, psev)}
        if section_only_when_fault and fault_type == normal:
            out["severity"] = "none"
        elif psev[k] < conf and not fired:
            out["severity"] = "uncertain"
        else:
            out["severity"] = csev[k]
        out["leak_severity"] = out["severity"]
    else:
        out["severity"] = "none" if fault_type == normal else "unknown"
        out["leak_severity"] = out["severity"]

    # Priority task
    if pprio is not None and "priority" in b["tasks"]:
        cprio = b["tasks"]["priority"]["classes"]
        m = int(pprio.argmax())
        out["probabilities"]["inspection_priority"] = {c: round(float(p), 4) for c, p in zip(cprio, pprio)}
        if section_only_when_fault and fault_type == normal:
            out["inspection_priority"] = "low"
        elif pprio[m] < conf and not fired:
            out["inspection_priority"] = "uncertain"
        else:
            out["inspection_priority"] = cprio[m]
    else:
        out["inspection_priority"] = "low" if fault_type == normal else "medium"

    # Actionable operational recommendations
    recs = []
    sec_str = f"Section {out['section']}" if out['section'] else "the network"
    if has_severe_sensor_fault:
        recs.append("SENSOR INTEGRITY ALERT: Abnormal physical measurements detected. Check sensor calibration and zero drift.")
    if fault_type == normal:
        recs.append("System operating within nominal hydraulic parameters. Continue routine SCADA monitoring.")
    elif fault_type == "damage":
        recs.append(f"EMERGENCY: Catastrophic pipe burst detected in {sec_str}.")
        recs.append("Immediately close upstream sectionalizing valves to minimize water loss and property damage.")
        recs.append("Dispatch emergency excavation and repair crews immediately.")
    elif fault_type == "leakage":
        recs.append(f"Active water leak detected in {sec_str} (Severity: {out['severity']}).")
        if out["severity"] == "critical":
            recs.append("High-rate leak: dispatch field acoustic leak detection team within 12 hours.")
        else:
            recs.append(f"Dispatch leak detection team for acoustic correlator survey (Priority: {out['inspection_priority']}).")
        recs.append("Check district minimum night flow (MNF) to quantify continuous leakage volume.")
    elif fault_type == "atmospheric_corrosion":
        recs.append(f"Structural wall degradation / corrosion detected in {sec_str}.")
        recs.append("Schedule non-destructive ultrasonic thickness testing (UT) and inspect cathodic protection within 72 hours.")
    else:
        recs.append("Hydraulic measurements show transient or ambiguous patterns.")
        recs.append("Verify sensor calibration and re-evaluate over a 15-minute observation window.")

    out["recommendations"] = recs
    out["warnings"] = warnings_list
    return out


WATER_SECTION_COORDS = {
    'DMA_A': (51.5074, -0.1278),
    'DMA_B': (51.5150, -0.1410),
    'DMA_C': (51.5220, -0.1180),
    'DMA_D': (51.5010, -0.1150),
}


def _enrich_with_area_and_coords(r: dict, row_data) -> dict:
    area_label = None
    if isinstance(row_data, (dict, pd.Series)):
        for k in ['sensor_id', 'area', 'sensor', 'area_name', 'location']:
            if k in row_data and pd.notna(row_data[k]):
                area_label = str(row_data[k])
                break
    if area_label is None:
        area_label = "Sensor 14"

    lat = float(row_data['latitude']) if (isinstance(row_data, (dict, pd.Series)) and 'latitude' in row_data and pd.notna(row_data['latitude'])) else None
    lon = float(row_data['longitude']) if (isinstance(row_data, (dict, pd.Series)) and 'longitude' in row_data and pd.notna(row_data['longitude'])) else None
    if lat is None or lon is None:
        sec_name = r.get("section")
        default_coords = WATER_SECTION_COORDS.get(sec_name, (51.5074, -0.1278))
        lat = default_coords[0] if lat is None else lat
        lon = default_coords[1] if lon is None else lon

    fault_t = str(r.get("fault_type", "normal")).lower()
    leak_str = "yes" if (fault_t == "leakage" or r.get("leak_probability", 0.0) >= 0.5) else "no"
    damage_str = "yes" if fault_t == "damage" else "no"
    block_str = "yes" if fault_t == "blockage" else "no"
    corr_str = "yes" if fault_t == "atmospheric_corrosion" else "no"
    disp_str = f"Area: {area_label} -> Leakage: {leak_str}, Damage: {damage_str}, Blockage: {block_str}, Corrosion: {corr_str}"

    r["area"] = area_label
    r["sensor_id"] = area_label
    r["display_output"] = disp_str
    r["leakage"] = leak_str
    r["damage"] = damage_str
    r["blockage"] = block_str
    r["corrosion"] = corr_str
    r["coordinates"] = {"latitude": lat, "longitude": lon}
    r["latitude"] = lat
    r["longitude"] = lon
    return r


def _task_proba(b: dict, task: str, tree: np.ndarray, seq: np.ndarray) -> np.ndarray:
    t = b["tasks"][task]
    m = t["model"]
    P = m.predict_proba(seq if m.kind == "deep" else tree)
    return P @ t["marginal"] if t["marginal"] is not None else P


def predict(input_data, bundle: dict | None = None, config_path: str = "config.yaml"):
    """Return dict (single prediction) or list of dicts (tabular model, several rows)."""
    b = bundle or _BUNDLE or load_bundle(config_path=config_path)
    try:
        cfg = load_config(config_path)
    except FileNotFoundError:
        cfg = b["cfg_snapshot"]
    cfg_feat = b["cfg_snapshot"]
    pc = cfg.get("predict", {})
    conf, sof = float(pc.get("confidence_threshold", 0.6)), bool(pc.get("section_only_when_fault", True))
    raw_df = _to_frame(input_data)
    df = _validate(raw_df, b, cfg)
    df = ft.add_row_features(df, cfg_feat)
    enc = b["encoder"]
    meta = {"model_version": b["version"], "run_timestamp": b["run_timestamp"]}
    has_sec = "section" in b["tasks"]
    has_sev = "severity" in b["tasks"]
    has_prio = "priority" in b["tasks"]

    if b["windowed"]:
        W = b["window_size"]
        df = df.sort_values("timestamp").reset_index(drop=True)
        if len(df) < W:
            raise PredictionInputError([f"Need at least {W} consecutive rows (window_size) for one prediction; got {len(df)}."])
        df = df.iloc[-W:].reset_index(drop=True)
        gaps = df["timestamp"].diff().dt.total_seconds().dropna()
        if (gaps > b["max_gap_seconds"]).any():
            raise PredictionInputError([f"Gap larger than {b['max_gap_seconds']} s inside the last {W} rows."])
        X, mask = enc.transform(df, return_mask=True)
        seq = X[None, :, :]
        tree, _ = ft.window_features(seq, enc.feature_names, cfg_feat)
        imputed = [enc.feature_names[j] for j in np.where(mask.any(0))[0]]
        pf = _task_proba(b, "fault", tree, seq)[0]
        ps = _task_proba(b, "section", tree, seq)[0] if has_sec else None
        psev = _task_proba(b, "severity", tree, seq)[0] if has_sev else None
        pprio = _task_proba(b, "priority", tree, seq)[0] if has_prio else None
        w_last = _check_row_physical_ranges(df.iloc[-1])
        res = _decide(pf, ps, b, conf, sof, psev=psev, pprio=pprio, row_warnings=w_last)
        res.update(imputed_values=imputed, **meta)
        res = _enrich_with_area_and_coords(res, raw_df.iloc[-1])
        return to_jsonable(res)

    X, mask = enc.transform(df, return_mask=True)
    PF = _task_proba(b, "fault", X, X)
    PS = _task_proba(b, "section", X, X) if has_sec else None
    PSEV = _task_proba(b, "severity", X, X) if has_sev else None
    PPRIO = _task_proba(b, "priority", X, X) if has_prio else None
    results = []
    for i in range(len(df)):
        w_i = _check_row_physical_ranges(df.iloc[i])
        r = _decide(PF[i], PS[i] if PS is not None else None, b, conf, sof,
                    psev=PSEV[i] if PSEV is not None else None,
                    pprio=PPRIO[i] if PPRIO is not None else None,
                    row_warnings=w_i)
        r.update(imputed_values=[enc.feature_names[j] for j in np.where(mask[i])[0]], **meta)
        r = _enrich_with_area_and_coords(r, raw_df.iloc[i])
        results.append(r)
    results = to_jsonable(results)
    return results[0] if len(results) == 1 else results


def safe_predict(input_data, **kw) -> dict | list:
    """Never raises for bad input: returns {'status': 'error', 'errors': [...]} (handy for an API layer)."""
    try:
        return predict(input_data, **kw)
    except PredictionInputError as e:
        return {"status": "error", "errors": e.errors}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help=".csv / .xlsx / .json (list of records)")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    p = Path(a.input)
    df = pd.read_csv(p) if p.suffix == ".csv" else pd.read_excel(p) if p.suffix in (".xlsx", ".xls") \
        else pd.DataFrame(json.loads(p.read_text()))
    print(json.dumps(safe_predict(df, config_path=a.config), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

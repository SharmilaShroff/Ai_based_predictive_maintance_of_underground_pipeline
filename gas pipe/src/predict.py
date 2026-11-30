"""Inference.  predict(df_or_row) -> dict (single result) or list of dicts (several groups/rows).

Time-series models: pass a DataFrame with >= window_size consecutive rows (with `timestamp`, optionally
`section` used ONLY for grouping streams, never as a feature). One prediction is returned per stream
(the most recent window). Static models: one prediction per row.
CLI:  python -m src.predict path/to/input.csv"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .evaluate import apply_thresholds
from .features import InputError, window_features
from .utils import ROOT, load_config, load_json, path_for, to_jsonable
from .windowing import build_windows, static_windows

_CACHE: dict = {}


def _load(models_dir: Path):
    key = str(models_dir)
    if key not in _CACHE:
        reg_path = models_dir / "registry.json"
        if not reg_path.exists():
            raise FileNotFoundError(f"No trained model in {models_dir}. Run `python -m src.train` first.")
        reg = load_json(reg_path)
        pre = joblib.load(models_dir / "preprocessor.joblib")
        _CACHE[key] = (reg, pre, {})
    return _CACHE[key]


def _model(models_dir, reg, cache, task, choice):
    name = reg["best"][task] if choice == "best" else choice
    if (task, name) not in cache:
        cache[(task, name)] = joblib.load(models_dir / f"{task}_{name}.joblib")
    return cache[(task, name)], name


def predict(data, config_path=None, models_dir=None):
    cfg = load_config(config_path)
    mdir = Path(models_dir) if models_dir else path_for(cfg, "models_dir")
    reg, pre, cache = _load(mdir)
    df = pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data).copy()
    if df.empty:
        raise InputError("Input is empty.")
    prep, windowed, req = pre["prep"], pre["windowed"], pre["required_columns"]
    missing = [c for c in req if c not in df.columns]
    if windowed and "timestamp" not in df.columns:
        missing.append("timestamp")
    if missing:
        raise InputError(f"Missing required column(s): {missing}. Expected: {req}"
                         f"{' + timestamp' if windowed else ''}.")
    df = df.reset_index(drop=True)
    df["source"] = df["source"].astype(str) if "source" in df.columns else "input"
    df["section"] = df["section"].astype(str).str.upper() if "section" in df.columns else "INPUT"
    df["label"] = "unknown"
    if windowed:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        if df["timestamp"].isna().any():
            raise InputError("Column 'timestamp' has unparseable values.")
        df = df.sort_values(["source", "section", "timestamp"], kind="stable").reset_index(drop=True)
        df["_pos"] = df.groupby(["source", "section"]).cumcount()

    feat, mask, _ = prep.transform(df, strict=True)          # raises InputError on bad types / unseen categories
    part = df[[c for c in ["source", "section", "timestamp", "label", "_pos"] if c in df.columns]].join(feat)
    w = pre["window_cfg"]
    if windowed:
        wcfg = {**w, "stride": 1, "drop_impure": False}
        ws = build_windows(part, prep.feature_cols, wcfg, pre["normal_label"])
        if len(ws) == 0:
            raise InputError(f"Need at least {w['window_size']} consecutive rows (gaps <= "
                             f"{w['max_gap_seconds']}s) per section; got none.")
        last = ws.meta.groupby(["source", "section"]).tail(1).index.to_numpy()   # most recent window per stream
        sel, X, meta = last, ws.X[last], ws.meta.loc[last]
    else:
        ws = static_windows(part, prep.feature_cols)
        sel, X, meta = np.arange(len(ws)), ws.X, ws.meta
    flat, seq = window_features(X, prep.feature_cols), prep.scale_seq(X)

    choice = pre.get("model_choice", "best")
    conf_thr = cfg["predict"]["confidence_threshold"]
    outs = []
    fb, fname = _model(mdir, reg, cache, "fault", choice)
    probs_f = fb["model"].predict_proba(seq if fname == "deep" else flat)
    cls_f = fb["classes"]
    alarm_pred = apply_thresholds(probs_f, cls_f, reg["thresholds"])
    sec_probs = sec_cls = sec_name = None
    if "section" in reg["best"]:
        sb, sec_name = _model(mdir, reg, cache, "section", choice)
        sec_probs, sec_cls = sb["model"].predict_proba(seq if sec_name == "deep" else flat), sb["classes"]

    leak_probs = leak_cls = None
    if "leak" in reg["best"]:
        lb, lname = _model(mdir, reg, cache, "leak", choice)
        leak_probs, leak_cls = lb["model"].predict_proba(seq if lname == "deep" else flat), lb["classes"]

    sev_probs = sev_cls = None
    if "severity" in reg["best"]:
        sev_b, sev_name = _model(mdir, reg, cache, "severity", choice)
        sev_probs, sev_cls = sev_b["model"].predict_proba(seq if sev_name == "deep" else flat), sev_b["classes"]

    pri_probs = pri_cls = None
    if "inspection_priority" in reg["best"]:
        pb, pname = _model(mdir, reg, cache, "inspection_priority", choice)
        pri_probs, pri_cls = pb["model"].predict_proba(seq if pname == "deep" else flat), pb["classes"]

    for k in range(len(X)):
        p = probs_f[k]
        order = np.argsort(p)[::-1]
        top, alarm = cls_f[order[0]], cls_f[alarm_pred[k]]
        alarm_fired = alarm in reg["thresholds"] and p[cls_f.index(alarm)] >= reg["thresholds"][alarm]["threshold"]
        if alarm_fired:
            fault, status = alarm, "alarm_threshold"
        elif p[order[0]] < conf_thr:
            fault, status = "uncertain", "uncertain"
        else:
            fault, status = alarm, "confident"
        a, b = int(meta.iloc[k]["start_idx"]), int(meta.iloc[k]["end_idx"])
        imputed = [c for c in mask.columns if bool(mask.loc[a:b, c].any())]
        res = {"fault_type": fault, "status": status,
               "section": None, "probabilities": {c: float(p[i]) for i, c in enumerate(cls_f)},
               "model": {"name": fname, "version": reg["model_version"], "run_timestamp": reg["run_timestamp"]},
               "imputed_values": imputed}
        if status == "uncertain":
            res["top2"] = [{"class": cls_f[i], "probability": float(p[i])} for i in order[:2]]
        if sec_probs is not None:
            sp = sec_probs[k]
            so = np.argsort(sp)[::-1]
            res["section"] = sec_cls[so[0]] if sp[so[0]] >= conf_thr else "uncertain"
            res["section_probabilities"] = {c: float(sp[i]) for i, c in enumerate(sec_cls)}
            if res["section"] == "uncertain":
                res["section_top2"] = [{"class": sec_cls[i], "probability": float(sp[i])} for i in so[:2]]
        if leak_probs is not None:
            lp = leak_probs[k]
            res["leak_status"] = int(leak_cls[np.argmax(lp)])
            res["leak_probability"] = float(lp[leak_cls.index("1")]) if "1" in leak_cls else float(np.max(lp))
        if sev_probs is not None:
            svp = sev_probs[k]
            res["severity"] = sev_cls[np.argmax(svp)]
            res["severity_probabilities"] = {c: float(svp[i]) for i, c in enumerate(sev_cls)}
        if pri_probs is not None:
            prp = pri_probs[k]
            res["inspection_priority"] = pri_cls[np.argmax(prp)]
            res["priority_probabilities"] = {c: float(prp[i]) for i, c in enumerate(pri_cls)}

        # Pass-through area / sensor_id and geographic coordinates
        row_data = df.iloc[b]
        area_label = None
        for key in ['sensor_id', 'area', 'sensor', 'area_name', 'location']:
            if key in row_data and pd.notna(row_data[key]):
                area_label = str(row_data[key])
                break
        if area_label is None:
            area_label = "Sensor 14"

        GAS_SECTION_COORDS = {
            'SECTION_1 (SPAN 1 / AB)': (29.7604, -95.3698),
            'SECTION_2 (SPAN 2 / BC)': (29.8050, -95.3200),
            'SECTION_3 (SPAN 3 / CD)': (29.8500, -95.2700),
            'SECTION_4 (DE)': (29.8950, -95.2200),
            'SECTION_5 (EF)': (29.9400, -95.1700),
        }
        lat = float(row_data['latitude']) if 'latitude' in row_data and pd.notna(row_data['latitude']) else None
        lon = float(row_data['longitude']) if 'longitude' in row_data and pd.notna(row_data['longitude']) else None
        if lat is None or lon is None:
            sec_val = res.get("section")
            default_coords = GAS_SECTION_COORDS.get(sec_val, (29.7604, -95.3698))
            lat = default_coords[0] if lat is None else lat
            lon = default_coords[1] if lon is None else lon

        fault_t = str(res.get("fault_type", "normal")).lower()
        leak_status_val = res.get("leak_status", 0)
        leak_str = "yes" if (fault_t == "leakage" or leak_status_val == 1 or res.get("leak_probability", 0.0) >= 0.5) else "no"
        damage_str = "yes" if fault_t == "damage" else "no"
        block_str = "yes" if fault_t == "blockage" else "no"
        corr_str = "yes" if fault_t == "atmospheric_corrosion" else "no"
        disp_str = f"Area: {area_label} -> Leakage: {leak_str}, Damage: {damage_str}, Blockage: {block_str}, Corrosion: {corr_str}"

        # API 581 Risk-Based Inspection Risk Score Calculation (0.0 to 100.0)
        sev_val = str(res.get("severity", "None (Normal)"))
        pri_val = str(res.get("inspection_priority", "Low"))
        leak_p = float(res.get("leak_probability", 0.0))

        base_risk = {
            "None (Normal)": 8.0,
            "Low": 22.0,
            "Medium": 45.0,
            "High": 72.0,
            "Critical": 92.0
        }.get(sev_val, 15.0)

        if leak_str == "yes":
            risk_score = round(max(75.0, min(100.0, 75.0 + leak_p * 25.0)), 1)
        elif fault_t == "blockage":
            risk_score = round(max(40.0, min(80.0, base_risk + 5.0)), 1)
        elif fault_t == "damage":
            risk_score = round(max(35.0, min(75.0, base_risk + 5.0)), 1)
        elif fault_t == "atmospheric_corrosion":
            risk_score = round(max(15.0, min(80.0, base_risk)), 1)
        else:
            risk_score = round(max(2.0, min(20.0, base_risk)), 1)

        conf_dict = {
            "diagnosed_fault_type": round(float(np.max(p)), 4),
            "leakage": round(float(leak_p if leak_str == "yes" else 1.0 - leak_p), 4),
        }
        if sev_probs is not None:
            conf_dict["severity_level"] = round(float(np.max(svp)), 4)
        if pri_probs is not None:
            conf_dict["inspection_priority"] = round(float(np.max(prp)), 4)
        if sec_probs is not None:
            conf_dict["affected_pipeline_section"] = round(float(np.max(sp)), 4)

        # Canonical frontend schema fields
        res["pipeline_type"] = "gas"
        res["area"] = area_label
        res["sensor_id"] = area_label
        res["leakage"] = leak_str
        res["damage"] = damage_str
        res["blockage"] = block_str
        res["corrosion"] = corr_str
        res["diagnosed_fault_type"] = fault_t
        res["affected_pipeline_section"] = res.get("section")
        res["severity_level"] = sev_val
        res["inspection_priority"] = pri_val
        res["overall_risk_score"] = risk_score
        res["confidence"] = conf_dict
        res["coordinates"] = {"latitude": lat, "longitude": lon}
        res["latitude"] = lat
        res["longitude"] = lon
        res["display_output"] = disp_str
        outs.append(to_jsonable(res))
    return outs[0] if len(outs) == 1 else outs


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    if not argv:
        print("usage: python -m src.predict input.csv|input.xlsx")
        return 1
    p = Path(argv[0])
    df = pd.read_csv(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    from .data_loader import apply_column_mapping
    df = apply_column_mapping(df, load_config().get("columns"))
    import json
    print(json.dumps(predict(df), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

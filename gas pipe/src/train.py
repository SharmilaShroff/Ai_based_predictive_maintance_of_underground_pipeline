"""Training entry point:  python -m src.train [--stage inspect|clean|all] [--reuse-split] [--config PATH]

Stages: inspect -> (summary, stop)  |  clean -> (cleaning log, stop)  |  all -> windows, train, evaluate, report.
Trains RF, XGBoost and a small 1D-CNN/MLP on the SAME split. Exits with a clear message if no real data."""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

from . import evaluate as ev
from .cleaning import CleaningLog, check_drift, log_missing, remove_duplicates, standardize_units
from .data_loader import (NoDataError, finalize_order, has_timeseries, inspect_summary, list_data_files,
                          load_frames, merge_frames, summary_text)
from .features import Preprocessor, window_feature_names, window_features
from .models import MODEL_NAMES, fit_model, tune
from .splitting import PARTS, make_split
from .utils import (file_hash, get_logger, lib_versions, load_config, load_json, path_for, save_json, set_seeds,
                    to_jsonable)
from .windowing import build_windows, static_windows

log = get_logger()
DRIFT_COLS = ["pressure_in", "pressure_out", "flow_in", "flow_out", "temperature", "vibration", "acoustic",
              "moisture_content", "gas_density", "gas_velocity"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Gas pipeline fault detection - training")
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", choices=["inspect", "clean", "all"], default="all")
    ap.add_argument("--reuse-split", action="store_true", help="reload reports/split_indices.json")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seeds(seed)
    reports, models_dir = path_for(cfg, "reports_dir", True), path_for(cfg, "models_dir", True)
    run_ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    clog = CleaningLog()

    # ---------- 1. load ----------
    try:
        frames, load_rep = load_frames(cfg)
    except NoDataError as e:
        log.error(str(e))
        print("\nSTOPPED: no real data. Nothing was trained (no synthetic data is ever generated).")
        return 2
    rows_loaded = sum(len(f) for f in frames.values())
    frames = standardize_units(frames, cfg, clog)
    df = merge_frames(frames, cfg, clog)
    unknown = set(df["label"]) - set([cfg["labels"]["normal_label"]] + cfg["labels"]["fault_labels"])
    if unknown:
        clog.warn(f"Labels not in config.labels (kept as-is): {sorted(unknown)}")
    if cfg["cleaning"]["remove_duplicates"]:
        df = remove_duplicates(df, clog)
    df = finalize_order(df)
    present = [c for c in df.columns if c in DRIFT_COLS]
    log_missing(df, [c for c in df.columns if c not in ("label", "section", "source", "_pos")], clog)
    df = check_drift(df, present, cfg, clog)

    # ---------- 2. inspect ----------
    summ = inspect_summary(df, cfg, load_rep)
    save_json(summ, reports / "data_summary.json")
    (reports / "data_summary.txt").write_text(summary_text(summ), encoding="utf-8")
    print(summary_text(summ))
    if args.stage == "inspect":
        print("\nInspect-only: review reports/data_summary.txt, then run again without --stage inspect.")
        return 0
    clog.save(reports)
    if args.stage == "clean":
        print("\nClean-only: review reports/cleaning_log.txt, then run the full pipeline.")
        return 0

    # ---------- 3. split (row level) ----------
    split_path = reports / "split_indices.json"
    if args.reuse_split and split_path.exists():
        split = load_json(split_path)
        if split["n_rows"] != len(df):
            log.error("Saved split has %d rows but cleaned data has %d. Data/config changed; rerun without "
                      "--reuse-split.", split["n_rows"], len(df))
            return 3
        log.info("Reusing saved split (%s)", split["method"])
    else:
        split = make_split(df, cfg, seed)
    if not split["train"] or not split["val"] or not split["test"]:
        log.error("An empty partition was produced - need more data."); return 3

    # ---------- 4. preprocess (fit on TRAIN only) + windows ----------
    prep = Preprocessor(cfg).fit(df.loc[split["train"]], clog)
    meta_cols = [c for c in ["source", "section", "timestamp", "label", "leak", "severity", "inspection_priority", "latitude", "longitude", "_pos"] if c in df.columns]
    wcfg = cfg["windowing"]
    use_win = has_timeseries(df) if wcfg["enabled"] == "auto" else bool(wcfg["enabled"])
    if use_win and not has_timeseries(df):
        log.error("windowing.enabled=true but no timestamp column"); return 3
    log.info("MODE: %s", f"time-series windows (W={wcfg['window_size']}, stride={wcfg['stride']}, "
             f"label={wcfg['label_strategy']})" if use_win else
             "STATIC tabular rows (no timestamp -> no windowing; deep model = MLP)")
    normal = cfg["labels"]["normal_label"]
    ws, win_reports = {}, {}
    for p in PARTS:
        feat, _, _ = prep.transform(df.loc[split[p]], strict=False, clog=clog, tag=f"_{p}")
        part = df.loc[split[p], meta_cols].join(feat)
        ws[p] = build_windows(part, prep.feature_cols, wcfg, normal) if use_win else static_windows(part, prep.feature_cols)
        win_reports[p] = ws[p].report
        log.info("windows[%s]: %s", p, ws[p].report)
        if len(ws[p]) == 0:
            log.error("No windows in partition '%s'. Lower window_size/block_size or add data.", p); return 3
    clog.add("windowing", prep.feature_cols[:1], sum(len(w) for w in ws.values()),
             "reports: " + str(win_reports))
    clog.save(reports)
    split_out = {**split, "windows": {p: {"start_idx": ws[p].meta["start_idx"].tolist(),
                                          "end_idx": ws[p].meta["end_idx"].tolist()} for p in PARTS}}
    save_json(split_out, split_path)

    names = window_feature_names(prep.feature_cols, use_win)
    flat = {p: window_features(ws[p].X, prep.feature_cols) for p in PARTS}
    seq = {p: prep.scale_seq(ws[p].X) for p in PARTS}
    shape = seq["train"].shape[1:]

    # ---------- 5. tasks ----------
    all_faults = sorted(set(np.concatenate([ws[p].y_fault for p in PARTS])))
    all_secs = sorted(set(np.concatenate([ws[p].y_section for p in PARTS])))
    task_labels = {"fault": {p: ws[p].y_fault for p in PARTS}}
    if ws["train"].y_leak is not None:
        task_labels["leak"] = {p: ws[p].y_leak for p in PARTS}
    if ws["train"].y_severity is not None:
        task_labels["severity"] = {p: ws[p].y_severity for p in PARTS}
    if ws["train"].y_priority is not None:
        task_labels["inspection_priority"] = {p: ws[p].y_priority for p in PARTS}
    if len(all_secs) > 1:
        task_labels["section"] = {p: ws[p].y_section for p in PARTS}
        task_labels["joint"] = {p: np.char.add(np.char.add(ws[p].y_fault.astype(str), "|"),
                                               ws[p].y_section.astype(str)) for p in PARTS}
    else:
        log.warning("Only one section in data: section/joint tasks skipped.")
    tasks = [t for t in cfg["tasks"] if t in task_labels]

    results, best_params_all, bundles = {}, {}, {}
    for task in tasks:
        lab = task_labels[task]
        classes = sorted(set(np.concatenate(list(lab.values()))))
        cidx = {c: i for i, c in enumerate(classes)}
        y = {p: np.array([cidx[c] for c in lab[p]]) for p in PARTS}
        log.info("=== TASK %s | classes=%d | train counts=%s", task, len(classes),
                 dict(zip(*np.unique(lab["train"], return_counts=True))))
        results[task] = {}
        for name in MODEL_NAMES:
            Xtr, Xva, Xte = ((seq[p] for p in PARTS) if name == "deep" else (flat[p] for p in PARTS))
            try:
                params, vscore = tune(name, Xtr, y["train"], Xva, y["val"], len(classes), cfg, seed, shape)
                model = fit_model(name, params, Xtr, y["train"], Xva, y["val"], len(classes), cfg, seed, shape)
            except Exception as e:  # noqa: BLE001
                log.error("%s/%s failed: %s", task, name, e); continue
            pv, pt = model.predict_proba(Xva), model.predict_proba(Xte)
            vm = ev.compute_metrics(y["val"], pv.argmax(1), pv, classes)
            tm = ev.compute_metrics(y["test"], pt.argmax(1), pt, classes)
            r = {"best_params": params, "val_macro_f1": vm["macro_f1"], "val": vm, "test": tm}
            if task == "joint":
                fp = np.array([classes[i].split("|")[0] for i in pt.argmax(1)])
                sp = np.array([classes[i].split("|")[1] for i in pt.argmax(1)])
                r["derived"] = {"fault_accuracy": float(accuracy_score(lab_true := ws["test"].y_fault, fp)),
                                "fault_macro_f1": float(f1_score(lab_true, fp, average="macro")),
                                "section_accuracy": float(accuracy_score(ws["test"].y_section, sp)),
                                "section_macro_f1": float(f1_score(ws["test"].y_section, sp, average="macro"))}
            results[task][name] = r
            best_params_all.setdefault(name, {})[task] = params
            ev.plot_confusion(tm["confusion_matrix"], classes, reports / f"confusion_{task}_{name}.png",
                              f"{task} / {name} (test)")
            bundles[(task, name)] = {"model": model, "classes": classes}
            log.info("%s/%s  val F1=%.3f | test acc=%.3f macroF1=%.3f", task, name, vm["macro_f1"],
                     tm["accuracy"], tm["macro_f1"])
        if not results[task]:
            log.error("All models failed for task %s", task); return 4

    # ---------- 6. best models, thresholds, importances ----------
    registry = {"model_version": cfg["model_version"], "run_timestamp": run_ts, "best": {}, "thresholds": {},
                "classes": {}, "windowed": use_win, "task_models": {}}
    threshold_reports = {}
    for task in tasks:
        best = max(results[task], key=lambda n: results[task][n]["val_macro_f1"])
        registry["best"][task] = best
        registry["classes"][task] = bundles[(task, best)]["classes"]
        if task == "fault":
            classes = bundles[(task, best)]["classes"]
            y_val = np.array([classes.index(c) for c in ws["val"].y_fault])
            y_te = np.array([classes.index(c) for c in ws["test"].y_fault])
            m = bundles[(task, best)]["model"]
            Xv, Xt = (seq["val"], seq["test"]) if best == "deep" else (flat["val"], flat["test"])
            th = ev.tune_thresholds(y_val, m.predict_proba(Xv), classes, cfg["thresholds"]["alarm_classes"],
                                    cfg["thresholds"]["target_recall"])
            registry["thresholds"] = th
            threshold_reports = ev.threshold_report(y_te, m.predict_proba(Xt), classes, th, normal,
                                                    cfg["thresholds"]["grid"], reports)
            for name in ("rf", "xgb"):
                if (task, name) in bundles:
                    ev.feature_importance(bundles[(task, name)]["model"], names, reports, f"{task}_{name}",
                                          flat["val"], cfg["shap"])
    for (task, name), b in bundles.items():
        joblib.dump({**b, "task": task, "name": name}, models_dir / f"{task}_{name}.joblib")
    joblib.dump({"prep": prep, "windowed": use_win, "window_cfg": wcfg, "feature_cols": prep.feature_cols,
                 "flat_names": names, "required_columns": prep.base_cols, "normal_label": normal,
                 "confidence_threshold": cfg["predict"]["confidence_threshold"],
                 "model_choice": cfg["predict"]["model"]}, models_dir / "preprocessor.joblib")
    save_json(registry, models_dir / "registry.json")

    # ---------- 7. learning curves (fault task, validation only) ----------
    lc_df, lc_text = pd.DataFrame(), "Learning curves disabled."
    if cfg["learning_curve"]["enabled"] and "fault" in tasks:
        classes = bundles[("fault", registry["best"]["fault"])]["classes"]
        d = {"Xtr_flat": flat["train"], "Xtr_seq": seq["train"], "Xva_flat": flat["val"], "Xva_seq": seq["val"],
             "ytr": np.array([classes.index(c) for c in ws["train"].y_fault]),
             "yva": np.array([classes.index(c) for c in ws["val"].y_fault]), "shape": shape}
        bp = {n: best_params_all.get(n, {}).get("fault", {}) for n in MODEL_NAMES}
        lc_df = ev.learning_curves(cfg, d, bp, len(classes), seed, reports)
        lc_text = ev.interpret_learning_curves(lc_df)

    # ---------- 8. reports ----------
    table = ev.comparison_table(results, reports)
    save_json({t: {n: {k: v for k, v in r.items() if k != "val"} for n, r in m.items()}
               for t, m in results.items()}, reports / "metrics.json")
    save_json(threshold_reports, reports / "threshold_report.json")
    f_best = registry["best"].get("fault")
    tm = results["fault"][f_best]["test"] if f_best else None
    target = tm is not None and tm["accuracy"] > 0.9 and tm["macro_f1"] > 0.9
    final = ["# Final report", f"Run: {run_ts} | mode: {'time-series windows' if use_win else 'static tabular'}",
             "", "## Comparison (test set)", (reports / "comparison_table.md").read_text(encoding="utf-8"), "",
             f"## Best model (fault task, by validation macro-F1): **{f_best}**",
             f"Test accuracy={tm['accuracy']:.3f}, macro-F1={tm['macro_f1']:.3f}. "
             f"90% target {'MET' if target else 'NOT met'} (honest numbers; no test tuning).", "",
             "## Learning curves", lc_text, "",
             "## Recall vs false-alarm trade-off (test)", f"```\n{threshold_reports}\n```",
             "Thresholds were tuned on validation only; see threshold_tradeoff.csv and pr_curves.png.", "",
             "## Data problems / warnings", *[f"- {w}" for w in summ["warnings"] + clog.warnings],
             "- Section task caveat: pipe_age/diameter/wall_thickness/material are constant per section, so the "
             "section model can reach high scores by recognising these static attributes rather than the fault "
             "location. Interpret section results accordingly.",
             "- 'source' is never used as a feature; see the source probe in data_summary.txt."]
    if "joint" in results:
        final += ["", "## Separate vs joint (fault_section) models",
                  str({n: r.get("derived") for n, r in results["joint"].items()})]
    (reports / "final_report.md").write_text("\n".join(final), encoding="utf-8")

    cfg_clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    save_json({"run_timestamp": run_ts, "seed": seed, "config": cfg_clean, "library_versions": lib_versions(),
               "data_files": {p.name: file_hash(p) for p in list_data_files(path_for(cfg, "data_dir"))},
               "rows_loaded": rows_loaded, "rows_after_merge_and_dedup": int(len(df)),
               "split_sizes_rows": {p: len(split[p]) for p in PARTS},
               "window_counts": {p: len(ws[p]) for p in PARTS}, "best_hyperparameters": best_params_all,
               "best_model": registry["best"], "thresholds": registry["thresholds"],
               "final_metrics": {t: {n: {"accuracy": r["test"]["accuracy"], "macro_f1": r["test"]["macro_f1"]}
                                     for n, r in m.items()} for t, m in results.items()}},
              reports / "run_log.json")
    clog.save(reports)
    print("\n".join(final))
    return 0


if __name__ == "__main__":
    sys.exit(main())

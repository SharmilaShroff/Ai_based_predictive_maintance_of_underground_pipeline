"""Train RF, XGBoost and a small deep model on the SAME split.   python -m src.train [--inspect] [--reuse-split]"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from . import data_loader, cleaning, evaluate as ev, features as ft, splitting, windowing
from .models import make_model, suggest_params
from .utils import (lib_versions, load_config, resolve_path, save_json, set_seed, setup_logging, to_jsonable)

LOG = logging.getLogger("water_pipeline")
MODELS = ["rf", "xgb", "deep"]
NICE = {"rf": "Random Forest", "xgb": "XGBoost", "deep": "Deep (1D-CNN / MLP)"}

NO_DATA_MSG = """
=====================  NO REAL DATA FOUND - STOPPING  =====================
Scaffolding is ready, but data/ contains only template.csv (header, no rows).
Nothing was trained: this project never trains on empty, fake or synthetic data.

What to do:
  1. Put your real .csv / .xlsx file(s) in:  {data_dir}
     (columns: see data/README.md and data/template.csv; at minimum `label`
      plus sensor columns; `section` and `timestamp` strongly recommended)
  2. If your column names differ, map them in config.yaml -> column_mapping.
  3. If units differ (psi, kPa, GPM, F, ...), declare them in config.yaml -> units.
  4. Run:  python -m src.train --inspect   (summary + cleaning log, no training)
     then: python -m src.train
===========================================================================
"""


def _targets(meta: pd.DataFrame, has_section: bool) -> dict:
    t = {"fault": meta["label"].astype(str).values}
    if has_section:
        t["section"] = meta["section"].astype(str).values
        t["joint"] = (meta["label"].astype(str) + "||" + meta["section"].astype(str)).values
    if "leak_severity" in meta.columns and meta["leak_severity"].nunique() > 1:
        t["severity"] = meta["leak_severity"].astype(str).values
    if "inspection_priority" in meta.columns and meta["inspection_priority"].nunique() > 1:
        t["priority"] = meta["inspection_priority"].astype(str).values
    return t


def _tune(name, Xtr, ytr, Xva, yva, n_classes, cfg, seed, windowed) -> dict:
    n_trials = int(cfg["tuning"]["n_trials"].get(name, 0))
    if n_trials <= 0:
        return {}
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        m = make_model(name, suggest_params(name, trial, windowed), n_classes, seed, cfg, windowed)
        m.fit(Xtr, ytr)
        return f1_score(yva, m.predict_proba(Xva).argmax(1), average="macro", zero_division=0)  # VALIDATION only

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--inspect", action="store_true", help="inspect + clean + window summary, then stop")
    ap.add_argument("--reuse-split", action="store_true", help="reload reports/split_indices.json")
    ap.add_argument("--skip-learning-curves", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    reports, models_dir = resolve_path(cfg, "reports_dir"), resolve_path(cfg, "models_dir")
    setup_logging(reports)
    models_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    started = datetime.now(timezone.utc)

    # 1-3. load + inspect --------------------------------------------------------------------
    df, rep = data_loader.load_data(cfg)
    if df is None:
        print(NO_DATA_MSG.format(data_dir=resolve_path(cfg, "data_dir")))
        return 0
    summary = data_loader.inspect_raw(df, cfg)
    summary["load_report"] = rep
    save_json(summary, reports / "data_summary.json")
    LOG.info("DATA SUMMARY: %s", to_jsonable({k: v for k, v in summary.items() if k != "load_report"}))
    if summary["classes_below_min_samples"]:
        LOG.warning("Classes with too few samples: %s", summary["classes_below_min_samples"])

    # 4. clean -------------------------------------------------------------------------------
    df, clog, clean_info = cleaning.clean(df, cfg)
    clog.save(reports)
    df = ft.add_row_features(df, cfg)
    windowed = windowing.windowing_enabled(df, cfg)
    has_section = "section" in df.columns and df["section"].nunique() > 1
    if windowed:
        df = windowing.sort_and_segment(df, cfg)
        wins, wrep = windowing.make_windows(df, cfg)
        meta = wins
    else:
        LOG.warning("No timestamp/windowing -> TABULAR mode: RF/XGB on rows, MLP (not CNN) as deep model.")
        df = df.reset_index(drop=True)
        wrep, wins, meta = {"mode": "tabular"}, None, df
    if args.inspect:
        save_json({"windowing": wrep, "clean": clean_info}, reports / "inspect_after_cleaning.json")
        print("\nInspection done. Review reports/data_summary.json and reports/cleaning_log.txt, "
              "then run `python -m src.train`.")
        return 0

    # 5. split -------------------------------------------------------------------------------
    split_path = reports / "split_indices.json"
    if args.reuse_split:
        split = splitting.load_split(split_path, len(meta))
    elif windowed:
        split = splitting.split_windows(wins, len(df), cfg, seed)
    else:
        gcol = cfg["split"].get("group_column")
        groups = df[gcol].astype(str).values if gcol and gcol in df.columns else None
        split = splitting.split_tabular(meta["label"].values, cfg, seed, groups)
    if not args.reuse_split:
        splitting.save_split(split, split_path, len(meta))
    tr, va, te = split["train"], split["val"], split["test"]
    LOG.info("Split sizes: train=%d val=%d test=%d", len(tr), len(va), len(te))
    if min(len(tr), len(va), len(te)) == 0:
        LOG.error("An empty split - not enough data/groups. Stopping.")
        return 1

    # 6. features (encoder/imputer fitted on TRAIN rows only) --------------------------------
    raw_cols = ft.raw_input_columns(df, cfg)
    enc = ft.RowEncoder()
    if windowed:
        W = int(cfg["windowing"]["window_size"])
        n = len(df)
        d = np.zeros(n + 1, int)
        np.add.at(d, wins["start"].values[tr], 1)
        np.add.at(d, wins["end"].values[tr], -1)
        enc.fit(df[np.cumsum(d)[:n] > 0], raw_cols, cfg)
        Xrows = enc.transform(df)
        seq = ft.gather_windows(Xrows, wins["start"].values, W)
        tree, fnames = ft.window_features(seq, enc.feature_names, cfg)
    else:
        enc.fit(df.iloc[tr], raw_cols, cfg)
        seq = tree = enc.transform(df)
        fnames = enc.feature_names
    LOG.info("Feature matrix: %s (tree) / %s (deep)", tree.shape, seq.shape)

    # 7. train all models on all tasks -------------------------------------------------------
    targets = _targets(meta, has_section)
    if not has_section:
        LOG.warning("Only one/no section -> section task skipped.")
    res, best_params, label_enc = {}, {}, {}
    for task, yraw in targets.items():
        le = LabelEncoder().fit(yraw)
        label_enc[task] = le
        y = le.transform(yraw)
        K = len(le.classes_)
        res[task] = {}
        for name in MODELS:
            kind = "seq" if name == "deep" else "tree"
            Xs = {"seq": seq, "tree": tree}[kind]
            LOG.info("== %s / %s: tuning (val only) + training", task, name)
            bp = _tune(name, Xs[tr], y[tr], Xs[va], y[va], K, cfg, seed, windowed)
            m = make_model(name, bp, K, seed, cfg, windowed).fit(Xs[tr], y[tr])
            pv, pt = m.predict_proba(Xs[va]), m.predict_proba(Xs[te])
            res[task][name] = {"model": m, "params": bp, "pv": pv, "pt": pt,
                               "val_macro_f1": float(f1_score(y[va], pv.argmax(1), average="macro", zero_division=0)),
                               "test": ev.compute_metrics(y[te], pt.argmax(1), pt, list(le.classes_))}
            best_params.setdefault(task, {})[name] = bp
            LOG.info("   val macro-F1=%.3f | test acc=%.3f macro-F1=%.3f", res[task][name]["val_macro_f1"],
                     res[task][name]["test"]["accuracy"], res[task][name]["test"]["macro_f1"])
    y_f, classes_f = label_enc["fault"].transform(targets["fault"]), list(label_enc["fault"].classes_)

    # 8. choose strategy on VALIDATION (separate vs joint) -----------------------------------
    best = {t: max(MODELS, key=lambda n: res[t][n]["val_macro_f1"]) for t in res}
    chosen = {"fault": {"strategy": "separate", "model_name": best["fault"], "classes": classes_f, "marginal": None}}
    for task_name in ["severity", "priority"]:
        if task_name in res:
            classes_t = list(label_enc[task_name].classes_)
            chosen[task_name] = {"strategy": "separate", "model_name": best[task_name], "classes": classes_t, "marginal": None}
    comparison = []
    if has_section:
        classes_s = list(label_enc["section"].classes_)
        y_s = label_enc["section"].transform(targets["section"])
        chosen["section"] = {"strategy": "separate", "model_name": best["section"], "classes": classes_s, "marginal": None}
        jc = [c.split("||") for c in label_enc["joint"].classes_]
        Mf = np.array([[1.0 if j[0] == c else 0.0 for c in classes_f] for j in jc])
        Ms = np.array([[1.0 if j[1] == c else 0.0 for c in classes_s] for j in jc])
        jres = {}
        for name in MODELS:
            pvf, pvs = res["joint"][name]["pv"] @ Mf, res["joint"][name]["pv"] @ Ms
            ptf, pts = res["joint"][name]["pt"] @ Mf, res["joint"][name]["pt"] @ Ms
            jres[name] = {"val": (f1_score(y_f[va], pvf.argmax(1), average="macro", zero_division=0) +
                                  f1_score(y_s[va], pvs.argmax(1), average="macro", zero_division=0)) / 2,
                          "pvf": pvf, "ptf": ptf, "pvs": pvs, "pts": pts}
            comparison.append(("fault (from joint)", name, ev.compute_metrics(y_f[te], ptf.argmax(1), ptf, classes_f),
                               f1_score(y_f[va], pvf.argmax(1), average="macro", zero_division=0)))
            comparison.append(("section (from joint)", name, ev.compute_metrics(y_s[te], pts.argmax(1), pts, classes_s),
                               f1_score(y_s[va], pvs.argmax(1), average="macro", zero_division=0)))
        sep_score = (res["fault"][best["fault"]]["val_macro_f1"] + res["section"][best["section"]]["val_macro_f1"]) / 2
        bj = max(MODELS, key=lambda n: jres[n]["val"])
        if jres[bj]["val"] > sep_score:
            chosen["fault"].update(strategy="joint", model_name=bj, marginal=Mf)
            chosen["section"].update(strategy="joint", model_name=bj, marginal=Ms)
        LOG.info("Separate val score %.3f vs joint %.3f -> using %s", sep_score, jres[bj]["val"],
                 chosen["fault"]["strategy"])

    def get(task):
        c = chosen[task]
        src = "joint" if c["strategy"] == "joint" else task
        r = res[src][c["model_name"]]
        mg = c["marginal"]
        return r["model"], (r["pv"] @ mg if mg is not None else r["pv"]), (r["pt"] @ mg if mg is not None else r["pt"])

    # 9. thresholds on VAL, report on TEST ---------------------------------------------------
    _, pv_f, pt_f = get("fault")
    normal, alert = cfg.get("normal_label", "normal"), cfg.get("alert_classes", [])
    thresholds = ev.tune_thresholds(pv_f, y_f[va], classes_f, alert, float(cfg["thresholds"]["target_recall"]))
    thr_rep = ev.threshold_report(pt_f, y_f[te], classes_f, thresholds, normal, reports)
    final_pred = ev.apply_thresholds(pt_f, classes_f, thresholds) if thresholds else pt_f.argmax(1)
    final_fault = ev.compute_metrics(y_f[te], final_pred, pt_f, classes_f)
    ev.plot_confusion(final_fault["confusion_matrix"], classes_f, reports / "confusion_fault_final.png",
                      "Fault type (test, with thresholds)")

    # 10. comparison table + plots -----------------------------------------------------------
    rows = []
    for task in res:
        for name in MODELS:
            r = res[task][name]
            comparison.append((task, name, r["test"], r["val_macro_f1"]))
            ev.plot_confusion(r["test"]["confusion_matrix"], r["test"]["classes"],
                              reports / f"confusion_{task}_{name}.png", f"{task} - {NICE[name]} (test)")
    for task, name, m, vf in comparison:
        rows.append({"task": task, "model": NICE[name], "val_macro_f1": vf, "test_accuracy": m["accuracy"],
                     "test_macro_f1": m["macro_f1"], "test_weighted_f1": m["weighted_f1"],
                     "roc_auc_ovr": m["roc_auc_macro_ovr"], "pr_auc": m["pr_auc_macro"]})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(reports / "comparison_table.csv", index=False)
    (reports / "comparison_table.md").write_text(table.to_markdown(index=False) if hasattr(table, "to_markdown")
                                                 and _has_tabulate() else table.to_string(index=False))

    # importance / SHAP (fault task, tree models)
    for name in ("rf", "xgb"):
        ev.feature_importance(res["fault"][name]["model"], fnames, reports, f"fault_{name}")
    if cfg.get("shap", {}).get("enabled", True):
        ev.shap_summary(res["fault"]["xgb"]["model"], tree[te], fnames, reports, "fault_xgb",
                        int(cfg["shap"]["max_samples"]))

    # learning curves (fault task, VALIDATION only)
    lc_notes = []
    if cfg["learning_curve"].get("enabled", True) and not args.skip_learning_curves:
        lc_data = {"Xtr": {"tree": tree[tr], "seq": seq[tr]}, "ytr": y_f[tr],
                   "Xva": {"tree": tree[va], "seq": seq[va]}, "yva": y_f[va],
                   "n_classes": len(classes_f), "windowed": windowed}
        lc_notes = ev.learning_curves(lc_data, best_params["fault"], cfg, seed, reports)["notes"]

    # 11. save bundle, logs, report ----------------------------------------------------------
    version = f"{started:%Y%m%d-%H%M%S}"
    bundle = {"version": version, "run_timestamp": started.isoformat(), "windowed": windowed,
              "window_size": int(cfg["windowing"]["window_size"]), "encoder": enc, "raw_columns": raw_cols,
              "feature_names": fnames, "thresholds": thresholds, "normal_label": normal,
              "max_gap_seconds": cfg["windowing"]["max_gap_seconds"], "needs_timestamp": windowed,
              "tasks": {t: {"strategy": c["strategy"], "model_name": c["model_name"], "classes": c["classes"],
                            "marginal": c["marginal"],
                            "model": res["joint" if c["strategy"] == "joint" else t][c["model_name"]]["model"]}
                        for t, c in chosen.items()},
              "joint_classes": list(label_enc["joint"].classes_) if has_section else None,
              "cfg_snapshot": {k: v for k, v in cfg.items() if not k.startswith("_")}}
    joblib.dump(bundle, models_dir / "model_bundle.joblib")

    fm = final_fault
    target_met = fm["accuracy"] > 0.90 and fm["macro_f1"] > 0.90
    warnings_ = list(summary.get("warnings", [])) + [e["detail"] for e in clog.entries if e["level"] == "warning"]
    if fm["accuracy"] >= 0.99 or fm["macro_f1"] >= 0.99:
        w = "Results look suspiciously perfect (>=99%). This usually signals leakage (overlapping windows, same run in train and test, source/label confounding). Investigate before trusting."
        LOG.warning(w); warnings_.append(w)
    metrics = {"fault_final_with_thresholds": fm, "threshold_report": thr_rep,
               "per_model": {t: {n: {"val_macro_f1": res[t][n]["val_macro_f1"], "test": res[t][n]["test"]}
                                 for n in MODELS} for t in res},
               "chosen": {t: {k: v for k, v in c.items() if k not in ("marginal",)} for t, c in chosen.items()},
               "target_90_met": bool(target_met)}
    save_json(metrics, reports / "metrics.json")
    save_json({"run_timestamp": started.isoformat(), "seeds": {"python/numpy/torch/xgboost": seed},
               "config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "libraries": lib_versions(),
               "data_files": [{"name": f["name"], "sha256": f["sha256"], "rows": f["rows"]} for f in rep["files"]],
               "rows_before_cleaning": clean_info["rows_before"], "rows_after_cleaning": clean_info["rows_after"],
               "windowing": wrep, "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
               "best_hyperparameters": best_params, "chosen_models": metrics["chosen"],
               "final_metrics": {"accuracy": fm["accuracy"], "macro_f1": fm["macro_f1"]},
               "model_version": version}, reports / "run_log.json")

    lines = ["# Final report", "", f"Mode: {'time-series windows' if windowed else 'tabular rows'} | model version {version}", "",
             "## Comparison (test set; best model picked on validation)", "", "```", table.to_string(index=False), "```", "",
             f"**Chosen:** fault -> {NICE[chosen['fault']['model_name']]} ({chosen['fault']['strategy']})"
             + (f", section -> {NICE[chosen['section']['model_name']]} ({chosen['section']['strategy']})" if has_section else "")
             + (f", severity -> {NICE[chosen['severity']['model_name']]}" if "severity" in chosen else "")
             + (f", priority -> {NICE[chosen['priority']['model_name']]}" if "priority" in chosen else ""), "",
             f"**90% target (accuracy and macro-F1 > 0.90, fault type, with thresholds):** "
             f"{'MET' if target_met else 'NOT met'} - accuracy {fm['accuracy']:.3f}, macro-F1 {fm['macro_f1']:.3f}.",
             "If not met, likely reasons: data size, class imbalance, noisy labels. Numbers are reported as measured.", "",
             "## Recall vs false alarms (thresholds tuned on validation, target recall "
             f"{cfg['thresholds']['target_recall']})", "", "```", pd.DataFrame(thr_rep["per_class"]).T.round(3).to_string(),
             "```", f"False-alarm rate on normal: {thr_rep.get('false_alarm_rate_on_normal')}", "",
             "See reports/threshold_tradeoff.csv and precision_recall_curves.png.", "",
             "## Learning curves", ""] + [f"- {n}" for n in lc_notes] + ["", "## Data problems / warnings", ""] + \
            [f"- {w}" for w in warnings_] + ["", f"Windows purged for overlap leakage: {split.get('purged', 0)}"]
    (reports / "final_report.md").write_text("\n".join(lines), encoding="utf-8")
    LOG.info("Done. See reports/final_report.md")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())

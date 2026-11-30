"""Training entry point:  python -m src.train [--inspect] [--reuse-split] [--trials N] ..."""
from __future__ import annotations

import argparse
import importlib.util
import logging
import sys

import joblib
import numpy as np
import pandas as pd

from . import cleaning
from .data_loader import NO_DATA_HELP, load_data
from .data_report import build_summary, render_text
from .evaluate import (apply_thresholds, compute_metrics, feature_importance_plot, learning_curves, plot_confusion,
                       shap_plot, threshold_report, tune_thresholds)
from .features import Preprocessor, window_features
from .models import MODEL_NAMES, ProbaModel, macro_f1, tune_model
from .splitting import SPLITS, apply_saved_split, assert_no_overlap, save_split, split_rows
from .utils import (CleaningLog, library_versions, load_config, resolve_dir, seed_everything, setup_logging,
                    utc_now_iso, write_json)
from .windowing import build_windows

log = logging.getLogger("pipeline")
TASKS = ("fault_type", "section")


# ---------------------------------------------------------------------------
def decide_time_series(df: pd.DataFrame, cfg: dict, clog: CleaningLog) -> bool:
    mode = cfg["windowing"]["enabled"]
    has_ts = "timestamp" in df.columns and df["timestamp"].notna().mean() >= 0.5
    if mode is False or str(mode).lower() == "false":
        clog.warn("Windowing disabled in config: using static tabular mode (MLP).")
        return False
    if not has_ts:
        clog.warn("No usable timestamp column: windowing is SKIPPED; rows are treated as static tabular samples "
                  "and the deep model is an MLP instead of a 1D-CNN.")
        return False
    return True


def clean_structural(df: pd.DataFrame, cfg: dict, clog: CleaningLog):
    """Steps that do not learn parameters from data: duplicates, units, drift."""
    df = cleaning.remove_duplicates(df, clog, cfg["cleaning"]["remove_duplicates"])
    df = cleaning.convert_units(df, cfg, clog)
    cleaning.detect_unit_mismatch(df, clog)
    sensors = [c for c in ["pressure_in", "pressure_out", "flow_in", "flow_out", "temperature", "vibration", "acoustic"]
               if c in df.columns]
    flagged = cleaning.check_drift(df, sensors, cfg, clog)
    if flagged and cfg["cleaning"]["drift"]["correct"]:
        df = cleaning.correct_drift(df, flagged, clog)
    elif flagged:
        clog.add("drift NOT corrected (cleaning.drift.correct is false)", [f["column"] for f in flagged], 0)
    return df, flagged


def build_views(df: pd.DataFrame, cfg: dict, has_time: bool, clog: CleaningLog, pre: Preprocessor | None = None):
    """Fit the preprocessor on TRAIN rows, transform every split, window (if time series), build features."""
    if pre is None:
        pre = Preprocessor(cfg).fit(df[df["split"] == "train"], clog)
    data = {"views": {}, "meta": {}, "window_stats": {}}
    feat_names = None
    for sp in SPLITS:
        part = df[df["split"] == sp]
        if part.empty:
            raise RuntimeError(f"The {sp} split is empty. More data (or fewer classes/blocks) is needed.")
        ch = pre.transform_rows(part, clog, sp)
        meta = part[["label", "section", "source", "block_id", "split", "_row_id"]
                    + (["timestamp"] if "timestamp" in part.columns else [])]
        if has_time:
            wr = build_windows(ch.reset_index(drop=True), meta.reset_index(drop=True), cfg["windowing"],
                               cfg["project"]["normal_label"])
            if len(wr.X) == 0:
                raise RuntimeError(f"No windows could be built for split '{sp}'. Reduce windowing.window_size, "
                                   f"increase split.block_rows or check timestamps/gaps.")
            feats, feat_names = window_features(wr.X, pre.channel_names, cfg)
            data["views"][sp] = {"seq": wr.X, "feat": feats}
            data["meta"][sp] = wr.meta
            data["window_stats"][sp] = wr.stats
            clog.add(f"windows built (split={sp})", None, len(wr.X),
                     f"dropped_impure={wr.stats['dropped_impure']}, dropped_gap={wr.stats['dropped_gap']}, "
                     f"flagged_impure={wr.stats['flagged_impure']}, blocks_too_short={wr.stats['blocks_too_short']}")
        else:
            data["views"][sp] = {"feat": ch.to_numpy(dtype=np.float64)}
            data["meta"][sp] = meta.reset_index(drop=True)
            feat_names = list(ch.columns)
    data["feature_names"], data["pre"] = feat_names, pre
    return data


def available(kind: str) -> bool:
    mod = {"xgboost": "xgboost", "deep": "torch"}.get(kind)
    return mod is None or importlib.util.find_spec(mod) is not None


def save_artifacts(models_dir, bundle: dict, models: dict) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for (task, kind), m in models.items():
        joblib.dump(m, models_dir / f"{task}__{kind}.joblib")
    joblib.dump(bundle, models_dir / "bundle.joblib")


# ---------------------------------------------------------------------------
def run(args) -> int:
    cfg = load_config(args.config)
    setup_logging()
    seed = int(cfg["project"]["seed"])
    seed_everything(seed)
    if args.trials is not None:
        cfg["tuning"]["n_trials"] = {k: args.trials for k in cfg["tuning"]["n_trials"]}
    reports, models_dir = resolve_dir(cfg, "reports_dir", True), resolve_dir(cfg, "models_dir", True)
    clog = CleaningLog()

    # 1) load -----------------------------------------------------------------------
    load = load_data(cfg, clog)
    if not load.has_data:
        print(NO_DATA_HELP.format(why=load.message, data_dir=resolve_dir(cfg, "data_dir")))
        return 2
    rows_loaded = int(len(load.df))
    df, drift_flagged = clean_structural(load.df, cfg, clog)
    rows_after_dedup = len(df)
    has_time = decide_time_series(df, cfg, clog)
    cleaning.missing_report(df, [c for c in load.columns_found if c not in ("timestamp", "section", "label")], clog)

    # 2) inspection summary (before any training) --------------------------------------
    summary = build_summary(df, load, cfg, has_time, clog)
    write_json(reports / "data_summary.json", summary)
    text = render_text(summary)
    (reports / "data_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text + "\n")
    clog.save(reports / "cleaning_log.json", reports / "cleaning_log.txt")
    if args.inspect:
        print("Inspection only (--inspect): review reports/data_summary.txt and reports/cleaning_log.txt, "
              "then run `python -m src.train`.")
        return 0

    # 3) split ----------------------------------------------------------------------------
    split_path = reports / "split_indices.json"
    if args.reuse_split:
        df = apply_saved_split(df, split_path)
        log.info("Re-using saved split %s", split_path)
    else:
        df = split_rows(df, cfg, has_time, seed)
    assert_no_overlap(df)
    if not args.reuse_split:
        save_split(df, split_path, "time_series_blocks" if has_time else "static_rows")

    # 4) preprocessing, windows, features -------------------------------------------------------
    data = build_views(df, cfg, has_time, clog)
    clog.save(reports / "cleaning_log.json", reports / "cleaning_log.txt")
    fault_classes = sorted(df["label"].unique())
    section_classes = sorted(df["section"].unique())
    tasks = ["fault_type"] + (["section"] if len([s for s in section_classes if s != "unknown"]) >= 2 else [])
    if "section" not in tasks:
        log.warning("Section task skipped: fewer than 2 distinct sections in the data.")
    classes = {"fault_type": fault_classes, "section": section_classes}
    col = {"fault_type": "label", "section": "section"}
    y = {t: {sp: np.array([classes[t].index(v) for v in data["meta"][sp][col[t]]]) for sp in SPLITS} for t in tasks}
    view_of = {"random_forest": "feat", "xgboost": "feat", "deep": "seq" if has_time else "feat"}
    V = data["views"]
    normal = cfg["project"]["normal_label"]

    # 5) train / tune / evaluate ---------------------------------------------------------------------
    metrics: dict = {t: {} for t in tasks}
    models: dict = {}
    best_params: dict = {t: {} for t in tasks}
    probas: dict = {}
    for t in tasks:
        nC = len(classes[t])
        for kind in MODEL_NAMES:
            if not available(kind):
                log.warning("Skipping %s (required library not installed).", kind)
                continue
            v = view_of[kind]
            log.info("== %s / %s ==", t, kind)
            params = tune_model(kind, V["train"][v], y[t]["train"], V["val"][v], y[t]["val"], nC, cfg, seed)
            m = ProbaModel(kind, params, nC, cfg, seed).fit(V["train"][v], y[t]["train"])
            pv, pt = m.predict_proba(V["val"][v]), m.predict_proba(V["test"][v])
            metrics[t][kind] = {"val": compute_metrics(y[t]["val"], pv, classes[t]),
                                "test": compute_metrics(y[t]["test"], pt, classes[t]), "best_params": params,
                                "view": v}
            best_params[t][kind], models[(t, kind)], probas[(t, kind)] = params, m, (pv, pt)
            plot_confusion(metrics[t][kind]["test"]["confusion_matrix"], classes[t], f"{t} / {kind} (test)",
                           reports / f"confusion_{t}_{kind}.png")
            log.info("%s/%s  val macro-F1=%.3f  test macro-F1=%.3f  test acc=%.3f", t, kind,
                     metrics[t][kind]["val"]["macro_f1"], metrics[t][kind]["test"]["macro_f1"],
                     metrics[t][kind]["test"]["accuracy"])
    if not models:
        raise RuntimeError("No model could be trained (check installed libraries).")
    best = {t: max(metrics[t], key=lambda k: metrics[t][k]["val"]["macro_f1"]) for t in tasks}  # chosen on VAL

    # 6) cost-aware thresholds (fault task, VALIDATION only) ----------------------------------------
    t_cfg = cfg["thresholds"]
    pv, pt = probas[("fault_type", best["fault_type"])]
    thr, thr_notes = tune_thresholds(pv, y["fault_type"]["val"], fault_classes, t_cfg["classes"], t_cfg["target_recall"])
    thr_rep = threshold_report(pt, y["fault_type"]["test"], fault_classes, thr, normal, t_cfg["grid"], reports)
    thr_rep["notes"] = thr_notes
    pred_thr = apply_thresholds(pt, fault_classes, thr)
    metrics["fault_type"]["best_with_thresholds_test"] = compute_metrics(y["fault_type"]["test"], pt, fault_classes, pred_thr)
    metrics["threshold_report"] = thr_rep

    # 7) importance / SHAP ----------------------------------------------------------------------------
    importance, shap_status = {}, "n/a"
    for kind in ("random_forest", "xgboost"):
        if ("fault_type", kind) in models:
            importance[kind] = feature_importance_plot(models[("fault_type", kind)], data["feature_names"],
                                                       f"Feature importance: {kind}", reports / f"feature_importance_{kind}.png")
    tree_best = best["fault_type"] if best["fault_type"] != "deep" else next(
        (k for k in ("xgboost", "random_forest") if ("fault_type", k) in models), None)
    if tree_best:
        shap_status = shap_plot(models[("fault_type", tree_best)], V["test"]["feat"], data["feature_names"],
                                reports / "shap_summary.png", cfg["evaluation"]["shap_max_rows"])

    # 8) comparison table --------------------------------------------------------------------------------
    rows = []
    for t in tasks:
        for kind, r in ((k, v) for k, v in metrics[t].items() if k in MODEL_NAMES):
            rows.append({"task": t, "model": kind, "val_accuracy": r["val"]["accuracy"], "val_macro_f1": r["val"]["macro_f1"],
                         "test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"],
                         "test_weighted_f1": r["test"]["weighted_f1"], "test_roc_auc_macro": r["test"]["roc_auc_macro"],
                         "test_pr_auc_macro": r["test"]["pr_auc_macro"], "chosen_best": best[t] == kind})
    comp = pd.DataFrame(rows)
    comp.to_csv(reports / "comparison_table.csv", index=False)
    (reports / "comparison_table.md").write_text(comp.round(4).to_markdown(index=False)
                                                  if importlib.util.find_spec("tabulate") else comp.round(4).to_string(index=False))

    # 9) learning curves (validation only) -----------------------------------------------------------
    lc_text = "Learning curves disabled."
    if cfg["learning_curve"]["enabled"] and not args.no_learning_curves:
        lc_text = ""
        for t in cfg["learning_curve"]["tasks"]:
            if t in tasks:
                specs = {k: (view_of[k], best_params[t][k]) for k in MODEL_NAMES if (t, k) in models}
                _, txt = learning_curves(specs, V["train"], y[t]["train"], V["val"], y[t]["val"], len(classes[t]), cfg,
                                         seed, reports, t)
                lc_text += f"[{t}]\n{txt}\n"

    # 10) honesty checks ---------------------------------------------------------------------------------
    warnings = list(summary["warnings"])
    ev = cfg["evaluation"]
    for t in tasks:
        b = metrics[t][best[t]]["test"]
        if b["accuracy"] >= ev["suspicious_score"] or b["macro_f1"] >= ev["suspicious_score"]:
            warnings.append(f"SUSPICIOUSLY PERFECT result on {t} (acc={b['accuracy']:.3f}, macro-F1={b['macro_f1']:.3f}). "
                            "This usually means leakage, duplicated/near-duplicate samples, a label-revealing feature, or "
                            "dataset shift (the model recognises the source file). Investigate before trusting it.")
    target_met = {t: bool(metrics[t][best[t]]["test"]["macro_f1"] > ev["target_score"] and
                          metrics[t][best[t]]["test"]["accuracy"] > ev["target_score"]) for t in tasks}

    # 11) artifacts + logs ---------------------------------------------------------------------------------
    ts = utc_now_iso()
    bundle = {"version": cfg["project"]["model_version"], "run_timestamp": ts, "mode": "window" if has_time else "tabular",
              "pre": data["pre"], "classes": classes, "tasks": tasks, "best": best, "view_of": view_of,
              "thresholds": thr, "feature_names": data["feature_names"], "channel_names": data["pre"].channel_names,
              "cfg": {k: cfg[k] for k in ("windowing", "features", "predict", "project", "columns")} | {"units_predict": cfg["units"].get("predict_input") or {}},
              "normal_label": normal}
    save_artifacts(models_dir, bundle, models)
    write_json(reports / "metrics.json", metrics)
    write_json(reports / "run_log.json", {
        "run_timestamp": ts, "seeds": {"python/numpy/torch/xgboost/sklearn": seed}, "config": cfg,
        "library_versions": library_versions(), "data_files": [{k: f[k] for k in ("file", "sha256", "rows")} for f in load.files],
        "rows": {"loaded": rows_loaded, "after_dedup": rows_after_dedup, "model_rows_by_split": {sp: int(len(data["meta"][sp])) for sp in SPLITS}},
        "window_stats": data["window_stats"], "best_hyperparameters": best_params, "best_model": best,
        "target_met": target_met, "thresholds": thr,
        "final_metrics": {t: {k: {"val_macro_f1": v["val"]["macro_f1"], "test_accuracy": v["test"]["accuracy"],
                                  "test_macro_f1": v["test"]["macro_f1"]} for k, v in metrics[t].items() if k in MODEL_NAMES} for t in tasks}})
    report = write_final_report(reports, cfg, summary, comp, best, target_met, lc_text, thr_rep, importance, shap_status, warnings, has_time)
    print("\n" + report)
    return 0


def write_final_report(reports, cfg, summary, comp, best, target_met, lc_text, thr_rep, importance, shap_status, warnings, has_time) -> str:
    L = ["# Final report", "", f"Mode: **{summary['mode']}**", "", "## Model comparison (test set)", "",
         comp.round(4).to_string(index=False), "", "## Best model (chosen on validation macro-F1)", ""]
    for t, k in best.items():
        L.append(f"- {t}: **{k}** - target >{cfg['evaluation']['target_score']:.0%} accuracy AND macro-F1 "
                 f"{'MET' if target_met[t] else 'NOT met'} (true numbers are in the table above).")
    if not all(target_met.values()):
        L.append("\nIf the target is not met, likely causes are data size, class imbalance, noisy labels or genuinely "
                 "overlapping signatures between fault types. No test data, tuning or fabricated data was used to push the scores.")
    L += ["", "## Learning curves (train fractions -> validation)", "", lc_text, "", "## Recall vs false-alarm trade-off (test)", ""]
    for c, v in thr_rep["per_class"].items():
        L.append(f"- {c}: threshold {thr_rep['thresholds'][c]:.3f} -> recall {v['recall']:.3f}, precision {v['precision']:.3f}, "
                 f"false-positive rate {v['false_positive_rate']:.3f} (support {v['support']})")
    if "false_alarm_rate_on_normal" in thr_rep:
        L.append(f"- false-alarm rate on normal operation: {thr_rep['false_alarm_rate_on_normal']:.3f} ({thr_rep['normal_samples']} normal samples)")
    L += [f"- notes: {thr_rep['notes'] or 'none'}", "- full table: reports/threshold_tradeoff.csv, curves: reports/pr_curves.png", "",
          f"## Feature importance / SHAP\n\nTop features: " + str({k: (v[:5] if v else None) for k, v in importance.items()}) + f"\nSHAP: {shap_status}",
          "", "## Data problems and warnings", ""] + ([f"- {w}" for w in warnings] or ["- none detected"])
    text = "\n".join(L)
    (reports / "final_report.md").write_text(text, encoding="utf-8")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.train", description=__doc__)
    ap.add_argument("--config", default=None, help="extra config file merged over config.yaml")
    ap.add_argument("--inspect", action="store_true", help="only load, clean, summarise (no training)")
    ap.add_argument("--reuse-split", action="store_true", help="reload reports/split_indices.json")
    ap.add_argument("--trials", type=int, default=None, help="override Optuna trials per model")
    ap.add_argument("--no-learning-curves", action="store_true")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

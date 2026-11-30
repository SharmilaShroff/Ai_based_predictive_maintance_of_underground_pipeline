"""Metrics, plots, comparison table, cost-aware thresholds, learning curves, importances."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split

from .models import fit_model
from .utils import get_logger, save_json

log = get_logger()


# ----------------------------- metrics -----------------------------
def compute_metrics(y_true, y_pred, proba, classes) -> dict:
    """y_* are integer indices into `classes`. Reports everything, not just accuracy."""
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    m = {"accuracy": float(accuracy_score(y_true, y_pred)),
         "macro_precision": float(p.mean()), "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
         "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
         "per_class": {classes[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                    "support": int(s[i])} for i in labels},
         "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
         "classes": list(classes)}
    roc, pr = {}, {}
    yt = np.asarray(y_true)
    for i, c in enumerate(classes):
        pos = (yt == i)
        if 0 < pos.sum() < len(yt):
            roc[c] = float(roc_auc_score(pos, proba[:, i]))
            pr[c] = float(average_precision_score(pos, proba[:, i]))
    m["roc_auc_ovr"], m["pr_auc"] = roc, pr
    m["macro_roc_auc"] = float(np.mean(list(roc.values()))) if roc else None
    m["macro_pr_auc"] = float(np.mean(list(pr.values()))) if pr else None
    if m["accuracy"] >= 0.99 or m["macro_f1"] >= 0.99:
        m["warning"] = ("SUSPICIOUSLY PERFECT (>=99%). Check for leakage: duplicated/overlapping rows across "
                        "splits, label-derived columns, source/section shortcuts, or trivially separable classes.")
        log.warning(m["warning"])
    return m


def plot_confusion(cm, classes, path, title=""):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 2.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def comparison_table(results: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    for task, models in results.items():
        for name, r in models.items():
            m = r["test"]
            rows.append({"task": task, "model": name, "val_macro_f1": r["val_macro_f1"],
                         "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                         "test_weighted_f1": m["weighted_f1"], "test_macro_precision": m["macro_precision"],
                         "test_macro_recall": m["macro_recall"], "test_macro_roc_auc": m["macro_roc_auc"],
                         "test_macro_pr_auc": m["macro_pr_auc"]})
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "comparison_table.csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        md.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    (Path(out_dir) / "comparison_table.md").write_text("\n".join(md), encoding="utf-8")
    return df


# ----------------------------- cost-aware thresholds -----------------------------
def tune_thresholds(y_val, proba_val, classes, alarm_classes, target_recall=0.95) -> dict:
    """Per-class one-vs-rest threshold on the VALIDATION set: the highest threshold whose recall >= target."""
    out = {}
    yv = np.asarray(y_val)
    for c in alarm_classes:
        if c not in classes:
            continue
        i = classes.index(c)
        pp = np.sort(proba_val[yv == i, i])[::-1]
        if len(pp) == 0:
            out[c] = {"threshold": 0.5, "val_recall": None, "n_val_positive": 0, "target_reached": False,
                      "note": "no validation positives: default 0.5 used"}
            continue
        k = max(1, math.ceil(target_recall * len(pp)))
        t = float(min(max(pp[k - 1], 1e-4), 1.0))
        out[c] = {"threshold": t, "val_recall": float((pp >= t).mean()), "n_val_positive": int(len(pp)),
                  "target_reached": bool((pp >= t).mean() >= target_recall)}
    return out


def apply_thresholds(proba, classes, thresholds) -> np.ndarray:
    """Alarm classes fire when p >= threshold (highest p/threshold wins); otherwise best non-alarm class."""
    proba = np.asarray(proba)
    alarm = [classes.index(c) for c in thresholds if c in classes]
    if not alarm:
        return proba.argmax(1)
    th = np.array([thresholds[classes[a]]["threshold"] for a in alarm])
    score = proba[:, alarm] / th
    fired = proba[:, alarm] >= th
    pred_alarm = np.array(alarm)[np.where(fired, score, -1).argmax(1)]
    rest = [i for i in range(len(classes)) if i not in alarm]
    masked = proba.copy()
    masked[:, alarm] = -1
    pred_rest = masked.argmax(1) if rest else proba.argmax(1)
    return np.where(fired.any(1), pred_alarm, pred_rest)


def threshold_report(y_test, proba_test, classes, thresholds, normal_label, grid, out_dir: Path) -> dict:
    """Test-set recall / precision / FPR with chosen thresholds, PR curves, recall-vs-false-alarm table."""
    yt = np.asarray(y_test)
    pred = apply_thresholds(proba_test, classes, thresholds)
    rep = {"per_class": {}}
    for c in thresholds:
        if c not in classes:
            continue
        i = classes.index(c)
        pos, ppos = yt == i, pred == i
        rep["per_class"][c] = {
            "threshold": thresholds[c]["threshold"],
            "recall": float((ppos & pos).sum() / max(pos.sum(), 1)) if pos.any() else None,
            "precision": float((ppos & pos).sum() / max(ppos.sum(), 1)) if ppos.any() else None,
            "false_positive_rate": float((ppos & ~pos).sum() / max((~pos).sum(), 1)),
            "n_true": int(pos.sum())}
    if normal_label in classes:
        n = classes.index(normal_label)
        nm = yt == n
        rep["false_alarm_rate_on_normal"] = float((pred[nm] != n).mean()) if nm.any() else None
        rep["missed_fault_rate"] = float((pred[~nm] == n).mean()) if (~nm).any() else None
    rows = []
    for c in thresholds:
        if c not in classes:
            continue
        i = classes.index(c)
        for t in grid:
            flag, pos = proba_test[:, i] >= t, yt == i
            nm = yt == classes.index(normal_label) if normal_label in classes else np.zeros(len(yt), bool)
            rows.append({"class": c, "threshold": t, "recall": float(flag[pos].mean()) if pos.any() else np.nan,
                         "precision": float(pos[flag].mean()) if flag.any() else np.nan,
                         "fpr": float(flag[~pos].mean()) if (~pos).any() else np.nan,
                         "false_alarm_on_normal": float(flag[nm].mean()) if nm.any() else np.nan})
    tab = pd.DataFrame(rows)
    tab.to_csv(Path(out_dir) / "threshold_tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in thresholds:
        if c not in classes:
            continue
        i = classes.index(c)
        if (yt == i).any():
            pr, rc, _ = precision_recall_curve(yt == i, proba_test[:, i])
            ax.plot(rc, pr, label=c)
            r = rep["per_class"][c]
            if r["recall"] is not None and r["precision"] is not None:
                ax.scatter([r["recall"]], [r["precision"]], marker="x", color="k")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(); ax.set_title("PR curves (x = chosen threshold)")
    fig.tight_layout(); fig.savefig(Path(out_dir) / "pr_curves.png", dpi=130); plt.close(fig)
    return rep


# ----------------------------- learning curves -----------------------------
def learning_curves(cfg, d: dict, best_params: dict, n_classes: int, seed: int, out_dir: Path) -> pd.DataFrame:
    """Train on growing fractions of TRAIN, evaluate on fixed VALIDATION (test never used).
    d: Xtr_flat, Xtr_seq, ytr, Xva_flat, Xva_seq, yva, shape."""
    lc = cfg["learning_curve"]
    rows = []
    n = len(d["ytr"])
    for name in ["rf", "xgb", "deep"]:
        for frac in lc["fractions"]:
            for rep in range(lc["repeats"]):
                s = seed + 100 * rep + 1
                if frac >= 1.0:
                    idx = np.arange(n)
                    if rep > 0 and name != "deep":
                        pass
                else:
                    try:
                        idx, _ = train_test_split(np.arange(n), train_size=frac, stratify=d["ytr"], random_state=s)
                    except ValueError:
                        idx, _ = train_test_split(np.arange(n), train_size=frac, random_state=s)
                Xtr = d["Xtr_seq"][idx] if name == "deep" else d["Xtr_flat"][idx]
                Xva = d["Xva_seq"] if name == "deep" else d["Xva_flat"]
                try:
                    m = fit_model(name, best_params.get(name, {}), Xtr, d["ytr"][idx], Xva, d["yva"], n_classes,
                                  cfg, s, d["shape"])
                    pred = m.predict(Xva)
                    rows.append({"model": name, "fraction": frac, "n_train": len(idx), "repeat": rep,
                                 "accuracy": accuracy_score(d["yva"], pred),
                                 "macro_f1": f1_score(d["yva"], pred, average="macro")})
                except Exception as e:  # noqa: BLE001
                    log.warning("learning-curve fit failed (%s, frac=%s): %s", name, frac, e)
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "learning_curves.csv", index=False)
    if df.empty:
        return df
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        for name in ["rf", "xgb", "deep"]:
            g = df[df.model == name].groupby("n_train")[metric].agg(["mean", "std"]).fillna(0)
            ax.plot(g.index, g["mean"], marker="o", label=name)
            ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
        ax.set_xlabel("training samples"); ax.set_ylabel(f"validation {metric}"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("Learning curves (fault task, validation set)")
    fig.tight_layout(); fig.savefig(Path(out_dir) / "learning_curves.png", dpi=130); plt.close(fig)
    return df


def interpret_learning_curves(df: pd.DataFrame) -> str:
    if df.empty:
        return "Learning curves unavailable."
    lines = []
    for name in ["rf", "xgb", "deep"]:
        g = df[df.model == name].groupby("n_train")["macro_f1"].mean().sort_index()
        if len(g) < 3:
            continue
        gain_last = g.iloc[-1] - g.iloc[-2]
        gain_total = g.iloc[-1] - g.iloc[0]
        verdict = "still improving" if gain_last > 0.01 else "roughly plateaued"
        lines.append(f"{name}: macro-F1 {g.iloc[0]:.3f} -> {g.iloc[-1]:.3f}; last step {gain_last:+.3f} ({verdict}).")
    lines.append("Caveat: with small datasets, these curves are noisy and cannot show whether the deep model "
                 "would overtake the tree models with much more data.")
    return " ".join(lines)


# ----------------------------- importance -----------------------------
def feature_importance(wrapper, names, out_dir: Path, tag: str, X_shap=None, shap_cfg=None):
    est = wrapper.est
    if not hasattr(est, "feature_importances_"):
        return
    imp = pd.Series(est.feature_importances_, index=names).sort_values(ascending=False)
    imp.to_csv(Path(out_dir) / f"feature_importance_{tag}.csv", header=["importance"])
    top = imp.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top.index, top.values)
    ax.set_title(f"Feature importance: {tag}"); fig.tight_layout()
    fig.savefig(Path(out_dir) / f"feature_importance_{tag}.png", dpi=130); plt.close(fig)
    if X_shap is not None and shap_cfg and shap_cfg.get("enabled", True):
        try:
            import shap
            X = X_shap[: shap_cfg.get("max_samples", 200)]
            sv = shap.TreeExplainer(est).shap_values(X)
            if isinstance(sv, list):
                arr = np.mean([np.abs(s).mean(0) for s in sv], axis=0)
            else:
                a = np.abs(sv)
                arr = a.mean(axis=(0, 2)) if a.ndim == 3 else a.mean(0)
            s = pd.Series(arr, index=names).sort_values(ascending=False)
            s.to_csv(Path(out_dir) / f"shap_importance_{tag}.csv", header=["mean_abs_shap"])
            top = s.head(20)[::-1]
            fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top.index, top.values)
            ax.set_title(f"Mean |SHAP|: {tag}"); fig.tight_layout()
            fig.savefig(Path(out_dir) / f"shap_importance_{tag}.png", dpi=130); plt.close(fig)
        except Exception as e:  # noqa: BLE001
            log.warning("SHAP skipped for %s: %s", tag, e)

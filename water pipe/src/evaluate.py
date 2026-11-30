"""Metrics, comparison table, cost-aware thresholds, PR curves, learning curves, importance, SHAP."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split

from .models import make_model

LOG = logging.getLogger("water_pipeline")


def compute_metrics(y_true, y_pred, proba, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=classes, output_dict=True,
                                zero_division=0)
    m = {"accuracy": float(accuracy_score(y_true, y_pred)),
         "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
         "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
         "report": rep, "classes": classes,
         "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}
    roc, pr = [], []
    for k in labels:
        yb = (np.asarray(y_true) == k)
        if proba is not None and 0 < yb.sum() < len(yb):
            roc.append(roc_auc_score(yb, proba[:, k]))
            pr.append(average_precision_score(yb, proba[:, k]))
    m["roc_auc_macro_ovr"] = float(np.mean(roc)) if roc else None
    m["pr_auc_macro"] = float(np.mean(pr)) if pr else None
    return m


def plot_confusion(cm, classes, path: Path, title: str):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(classes), 1.0 + 0.7 * len(classes)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# ---------- cost-aware thresholds ----------
def tune_thresholds(proba_val, y_val, classes: list[str], alert: list[str], target_recall: float) -> dict:
    """Highest threshold per alert class that still reaches target recall on VALIDATION (one-vs-rest)."""
    th = {}
    for c in alert:
        if c not in classes:
            continue
        k = classes.index(c)
        pos = np.sort(proba_val[np.asarray(y_val) == k, k])[::-1]
        if len(pos) == 0:
            LOG.warning("No '%s' samples in validation - threshold left at 0.5", c)
            th[c] = 0.5
            continue
        if len(pos) < 20:
            LOG.warning("Only %d '%s' validation samples: threshold is noisy.", len(pos), c)
        need = int(np.ceil(target_recall * len(pos)))
        th[c] = float(max(pos[need - 1], 1e-3))
    return th


def apply_thresholds(proba: np.ndarray, classes: list[str], thresholds: dict) -> np.ndarray:
    """Alert class fires if p >= its threshold (largest p/threshold wins); else best non-alert class."""
    P = np.asarray(proba)
    alert_idx = [classes.index(c) for c in thresholds if c in classes]
    non_alert = [i for i in range(len(classes)) if i not in alert_idx] or list(range(len(classes)))
    pred = np.array(non_alert)[P[:, non_alert].argmax(1)]
    if alert_idx:
        ratio = np.stack([P[:, i] / thresholds[classes[i]] for i in alert_idx], 1)
        fired = ratio.max(1) >= 1.0
        pred = np.where(fired, np.array(alert_idx)[ratio.argmax(1)], pred)
    return pred


def threshold_report(proba_test, y_test, classes, thresholds, normal: str, out_dir: Path) -> dict:
    y = np.asarray(y_test)
    pred = apply_thresholds(proba_test, classes, thresholds)
    res = {"thresholds": thresholds, "per_class": {}}
    nk = classes.index(normal) if normal in classes else None
    if nk is not None and (y == nk).any():
        res["false_alarm_rate_on_normal"] = float(((y == nk) & (pred != nk)).sum() / (y == nk).sum())
    rows = []
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c, t in thresholds.items():
        k = classes.index(c)
        yb = y == k
        if yb.sum() == 0:
            continue
        pb = pred == k
        tp, fp = int((pb & yb).sum()), int((pb & ~yb).sum())
        res["per_class"][c] = {"recall": tp / yb.sum(), "precision": tp / max(tp + fp, 1),
                               "false_positive_rate": fp / max((~yb).sum(), 1), "threshold": t}
        for tt in sorted(set(list(np.round(np.linspace(0.1, 0.9, 9), 2)) + [round(t, 4)])):
            sel = proba_test[:, k] >= tt
            rows.append({"class": c, "threshold": tt, "chosen": tt == round(t, 4),
                         "recall": (sel & yb).sum() / yb.sum(),
                         "precision": (sel & yb).sum() / max(sel.sum(), 1),
                         "false_alarm_rate": (sel & ~yb).sum() / max((~yb).sum(), 1)})
        p, r, _ = precision_recall_curve(yb, proba_test[:, k])
        ax.plot(r, p, label=c)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall (test, one-vs-rest)")
    ax.legend(); fig.tight_layout(); fig.savefig(out_dir / "precision_recall_curves.png", dpi=130); plt.close(fig)
    pd.DataFrame(rows).to_csv(out_dir / "threshold_tradeoff.csv", index=False)
    res["after_threshold_accuracy"] = float(accuracy_score(y, pred))
    res["after_threshold_macro_f1"] = float(f1_score(y, pred, labels=range(len(classes)), average="macro",
                                                     zero_division=0))
    return res


# ---------- learning curves ----------
def learning_curves(data: dict, best_params: dict, cfg: dict, seed: int, out_dir: Path) -> dict:
    """data: Xtr (dict kind->array), ytr, Xva, yva, n_classes, windowed. Uses VALIDATION only."""
    lc = cfg["learning_curve"]
    rows = []
    for name in ("rf", "xgb", "deep"):
        kind = "seq" if name == "deep" else "tree"
        for frac in lc["fractions"]:
            for r in range(int(lc["repeats"])):
                s = seed + 1000 * r + int(frac * 100)
                n = len(data["ytr"])
                if frac >= 1.0:
                    idx = np.arange(n)
                else:
                    try:
                        idx, _ = train_test_split(np.arange(n), train_size=frac, stratify=data["ytr"], random_state=s)
                    except ValueError:
                        idx, _ = train_test_split(np.arange(n), train_size=frac, random_state=s)
                try:
                    m = make_model(name, best_params.get(name, {}), data["n_classes"], s, cfg, data["windowed"])
                    m.fit(data["Xtr"][kind][idx], data["ytr"][idx])
                    pr = m.predict_proba(data["Xva"][kind]).argmax(1)
                    rows.append({"model": name, "fraction": frac, "n_train": len(idx), "repeat": r,
                                 "accuracy": accuracy_score(data["yva"], pr),
                                 "macro_f1": f1_score(data["yva"], pr, average="macro", zero_division=0)})
                except Exception as e:  # noqa: BLE001
                    LOG.warning("learning-curve fit failed (%s, frac=%s): %s", name, frac, e)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "learning_curves.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    names = {"rf": "Random Forest", "xgb": "XGBoost", "deep": "Deep (1D-CNN/MLP)"}
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        for name, g in df.groupby("model"):
            s = g.groupby("n_train")[metric].agg(["mean", "std"]).fillna(0)
            ax.plot(s.index, s["mean"], marker="o", label=names[name])
            ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.2)
        ax.set_xlabel("Training-set size"); ax.set_ylabel(metric); ax.set_title(f"{metric} on validation")
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "learning_curves.png", dpi=130); plt.close(fig)
    # automatic, data-based interpretation
    notes = []
    for name, g in df.groupby("model"):
        s = g.groupby("fraction")["macro_f1"].mean()
        if 0.8 in s.index and 1.0 in s.index:
            gain = s[1.0] - s[0.8]
            notes.append(f"{names[name]}: macro-F1 {s[0.8]:.3f} at 80% -> {s[1.0]:.3f} at 100% of train "
                         f"({'still improving' if gain > 0.01 else 'roughly plateaued'}).")
    notes.append("Caution: with small datasets, the repeats vary a lot and these curves cannot prove that any "
                 "model will plateau or keep improving with much more data.")
    return {"notes": notes}


# ---------- importance / SHAP ----------
def feature_importance(model, names: list[str], out_dir: Path, tag: str, top: int = 20):
    imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    imp.to_csv(out_dir / f"feature_importance_{tag}.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(7, 0.3 * top + 1))
    imp.head(top)[::-1].plot.barh(ax=ax)
    ax.set_title(f"Feature importance - {tag}")
    fig.tight_layout(); fig.savefig(out_dir / f"feature_importance_{tag}.png", dpi=130); plt.close(fig)


def shap_summary(model, X, names: list[str], out_dir: Path, tag: str, max_samples: int = 200):
    try:
        import shap
        Xs = X[:max_samples]
        sv = shap.TreeExplainer(model.est).shap_values(Xs)
        a = np.mean([np.abs(s) for s in sv], axis=0) if isinstance(sv, list) else \
            (np.abs(sv).mean(axis=2) if np.ndim(sv) == 3 else np.abs(sv))
        imp = pd.Series(a.mean(0), index=names).sort_values(ascending=False)
        imp.to_csv(out_dir / f"shap_{tag}.csv", header=["mean_abs_shap"])
        fig, ax = plt.subplots(figsize=(7, 6))
        imp.head(20)[::-1].plot.barh(ax=ax)
        ax.set_title(f"Mean |SHAP| - {tag}")
        fig.tight_layout(); fig.savefig(out_dir / f"shap_{tag}.png", dpi=130); plt.close(fig)
    except Exception as e:  # noqa: BLE001
        LOG.warning("SHAP skipped for %s: %s", tag, e)

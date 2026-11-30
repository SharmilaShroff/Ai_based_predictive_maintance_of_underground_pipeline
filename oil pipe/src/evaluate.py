"""Metrics, plots, cost-aware thresholds, learning curves."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split

from .models import ProbaModel, macro_f1

log = logging.getLogger("pipeline")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, proba: np.ndarray, class_names: list[str], y_pred: np.ndarray | None = None) -> dict:
    y_pred = proba.argmax(axis=1) if y_pred is None else y_pred
    used = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(class_names))), zero_division=0)
    per_class = {class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                 for i in range(len(class_names)) if s[i] > 0 or i in set(y_pred.tolist())}
    out = {"n": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_precision": float(precision_recall_fscore_support(y_true, y_pred, labels=used, average="macro", zero_division=0)[0]),
           "macro_recall": float(precision_recall_fscore_support(y_true, y_pred, labels=used, average="macro", zero_division=0)[1]),
           "macro_f1": float(f1_score(y_true, y_pred, labels=used, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_true, y_pred, labels=used, average="weighted", zero_division=0)),
           "per_class": per_class,
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
           "class_names": class_names}
    roc, pr = {}, {}
    for i, name in enumerate(class_names):
        yt = (y_true == i).astype(int)
        if 0 < yt.sum() < len(yt):
            roc[name] = float(roc_auc_score(yt, proba[:, i]))
            pr[name] = float(average_precision_score(yt, proba[:, i]))
    out["roc_auc_per_class"], out["pr_auc_per_class"] = roc, pr
    out["roc_auc_macro"] = float(np.mean(list(roc.values()))) if roc else None
    out["pr_auc_macro"] = float(np.mean(list(pr.values()))) if pr else None
    return out


def plot_confusion(cm, class_names, title, path) -> None:
    cm = np.array(cm)
    keep = [i for i in range(len(class_names)) if cm[i].sum() + cm[:, i].sum() > 0]
    cm, names = cm[np.ix_(keep, keep)], [class_names[i] for i in keep]
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(names) + 2),) * 2)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def feature_importance_plot(model: ProbaModel, names: list[str], title: str, path, top: int = 20) -> list | None:
    est = getattr(model, "model", None)
    imp = getattr(est, "feature_importances_", None)
    if imp is None or len(imp) != len(names):
        return None
    order = np.argsort(imp)[::-1][:top]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.5))
    ax.barh([names[i] for i in order][::-1], imp[order][::-1])
    ax.set_title(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return [(names[i], float(imp[i])) for i in order]


def shap_plot(model: ProbaModel, X: np.ndarray, names: list[str], path, max_rows: int) -> str:
    """SHAP summary for a tree model. Returns a status string (never raises)."""
    try:
        import shap
        Xs = X[:max_rows]
        sv = shap.TreeExplainer(model.model).shap_values(Xs)
        sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv
        imp = np.abs(sv).mean(axis=(0, 2)) if sv.ndim == 3 else np.abs(sv).mean(axis=0)
        order = np.argsort(imp)[::-1][:20]
        fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.5))
        ax.barh([names[i] for i in order][::-1], imp[order][::-1]); ax.set_title("Mean |SHAP| (all classes)")
        fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
        return "ok"
    except Exception as exc:
        return f"skipped ({type(exc).__name__}: {exc})"


# ---------------------------------------------------------------------------
# Cost-aware thresholds
# ---------------------------------------------------------------------------
def tune_thresholds(proba_val: np.ndarray, y_val: np.ndarray, class_names: list[str], target_classes: list[str],
                    target_recall: float) -> tuple[dict, list[str]]:
    """Per-class one-vs-rest threshold on VALIDATION probabilities so that val recall >= target_recall.
    Threshold = (1 - target) quantile of the true-positive scores (small classes => noisy; see report)."""
    thr, notes = {}, []
    for c in target_classes:
        if c not in class_names:
            notes.append(f"threshold class '{c}' does not exist in the data: skipped"); continue
        i = class_names.index(c)
        pos = proba_val[y_val == i, i]
        if len(pos) == 0:
            notes.append(f"no '{c}' samples in validation: threshold not tuned"); continue
        thr[c] = float(max(np.quantile(pos, 1 - target_recall, method="lower"), 1e-3))
        if len(pos) < 20:
            notes.append(f"'{c}' has only {len(pos)} validation positives: its threshold is statistically weak")
    return thr, notes


def apply_thresholds(proba: np.ndarray, class_names: list[str], thresholds: dict) -> np.ndarray:
    """Alarm rule: if any thresholded class reaches its threshold, predict the one with highest p/threshold;
    otherwise predict the best remaining (non-thresholded) class."""
    pred = proba.argmax(axis=1).copy()
    if not thresholds:
        return pred
    ti = {class_names.index(c): t for c, t in thresholds.items() if c in class_names}
    others = [i for i in range(len(class_names)) if i not in ti]
    for r in range(len(proba)):
        ratios = {i: proba[r, i] / t for i, t in ti.items()}
        best = max(ratios, key=ratios.get)
        if ratios[best] >= 1.0:
            pred[r] = best
        elif others:
            pred[r] = others[int(np.argmax(proba[r, others]))]
    return pred


def threshold_report(proba: np.ndarray, y: np.ndarray, class_names: list[str], thresholds: dict,
                     normal_label: str, grid: list[float], reports_dir: Path) -> dict:
    """Test-set recall / precision / false-alarm rate with the chosen thresholds + trade-off table + PR curves."""
    pred = apply_thresholds(proba, class_names, thresholds)
    normal_i = class_names.index(normal_label) if normal_label in class_names else None
    out = {"thresholds": thresholds, "per_class": {}}
    for c in thresholds:
        i = class_names.index(c)
        tp = int(((pred == i) & (y == i)).sum()); fn = int(((pred != i) & (y == i)).sum())
        fp = int(((pred == i) & (y != i)).sum()); tn = int(((pred != i) & (y != i)).sum())
        out["per_class"][c] = {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                               "false_positive_rate": fp / max(fp + tn, 1), "tp": tp, "fn": fn, "fp": fp,
                               "support": tp + fn}
    if normal_i is not None and (y == normal_i).any():
        m = y == normal_i
        out["false_alarm_rate_on_normal"] = float((pred[m] != normal_i).mean())
        out["normal_samples"] = int(m.sum())
    rows = []
    for c in thresholds:
        i = class_names.index(c)
        for t in grid:
            flag = proba[:, i] >= t
            pos = y == i
            rows.append({"class": c, "threshold": t, "recall": float(flag[pos].mean()) if pos.any() else np.nan,
                         "precision": float(pos[flag].mean()) if flag.any() else np.nan,
                         "false_positive_rate": float(flag[~pos].mean()) if (~pos).any() else np.nan,
                         "false_alarm_rate_normal": float(flag[y == normal_i].mean()) if normal_i is not None and (y == normal_i).any() else np.nan})
    pd.DataFrame(rows).to_csv(reports_dir / "threshold_tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for c in thresholds:
        i = class_names.index(c)
        if (y == i).any():
            p, r, _ = precision_recall_curve((y == i).astype(int), proba[:, i])
            ax.plot(r, p, label=f"{c} (AP={average_precision_score((y == i).astype(int), proba[:, i]):.2f})")
            if c in out["per_class"]:
                ax.scatter([out["per_class"][c]["recall"]], [out["per_class"][c]["precision"]], marker="x", color="k")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Precision-recall (test); x = chosen threshold")
    ax.legend(); fig.tight_layout(); fig.savefig(reports_dir / "pr_curves.png", dpi=130); plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Learning curves (validation set only)
# ---------------------------------------------------------------------------
def learning_curves(specs: dict, Xtr_views: dict, ytr: np.ndarray, Xva_views: dict, yva: np.ndarray,
                    n_classes: int, cfg: dict, seed: int, reports_dir: Path, tag: str = "fault_type") -> tuple[pd.DataFrame, str]:
    """specs: {model_name: (view_name, best_params)}. Train on growing fractions of TRAIN, score on VAL."""
    lc = cfg["learning_curve"]
    rows = []
    for name, (view, params) in specs.items():
        Xt, Xv = Xtr_views[view], Xva_views[view]
        for frac in lc["fractions"]:
            for rep in range(int(lc["repeats"])):
                s = seed + 1000 * rep + int(frac * 100)
                if frac >= 1.0:
                    idx = np.arange(len(ytr))
                else:
                    try:
                        idx, _ = train_test_split(np.arange(len(ytr)), train_size=frac, stratify=ytr, random_state=s)
                    except ValueError:
                        idx = np.random.RandomState(s).choice(len(ytr), max(int(frac * len(ytr)), 2), replace=False)
                m = ProbaModel(name, params, n_classes, cfg, s).fit(Xt[idx], ytr[idx])
                pred = m.predict(Xv)
                rows.append({"task": tag, "model": name, "fraction": frac, "repeat": rep, "n_train": len(idx),
                             "accuracy": accuracy_score(yva, pred), "macro_f1": macro_f1(yva, pred)})
        log.info("Learning curve done for %s", name)
    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / ("learning_curves.csv" if tag == "fault_type" else f"learning_curves_{tag}.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["accuracy", "macro_f1"]):
        for name in specs:
            g = df[df["model"] == name].groupby("fraction")[metric].agg(["mean", "std"]).fillna(0)
            n = df[df["model"] == name].groupby("fraction")["n_train"].mean()
            ax.plot(n.values, g["mean"], marker="o", label=name)
            ax.fill_between(n.values, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.2)
        ax.set_xlabel("training samples"); ax.set_ylabel(metric); ax.set_title(f"{tag}: {metric} on validation")
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / ("learning_curves.png" if tag == "fault_type" else f"learning_curves_{tag}.png"), dpi=130)
    plt.close(fig)
    return df, interpret_learning_curves(df, lc["plateau_gain"])


def interpret_learning_curves(df: pd.DataFrame, plateau_gain: float) -> str:
    lines = []
    fr = sorted(df["fraction"].unique())
    if len(fr) < 3:
        return "Too few training fractions to interpret."
    f60 = min(fr, key=lambda x: abs(x - 0.6)); f100 = max(fr)
    for name, g in df.groupby("model"):
        m = g.groupby("fraction")["macro_f1"].mean()
        gain = m[f100] - m[f60]
        last = m[f100] - m[fr[-2]]
        verdict = ("plateaus (gain from 60% to 100% of the training data is below the plateau threshold)"
                   if gain < plateau_gain else "is still improving as training data grows")
        lines.append(f"- {name}: macro-F1 {m[f60]:.3f} at {int(f60*100)}% -> {m[f100]:.3f} at 100% "
                     f"(last step {last:+.3f}); it {verdict}.")
    lines.append("Caveat: these curves come from YOUR data only; with a small dataset the repeats are noisy and the "
                 "comparison of how the models scale (especially whether the deep model would keep improving with "
                 "more data) is not reliable.")
    return "\n".join(lines)

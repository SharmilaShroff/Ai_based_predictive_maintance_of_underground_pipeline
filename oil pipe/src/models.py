"""Model wrappers (Random Forest, XGBoost, small 1D-CNN / MLP) with a uniform interface,
class-imbalance handling (TRAIN only) and Optuna tuning on the VALIDATION set.

Why a 1D-CNN (not an LSTM) for windows: it is much cheaper on a CPU, has few parameters (good for small
datasets), and local convolutions + global pooling capture spikes / slopes / vibration texture inside a
window. For static tabular data (no timestamp) a small MLP is used instead.
Heavy libraries (torch, xgboost, imblearn, optuna) are imported lazily."""
from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

log = logging.getLogger("pipeline")
MODEL_NAMES = ["random_forest", "xgboost", "deep"]


def oversample_targets(counts: dict, floor_ratio: float, max_mult: float) -> dict:
    top = max(counts.values())
    floor = int(top * floor_ratio)
    return {c: (n if n >= floor else int(min(floor, n * max_mult))) for c, n in counts.items()}


def resample_train(X, y, cfg_imb: dict, seed: int, kind: str):
    """Oversample minority classes on TRAIN only. SMOTE for 2-D features, random oversampling otherwise."""
    if not cfg_imb.get("smote", True):
        return X, y
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y
    cdict = dict(zip(classes.tolist(), counts.tolist()))
    targets = oversample_targets(cdict, cfg_imb["floor_ratio"], cfg_imb["max_multiplier"])
    if all(targets[c] == cdict[c] for c in cdict):
        return X, y
    shape = X.shape
    if X.ndim == 2 and kind != "deep" and min(counts) >= 2:
        try:
            from imblearn.over_sampling import SMOTE
            sm = SMOTE(sampling_strategy=targets, k_neighbors=int(min(5, min(counts) - 1)), random_state=seed)
            Xr, yr = sm.fit_resample(X, y)
            return Xr, yr
        except ImportError:
            log.warning("imbalanced-learn not installed: using random oversampling instead of SMOTE.")
        except Exception as exc:  # pragma: no cover
            log.warning("SMOTE failed (%s): using random oversampling.", exc)
    rng = np.random.RandomState(seed)
    idx = [np.arange(len(y))]
    for c, t in targets.items():
        extra = t - cdict[c]
        if extra > 0:
            idx.append(rng.choice(np.where(y == c)[0], size=extra, replace=True))
    sel = np.concatenate(idx)
    return X[sel].reshape((-1,) + shape[1:]), y[sel]


# ---------------------------------------------------------------------------
# Torch model
# ---------------------------------------------------------------------------
def _build_net(in_ch: int, n_out: int, hidden: int, dropout: float, seq: bool):
    import torch.nn as nn

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(in_ch, hidden, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, n_out))

        def forward(self, x):  # x: (N, W, C)
            h = self.conv(x.transpose(1, 2))
            return self.head(__import__("torch").cat([h.mean(-1), h.amax(-1)], dim=1))

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_ch, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))

        def forward(self, x):
            return self.net(x)

    return CNN() if seq else MLP()


class TorchClassifier:
    """Small CPU-friendly classifier. Standardisation is fitted on the training data it is given."""

    def __init__(self, hidden=32, lr=3e-3, dropout=0.2, epochs=40, patience=6, batch_size=64, seed=42):
        self.hidden, self.lr, self.dropout = hidden, lr, dropout
        self.epochs, self.patience, self.batch_size, self.seed = epochs, patience, batch_size, seed
        self.net = None

    def _scale(self, X):
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit(self, X, y, n_classes, sample_weight=None):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        axes = tuple(range(X.ndim - 1))
        self.mean_ = X.mean(axis=axes, keepdims=True)
        self.std_ = X.std(axis=axes, keepdims=True) + 1e-6
        Xs, self.seq_ = self._scale(X), X.ndim == 3
        self.net = _build_net(X.shape[-1], n_classes, self.hidden, self.dropout, self.seq_)
        rng = np.random.RandomState(self.seed)
        perm = rng.permutation(len(y))
        n_in = int(0.1 * len(y)) if len(y) >= 200 else 0   # inner split for early stopping (not the real val set)
        va_idx, tr_idx = perm[:n_in], perm[n_in:]
        counts = np.bincount(y[tr_idx], minlength=n_classes).astype(np.float32)
        cw = torch.tensor(np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0), dtype=torch.float32)
        lossf = nn.CrossEntropyLoss(weight=cw)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y.astype(np.int64))
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            order = rng.permutation(tr_idx)
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = lossf(self.net(Xt[b]), yt[b])
                loss.backward()
                opt.step()
            if n_in:
                self.net.eval()
                with torch.no_grad():
                    vl = float(lossf(self.net(Xt[va_idx]), yt[va_idx]))
                if vl < best - 1e-4:
                    best, bad = vl, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_proba(self, X):
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            Xs = torch.from_numpy(self._scale(X))
            for i in range(0, len(Xs), 512):
                out.append(torch.softmax(self.net(Xs[i:i + 512]), dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 1))


# ---------------------------------------------------------------------------
# Uniform wrapper
# ---------------------------------------------------------------------------
class ProbaModel:
    """fit(X, y) / predict_proba(X) always returning (n, n_classes) probabilities, even when some
    classes are absent from the training data (their probability is 0)."""

    def __init__(self, kind: str, params: dict | None, n_classes: int, cfg: dict, seed: int):
        assert kind in MODEL_NAMES, kind
        self.kind, self.params, self.n_classes, self.cfg, self.seed = kind, dict(params or {}), n_classes, cfg, seed
        self.model = None
        self.present_: np.ndarray | None = None
        self.feature_names: list[str] | None = None

    def _make(self, k: int):
        p = self.params
        if self.kind == "random_forest":
            return RandomForestClassifier(
                n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth"),
                min_samples_leaf=p.get("min_samples_leaf", 1), max_features=p.get("max_features", "sqrt"),
                class_weight="balanced_subsample" if self.cfg["imbalance"]["class_weight"] else None,
                n_jobs=-1, random_state=self.seed)
        if self.kind == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth", 5),
                learning_rate=p.get("learning_rate", 0.1), subsample=p.get("subsample", 0.9),
                colsample_bytree=p.get("colsample_bytree", 0.9), tree_method="hist", n_jobs=-1,
                random_state=self.seed, eval_metric="mlogloss" if k > 2 else "logloss", verbosity=0)
        d = self.cfg["deep"]
        return TorchClassifier(hidden=p.get("hidden", 32), lr=p.get("lr", 3e-3), dropout=p.get("dropout", 0.2),
                               epochs=d["epochs"], patience=d["patience"], batch_size=d["batch_size"], seed=self.seed)

    def fit(self, X, y):
        Xr, yr = resample_train(X, np.asarray(y), self.cfg["imbalance"], self.seed, self.kind)
        self.present_ = np.unique(yr)
        remap = {c: i for i, c in enumerate(self.present_)}
        y2 = np.array([remap[c] for c in yr])
        k = len(self.present_)
        if k < 2:
            self.model = None
            return self
        self.model = self._make(k)
        if self.kind == "deep":
            self.model.fit(Xr, y2, k)
        elif self.kind == "xgboost":
            sw = compute_sample_weight("balanced", y2) if self.cfg["imbalance"]["class_weight"] else None
            self.model.fit(Xr, y2, sample_weight=sw)
        else:
            self.model.fit(Xr, y2)
        return self

    def predict_proba(self, X) -> np.ndarray:
        out = np.zeros((len(X), self.n_classes))
        if self.model is None:
            out[:, self.present_[0]] = 1.0
            return out
        out[:, self.present_] = self.model.predict_proba(X)
        return out

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


# ---------------------------------------------------------------------------
# Tuning (validation set only)
# ---------------------------------------------------------------------------
def _space(kind: str, trial, cfg: dict) -> dict:
    if kind == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 24),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.3, 0.5])}
    if kind == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0)}
    mh = int(cfg["deep"]["max_hidden"])
    return {"hidden": trial.suggest_int("hidden", 16, max(mh, 16), step=8),
            "lr": trial.suggest_float("lr", 1e-3, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4)}


def tune_model(kind: str, Xtr, ytr, Xva, yva, n_classes: int, cfg: dict, seed: int) -> dict:
    """Optuna TPE on validation macro-F1. Returns best params ({} -> defaults when no trials)."""
    n_trials = int(cfg["tuning"]["n_trials"].get(kind, 0))
    if n_trials <= 0:
        return {}
    try:
        import optuna
    except ImportError:
        log.warning("optuna not installed: %s uses default hyperparameters.", kind)
        return {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = _space(kind, trial, cfg)
        m = ProbaModel(kind, params, n_classes, cfg, seed).fit(Xtr, ytr)
        return macro_f1(yva, m.predict(Xva))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    log.info("Tuned %s: best val macro-F1=%.4f params=%s", kind, study.best_value, study.best_params)
    return dict(study.best_params)

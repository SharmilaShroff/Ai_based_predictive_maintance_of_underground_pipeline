"""RF / XGBoost / small 1D-CNN (or MLP) with SMOTE, class weights and Optuna tuning (validation only)."""
from __future__ import annotations

import copy

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight

from .utils import get_logger

log = get_logger()
MODEL_NAMES = ["rf", "xgb", "deep"]


# ----------------------------- deep model -----------------------------
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


class DeepClassifier:
    """Small 1D-CNN over (window x features) tensors; an MLP when window length is 1 (static data).
    Chosen over LSTM: ~10x fewer FLOPs on CPU, trains in seconds, handles local patterns
    (pressure-wave steps, vibration bursts) well on short windows."""

    def __init__(self, n_features, seq_len, n_classes, hidden=64, lr=3e-3, dropout=0.2,
                 epochs=40, batch_size=64, patience=6, seed=42):
        self.n_features, self.seq_len, self.n_classes = n_features, seq_len, n_classes
        self.hidden, self.lr, self.dropout = hidden, lr, dropout
        self.epochs, self.batch_size, self.patience, self.seed = epochs, batch_size, patience, seed
        self.net = None

    def _build(self):
        torch, nn = _torch()
        h = self.hidden
        if self.seq_len > 1:
            return nn.Sequential(
                nn.Conv1d(self.n_features, h, 3, padding=1), nn.ReLU(),
                nn.Conv1d(h, h, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Dropout(self.dropout), nn.Linear(h, self.n_classes))
        return nn.Sequential(nn.Flatten(), nn.Linear(self.n_features, h), nn.ReLU(), nn.Dropout(self.dropout),
                             nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, self.n_classes))

    def _prep(self, X):
        torch, _ = _torch()
        t = torch.tensor(np.asarray(X, np.float32))
        return t.permute(0, 2, 1).contiguous() if self.seq_len > 1 else t

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        torch, nn = _torch()
        torch.manual_seed(self.seed)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        self.net = self._build()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        counts = np.bincount(y, minlength=self.n_classes).astype(float)
        w = np.where(counts > 0, len(y) / (self.n_classes * np.maximum(counts, 1)), 1.0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))   # class weights
        Xt, yt = self._prep(X), torch.tensor(y, dtype=torch.long)
        rng = np.random.default_rng(self.seed)
        best, best_state, bad = -1, None, 0
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(len(Xt))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss_fn(self.net(Xt[b]), yt[b]).backward()
                opt.step()
            if X_val is not None and len(X_val):
                score = f1_score(y_val, self.predict_proba(X_val).argmax(1), average="macro")
                if score > best:
                    best, bad, best_state = score, 0, copy.deepcopy(self.net.state_dict())
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        torch, _ = _torch()
        self.net.eval()
        out = []
        with torch.no_grad():
            Xt = self._prep(X)
            for i in range(0, len(Xt), 1024):
                out.append(torch.softmax(self.net(Xt[i:i + 1024]), 1).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.n_classes))


# ----------------------------- wrapper -----------------------------
class ClassifierWrapper:
    """Uniform fit/predict_proba over the FULL class list, even if some classes are absent in train."""

    def __init__(self, name: str, params: dict, n_classes: int, seed: int, shape=None, deep_cfg=None):
        self.name, self.params, self.n_classes, self.seed = name, dict(params), n_classes, seed
        self.shape, self.deep_cfg = shape, deep_cfg or {}
        self.present = None
        self.est = None

    def _make(self, n_present):
        if self.name == "rf":
            return RandomForestClassifier(random_state=self.seed, n_jobs=-1, **self.params)
        if self.name == "xgb":
            from xgboost import XGBClassifier
            return XGBClassifier(random_state=self.seed, n_jobs=-1, tree_method="hist", verbosity=0,
                                 eval_metric="mlogloss", **self.params)
        allowed = {"epochs", "batch_size", "patience"}
        p = {**{k: v for k, v in self.deep_cfg.items() if k in allowed}, **self.params}
        return DeepClassifier(self.shape[1], self.shape[0], n_present, seed=self.seed, **p)

    def fit(self, X, y, X_val=None, y_val=None, sample_weight=None):
        self.present = np.unique(y)
        remap = {c: i for i, c in enumerate(self.present)}
        y2 = np.array([remap[c] for c in y])
        self.est = self._make(len(self.present))
        if self.name == "deep":
            yv = None if y_val is None else np.array([remap.get(c, -1) for c in y_val])
            keep = None if yv is None else yv >= 0
            self.est.fit(X, y2, None if keep is None else X_val[keep], None if keep is None else yv[keep])
        else:
            self.est.fit(X, y2, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p = self.est.predict_proba(X)
        full = np.zeros((len(p), self.n_classes))
        full[:, self.present] = p
        return full

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


# ----------------------------- data prep -----------------------------
def smote_resample(X, y, seed, max_mult=10):
    """SMOTE on TRAIN only. Skips classes with <2 samples; capped oversampling."""
    from imblearn.over_sampling import SMOTE
    vals, counts = np.unique(y, return_counts=True)
    maj = counts.max()
    strat = {int(v): int(min(maj, c * max_mult)) for v, c in zip(vals, counts) if 2 <= c < maj}
    if not strat:
        return X, y
    k = max(1, min(5, min(counts[np.isin(vals, list(strat))]) - 1))
    try:
        return SMOTE(sampling_strategy=strat, k_neighbors=k, random_state=seed).fit_resample(X, y)
    except ValueError as e:
        log.warning("SMOTE skipped: %s", e)
        return X, y


def fit_model(name, params, Xtr, ytr, Xva, yva, n_classes, cfg, seed, shape=None):
    """Fit one model: SMOTE (trees) + balanced weights (trees) / weighted loss (deep)."""
    w = ClassifierWrapper(name, params, n_classes, seed, shape, cfg["deep"] if name == "deep" else None)
    if name == "deep":
        return w.fit(Xtr, ytr, Xva, yva)
    X, y = Xtr, ytr
    if cfg["imbalance"].get("use_smote", True):
        X, y = smote_resample(Xtr, ytr, seed, cfg["imbalance"].get("smote_max_multiplier", 10))
    return w.fit(X, y, sample_weight=compute_sample_weight("balanced", y))


# ----------------------------- tuning (validation only) -----------------------------
def tune(name, Xtr, ytr, Xva, yva, n_classes, cfg, seed, shape=None):
    """Optuna on VALIDATION macro-F1. Test set is never touched here. Returns best params."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_trials = cfg["tuning"]["n_trials_deep" if name == "deep" else "n_trials"]

    def suggest(trial):
        if name == "rf":
            return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                    "max_depth": trial.suggest_int("max_depth", 4, 30),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                    "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
        if name == "xgb":
            return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
                    "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10)}
        return {"hidden": trial.suggest_categorical("hidden", [32, 64, 128]),
                "lr": trial.suggest_float("lr", 1e-3, 1e-2, log=True),
                "dropout": trial.suggest_float("dropout", 0.0, 0.4)}

    def objective(trial):
        params = suggest(trial)
        c = copy.deepcopy(cfg)
        if name == "deep":
            c["deep"]["epochs"] = cfg["deep"]["epochs_tune"]
        m = fit_model(name, params, Xtr, ytr, Xva, yva, n_classes, c, seed, shape)
        return f1_score(yva, m.predict(Xva), average="macro")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=cfg["tuning"].get("timeout_seconds"))
    log.info("tuned %s: val macro-F1=%.4f params=%s", name, study.best_value, study.best_params)
    return study.best_params, float(study.best_value)

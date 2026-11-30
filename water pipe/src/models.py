"""Model wrappers: Random Forest, XGBoost, small deep model (1D-CNN for windows, MLP for tabular).
All wrappers take integer labels 0..n_classes-1 (some classes may be absent from a training subset)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight


def _pad(proba: np.ndarray, present: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)
    out[:, present] = proba
    return out


def _smote(X, y, seed):
    from imblearn.over_sampling import SMOTE
    counts = np.bincount(y)
    counts = counts[counts > 0]
    if len(counts) < 2 or counts.min() < 2:
        return X, y
    k = int(min(5, counts.min() - 1))
    return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X, y)


class TreeModel:
    kind = "tree"

    def __init__(self, name: str, params: dict, n_classes: int, seed: int, imb: dict, n_jobs: int = -1):
        self.name, self.params, self.n_classes, self.seed, self.imb, self.n_jobs = name, params, n_classes, seed, imb, n_jobs

    def fit(self, X, y):
        if self.imb.get("use_smote", True):
            X, y = _smote(X, y, self.seed)
        self.present = np.unique(y)
        remap = {c: i for i, c in enumerate(self.present)}
        yy = np.array([remap[c] for c in y])
        p = dict(self.params)
        if self.name == "rf":
            self.est = RandomForestClassifier(
                n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth"),
                min_samples_leaf=p.get("min_samples_leaf", 1), max_features=p.get("max_features", "sqrt"),
                class_weight="balanced_subsample" if self.imb.get("use_class_weights", True) else None,
                n_jobs=self.n_jobs, random_state=self.seed)
            self.est.fit(X, yy)
        else:
            from xgboost import XGBClassifier
            self.est = XGBClassifier(
                n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth", 5),
                learning_rate=p.get("learning_rate", 0.1), subsample=p.get("subsample", 0.9),
                colsample_bytree=p.get("colsample_bytree", 0.9), tree_method="hist",
                n_jobs=self.n_jobs, random_state=self.seed, eval_metric="mlogloss", verbosity=0)
            sw = compute_sample_weight("balanced", yy) if self.imb.get("use_class_weights", True) else None
            self.est.fit(X, yy, sample_weight=sw)
        return self

    def predict_proba(self, X):
        return _pad(self.est.predict_proba(X), self.present, self.n_classes)

    @property
    def feature_importances_(self):
        return self.est.feature_importances_


class DeepModel:
    """1D-CNN over (window x features) for time-series; MLP over features for tabular rows."""
    kind = "deep"

    def __init__(self, params: dict, n_classes: int, seed: int, imb: dict, deep_cfg: dict, windowed: bool):
        self.params, self.n_classes, self.seed, self.imb = params, n_classes, seed, imb
        self.deep_cfg, self.windowed = deep_cfg, windowed

    def _build(self, n_feat):
        import torch.nn as nn
        p, K = self.params, self.n_classes
        c, h, d = int(p.get("channels", 32)), int(p.get("hidden", 64)), float(p.get("dropout", 0.2))
        if self.windowed:
            class Net(nn.Module):
                def __init__(s):
                    super().__init__()
                    s.conv = nn.Sequential(nn.Conv1d(n_feat, c, 3, padding=1), nn.ReLU(),
                                           nn.Conv1d(c, c, 3, padding=1), nn.ReLU())
                    s.head = nn.Sequential(nn.Linear(2 * c, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, K))

                def forward(s, x):                      # x: (N, W, F)
                    import torch
                    z = s.conv(x.transpose(1, 2))
                    return s.head(torch.cat([z.mean(2), z.amax(2)], 1))
            return Net()
        return nn.Sequential(nn.Linear(n_feat, h), nn.ReLU(), nn.Dropout(d), nn.Linear(h, h), nn.ReLU(),
                             nn.Dropout(d), nn.Linear(h, K))

    def _scale(self, X):
        sh = X.shape
        return self.scaler.transform(X.reshape(-1, sh[-1])).reshape(sh).astype(np.float32)

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        torch.set_num_threads(int(self.deep_cfg.get("threads", 4)))
        torch.manual_seed(self.seed)
        rng = np.random.RandomState(self.seed)
        self.scaler = StandardScaler().fit(X.reshape(-1, X.shape[-1]))
        Xs = self._scale(X)
        idx = np.arange(len(y))
        if self.imb.get("use_smote", True):                # random oversampling of minority classes (train only)
            counts = np.bincount(y)
            target = min(int(counts.max()), 2500)
            extra = [rng.choice(np.where(y == c)[0], target - n, replace=True)
                     for c, n in enumerate(counts) if 0 < n < target]
            if extra:
                idx = np.concatenate([idx] + extra)
        Xt, yt = torch.tensor(Xs[idx]), torch.tensor(y[idx])
        counts = np.bincount(y[idx], minlength=self.n_classes).astype(float)
        w = np.where(counts > 0, counts.sum() / (np.maximum(counts, 1) * (counts > 0).sum()), 0.0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32)
                                      if self.imb.get("use_class_weights", True) else None)
        self.net = self._build(X.shape[-1])
        opt = torch.optim.Adam(self.net.parameters(), lr=float(self.params.get("lr", 3e-3)),
                               weight_decay=float(self.params.get("weight_decay", 1e-4)))
        bs, g = int(self.deep_cfg.get("batch_size", 128)), torch.Generator().manual_seed(self.seed)
        self.net.train()
        for _ in range(int(self.deep_cfg.get("epochs", 30))):
            perm = torch.randperm(len(yt), generator=g)
            for i in range(0, len(yt), bs):
                b = perm[i:i + bs]
                opt.zero_grad()
                loss_fn(self.net(Xt[b]), yt[b]).backward()
                opt.step()
        return self

    def predict_proba(self, X):
        import torch
        self.net.eval()
        Xs = torch.tensor(self._scale(X))
        out = []
        with torch.no_grad():
            for i in range(0, len(Xs), 512):
                out.append(torch.softmax(self.net(Xs[i:i + 512]), 1).numpy())
        return np.vstack(out)


def make_model(name: str, params: dict, n_classes: int, seed: int, cfg: dict, windowed: bool):
    imb = cfg.get("imbalance", {})
    if name in ("rf", "xgb"):
        return TreeModel(name, params, n_classes, seed, imb, cfg.get("tuning", {}).get("n_jobs", -1))
    return DeepModel(params, n_classes, seed, imb, cfg.get("deep", {}), windowed)


def suggest_params(name: str, trial, windowed: bool) -> dict:
    if name == "rf":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5])}
    if name == "xgb":
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0)}
    return {"channels": trial.suggest_int("channels", 16, 48, step=16),
            "hidden": trial.suggest_int("hidden", 32, 128, step=32),
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "lr": trial.suggest_float("lr", 1e-3, 1e-2, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)}

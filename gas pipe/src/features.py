"""Row-level engineered features, preprocessing (fit on TRAIN only), window-level features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .cleaning import OutlierClipper
from .data_loader import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from .utils import get_logger

log = get_logger()
EPS = 1e-6
SPECTRAL_COLS = ["vibration", "acoustic"]


class InputError(ValueError):
    """Clear, specific input problems (used by predict.py)."""


def add_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Gas-specific engineered features; each is created only if its inputs exist."""
    d, c = df.copy(), set(df.columns)

    def has(*cols):
        return all(x in c for x in cols)

    if has("pressure_in", "pressure_out"):
        d["pressure_diff"] = d["pressure_in"] - d["pressure_out"]
        d["pressure_ratio"] = d["pressure_in"] / (d["pressure_out"].abs() + EPS)
    if has("flow_in", "flow_out"):
        d["flow_diff"] = d["flow_in"] - d["flow_out"]
        d["flow_imbalance_pct"] = d["flow_diff"] / (d["flow_in"].abs() + EPS)
        if "gas_density" in c:
            d["mass_imbalance"] = d["flow_diff"] * d["gas_density"]
    if has("pressure_in", "pressure_out", "flow_in"):
        d["dp_per_flow"] = d["pressure_diff"] / (d["flow_in"].abs() + EPS)
    if has("temperature", "moisture_content"):
        d["cold_wet_index"] = d["moisture_content"] / (d["temperature"] + 273.15)   # hydrate/debris proxy
    if has("temperature", "water_dew_point"):
        d["dewpoint_margin"] = d["temperature"] - d["water_dew_point"]
    if has("co2", "h2s"):
        d["acid_gas"] = d["co2"].fillna(0) + d["h2s"].fillna(0)
        if "moisture_content" in c:
            d["internal_corrosion_idx"] = d["acid_gas"] * d["moisture_content"]
    if has("humidity", "salinity_or_chloride"):
        d["atm_corrosion_exposure"] = d["humidity"] * d["salinity_or_chloride"]
    if has("humidity", "ambient_temperature"):
        d["humid_temp_idx"] = d["humidity"] * d["ambient_temperature"]
    if has("wall_thickness_loss", "pipe_age"):
        d["wall_loss_rate"] = d["wall_thickness_loss"] / (d["pipe_age"].abs() + EPS)
    if has("wall_thickness_loss", "wall_thickness"):
        d["wall_loss_frac"] = d["wall_thickness_loss"] / (d["wall_thickness"].abs() + EPS)
    if has("pressure_diff", "gas_density", "gas_velocity", "diameter"):
        diam_m = d["diameter"] / 1000.0
        dp_expected = (0.015 * (2500.0 / diam_m.clip(lower=0.05)) * (d["gas_density"] * (d["gas_velocity"] ** 2) / 2.0)) / 1e5
        d["dp_residual"] = d["pressure_diff"] - dp_expected
    if has("temperature", "ambient_temperature"):
        d["jt_cooling_index"] = (d["ambient_temperature"] + 12.0) - d["temperature"]
    if has("acoustic", "vibration"):
        d["acoustic_vibration_ratio"] = d["acoustic"] / (d["vibration"].abs() + EPS)
    if has("internal_corrosion_idx", "dewpoint_margin"):
        d["corrosion_risk_index"] = d["internal_corrosion_idx"] / (d["dewpoint_margin"].abs() + 1.0)
    new = [x for x in d.columns if x not in df.columns]
    d[new] = d[new].replace([np.inf, -np.inf], np.nan)
    return d


class Preprocessor:
    """Encoders + engineered features + outlier clipper + imputer + scaler. fit() uses TRAIN rows only."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base_cols: list[str] = []          # raw columns required at inference
        self.cat_maps: dict[str, dict] = {}     # categorical -> {value: code}
        self.feature_cols: list[str] = []
        self.dropped_cols: dict[str, str] = {}
        self.clipper: OutlierClipper | None = None
        self.imputer: SimpleImputer | None = None
        self.scaler: StandardScaler | None = None

    # -- raw -> numeric frame (encoding + engineered) --
    def _numeric_frame(self, df: pd.DataFrame, strict: bool) -> pd.DataFrame:
        d = pd.DataFrame(index=df.index)
        for c in self.base_cols:
            if c not in df.columns:
                raise InputError(f"Missing required column '{c}'.")
            if c in self.cat_maps:
                s = df[c].astype("string").str.strip().str.lower()
                codes = s.map(self.cat_maps[c])
                unseen = sorted(set(s.dropna().unique()) - set(self.cat_maps[c]))
                if unseen and strict:
                    raise InputError(f"Unseen category in '{c}': {unseen}. Known: {sorted(self.cat_maps[c])}")
                d[c] = pd.to_numeric(codes, errors="coerce").astype(float)
            else:
                x = pd.to_numeric(df[c], errors="coerce")
                bad = x.isna() & df[c].notna()
                if bad.any() and strict:
                    raise InputError(f"Column '{c}' must be numeric; got non-numeric values "
                                     f"{df.loc[bad, c].astype(str).unique()[:3].tolist()}.")
                d[c] = x
        d = add_row_features(d)
        return d[self.feature_cols] if self.feature_cols else d

    def fit(self, train_df: pd.DataFrame, clog=None) -> "Preprocessor":
        maxmiss = self.cfg["cleaning"].get("max_missing_frac_drop_column", 0.9)
        base = []
        for c in NUMERIC_COLUMNS + CATEGORICAL_COLUMNS:
            if c not in train_df.columns:
                continue
            if train_df[c].isna().mean() > maxmiss:
                self.dropped_cols[c] = f">{int(maxmiss*100)}% missing in train"
                continue
            if c in CATEGORICAL_COLUMNS:
                num = pd.to_numeric(train_df[c], errors="coerce")
                if num.notna().sum() >= train_df[c].notna().sum():       # numeric/bool-like: keep ordinal
                    pass
                else:
                    vals = sorted(train_df[c].astype("string").str.strip().str.lower().dropna().unique())
                    self.cat_maps[c] = {v: i for i, v in enumerate(vals)}
            base.append(c)
        self.base_cols = base
        # build once without column restriction to learn engineered names
        self.feature_cols = []
        tmp = self._numeric_frame(train_df, strict=False)
        keep = [c for c in tmp.columns if tmp[c].notna().any() and tmp[c].nunique(dropna=True) > 0]
        for c in tmp.columns:
            if c not in keep:
                self.dropped_cols[c] = "all-missing/constant in train"
        self.feature_cols = keep
        tmp = tmp[keep]
        cc = self.cfg["cleaning"]
        self.clipper = OutlierClipper(cc["outlier_method"], cc["outlier_k"], cc["outlier_action"]).fit(tmp, keep)
        tmp, _ = self.clipper.transform(tmp)
        self.imputer = SimpleImputer(strategy="median").fit(tmp)
        self.scaler = StandardScaler().fit(self.imputer.transform(tmp))
        if clog is not None:
            clog.add("fit_preprocessor_on_train", keep, len(train_df),
                     f"{len(keep)} features; dropped: {self.dropped_cols}; outlier bounds for "
                     f"{len(self.clipper.bounds)} cols; imputer=median (train only)")
        return self

    def transform(self, df: pd.DataFrame, strict: bool = False, clog=None, tag: str = ""):
        """Return (imputed feature DataFrame, imputed_mask DataFrame, outlier_counts)."""
        num = self._numeric_frame(df, strict=strict)
        num, counts = self.clipper.transform(num)
        mask = num.isna()
        arr = self.imputer.transform(num)
        out = pd.DataFrame(arr, columns=self.feature_cols, index=df.index)
        if clog is not None:
            clog.add(f"outliers_{self.cfg['cleaning']['outlier_action']}{tag}", list(counts), sum(counts.values()),
                     f"per column: {counts}")
            clog.add(f"impute_missing_median{tag}", [c for c in mask.columns if mask[c].any()],
                     int(mask.values.sum()), "imputer fitted on TRAIN only")
        return out, mask, counts

    def scale_seq(self, X: np.ndarray) -> np.ndarray:
        n, w, f = X.shape
        return self.scaler.transform(X.reshape(-1, f)).reshape(n, w, f).astype(np.float32)


def window_feature_names(feature_cols: list[str], windowed: bool) -> list[str]:
    if not windowed:
        return list(feature_cols)
    stats = ["mean", "std", "min", "max", "last", "slope", "min_diff", "max_diff"]
    names = [f"{c}__{s}" for c in feature_cols for s in stats]
    for c in SPECTRAL_COLS:
        if c in feature_cols:
            names += [f"{c}__{s}" for s in ["rms", "kurtosis", "fft_low", "fft_mid", "fft_high", "max_abs"]]
    return names


def window_features(X: np.ndarray, feature_cols: list[str]) -> np.ndarray:
    """(n, W, F) -> (n, d). W == 1 returns the raw row features (static mode)."""
    n, W, F = X.shape
    if W == 1:
        return X[:, 0, :].astype(np.float32)
    mean, std = X.mean(1), X.std(1)
    mn, mx, last = X.min(1), X.max(1), X[:, -1, :]
    t = np.arange(W) - (W - 1) / 2.0
    slope = ((X - mean[:, None, :]) * t[None, :, None]).sum(1) / (t ** 2).sum()
    dX = np.diff(X, axis=1)
    feats = [mean, std, mn, mx, last, slope, dX.min(1), dX.max(1)]
    stacked = np.stack(feats, axis=2).reshape(n, -1)       # per column: its 8 stats contiguous
    extra = []
    for c in SPECTRAL_COLS:
        if c in feature_cols:
            x = X[:, :, feature_cols.index(c)]
            xc = x - x.mean(1, keepdims=True)
            spec = np.abs(np.fft.rfft(xc, axis=1)) ** 2
            k = spec.shape[1]
            b = np.array_split(np.arange(k), 3)
            bands = [spec[:, i].sum(1) if len(i) else np.zeros(n) for i in b]
            kur = kurtosis(x, axis=1, fisher=True, nan_policy="omit")
            extra += [np.sqrt((x ** 2).mean(1)), np.nan_to_num(kur), *bands, np.abs(xc).max(1)]
    if extra:
        stacked = np.concatenate([stacked, np.stack(extra, axis=1)], axis=1)
    return np.nan_to_num(stacked).astype(np.float32)

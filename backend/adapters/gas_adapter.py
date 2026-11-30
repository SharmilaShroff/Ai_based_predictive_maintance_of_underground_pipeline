"""Gas pipeline adapter – pre-loads ALL gas model files while `src` resolves to gas pipe/src/.

The preprocessor.joblib AND per-task model files (e.g. fault_rf.joblib) are pickled
with references to gas's `src.features.Preprocessor`, `src.models.ClassifierWrapper`,
etc.  We must load every .joblib file during init() — before water_adapter swaps `src`.
"""
import json
import sys
from pathlib import Path

import joblib

_GAS_ROOT = Path(__file__).resolve().parents[2] / "gas pipe"
_predict_fn = None
_initialized = False


def init():
    """Load ALL gas models eagerly. MUST be called before water_adapter.init()."""
    global _predict_fn, _initialized
    if _initialized:
        return

    gas_root = str(_GAS_ROOT)
    models_dir = _GAS_ROOT / "models"

    # Remove any prior `src` module entries
    for key in list(sys.modules):
        if key == "src" or key.startswith("src."):
            del sys.modules[key]

    # Put gas pipe at front of sys.path
    if gas_root in sys.path:
        sys.path.remove(gas_root)
    sys.path.insert(0, gas_root)

    # Import the predict function and its internal cache
    from src.predict import predict, _load, _CACHE  # noqa: E402
    _predict_fn = predict

    # Force-load the preprocessor (triggers unpickling of src.features.Preprocessor)
    reg, pre, cache = _load(models_dir)

    # Pre-load ALL per-task model files into the predict module's cache
    for jf in sorted(models_dir.glob("*.joblib")):
        if jf.name == "preprocessor.joblib":
            continue
        parts = jf.stem.rsplit("_", 1)  # e.g. "fault_rf" -> ["fault", "rf"]
        if len(parts) == 2:
            task, algo = parts
            cache[(task, algo)] = joblib.load(jf)

    _initialized = True


def predict(input_dict: dict) -> dict:
    """Run prediction on a single row dict. Returns the model's native output dict."""
    if not _initialized:
        init()
    result = _predict_fn(
        input_dict,
        config_path=str(_GAS_ROOT / "config.yaml"),
        models_dir=str(_GAS_ROOT / "models"),
    )
    return result

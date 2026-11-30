"""Water pipeline adapter – imports the existing water predict module unchanged.

NOTE: gas_adapter.init() MUST be called before this adapter's init(), because
both gas and water pickle files reference `src.*` classes. Gas loads first to
unpickle its preprocessor, then we swap `src` to water's.
"""
import sys
from pathlib import Path

_WATER_ROOT = Path(__file__).resolve().parents[2] / "water pipe"
_bundle = None
_predict_fn = None
_safe_predict_fn = None
_initialized = False


def init():
    """Load the water model bundle."""
    global _bundle, _predict_fn, _safe_predict_fn, _initialized
    if _initialized:
        return

    water_root = str(_WATER_ROOT)

    # Save gas `src` modules and remove them so water's `src` can be loaded
    gas_src_modules = {}
    for key in list(sys.modules):
        if key == "src" or key.startswith("src."):
            gas_src_modules[key] = sys.modules.pop(key)

    # Put water pipe at front of sys.path
    if water_root in sys.path:
        sys.path.remove(water_root)
    sys.path.insert(0, water_root)

    from src.predict import load_bundle, predict as _pred, safe_predict  # noqa: E402
    _predict_fn = _pred
    _safe_predict_fn = safe_predict

    _bundle = load_bundle(
        path=_WATER_ROOT / "models" / "model_bundle.joblib",
        config_path=str(_WATER_ROOT / "config.yaml"),
    )

    # Restore gas `src` modules under aliased names so gas adapter continues to work
    # (The gas adapter's _predict_fn already holds a direct reference, so it doesn't
    # need `src` in sys.modules anymore. But for safety, restore them with a prefix.)
    for key, mod in gas_src_modules.items():
        sys.modules[f"gas_{key}"] = mod

    _initialized = True


def predict(input_dict: dict) -> dict:
    """Run prediction on a single row dict. Returns the model's native output dict."""
    if not _initialized:
        init()
    return _safe_predict_fn(
        input_dict,
        bundle=_bundle,
        config_path=str(_WATER_ROOT / "config.yaml"),
    )

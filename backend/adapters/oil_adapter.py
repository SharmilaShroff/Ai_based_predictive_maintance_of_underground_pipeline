"""Oil pipeline adapter – imports the existing run_pipeline_monitoring.predict unchanged."""
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[2]

# The oil predict function lives in run_pipeline_monitoring.py at the code root
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import importlib
_mod = None
_bundle = None

def _get_module():
    global _mod
    if _mod is None:
        _mod = importlib.import_module("run_pipeline_monitoring")
    return _mod

def init():
    """Load the oil model bundle once at startup."""
    global _bundle
    mod = _get_module()
    _bundle = mod.load_model_bundle(
        str(_CODE_ROOT / "oil pipe" / "models" / "oil_pipeline_model_bundle.joblib")
    )
    return _bundle

def predict(input_dict: dict) -> dict:
    """Run prediction on a single row dict.  Returns the model's native output dict."""
    if _bundle is None:
        init()
    mod = _get_module()
    return mod.predict(input_dict, bundle=_bundle)

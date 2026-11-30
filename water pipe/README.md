# Water pipeline fault detection - backend (ML + deep learning)

Predicts **fault type** (normal, corrosion, blockage, leakage, damage) and **pipeline section** (AB, BC, ... taken from
your data) for water supply / distribution pipelines. Backend only; `predict()` returns JSON-safe dicts so FastAPI
(or anything else) can wrap it later. CPU only, no paid services.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # CPU torch: see note below
```
If a pinned version has no wheel for your Python/OS, change that one pin (do not unpin everything).
CPU-only torch: `pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu`

## Run
```bash
python -m src.train --inspect     # 1) load + summary + cleaning log + window count, NO training
python -m src.train               # 2) full run (tune on validation, train, evaluate, thresholds, learning curves)
python -m src.train --reuse-split # reproduce with the exact saved split (reports/split_indices.json)
python -m src.predict --input rows.csv
pytest                            # unit tests (tiny hand-made fixture only)
```
**If `data/` has no real data, training stops and tells you what is missing. Nothing is ever fabricated.**

## Pipeline
1. `data_loader` - CSV/XLSX, column mapping, `source` per file, found/missing column report, inspection summary
   (class counts per fault/section/source, duplicates, timestamp gaps, small classes, dataset-shift warning).
2. `cleaning` - duplicates, declared unit conversion (undeclared suspected mismatch = WARNING), outliers FLAGGED by
   default (water hammer), drift report (correction only if enabled), missing-% report -> `reports/cleaning_log.{json,txt}`.
   Outlier bounds are label-free; imputation is fitted on TRAIN only.
3. `windowing` - per (source, section) series, never across gaps/sections/sources; `last | majority | any_fault`;
   purity threshold flag/drop. No timestamp -> tabular mode (RF/XGB on rows, MLP as deep model).
4. `splitting` - stratified group split by contiguous blocks, then **purge** of any train/val window that shares rows
   with a val/test window. Indices saved; `--reuse-split` reloads.
5. `features` - water-specific: dp, dq, dq%, head-loss per flow^2, velocity, hour/night flag, min night flow, rolling
   mean/std/min/max/slope/last, RMS, kurtosis, FFT bands for vibration/acoustic, pipe info, one-hot material.
6. `train` - RF, XGBoost, deep model (**1D-CNN** over window x features: small, captures local temporal patterns, fast on
   CPU; **MLP** in tabular mode). Tasks: fault, section, and a joint `fault||section`; chooses separate vs joint on
   VALIDATION. Imbalance: class weights + SMOTE (RF/XGB) / random oversampling (deep), TRAIN only. Optuna on validation only.
7. `evaluate` - accuracy, P/R/F1 per class + macro/weighted, confusion matrices, ROC-AUC/PR-AUC, comparison table,
   feature importance, SHAP, learning curves (validation only), cost-aware thresholds.
8. `predict` - validates columns/types/categories, imputes with the saved imputer and reports which values,
   applies saved thresholds, returns `uncertain` + top-2 below `predict.confidence_threshold`, adds model version/timestamp.

## Notes on honesty
* Best model is chosen on validation; test is only reported. Thresholds are tuned on validation only.
* 90% target is checked and reported as measured. >=99% triggers a leakage warning.
* `section` is NOT used as an input feature (predict() does not need it); the section model must infer it from signals.
* Time-series `predict()` expects >= `window_size` consecutive rows of ONE section and returns one prediction.
* The unit tests use a tiny hand-made fixture (`tests/fixtures.py`). It is not training data, is never written to
  `data/`, and never appears in any metric.

## Outputs
`models/model_bundle.joblib`; `reports/`: cleaning_log, data_summary, split_indices, run_log, metrics.json,
comparison_table, confusion matrices, feature_importance_*, shap_*, threshold_tradeoff.csv,
precision_recall_curves.png, learning_curves.{png,csv}, final_report.md.

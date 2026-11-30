# Gas Pipeline Fault Detection - backend ML pipeline

Predicts **fault type** (`normal, atmospheric_corrosion, blockage, leakage, damage`) and **pipeline section**
(AB, BC, ... taken from your data) with Random Forest, XGBoost and a small 1D-CNN (MLP for static data).
Backend only. **No synthetic data is ever generated or downloaded.**

## Setup
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# CPU-only torch (smaller download):
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
```

## Run (from the project root)
```bash
python -m src.train --stage inspect   # 1) data summary only  -> reports/data_summary.txt
python -m src.train --stage clean     # 2) cleaning log only  -> reports/cleaning_log.txt
python -m src.train                   # 3) window, train, evaluate, learning curves, thresholds, report
python -m src.train --reuse-split     # reproduce the exact saved split (reports/split_indices.json)
python -m src.predict my_rows.csv     # JSON prediction(s)
pytest                                # unit tests (tiny in-test fixture, NOT training data)
```
With only `data/README.md` + `data/template.csv`, `python -m src.train` stops with exit code 2 and tells you
what is missing.

## What to configure (`config.yaml`)
Column mapping, **units** (per column/file) and `units.flow_basis`, outlier/drift options, window size / stride /
label strategy / purity / max gap, split method, SMOTE, tuning budget (`tuning.n_trials`), target recall,
alarm classes, `predict.confidence_threshold`, seeds.

## Design notes
* **Leakage control:** the split is made on *rows* first (`run_blocks`: contiguous same-label blocks assigned
  stratified by label; or chronological / group / stratified for static data). Windows are built *inside*
  each partition and never bridge rows that are not consecutive, so no window or row is in two partitions.
  Imputer, scaler and outlier bounds are fitted on TRAIN only; SMOTE touches TRAIN only; Optuna tunes on
  VALIDATION only; thresholds are chosen on VALIDATION only.
* **Deep model:** 1D-CNN (cheap on CPU, good for short sensor windows). Imbalance: weighted loss (SMOTE is
  used for RF/XGBoost). Static data (no timestamp): windowing is skipped and an MLP is used.
* **Tasks:** `fault`, `section`, and a `joint` (fault|section) model; the final report compares separate vs joint.
* **Predict:** per-stream most-recent window (time series) or per-row (static). Returns `uncertain` + top-2
  when confidence is below the configured threshold; the cost-aware alarm thresholds
  (leakage/blockage/damage) take priority so a possible fault is never hidden behind `uncertain`.
  Clear errors for missing columns, non-numeric values and unseen categories; imputed columns are listed.
* **Honesty:** results `>= 99%` trigger a leakage warning. The 90% target is reported as met / not met.

## Known caveats (read before trusting numbers)
* **Section task shortcut:** pipe age, diameter, wall thickness and material are usually constant per section,
  so the model can identify the section from those static columns instead of the fault location.
* **Dataset shift:** if different faults come from different files, a model can learn the file (`source`).
  `source` is excluded from features and a source-separability probe is printed, but this cannot be fixed by code.
* Duplicate-row removal can delete legitimately identical readings in data with no timestamp.
* Gauge vs absolute pressure is not converted.
* Drift correction (if enabled) fits its trend on the whole normal series.
* **Tests:** the fixture inside `tests/` is for code checks only; it is never written to `data/`.

## Layout
`src/{data_loader,cleaning,windowing,splitting,features,models,evaluate,train,predict}.py`, `tests/`, `data/`,
`models/` (joblib bundles, `registry.json`), `reports/` (metrics, comparison table, confusion matrices, plots,
cleaning_log, split_indices, run_log, learning_curves, final_report.md).

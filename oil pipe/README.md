# Oil pipeline fault detection - backend ML pipeline

Predicts **fault type** (normal, atmospheric_corrosion, blockage, leakage, damage) and the **pipeline section**
(AB, BC, ... read from your data) from sensor/environment readings. Backend only: no UI. Trains on a laptop CPU.

**No synthetic data is ever generated or downloaded.** With only `data/template.csv` present, `python -m src.train`
stops and tells you what is missing.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu    # CPU build first
pip install -r requirements.txt
```
Run everything from the project root (`python -m src.train` works because of `pyproject.toml`).

## Workflow
1. Put your real `.csv` / `.xlsx` files in `data/` (see `data/README.md`). Map column names / declare units in `config.yaml`.
2. **Inspect first (no training):** `python -m src.train --inspect`
   -> `reports/data_summary.txt|json` (shape, columns found/missing, class counts per fault and section, missing %,
   timestamp gaps, small classes, dataset-shift signals) and `reports/cleaning_log.txt|json`.
3. **Train everything:** `python -m src.train`
   (options: `--reuse-split`, `--trials N`, `--no-learning-curves`, `--config other.yaml`)
4. **Predict:** `python -m src.predict --input rows.csv`, or in Python:
   ```python
   from src.predict import predict
   predict(df_or_dict)   # -> {"fault_type", "section", "probabilities", "uncertain_tasks", "top2_candidates", "imputed_values", "model_version", "run_timestamp", ...}
   ```
   Invalid input returns `{"status": "error", "error": {"type": "missing_columns|wrong_dtype|unseen_category|insufficient_rows|...", "message": ...}}`
   (use `raise_errors=True` to raise `PredictionInputError` instead). Time-series models need >= `window_size`
   consecutive rows with timestamps; the last window is classified.
5. **Tests:** `pytest`

## What it does
| Stage | Where | Notes |
|---|---|---|
| Load / map / merge | `src/data_loader.py` | CSV+XLSX, `source` column added, missing columns reported |
| Cleaning | `src/cleaning.py` | duplicates, declared unit conversion (+warning on undeclared mismatches), outlier clip/flag (bounds from TRAIN), drift report (+optional correction), missing-% report, imputation on TRAIN only. Everything in `reports/cleaning_log.*` |
| Split | `src/splitting.py` | Time series: contiguous **blocks** per (source, section) are assigned to train/val/test, stratified by label, and windows are built *inside* a split, so windows never overlap across splits. Static data: stratified rows. Saved to `reports/split_indices.json` |
| Windowing | `src/windowing.py` | `window_size`, `stride`, `label_strategy` (last/majority/any_fault), purity threshold, `max_gap_seconds`; never across sections/sources/blocks/gaps |
| Features | `src/features.py` | pressure drop, flow imbalance, corrosion exposure, wall-loss rate; window mean/std/min/max/slope/RMS/kurtosis, FFT bands (vibration, acoustic), blockage signal |
| Models | `src/models.py` | Random Forest, XGBoost, 1D-CNN (windows) or MLP (static). Class weights + SMOTE on TRAIN only. Optuna tuned on VALIDATION |
| Evaluation | `src/evaluate.py` | accuracy, P/R/F1 per class + macro/weighted, confusion matrices, ROC/PR-AUC, comparison table, importance, SHAP, learning curves, thresholds |

Fault type and section are two separate models per algorithm (simple, and each can be compared). The best algorithm per
task is chosen by **validation** macro-F1 and saved in `models/`.

**Cost-aware thresholds:** for leakage/blockage/damage a per-class probability threshold is tuned on validation to reach
`thresholds.target_recall` (default 0.95), saved in `models/bundle.joblib`, and applied by `predict.py`. Test-set recall,
precision, per-class false-positive rate, false-alarm rate on normal operation, `reports/threshold_tradeoff.csv`, `reports/pr_curves.png`.

**Learning curves:** RF/XGBoost/deep trained on 10-100% of TRAIN (repeats with different seeds), scored on VAL ->
`reports/learning_curves.png|csv`, interpretation in `reports/final_report.md`.

## Outputs
`reports/`: data_summary, cleaning_log, split_indices.json, run_log.json (timestamp, seeds, config, library versions,
file hashes, row counts, best hyperparameters, metrics), metrics.json, comparison_table, confusion matrices, feature
importance, shap_summary, learning curves, threshold tables, **final_report.md**. `models/`: saved models, preprocessor
(imputer, categories, outlier bounds), classes, thresholds.

## Honest-results rules built in
- A warning is written if any result is >= 99% (usual sign of leakage, duplicates or source-file recognition).
- Dataset-shift warnings: labels that exist in only one source file; source predictable from sensor values.
- The 90% target is reported as MET / NOT met with the true numbers; nothing is tuned on the test set.
- Thresholds, hyperparameters and model choice use validation data only.

## Known limits
- Outlier clipping can flatten genuine fault spikes: use `cleaning.outliers.action: flag` if that matters for your data.
- Thresholds tuned on few validation positives are noisy (flagged in the report).
- Section can only be predicted if sensors carry location information; check the section confusion matrix.
- Windows split by blocks: neighbouring blocks in different splits are still correlated in time (small optimistic bias).

## Test fixtures
`tests/fixtures.py` builds tiny hand-made tables **only inside tests** (pytest `tmp_path`). They are NOT training data,
are never written to `data/`, never used by `src.train` on your data, and never appear in any reported metric.

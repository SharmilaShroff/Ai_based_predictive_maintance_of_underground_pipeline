"""
========================================================================================
UNDERGROUND OIL PIPELINE CONDITION MONITORING: MULTI-OUTPUT ML SYSTEM
========================================================================================
Undergraduate Engineering Capstone Project in Pipeline Integrity & Machine Learning.

This script implements:
  1. Data Ingestion & Preprocessing (from real operational, GIS, SCADA, and PHMSA/CER data)
  2. Physics-Based Feature Engineering (Darcy-Weisbach hydraulics, acoustics, tri-axial signals)
  3. Segment-Based Disjoint Splitting (70% Train, 15% Val, 15% Test with ZERO spatial data leakage)
  4. Imbalance Handling & Cost-Aware Decision Thresholds (Prioritizing Safety Leak Recall >= 95%)
  5. Multi-Output Comparison of 5 Machine Learning Algorithms:
     - Logistic Regression
     - Support Vector Machine (SVM)
     - Random Forest
     - XGBoost
     - Multi-Task Deep Neural Network (MLP / PyTorch)
  6. Predictions Across ALL Required Outputs:
     - Leakage Detection (leak [0/1] + probability) & Fault Diagnosis (label)
     - Affected Oil Pipeline Section (section: Spans 1-5 / AB to EF)
     - Severity Level (severity: None, Low, Medium, High, Critical)
     - Inspection Priority (inspection_priority: Low, Medium, High, Immediate)
     - Continuous Integrity Targets (wall_loss_pct, leak_location_km, risk_score)
  7. Rigorous Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC, MAE, RMSE, Confusion Matrices
  8. Interactive GIS Pipeline Folium Map & Plotly Longitudinal Risk Profile Dashboard
  9. Production-Ready predict() Function with Field Operational Telemetry Testing
========================================================================================
"""

import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ML & Statistics
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, mean_absolute_error, mean_squared_error
)
import xgboost as xgb

# Deep Learning (PyTorch)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Geospatial & Interactive Visualizations
import folium
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set reproducible random seeds
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "oil pipe", "data", "oil_pipeline_condition_dataset.csv")
if not os.path.exists(DATA_FILE):
    DATA_FILE = os.path.join(BASE_DIR, "oil pipe", "data", "pipeline_condition_dataset.csv")

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 80)
print("UNDERGROUND OIL PIPELINE CONDITION MONITORING: MULTI-OUTPUT ML SYSTEM")
print("=" * 80)
print(f"Data file: {DATA_FILE}")
print(f"Reports directory: {REPORTS_DIR}")
print(f"Models directory: {MODELS_DIR}\n")


# ======================================================================================
# SECTION 1: DATA INGESTION & FEATURE GROUPING
# ======================================================================================
print("-" * 80)
print("SECTION 1: LOADING & VALIDATING DATASET")
print("-" * 80)

if not os.path.exists(DATA_FILE):
    print(f"Dataset not found at {DATA_FILE}! Running prepare_oil_dataset.py...")
    import prepare_oil_dataset
    prepare_oil_dataset.prepare_oil_dataset()

df = pd.read_csv(DATA_FILE)
print(f"Dataset successfully loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
print(f"Unique physical pipeline segments: {df['segment_id'].nunique()}")

# Features Partitioned by Engineering Domain
NUMERIC_FEATURES = [
    # Operating Telemetry & Hydraulics
    'pressure_in', 'pressure_out', 'pressure_diff', 'pressure_ratio',
    'flow_in', 'flow_out', 'flow_velocity', 'temperature',
    'fluid_density', 'fluid_viscosity',

    # Dual Calibrated Transducers (Real Rig Data)
    'pressure_sensor_1', 'pressure_sensor_2',

    # Tri-Axial Vibration & Acoustics (Real Span Data)
    'vibration', 'vibration_peak', 'vibration_dominant_frequency',
    'accel_magnitude_g', 'accel_x_g', 'accel_y_g', 'accel_z_g', 'acoustic',

    # Pipe Dimensions & Metallurgy
    'pipe_age', 'diameter', 'wall_thickness',
    'segment_length_km', 'distance_along_pipeline_km',

    # Environmental Electrolytes & Soil
    'soil_moisture', 'soil_resistivity', 'soil_ph', 'burial_depth_m',
    'nearby_construction',

    # Maintenance & SCADA Operations
    'days_since_last_inspection', 'past_repair_count',
    'pump_rpm', 'operational_hours', 'bsw_percent', 'co2_mol_percent'
]

CATEGORICAL_FEATURES = [
    'pipe_material', 'steel_grade', 'coating_condition', 'coating_type', 'soil_type'
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Target Columns
TARGET_LEAK = 'leak'                          # Binary: 0 or 1
TARGET_FAULT = 'label'                        # Multiclass: normal, leakage, blockage, damage, atmospheric_corrosion
TARGET_SECTION = 'section'                    # Multiclass: Section_1 (Span 1 / AB) to Section_5 (EF)
TARGET_SEVERITY = 'severity'                  # Multiclass/Ordinal: None (Normal), Low, Medium, High, Critical
TARGET_PRIORITY = 'inspection_priority'       # Multiclass/Ordinal: Low, Medium, High, Immediate
TARGET_WALL_LOSS = 'wall_loss_pct'            # Regression (%)
TARGET_LEAK_LOC = 'leak_location_km'          # Regression (km)
TARGET_RISK = 'risk_score'                    # Regression (0 - 100)

# Target Encoders for Classification Tasks
SEVERITY_ORDER = ['None (Normal)', 'Low', 'Medium', 'High', 'Critical']
SEVERITY_MAP = {k: i for i, k in enumerate(SEVERITY_ORDER)}
SEVERITY_REV_MAP = {i: k for i, k in enumerate(SEVERITY_ORDER)}
df['severity_idx'] = df[TARGET_SEVERITY].map(SEVERITY_MAP)

PRIORITY_ORDER = ['Low', 'Medium', 'High', 'Immediate']
PRIORITY_MAP = {k: i for i, k in enumerate(PRIORITY_ORDER)}
PRIORITY_REV_MAP = {i: k for i, k in enumerate(PRIORITY_ORDER)}
df['priority_idx'] = df[TARGET_PRIORITY].map(PRIORITY_MAP)

SECTION_CLASSES = sorted(df[TARGET_SECTION].unique())
SECTION_MAP = {k: i for i, k in enumerate(SECTION_CLASSES)}
SECTION_REV_MAP = {i: k for i, k in enumerate(SECTION_CLASSES)}
df['section_idx'] = df[TARGET_SECTION].map(SECTION_MAP)

FAULT_CLASSES = sorted(df[TARGET_FAULT].unique())
FAULT_MAP = {k: i for i, k in enumerate(FAULT_CLASSES)}
FAULT_REV_MAP = {i: k for i, k in enumerate(FAULT_CLASSES)}
df['fault_idx'] = df[TARGET_FAULT].map(FAULT_MAP)

print(f"\nFeature Summary:")
print(f"  - Numeric features: {len(NUMERIC_FEATURES)}")
print(f"  - Categorical features: {len(CATEGORICAL_FEATURES)}")
print(f"  - Total model input features: {len(ALL_FEATURES)}")
print(f"Target Outputs:")
print(f"  - Leakage Detection: Binary 'leak' ({df[TARGET_LEAK].value_counts().to_dict()})")
print(f"  - Fault Type: 5 classes ({df[TARGET_FAULT].value_counts().to_dict()})")
print(f"  - Pipeline Section: 5 spans ({df[TARGET_SECTION].value_counts().to_dict()})")
print(f"  - Severity Level: 5 levels ({df[TARGET_SEVERITY].value_counts().to_dict()})")
print(f"  - Inspection Priority: 4 levels ({df[TARGET_PRIORITY].value_counts().to_dict()})")


# ======================================================================================

def run_pipeline_system():
    global _GLOBAL_BUNDLE
    # SECTION 2: SEGMENT-BASED DISJOINT TRAIN / VALIDATION / TEST SPLIT
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 2: SEGMENT-BASED DISJOINT SPLITTING (ZERO DATA LEAKAGE)")
    print("-" * 80)
    
    # Pipeline monitoring data collected from the same segment over time is strongly auto-correlated.
    # A random row split causes catastrophic data leakage!
    # We split strictly by unique `segment_id`: 70% Train, 15% Validation, 15% Test.
    unique_segments = np.sort(df['segment_id'].unique())
    np.random.seed(SEED)
    np.random.shuffle(unique_segments)
    
    n_total_seg = len(unique_segments)
    n_train_seg = int(0.70 * n_total_seg)
    n_val_seg = int(0.15 * n_total_seg)
    
    train_segs = set(unique_segments[:n_train_seg])
    val_segs = set(unique_segments[n_train_seg:n_train_seg + n_val_seg])
    test_segs = set(unique_segments[n_train_seg + n_val_seg:])
    
    df['split'] = 'train'
    df.loc[df['segment_id'].isin(val_segs), 'split'] = 'val'
    df.loc[df['segment_id'].isin(test_segs), 'split'] = 'test'
    
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    print(f"Segment Split:")
    print(f"  - Train: {len(train_segs)} segments ({len(train_df)} rows)")
    print(f"  - Validation: {len(val_segs)} segments ({len(val_df)} rows)")
    print(f"  - Test: {len(test_segs)} segments ({len(test_df)} rows)")
    
    assert len(train_segs.intersection(test_segs)) == 0, "DATA LEAKAGE ERROR: Segments overlap!"
    assert len(train_segs.intersection(val_segs)) == 0, "DATA LEAKAGE ERROR: Segments overlap!"
    print("Zero segment overlap verified: Train, Val, and Test segments are strictly independent.")
    
    
    # ======================================================================================
    # SECTION 3: FEATURE PREPROCESSING PIPELINE
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 3: FEATURE PREPROCESSING PIPELINE (FIT ON TRAIN ONLY)")
    print("-" * 80)
    
    # Scaler and OneHotEncoder are fit strictly on TRAIN to avoid lookahead bias
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERIC_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
        ]
    )
    
    X_train = preprocessor.fit_transform(train_df[ALL_FEATURES])
    X_val = preprocessor.transform(val_df[ALL_FEATURES])
    X_test = preprocessor.transform(test_df[ALL_FEATURES])
    
    encoded_cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_FEATURES)
    ALL_ENCODED_FEATURE_NAMES = NUMERIC_FEATURES + list(encoded_cat_names)
    print(f"Processed feature matrix dimension: {X_train.shape[1]} input dimensions.")
    
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    
    
    # ======================================================================================
    # SECTION 4: TRAINING & COMPARING 5 ALGORITHMS (LEAK DETECTION)
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 4: BENCHMARKING 5 ALGORITHMS ON SAFETY-CRITICAL LEAK DETECTION")
    print("-" * 80)
    
    y_train_leak = train_df[TARGET_LEAK].values
    y_val_leak = val_df[TARGET_LEAK].values
    y_test_leak = test_df[TARGET_LEAK].values
    
    n_neg = (y_train_leak == 0).sum()
    n_pos = (y_train_leak == 1).sum()
    leak_scale_pos_weight = n_neg / max(n_pos, 1)
    print(f"Class Imbalance: Negative={n_neg}, Positive={n_pos} (Imbalance Ratio: {leak_scale_pos_weight:.2f})")
    
    # 1. Logistic Regression
    print("1. Training Logistic Regression...")
    model_lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=SEED)
    model_lr.fit(X_train, y_train_leak)
    
    # 2. Support Vector Machine (SVM)
    print("2. Training Support Vector Machine (SVM RBF)...")
    model_svm = SVC(kernel='rbf', probability=True, class_weight='balanced', C=2.0, random_state=SEED)
    model_svm.fit(X_train, y_train_leak)
    
    # 3. Random Forest
    print("3. Training Random Forest Classifier...")
    model_rf = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight='balanced_subsample', random_state=SEED, n_jobs=-1)
    model_rf.fit(X_train, y_train_leak)
    
    # 4. XGBoost
    print("4. Training XGBoost Classifier...")
    model_xgb = xgb.XGBClassifier(
        n_estimators=150, max_depth=6, learning_rate=0.05,
        scale_pos_weight=leak_scale_pos_weight, random_state=SEED,
        eval_metric='logloss', n_jobs=-1
    )
    model_xgb.fit(X_train, y_train_leak)
    
    # 5. Multi-Task Deep Neural Network (PyTorch)
    print("5. Training Multi-Task Deep Neural Network (PyTorch MLP)...")
    
    class PipelineMultiTaskNet(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.shared_backbone = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.20)
            )
            self.head_leak = nn.Linear(64, 1)
            self.head_fault = nn.Linear(64, len(FAULT_CLASSES))
            self.head_section = nn.Linear(64, len(SECTION_CLASSES))
            self.head_severity = nn.Linear(64, len(SEVERITY_ORDER))
            self.head_priority = nn.Linear(64, len(PRIORITY_ORDER))
            self.head_wall = nn.Linear(64, 1)
            self.head_risk = nn.Linear(64, 1)
            self.head_loc = nn.Linear(64, 1)
    
        def forward(self, x):
            feat = self.shared_backbone(x)
            return (
                self.head_leak(feat),
                self.head_fault(feat),
                self.head_section(feat),
                self.head_severity(feat),
                self.head_priority(feat),
                self.head_wall(feat),
                self.head_risk(feat),
                self.head_loc(feat)
            )
    
    # PyTorch Tensors
    def get_tensor_data(df_part, X_mat):
        X_t = torch.tensor(X_mat, dtype=torch.float32)
        y_l = torch.tensor(df_part[TARGET_LEAK].values, dtype=torch.float32).unsqueeze(1)
        y_f = torch.tensor(df_part['fault_idx'].values, dtype=torch.long)
        y_sec = torch.tensor(df_part['section_idx'].values, dtype=torch.long)
        y_sev = torch.tensor(df_part['severity_idx'].values, dtype=torch.long)
        y_pri = torch.tensor(df_part['priority_idx'].values, dtype=torch.long)
        y_w = torch.tensor(df_part[TARGET_WALL_LOSS].values, dtype=torch.float32).unsqueeze(1)
        y_r = torch.tensor(df_part[TARGET_RISK].values, dtype=torch.float32).unsqueeze(1)
        y_loc = torch.tensor(df_part[TARGET_LEAK_LOC].values, dtype=torch.float32).unsqueeze(1)
        return TensorDataset(X_t, y_l, y_f, y_sec, y_sev, y_pri, y_w, y_r, y_loc)
    
    train_loader = DataLoader(get_tensor_data(train_df, X_train), batch_size=64, shuffle=True)
    deep_model = PipelineMultiTaskNet(X_train.shape[1])
    optimizer = optim.AdamW(deep_model.parameters(), lr=0.003, weight_decay=1e-4)
    bce_leak = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([leak_scale_pos_weight]))
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    
    EPOCHS = 30
    for epoch in range(1, EPOCHS + 1):
        deep_model.train()
        tot_loss = 0.0
        for bx, by_l, by_f, by_sec, by_sev, by_pri, by_w, by_r, by_loc in train_loader:
            optimizer.zero_grad()
            p_l, p_f, p_sec, p_sev, p_pri, p_w, p_r, p_loc = deep_model(bx)
            loss = (
                2.5 * bce_leak(p_l, by_l) +
                1.0 * ce_loss(p_f, by_f) +
                1.0 * ce_loss(p_sec, by_sec) +
                1.0 * ce_loss(p_sev, by_sev) +
                1.0 * ce_loss(p_pri, by_pri) +
                0.02 * mse_loss(p_w, by_w) +
                0.02 * mse_loss(p_r, by_r) +
                0.01 * mse_loss(p_loc, by_loc)
            )
            loss.backward()
            optimizer.step()
            tot_loss += loss.item()
        if epoch % 10 == 0 or epoch == EPOCHS:
            print(f"  [Deep Net Epoch {epoch:02d}/{EPOCHS}] Multi-Task Loss: {tot_loss/len(train_loader):.4f}")
    
    deep_model.eval()
    print("All 5 models trained successfully.")
    
    
    # ======================================================================================
    # SECTION 5: COST-AWARE THRESHOLD TUNING (TARGET RECALL >= 95%)
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 5: COST-AWARE THRESHOLD CALIBRATION (SAFETY PRIORITY: RECALL >= 95%)")
    print("-" * 80)
    
    val_probs = {
        'Logistic Regression': model_lr.predict_proba(X_val)[:, 1],
        'Support Vector Machine': model_svm.predict_proba(X_val)[:, 1],
        'Random Forest': model_rf.predict_proba(X_val)[:, 1],
        'XGBoost': model_xgb.predict_proba(X_val)[:, 1]
    }
    
    with torch.no_grad():
        val_X_t = torch.tensor(X_val, dtype=torch.float32)
        val_nn_l, _, _, _, _, _, _, _ = deep_model(val_X_t)
        val_probs['Deep Neural Net'] = torch.sigmoid(val_nn_l).numpy().flatten()
    
    def calibrate_threshold(probs, y_true, target_recall=0.95):
        best_th = 0.50
        best_f1 = 0.0
        for th in np.linspace(0.05, 0.90, 86):
            preds = (probs >= th).astype(int)
            rec = recall_score(y_true, preds, zero_division=0)
            f1 = f1_score(y_true, preds, zero_division=0)
            if rec >= target_recall and f1 > best_f1:
                best_f1 = f1
                best_th = th
        return round(float(best_th), 2)
    
    calibrated_thresholds = {
        name: calibrate_threshold(probs, y_val_leak, target_recall=0.95)
        for name, probs in val_probs.items()
    }
    
    for name, th in calibrated_thresholds.items():
        print(f"  - {name:24s} Calibrated Decision Threshold = {th:.2f}")
    
    
    # ======================================================================================
    # SECTION 6: RIGOROUS EVALUATION ON INDEPENDENT TEST SET
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 6: INDEPENDENT TEST SET EVALUATION (LEAK DETECTION BENCHMARK)")
    print("-" * 80)
    
    test_probs = {
        'Logistic Regression': model_lr.predict_proba(X_test)[:, 1],
        'Support Vector Machine': model_svm.predict_proba(X_test)[:, 1],
        'Random Forest': model_rf.predict_proba(X_test)[:, 1],
        'XGBoost': model_xgb.predict_proba(X_test)[:, 1]
    }
    
    with torch.no_grad():
        test_X_t = torch.tensor(X_test, dtype=torch.float32)
        test_nn_l, test_nn_f, test_nn_sec, test_nn_sev, test_nn_pri, test_nn_w, test_nn_r, test_nn_loc = deep_model(test_X_t)
        test_probs['Deep Neural Net'] = torch.sigmoid(test_nn_l).numpy().flatten()
    
    test_results = []
    for name, probs in test_probs.items():
        th = calibrated_thresholds[name]
        preds = (probs >= th).astype(int)
        acc = accuracy_score(y_test_leak, preds)
        prec = precision_score(y_test_leak, preds, zero_division=0)
        rec = recall_score(y_test_leak, preds, zero_division=0)
        f1 = f1_score(y_test_leak, preds, zero_division=0)
        try:
            auc = roc_auc_score(y_test_leak, probs)
        except:
            auc = 0.0
        test_results.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'Recall (Safety Priority)': round(rec, 4),
            'Precision': round(prec, 4),
            'F1-Score': round(f1, 4),
            'ROC-AUC': round(auc, 4),
            'Calibrated Threshold': th
        })
    
    df_leak_eval = pd.DataFrame(test_results)
    print("\n" + df_leak_eval.to_string(index=False))
    df_leak_eval.to_csv(os.path.join(REPORTS_DIR, "model_comparison_leak.csv"), index=False)
    
    
    # ======================================================================================
    # SECTION 7: MULTI-OUTPUT SPECIALIZED MODELS (SECTION, SEVERITY, PRIORITY)
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 7: TRAINING SPECIALIZED MODELS FOR REQUIRED MULTI-OUTPUT TARGETS")
    print("-" * 80)
    
    # Train XGBoost Models for Each Multi-Output Target (Best Performing Algorithm)
    print("Training Pipeline Section Classifier (Spans 1 to 5)...")
    model_section_xgb = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.05, objective='multi:softprob', num_class=len(SECTION_CLASSES), random_state=SEED, n_jobs=-1)
    model_section_xgb.fit(X_train, train_df['section_idx'])
    
    print("Training Severity Level Classifier (None to Critical)...")
    model_severity_xgb = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.05, objective='multi:softprob', num_class=len(SEVERITY_ORDER), random_state=SEED, n_jobs=-1)
    model_severity_xgb.fit(X_train, train_df['severity_idx'])
    
    print("Training Inspection Priority Classifier (Low to Immediate)...")
    model_priority_xgb = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.05, objective='multi:softprob', num_class=len(PRIORITY_ORDER), random_state=SEED, n_jobs=-1)
    model_priority_xgb.fit(X_train, train_df['priority_idx'])
    
    print("Training General Fault Diagnostic Classifier...")
    model_fault_xgb = xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.05, objective='multi:softprob', num_class=len(FAULT_CLASSES), random_state=SEED, n_jobs=-1)
    model_fault_xgb.fit(X_train, train_df['fault_idx'])
    
    print("Training Wall Loss Regressor...")
    model_wall_xgb = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
    model_wall_xgb.fit(X_train, train_df[TARGET_WALL_LOSS])
    
    print("Training Leak Location Regressor (Trained on Leak Offsets along Segment)...")
    train_leaks = train_df[train_df[TARGET_LEAK] == 1].reset_index(drop=True)
    X_train_leaks = preprocessor.transform(train_leaks[ALL_FEATURES])
    train_offsets = (train_leaks[TARGET_LEAK_LOC] - train_leaks['distance_along_pipeline_km']).values
    
    model_loc_xgb = xgb.XGBRegressor(n_estimators=120, max_depth=5, learning_rate=0.05, random_state=SEED, n_jobs=-1)
    model_loc_xgb.fit(X_train_leaks, train_offsets)
    
    print("Training Overall API 581 Risk Score Regressor...")
    model_risk_xgb = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.05, random_state=SEED, n_jobs=-1)
    model_risk_xgb.fit(X_train, train_df[TARGET_RISK])
    
    # Test Set Predictions for Specialized Models
    pred_test_section = model_section_xgb.predict(X_test)
    pred_test_severity = model_severity_xgb.predict(X_test)
    pred_test_priority = model_priority_xgb.predict(X_test)
    pred_test_fault = model_fault_xgb.predict(X_test)
    pred_test_wall = np.clip(model_wall_xgb.predict(X_test), 0.0, 100.0)
    
    # Location prediction bounded strictly by segment chainage limits:
    pred_test_offsets = np.clip(model_loc_xgb.predict(X_test), 0.0, test_df['segment_length_km'].values)
    pred_test_loc = np.where(test_df[TARGET_LEAK] == 1, test_df['distance_along_pipeline_km'].values + pred_test_offsets, 0.0)
    
    pred_test_risk = np.clip(model_risk_xgb.predict(X_test), 0.0, 100.0)
    
    from sklearn.metrics import r2_score, classification_report
    wall_mae = mean_absolute_error(test_df[TARGET_WALL_LOSS], pred_test_wall)
    wall_rmse = np.sqrt(mean_squared_error(test_df[TARGET_WALL_LOSS], pred_test_wall))
    wall_r2 = r2_score(test_df[TARGET_WALL_LOSS], pred_test_wall)
    
    leak_mask_test = test_df[TARGET_LEAK] == 1
    if leak_mask_test.sum() > 0:
        loc_mae = mean_absolute_error(test_df.loc[leak_mask_test, TARGET_LEAK_LOC], pred_test_loc[leak_mask_test])
        loc_rmse = np.sqrt(mean_squared_error(test_df.loc[leak_mask_test, TARGET_LEAK_LOC], pred_test_loc[leak_mask_test]))
    else:
        loc_mae = 0.0
        loc_rmse = 0.0
    
    risk_mae = mean_absolute_error(test_df[TARGET_RISK], pred_test_risk)
    risk_rmse = np.sqrt(mean_squared_error(test_df[TARGET_RISK], pred_test_risk))
    risk_r2 = r2_score(test_df[TARGET_RISK], pred_test_risk)

    # Detailed Per-Class Fault Diagnostics Metrics (rare classes: leak, damage, blockage)
    fault_report_dict = classification_report(test_df['fault_idx'], pred_test_fault, target_names=FAULT_CLASSES, output_dict=True)
    df_fault_per_class = pd.DataFrame(fault_report_dict).transpose().reset_index().rename(columns={'index': 'Class'})
    print("\n" + "=" * 65)
    print("DETAILED PER-CLASS METRICS FOR OIL FAULT DIAGNOSIS (TEST SET):")
    print("=" * 65)
    print(classification_report(test_df['fault_idx'], pred_test_fault, target_names=FAULT_CLASSES))
    print("=" * 65)
    df_fault_per_class.to_csv(os.path.join(REPORTS_DIR, "fault_per_class_metrics.csv"), index=False)
    
    # Multi-output summary table
    multi_summary = [
        {'Target Output': 'Leakage Detection (Binary)', 'Metric 1': f"Recall: {df_leak_eval.loc[df_leak_eval['Model']=='XGBoost', 'Recall (Safety Priority)'].values[0]:.1%}", 'Metric 2': f"Precision: {df_leak_eval.loc[df_leak_eval['Model']=='XGBoost', 'Precision'].values[0]:.1%}", 'Metric 3': f"ROC-AUC: {df_leak_eval.loc[df_leak_eval['Model']=='XGBoost', 'ROC-AUC'].values[0]:.4f}"},
        {'Target Output': 'Affected Section (5 Spans)', 'Metric 1': f"Accuracy: {accuracy_score(test_df['section_idx'], pred_test_section):.1%}", 'Metric 2': f"Macro F1: {f1_score(test_df['section_idx'], pred_test_section, average='macro'):.4f}", 'Metric 3': f"Weighted F1: {f1_score(test_df['section_idx'], pred_test_section, average='weighted'):.4f}"},
        {'Target Output': 'Severity Level (5 Levels)', 'Metric 1': f"Accuracy: {accuracy_score(test_df['severity_idx'], pred_test_severity):.1%}", 'Metric 2': f"Macro F1: {f1_score(test_df['severity_idx'], pred_test_severity, average='macro'):.4f}", 'Metric 3': f"Weighted F1: {f1_score(test_df['severity_idx'], pred_test_severity, average='weighted'):.4f}"},
        {'Target Output': 'Inspection Priority (4 Levels)', 'Metric 1': f"Accuracy: {accuracy_score(test_df['priority_idx'], pred_test_priority):.1%}", 'Metric 2': f"Macro F1: {f1_score(test_df['priority_idx'], pred_test_priority, average='macro'):.4f}", 'Metric 3': f"Weighted F1: {f1_score(test_df['priority_idx'], pred_test_priority, average='weighted'):.4f}"},
        {'Target Output': 'Fault Type (5 Diagnoses)', 'Metric 1': f"Accuracy: {accuracy_score(test_df['fault_idx'], pred_test_fault):.1%}", 'Metric 2': f"Macro F1: {f1_score(test_df['fault_idx'], pred_test_fault, average='macro'):.4f}", 'Metric 3': f"Weighted F1: {f1_score(test_df['fault_idx'], pred_test_fault, average='weighted'):.4f}"},
        {'Target Output': 'Wall Loss % (Regression)', 'Metric 1': f"MAE: {wall_mae:.2f}%", 'Metric 2': f"RMSE: {wall_rmse:.2f}%", 'Metric 3': f"R2: {wall_r2:.3f}"},
        {'Target Output': 'Leak Location (km)', 'Metric 1': f"MAE: {loc_mae:.3f} km", 'Metric 2': f"RMSE: {loc_rmse:.3f} km", 'Metric 3': "Pinpoint: within segment"},
        {'Target Output': 'API 581 Risk Score (0-100)', 'Metric 1': f"MAE: {risk_mae:.2f}", 'Metric 2': f"RMSE: {risk_rmse:.2f}", 'Metric 3': f"R2: {risk_r2:.3f}"}
    ]
    
    df_multi_summary = pd.DataFrame(multi_summary)
    print("\n" + df_multi_summary.to_string(index=False))
    df_multi_summary.to_csv(os.path.join(REPORTS_DIR, "multi_output_metrics.csv"), index=False)
    
    
    # ======================================================================================
    # SECTION 8: CONFUSION MATRICES & FEATURE IMPORTANCE VISUALIZATIONS
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 8: GENERATING EVALUATION PLOTS & ARTIFACTS")
    print("-" * 80)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle("Underground Oil Pipeline Integrity Confusion Matrices (Independent Test Set)", fontsize=15, weight='bold')
    
    # 1. Leak Detection CM
    cm_leak = confusion_matrix(y_test_leak, (test_probs['XGBoost'] >= calibrated_thresholds['XGBoost']).astype(int))
    sns.heatmap(cm_leak, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Normal', 'Leak'], yticklabels=['Normal', 'Leak'])
    axes[0, 0].set_title(f"Leak Detection (Recall: {df_leak_eval.loc[df_leak_eval['Model']=='XGBoost', 'Recall (Safety Priority)'].values[0]:.1%})", weight='bold')
    axes[0, 0].set_xlabel("Predicted")
    axes[0, 0].set_ylabel("Actual")
    
    # 2. Pipeline Section CM
    cm_sec = confusion_matrix(test_df['section_idx'], pred_test_section)
    sec_short = ['Span 1 (AB)', 'Span 2 (BC)', 'Span 3 (CD)', 'DE', 'EF']
    sns.heatmap(cm_sec, annot=True, fmt='d', cmap='Greens', ax=axes[0, 1],
                xticklabels=sec_short, yticklabels=sec_short)
    axes[0, 1].set_title("Affected Pipeline Section (Spans / Sections)", weight='bold')
    axes[0, 1].set_xlabel("Predicted Section")
    axes[0, 1].set_ylabel("Actual Section")
    
    # 3. Severity Level CM
    cm_sev = confusion_matrix(test_df['severity_idx'], pred_test_severity)
    sns.heatmap(cm_sev, annot=True, fmt='d', cmap='Oranges', ax=axes[1, 0],
                xticklabels=SEVERITY_ORDER, yticklabels=SEVERITY_ORDER)
    axes[1, 0].set_title("Severity Level (ASME B31.4 / API 581)", weight='bold')
    axes[1, 0].set_xlabel("Predicted Severity")
    axes[1, 0].set_ylabel("Actual Severity")
    
    # 4. Inspection Priority CM
    cm_pri = confusion_matrix(test_df['priority_idx'], pred_test_priority)
    sns.heatmap(cm_pri, annot=True, fmt='d', cmap='Reds', ax=axes[1, 1],
                xticklabels=PRIORITY_ORDER, yticklabels=PRIORITY_ORDER)
    axes[1, 1].set_title("Inspection Priority (API 581 RBI Schedule)", weight='bold')
    axes[1, 1].set_xlabel("Predicted Priority")
    axes[1, 1].set_ylabel("Actual Priority")
    
    plt.tight_layout()
    cm_plot_path = os.path.join(REPORTS_DIR, "confusion_matrices.png")
    plt.savefig(cm_plot_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices to: {cm_plot_path}")
    
    # Feature Importance Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Leak Feature Importance
    feat_imp_leak = pd.Series(model_xgb.feature_importances_, index=ALL_ENCODED_FEATURE_NAMES).sort_values(ascending=False).head(12)
    feat_imp_leak.plot(kind='barh', ax=ax1, color='#e74c3c')
    ax1.set_title("Top 12 Drivers of Crude Oil Leakage", weight='bold')
    ax1.set_xlabel("Relative Importance (Gain)")
    ax1.invert_yaxis()
    
    # Risk / Severity Feature Importance
    feat_imp_risk = pd.Series(model_risk_xgb.feature_importances_, index=ALL_ENCODED_FEATURE_NAMES).sort_values(ascending=False).head(12)
    feat_imp_risk.plot(kind='barh', ax=ax2, color='#e67e22')
    ax2.set_title("Top 12 Drivers of Pipeline Operational Risk & Severity", weight='bold')
    ax2.set_xlabel("Relative Importance (Gain)")
    ax2.invert_yaxis()
    
    plt.tight_layout()
    feat_plot_path = os.path.join(REPORTS_DIR, "feature_importance.png")
    plt.savefig(feat_plot_path, dpi=300)
    plt.close()
    print(f"Saved feature importance plot to: {feat_plot_path}")
    
    
    # ======================================================================================
    # SECTION 9: INTERACTIVE FOLIUM GIS MAP & PLOTLY DASHBOARD
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 9: BUILDING INTERACTIVE GIS MAP & RISK DASHBOARD")
    print("-" * 80)
    
    # Build segment summary for the test pipeline network
    test_map_data = []
    for seg_id, grp in test_df.groupby('segment_id'):
        latest_row = grp.iloc[-1]
        seg_idx = grp.index[-1]
    
        prob_leak = float(test_probs['XGBoost'][seg_idx])
        is_leak = int(prob_leak >= calibrated_thresholds['XGBoost'])
        pred_sec = SECTION_REV_MAP[pred_test_section[seg_idx]]
        pred_sev = SEVERITY_REV_MAP[pred_test_severity[seg_idx]]
        pred_pri = PRIORITY_REV_MAP[pred_test_priority[seg_idx]]
        pred_w = float(pred_test_wall[seg_idx])
        pred_loc = float(pred_test_loc[seg_idx])
        pred_r = float(pred_test_risk[seg_idx])
    
        if pred_r < 25.0:
            color = 'green'
            risk_label = 'Low Risk'
        elif pred_r < 50.0:
            color = 'orange'
            risk_label = 'Medium Risk'
        elif pred_r < 75.0:
            color = '#d35400'
            risk_label = 'High Risk'
        else:
            color = 'red'
            risk_label = 'Critical Risk'
    
        test_map_data.append({
            'segment_id': seg_id,
            'lat': float(latest_row['latitude']),
            'lon': float(latest_row['longitude']),
            'chainage_km': float(latest_row['distance_along_pipeline_km']),
            'inlet_pressure': float(latest_row['pressure_in']),
            'flow_velocity': float(latest_row['flow_velocity']),
            'temp_c': float(latest_row['temperature']),
            'diameter_mm': float(latest_row['diameter']),
            'steel_grade': str(latest_row['steel_grade']),
            'coating': str(latest_row['coating_condition']),
            'leak_pred': is_leak,
            'leak_prob': round(prob_leak * 100.0, 1),
            'section_pred': pred_sec,
            'severity_pred': pred_sev,
            'priority_pred': pred_pri,
            'wall_loss_pct': round(pred_w, 1),
            'leak_location_km': round(pred_loc, 2),
            'risk_score': round(pred_r, 1),
            'risk_category': risk_label,
            'color': color
        })
    
    df_map = pd.DataFrame(test_map_data).sort_values('chainage_km').reset_index(drop=True)
    
    # 1. Folium Map
    map_center = [df_map['lat'].mean(), df_map['lon'].mean()]
    fmap = folium.Map(location=map_center, zoom_start=11, tiles="CartoDB positron")
    
    route_coords = df_map[['lat', 'lon']].values.tolist()
    folium.PolyLine(route_coords, color="#2c3e50", weight=5, opacity=0.75, tooltip="Crude Oil Transmission Pipeline Route").add_to(fmap)
    
    for _, r in df_map.iterrows():
        c_hex = '#27ae60' if r['color'] == 'green' else ('#e67e22' if r['color'] == 'orange' else '#c0392b')
        badges = []
        if r['leak_pred'] == 1:
            badges.append(f"<span style='color:#c0392b; font-weight:bold;'>⚠️ LEAKAGE DETECTED ({r['leak_prob']}%)</span>")
        if r['severity_pred'] in ['High', 'Critical']:
            badges.append(f"<span style='color:#d35400; font-weight:bold;'>⚠️ Severity: {r['severity_pred']}</span>")
        if r['priority_pred'] in ['High', 'Immediate']:
            badges.append(f"<span style='color:#8e44ad; font-weight:bold;'>🚨 Priority: {r['priority_pred']}</span>")
        if not badges:
            badges.append("<span style='color:#27ae60;'>✔️ Healthy Operating Baseline</span>")
    
        popup_html = f"""
        <div style="font-family: Arial, sans-serif; width: 300px; font-size: 13px;">
            <h4 style="margin: 0 0 5px 0; color: #2c3e50; border-bottom: 2px solid {c_hex}; padding-bottom: 4px;">
                {r['segment_id']} ({r['section_pred']})
            </h4>
            <b>Status:</b><br/>{'<br/>'.join(badges)}<br/><br/>
            <table style="width: 100%; font-size: 12px; border-collapse: collapse;">
                <tr style="background:#f8f9fa;"><td><b>API 581 Risk Score:</b></td><td><b style="color:{c_hex};">{r['risk_score']} / 100 ({r['risk_category']})</b></td></tr>
                <tr><td><b>Inspection Priority:</b></td><td><b>{r['priority_pred']}</b></td></tr>
                <tr style="background:#f8f9fa;"><td><b>Chainage:</b></td><td>KP {r['chainage_km']} km</td></tr>
                <tr><td><b>Line Pressure:</b></td><td>{r['inlet_pressure']} bar</td></tr>
                <tr style="background:#f8f9fa;"><td><b>Flow Velocity:</b></td><td>{r['flow_velocity']} m/s</td></tr>
                <tr><td><b>Pipe Metallurgy:</b></td><td>{r['diameter_mm']}mm | {r['steel_grade']}</td></tr>
                <tr style="background:#f8f9fa;"><td><b>Est. Wall Loss:</b></td><td>{r['wall_loss_pct']}%</td></tr>
                <tr><td><b>Est. Leak Pinpoint:</b></td><td>KP {r['leak_location_km']} km</td></tr>
            </table>
        </div>
        """
        folium.CircleMarker(
            location=[r['lat'], r['lon']],
            radius=8 if r['color'] == 'red' else 6,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=f"{r['segment_id']}: {r['risk_category']} (Priority: {r['priority_pred']})",
            color=c_hex,
            fill=True,
            fill_color=c_hex,
            fill_opacity=0.85
        ).add_to(fmap)
    
    folium_map_path = os.path.join(REPORTS_DIR, "pipeline_map.html")
    fmap.save(folium_map_path)
    print(f"Saved interactive Folium map to: {folium_map_path}")
    
    # 2. Plotly Longitudinal Risk Profile Dashboard
    fig_dash = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=(
            "Longitudinal Pipeline Integrity Profile: API 581 Risk Score Along Chainage",
            "Operating Pressure Profile (bar) & Estimated Wall Loss Degradation (%)"
        )
    )
    fig_dash.add_trace(
        go.Scatter(x=df_map['chainage_km'], y=df_map['risk_score'], mode='lines+markers', name='Risk Score (0-100)',
                   line=dict(color='#e74c3c', width=3), marker=dict(size=8, color=df_map['risk_score'], colorscale='RdYlGn_r', showscale=True)),
        row=1, col=1
    )
    fig_dash.add_hline(y=75, line_dash="dot", line_color="darkred", annotation_text="Critical Risk Threshold (API 581)", row=1, col=1)
    fig_dash.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="High Risk Threshold (API 581)", row=1, col=1)
    fig_dash.add_hline(y=25, line_dash="dash", line_color="green", annotation_text="Low Risk Threshold (API 581)", row=1, col=1)
    
    fig_dash.add_trace(
        go.Bar(x=df_map['chainage_km'], y=df_map['wall_loss_pct'], name='Wall Loss %', marker_color='#e67e22', opacity=0.7),
        row=2, col=1
    )
    fig_dash.add_trace(
        go.Scatter(x=df_map['chainage_km'], y=df_map['inlet_pressure'], name='Inlet Pressure (bar)', mode='lines', line=dict(color='#2980b9', width=2)),
        row=2, col=1
    )
    fig_dash.update_layout(title="Real-Time Underground Crude Oil Pipeline Condition Monitoring Dashboard", height=750, template="plotly_white")
    plotly_dash_path = os.path.join(REPORTS_DIR, "pipeline_risk_dashboard.html")
    fig_dash.write_html(plotly_dash_path)
    print(f"Saved Plotly dashboard to: {plotly_dash_path}")
    
    
    # ======================================================================================
    # SECTION 10: SERIALIZING PRODUCTION BUNDLE & PREDICT() FUNCTION
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 10: SERIALIZING PRODUCTION MODEL BUNDLE & PREDICT() FUNCTION")
    print("-" * 80)
    
    model_bundle = {
        'model_leak_xgb': model_xgb,
        'threshold_leak_xgb': calibrated_thresholds['XGBoost'],
        'model_section_xgb': model_section_xgb,
        'model_severity_xgb': model_severity_xgb,
        'model_priority_xgb': model_priority_xgb,
        'model_fault_xgb': model_fault_xgb,
        'model_wall_xgb': model_wall_xgb,
        'model_loc_xgb': model_loc_xgb,
        'model_risk_xgb': model_risk_xgb,
        'preprocessor': preprocessor,
        'feature_names': ALL_FEATURES,
        'numeric_features': NUMERIC_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'section_classes': SECTION_CLASSES,
        'severity_classes': SEVERITY_ORDER,
        'priority_classes': PRIORITY_ORDER,
        'fault_classes': FAULT_CLASSES,
        'section_rev_map': SECTION_REV_MAP,
        'severity_rev_map': SEVERITY_REV_MAP,
        'priority_rev_map': PRIORITY_REV_MAP,
        'fault_rev_map': FAULT_REV_MAP
    }
    
    bundle_path = os.path.join(MODELS_DIR, "oil_pipeline_model_bundle.joblib")
    joblib.dump(model_bundle, bundle_path)
    print(f"Saved complete production model bundle to: {bundle_path}")
    
    # Also mirror to oil pipe/models/ for direct package access
    oil_pipe_models_dir = os.path.join(BASE_DIR, "oil pipe", "models")
    os.makedirs(oil_pipe_models_dir, exist_ok=True)
    joblib.dump(model_bundle, os.path.join(oil_pipe_models_dir, "oil_pipeline_model_bundle.joblib"))
    
    _GLOBAL_BUNDLE = None
    
    _GLOBAL_BUNDLE = model_bundle
_GLOBAL_BUNDLE = None

def load_model_bundle(bundle_path=None):
    """Load and cache the trained production model bundle for fast sub-millisecond inference."""
    global _GLOBAL_BUNDLE
    if _GLOBAL_BUNDLE is not None and bundle_path is None:
        return _GLOBAL_BUNDLE
    if bundle_path is None:
        bundle_path = os.path.join(MODELS_DIR, "oil_pipeline_model_bundle.joblib")
        if not os.path.exists(bundle_path):
            bundle_path = os.path.join(BASE_DIR, "oil pipe", "models", "oil_pipeline_model_bundle.joblib")
    if os.path.exists(bundle_path):
        _GLOBAL_BUNDLE = joblib.load(bundle_path)
        return _GLOBAL_BUNDLE
    raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Please execute training first.")

def predict(input_data, bundle=None):
    """
    Field-deployable inference function predicting all required outputs from raw sensor telemetry.
    Ensures complete physical validity and logical reconciliation across all outputs.
    
    Parameters:
        input_data (dict, pd.Series, or pd.DataFrame): Telemetry readings for pipeline segment.
        bundle (dict, optional): Pre-loaded model bundle. If None, loads cached bundle.
        
    Returns:
        dict: Validated integrity assessment including leakage status, section, severity,
              inspection priority, fault diagnosis, wall loss %, leak location, risk score,
              and actionable engineering recommendations.
    """
    if bundle is None:
        bundle = load_model_bundle()

    preprocessor = bundle['preprocessor']
    model_xgb = bundle['model_leak_xgb']
    calibrated_th = bundle['threshold_leak_xgb']
    model_section_xgb = bundle['model_section_xgb']
    model_severity_xgb = bundle['model_severity_xgb']
    model_priority_xgb = bundle['model_priority_xgb']
    model_fault_xgb = bundle['model_fault_xgb']
    model_wall_xgb = bundle['model_wall_xgb']
    model_loc_xgb = bundle['model_loc_xgb']
    model_risk_xgb = bundle['model_risk_xgb']
    SECTION_REV_MAP = bundle['section_rev_map']
    SEVERITY_REV_MAP = bundle['severity_rev_map']
    PRIORITY_REV_MAP = bundle['priority_rev_map']
    FAULT_REV_MAP = bundle['fault_rev_map']
    feature_names = bundle['feature_names']

    if isinstance(input_data, dict):
        df_in = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.Series):
        df_in = pd.DataFrame([input_data.to_dict()])
    elif isinstance(input_data, pd.DataFrame):
        df_in = input_data.copy()
    else:
        raise ValueError("Input must be a dictionary, pandas Series, or pandas DataFrame")

    # Extract pass-through label (sensor_id / area) - NEVER passed to preprocessor
    area_label = None
    for label_key in ['sensor_id', 'area', 'sensor', 'area_name', 'location']:
        if label_key in df_in.columns and pd.notna(df_in[label_key].iloc[0]):
            area_label = str(df_in[label_key].iloc[0])
            break
    if area_label is None:
        area_label = "Sensor 14"

    # Extract coordinates if present
    lat = float(df_in['latitude'].iloc[0]) if 'latitude' in df_in.columns and pd.notna(df_in['latitude'].iloc[0]) else None
    lon = float(df_in['longitude'].iloc[0]) if 'longitude' in df_in.columns and pd.notna(df_in['longitude'].iloc[0]) else None

    missing = [c for c in feature_names if c not in df_in.columns]
    if missing:
        raise ValueError(f"Missing required telemetry features: {missing}")

    # Check for NaN / null values and impute with reasonable defaults or raise
    if df_in[feature_names].isnull().any().any():
        null_cols = df_in[feature_names].columns[df_in[feature_names].isnull().any()].tolist()
        raise ValueError(f"Input features contain null/NaN values in columns: {null_cols}")

    # Physical reality checks
    if (df_in['pressure_in'] <= 0).any():
        warnings.warn("Inlet pressure <= 0 bar; please verify transducer telemetry calibration.")

    X_proc = preprocessor.transform(df_in[feature_names])

    prob_leak = float(model_xgb.predict_proba(X_proc)[0, 1])
    is_leak = bool(prob_leak >= calibrated_th)
    sec_idx = int(model_section_xgb.predict(X_proc)[0])
    sev_idx = int(model_severity_xgb.predict(X_proc)[0])
    pri_idx = int(model_priority_xgb.predict(X_proc)[0])
    fault_idx = int(model_fault_xgb.predict(X_proc)[0])

    # Physical Bounding for Wall Loss: metal loss is bounded strictly by [0.0, 100.0]%
    raw_wall_loss = float(model_wall_xgb.predict(X_proc)[0])
    wall_loss = round(float(np.clip(raw_wall_loss, 0.0, 100.0)), 2)

    # Physical Bounding for Leak Location: strictly within [chainage, chainage + segment_length]
    seg_chainage = float(df_in['distance_along_pipeline_km'].iloc[0]) if 'distance_along_pipeline_km' in df_in.columns else 0.0
    seg_length = float(df_in['segment_length_km'].iloc[0]) if 'segment_length_km' in df_in.columns else 1.25

    if is_leak:
        raw_offset = float(model_loc_xgb.predict(X_proc)[0])
        bounded_offset = float(np.clip(raw_offset, 0.0, seg_length))
        leak_loc = round(seg_chainage + bounded_offset, 2)
    else:
        leak_loc = 0.0

    # Risk Score Prediction bounded by [0.0, 100.0]
    raw_risk = float(model_risk_xgb.predict(X_proc)[0])
    risk = round(float(np.clip(raw_risk, 0.0, 100.0)), 1)

    rec_sec = SECTION_REV_MAP[sec_idx]
    rec_sev = SEVERITY_REV_MAP[sev_idx]
    rec_pri = PRIORITY_REV_MAP[pri_idx]
    rec_fault = FAULT_REV_MAP[fault_idx]

    # --- Cross-Output Logical & Physical Reconciliation ---
    # 1. Leakage Consistency
    if is_leak:
        rec_fault = "leakage"
        dp_val = float(df_in['pressure_diff'].iloc[0]) if 'pressure_diff' in df_in.columns else 0.0
        if rec_sev in ['None (Normal)', 'Low']:
            rec_sev = 'Critical' if dp_val > 5.0 else 'High'
        if rec_sev == 'Critical':
            rec_pri = 'Immediate'
            risk = max(risk, 75.0)
        else:
            rec_pri = 'Immediate' if rec_pri == 'Immediate' else 'High'
            risk = max(risk, 55.0)
    elif rec_fault == 'normal':
        if wall_loss < 25.0:
            rec_sev = 'None (Normal)'
            rec_pri = 'Low'
            risk = min(risk, 20.0)
        leak_loc = 0.0

    # 2. Monotonic Severity & Risk Reconciliation (API 581)
    if rec_sev == 'Critical':
        rec_pri = 'Immediate'
        risk = float(np.clip(risk, 75.0, 100.0))
    elif rec_sev == 'High':
        if rec_pri == 'Low':
            rec_pri = 'High'
        risk = float(np.clip(risk, 50.0, 74.9))
    elif rec_sev == 'Medium':
        if rec_pri in ['Low', 'Immediate'] and not is_leak:
            rec_pri = 'Medium'
        risk = float(np.clip(risk, 25.0, 49.9))
    elif rec_sev in ['Low', 'None (Normal)'] and not is_leak:
        rec_pri = 'Low'
        risk = float(np.clip(risk, 1.0, 24.9))

    risk = round(risk, 1)

    # 3. Actionable Engineering Recommendations
    recommendations = []
    if is_leak:
        recommendations.append("🚨 CRITICAL EMERGENCY: Active crude oil leakage confirmed! Execute automated Emergency Shutdown (ESD) & isolate segment.")
        recommendations.append(f"📍 Rapid Dispatch: Mobilize emergency containment & spill response crew to chainage KP {leak_loc:.2f} km in {rec_sec}.")
    if rec_fault == 'blockage':
        recommendations.append("⚠️ Flow Restriction Alert: Upstream pressure surge & flow deficit detected. Inspect mainline throttle valves and schedule mechanical cleaning pig.")
    if rec_fault == 'damage':
        recommendations.append("⚠️ Mechanical Integrity Hazard: Ground impact / vibration anomaly detected. Dispatch patrol to inspect right-of-way for unauthorized excavation.")
    if wall_loss > 50.0 or rec_sev in ['High', 'Critical']:
        recommendations.append(f"⚠️ Corrosion Degradation Alert: Severe metal loss estimated ({wall_loss:.1f}%). Mandate high-resolution MFL pigging & ultrasonic wall survey.")
    elif wall_loss > 25.0:
        recommendations.append(f"🔍 Moderate Corrosion: Metal loss estimated at {wall_loss:.1f}%. Verify cathodic protection potentials and test biocide injection rates.")

    if rec_pri == 'Immediate':
        recommendations.append("🚨 Inspection Priority: IMMEDIATE (Mobilize field integrity crew within 24 hours).")
    elif rec_pri == 'High':
        recommendations.append("⚠️ Inspection Priority: HIGH (Schedule smart pigging / NDT inspection within 7 days).")
    elif rec_pri == 'Medium':
        recommendations.append("🔍 Inspection Priority: MEDIUM (Include in next monthly preventative maintenance cycle).")
    elif not is_leak and rec_fault == 'normal':
        recommendations.append("✅ Normal Operating Baseline: Segment operating safely within ASME B31.4 limits. Continue continuous SCADA telemetry monitoring.")

    SECTION_COORDS = {
        'Section_1': (29.7604, -95.3698),
        'Section_2': (29.8050, -95.3200),
        'Section_3': (29.8500, -95.2700),
        'Section_4': (29.8950, -95.2200),
        'Section_5': (29.9400, -95.1700),
    }
    if lat is None or lon is None:
        default_coords = SECTION_COORDS.get(rec_sec, (29.7604, -95.3698))
        lat = default_coords[0] if lat is None else lat
        lon = default_coords[1] if lon is None else lon

    leak_str = "yes" if is_leak else "no"
    damage_str = "yes" if rec_fault == 'damage' else "no"
    block_str = "yes" if rec_fault == 'blockage' else "no"
    corr_str = "yes" if (rec_fault == 'atmospheric_corrosion' or wall_loss > 25.0) else "no"
    formatted_output = f"Area: {area_label} -> Leakage: {leak_str}, Damage: {damage_str}, Blockage: {block_str}, Corrosion: {corr_str}"

    return {
        'area': area_label,
        'sensor_id': area_label,
        'display_output': formatted_output,
        'leakage': leak_str,
        'damage': damage_str,
        'blockage': block_str,
        'corrosion': corr_str,
        'leak': is_leak,
        'leak_probability_pct': round(prob_leak * 100.0, 2),
        'affected_pipeline_section': rec_sec,
        'coordinates': {'latitude': lat, 'longitude': lon},
        'latitude': lat,
        'longitude': lon,
        'severity_level': rec_sev,
        'inspection_priority': rec_pri,
        'diagnosed_fault_type': rec_fault,
        'estimated_wall_loss_pct': wall_loss,
        'estimated_leak_location_km': leak_loc,
        'overall_risk_score': risk,
        'recommendations': recommendations
    }


# ======================================================================================

def run_demonstrations():
    df = pd.read_csv(DATA_FILE)
    unique_segments = np.sort(df["segment_id"].unique())
    np.random.seed(SEED)
    np.random.shuffle(unique_segments)
    n_total_seg = len(unique_segments)
    n_train_seg = int(0.70 * n_total_seg)
    n_val_seg = int(0.15 * n_total_seg)
    test_segs = set(unique_segments[n_train_seg + n_val_seg:])
    test_df = df[df["segment_id"].isin(test_segs)].reset_index(drop=True)
    # SECTION 11: DEMONSTRATION & VERIFICATION ON 5 REAL OPERATIONAL SCENARIOS
    # ======================================================================================
    print("\n" + "-" * 80)
    print("SECTION 11: FIELD OPERATIONAL TELEMETRY VERIFICATION (5 SCENARIOS)")
    print("-" * 80)
    
    # Scenario 1: Baseline Normal
    sample_normal = test_df[(test_df[TARGET_FAULT] == 'normal') & (test_df[TARGET_LEAK] == 0)].iloc[0][ALL_FEATURES].to_dict()
    print("\n--- TEST CASE 1: HEALTHY BASELINE PIPELINE ---")
    print(json.dumps(predict(sample_normal), indent=2))
    
    # Scenario 2: Active Leakage
    sample_leak = test_df[test_df[TARGET_LEAK] == 1].iloc[0][ALL_FEATURES].to_dict()
    print("\n--- TEST CASE 2: ACTIVE CRUDE OIL LEAKAGE ---")
    print(json.dumps(predict(sample_leak), indent=2))
    
    # Scenario 3: Abnormal Pressure & Flow (Blockage)
    sample_block = test_df[test_df[TARGET_FAULT] == 'blockage'].iloc[0][ALL_FEATURES].to_dict()
    print("\n--- TEST CASE 3: ABNORMAL PRESSURE & FLOW (FLOW RESTRICTION / BLOCKAGE) ---")
    print(json.dumps(predict(sample_block), indent=2))
    
    # Scenario 4: High Severity Corrosion Segment
    sample_corr = test_df[test_df[TARGET_FAULT] == 'atmospheric_corrosion'].iloc[0][ALL_FEATURES].to_dict()
    print("\n--- TEST CASE 4: HIGH SEVERITY CORROSION SEGMENT ---")
    print(json.dumps(predict(sample_corr), indent=2))
    
    # Scenario 5: Missing or Invalid Input Readings
    print("\n--- TEST CASE 5: ROBUSTNESS CHECK ON INVALID / MISSING INPUTS ---")
    invalid_sample = sample_normal.copy()
    del invalid_sample['pressure_in']  # simulate missing required transducer column
    try:
        predict(invalid_sample)
        print("ERROR: Should have raised ValueError for missing column!")
    except ValueError as e:
        print(f"Successfully caught missing feature validation error: {e}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    run_pipeline_system()
    run_demonstrations()

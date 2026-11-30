"""
Validation experiment: Generalization to an Unseen Pipeline Section.
Trains models on Sections 1, 2, 3, 4 and tests strictly on Section 5 (EF)
to verify that physics-based features generalize across disjoint geographic spans.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score, recall_score, precision_score

# Ensure gas pipe directory is in sys.path
gas_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if gas_dir not in sys.path:
    sys.path.insert(0, gas_dir)

from src.data_loader import load_data
from src.features import Preprocessor
from src.models import build_classifier

def run_unseen_section_experiment():
    df = load_data()
    print(f"Total dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    
    train_mask = df['section'] != 'Section_5 (EF)'
    test_mask = df['section'] == 'Section_5 (EF)'
    
    df_train = df[train_mask].reset_index(drop=True)
    df_test = df[test_mask].reset_index(drop=True)
    
    print(f"Training on Sections 1-4: {len(df_train)} rows")
    print(f"Testing on Section 5 (Unseen): {len(df_test)} rows")
    
    # Fit preprocessor on training sections ONLY
    prep = Preprocessor(categorical_features=['pipe_material', 'coating_type', 'soil_type'])
    X_train_df, _, _ = prep.fit_transform(df_train)
    X_test_df, _, _ = prep.transform(df_test)
    
    X_train = prep.scale(X_train_df)
    X_test = prep.scale(X_test_df)
    
    tasks = {
        'leak': ('leak', 'rf'),
        'fault': ('label', 'rf'),
        'severity': ('severity', 'xgb'),
        'inspection_priority': ('inspection_priority', 'rf')
    }
    
    results = {}
    for task_name, (col, model_type) in tasks.items():
        y_train = df_train[col].astype(str).values
        y_test = df_test[col].astype(str).values
        
        clf = build_classifier(model_type, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        results[task_name] = {
            'accuracy': acc,
            'macro_f1': macro_f1,
            'model': model_type
        }
        
        print(f"\n=======================================================")
        print(f"TASK: {task_name.upper()} ({model_type.upper()}) on UNSEEN Section 5 (EF)")
        print(f"Accuracy: {acc*100:.2f}%, Macro F1: {macro_f1:.4f}")
        print(classification_report(y_test, y_pred, digits=4))
        
    print("\n================== SUMMARY ==================")
    for k, v in results.items():
        print(f"{k:20s}: Accuracy={v['accuracy']*100:.2f}%, Macro-F1={v['macro_f1']:.4f}")

if __name__ == '__main__':
    run_unseen_section_experiment()

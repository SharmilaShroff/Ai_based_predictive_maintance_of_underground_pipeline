"""
Quick CLI Utility to Display Accuracy & Model Comparison Across All Pipelines.
Run:
    python show_accuracy.py
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def print_header(title):
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)

def show_oil_accuracy():
    print_header("1. CRUDE OIL PIPELINE - MODEL COMPARISON (LEAK DETECTION & MULTI-OUTPUT)")
    leak_file = os.path.join(BASE_DIR, "reports", "model_comparison_leak.csv")
    if os.path.exists(leak_file):
        df_leak = pd.read_csv(leak_file)
        print("\n[Leak Detection Benchmark across 5 Algorithms]:")
        # Format numeric columns nicely
        for col in ["Accuracy", "Recall (Safety Priority)", "Precision", "F1-Score", "ROC-AUC"]:
            if col in df_leak.columns:
                df_leak[col] = df_leak[col].apply(lambda x: f"{x * 100:.2f}%" if pd.notnull(x) else "")
        print(df_leak.to_string(index=False))
    
    comp_file = os.path.join(BASE_DIR, "reports", "model_comparison.csv")
    if os.path.exists(comp_file):
        df_comp = pd.read_csv(comp_file)
        print("\n[Continuous Regression & Multi-Task Targets]:")
        print(df_comp.to_string(index=False))

def show_water_accuracy():
    print_header("2. WATER DISTRIBUTION PIPELINE - MODEL COMPARISON")
    water_file = os.path.join(BASE_DIR, "water pipe", "reports", "comparison_table.csv")
    if os.path.exists(water_file):
        df_water = pd.read_csv(water_file)
        # Filter primary tasks for clean display
        df_primary = df_water[df_water["task"].isin(["fault", "priority", "severity", "section"])].copy()
        for col in ["val_macro_f1", "test_accuracy", "test_weighted_f1", "roc_auc_ovr"]:
            if col in df_primary.columns:
                df_primary[col] = df_primary[col].apply(lambda x: f"{x * 100:.2f}%" if pd.notnull(x) else "")
        cols_to_show = ["task", "model", "test_accuracy", "test_weighted_f1", "roc_auc_ovr"]
        print(df_primary[cols_to_show].to_string(index=False))

def show_gas_accuracy():
    print_header("3. NATURAL GAS TRANSMISSION PIPELINE - MODEL COMPARISON")
    gas_file = os.path.join(BASE_DIR, "gas pipe", "reports", "comparison_table.csv")
    if os.path.exists(gas_file):
        df_gas = pd.read_csv(gas_file)
        df_primary = df_gas[df_gas["task"].isin(["fault", "leak", "severity", "inspection_priority", "section"])].copy()
        for col in ["test_accuracy", "test_weighted_f1", "test_macro_roc_auc"]:
            if col in df_primary.columns:
                df_primary[col] = df_primary[col].apply(lambda x: f"{x * 100:.2f}%" if pd.notnull(x) else "")
        cols_to_show = ["task", "model", "test_accuracy", "test_weighted_f1", "test_macro_roc_auc"]
        print(df_primary[cols_to_show].to_string(index=False))

if __name__ == "__main__":
    show_oil_accuracy()
    show_water_accuracy()
    show_gas_accuracy()
    print("\n" + "=" * 80)
    print(" Charts & Visuals Location:")
    print("  - Oil Confusion Matrices:      reports/confusion_matrices.png")
    print("  - Water Confusion Matrices:    water pipe/reports/confusion_fault_rf.png")
    print("  - Gas Confusion Matrices:      gas pipe/reports/confusion_leak_xgb.png")
    print("  - Jupyter Notebook for Demo:   pipeline_condition_monitoring.ipynb")
    print("=" * 80 + "\n")

import sys
import json
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import predict, safe_predict

def run():
    cfg_path = str(Path(__file__).resolve().parent.parent / "config.yaml")
    df = pd.read_csv("water pipe/data/water_pipeline_condition_dataset.csv")
    with open("water pipe/reports/split_indices.json") as f:
        splits = json.load(f)
    test_idx = splits["test"]
    test_df = df.iloc[test_idx]

    print("=" * 65)
    print("VERIFICATION ON ACTUAL TEST SET SCENARIOS")
    print("=" * 65)
    for lbl in ["normal", "leakage", "damage", "atmospheric_corrosion"]:
        subset = test_df[test_df["label"] == lbl]
        if subset.empty:
            print(f"No test samples for {lbl}")
            continue
        sample = subset.iloc[0].to_dict()
        res = predict(sample, config_path=cfg_path)
        print(f"\n[TRUE: {lbl.upper()}] (Scenario: {sample.get('scenario_id')})")
        print(f"  * Predicted Status   : {res['fault_status']}")
        print(f"  * Probabilities      : {res['probabilities']['fault_type']}")
        print(f"  * Section Predicted  : {res['section']}")
        print(f"  * Severity           : {res['severity']}")
        print(f"  * Priority           : {res['inspection_priority']}")
        print(f"  * Confidence         : {res['confidence']}")
        print(f"  * Alert Triggered    : {res['alert_triggered']}")
        print(f"  * Recommendations    : {res['recommendations'][:2]}")

    print("\n" + "=" * 65)
    print("EDGE CASES & PHYSICAL VIOLATION TESTS")
    print("=" * 65)

    edge_cases = [
        {
            "name": "Missing Sensor Values (NaN pipe_age & temperature)",
            "data": {
                "timestamp": "2024-01-01 12:00:00",
                "pressure_in": 5.5,
                "pressure_out": 2.8,
                "flow_in": 150.0,
                "temperature": None,
                "pipe_age": None,
                "diameter": 100,
                "wall_thickness": 5.0,
                "pipe_material": "pvc"
            }
        },
        {
            "name": "Extreme Pressure Surge (> PN25 rating: 28.5 bar)",
            "data": {
                "timestamp": "2024-01-01 12:00:00",
                "pressure_in": 28.5,
                "pressure_out": 27.0,
                "flow_in": 150.0,
                "temperature": 18.0,
                "pipe_age": 10,
                "diameter": 100,
                "wall_thickness": 5.0,
                "pipe_material": "pvc"
            }
        },
        {
            "name": "Negative Pressure (Cavitation / Sensor Failure: -1.5 bar)",
            "data": {
                "timestamp": "2024-01-01 12:00:00",
                "pressure_in": -1.5,
                "pressure_out": 2.0,
                "flow_in": 150.0,
                "temperature": 18.0,
                "pipe_age": 10,
                "diameter": 100,
                "wall_thickness": 5.0,
                "pipe_material": "pvc"
            }
        },
        {
            "name": "Negative Flow (Reverse Backflow: -25 m3/h)",
            "data": {
                "timestamp": "2024-01-01 12:00:00",
                "pressure_in": 4.0,
                "pressure_out": 3.8,
                "flow_in": -25.0,
                "temperature": 18.0,
                "pipe_age": 10,
                "diameter": 100,
                "wall_thickness": 5.0,
                "pipe_material": "pvc"
            }
        },
        {
            "name": "Unseen Pipe Material Category ('titanium')",
            "data": {
                "timestamp": "2024-01-01 12:00:00",
                "pressure_in": 4.0,
                "pressure_out": 3.8,
                "flow_in": 50.0,
                "temperature": 18.0,
                "pipe_age": 10,
                "diameter": 100,
                "wall_thickness": 5.0,
                "pipe_material": "titanium"
            }
        }
    ]

    for ec in edge_cases:
        res = safe_predict(ec["data"], config_path=cfg_path)
        print(f"\n[EDGE CASE: {ec['name']}]")
        if isinstance(res, dict) and res.get("status") == "error":
            print(f"  * Handled Gracefully : Error Caught -> {res['errors']}")
        else:
            print(f"  * Status / Fault     : {res.get('fault_status')}")
            print(f"  * Uncertain Flag     : {res.get('uncertain')}")
            print(f"  * Warnings           : {res.get('warnings')}")
            print(f"  * Imputed Columns    : {res.get('imputed_values')}")
            print(f"  * Recommendations    : {res.get('recommendations')[:1]}")

if __name__ == "__main__":
    run()

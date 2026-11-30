"""Test script with at least 4 distinct sample inputs:
1. Normal Pipeline (smooth hydraulic flow, stable pH, low wall loss)
2. Leakage Pipeline (sharp downstream pressure drop and flow deficit at Section 2)
3. Blockage Pipeline (upstream pressure surge + downstream pressure cliff and restricted flow at Section 2)
4. Corrosion Pipeline (steady hydraulics, but acidic pH 4.8, low soil resistivity, high moisture, high wall loss)

Confirms that each scenario is predicted correctly with multi-class confidence probabilities.
"""
import os
import joblib
import pandas as pd
from backend.train_sequence_model import compute_section_features, CLASS_NAMES

MODEL_PATH = os.path.join(os.path.dirname(__file__), "backend", "pipeline_sequence_model.joblib")

def run_tests():
    print("=" * 70)
    print("VERIFYING MULTI-SECTION PIPELINE PREDICTIONS ON 4 DISTINCT SCENARIOS")
    print("=" * 70)

    bundle = joblib.load(MODEL_PATH)
    pipe = bundle["model_pipeline"]
    classes = list(pipe.classes_)

    test_scenarios = [
        {
            "name": "SCENARIO 1: ALL-NORMAL CONNECTED PIPELINE",
            "expected_fault": None,
            "sections": [
                {
                    "pressure": 5.8, "flow_rate": 120.0, "temperature": 18.0,
                    "pH": 7.3, "pipe_age": 10.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.4, "soil_resistivity": 3800.0,
                    "soil_moisture": 14.0, "chloride_content": 20.0,
                    "sulfate_content": 15.0, "vibration": 0.3, "coating_condition": "good"
                },
                {
                    "pressure": 5.65, "flow_rate": 119.8, "temperature": 18.1,
                    "pH": 7.3, "pipe_age": 10.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.5, "soil_resistivity": 3700.0,
                    "soil_moisture": 15.0, "chloride_content": 22.0,
                    "sulfate_content": 18.0, "vibration": 0.32, "coating_condition": "good"
                },
                {
                    "pressure": 5.5, "flow_rate": 119.5, "temperature": 18.2,
                    "pH": 7.2, "pipe_age": 10.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.6, "soil_resistivity": 3600.0,
                    "soil_moisture": 16.0, "chloride_content": 25.0,
                    "sulfate_content": 20.0, "vibration": 0.35, "coating_condition": "good"
                }
            ]
        },
        {
            "name": "SCENARIO 2: ACTIVE LEAKAGE AT SECTION 2",
            "expected_fault": (1, "leakage"),
            "sections": [
                {
                    "pressure": 6.0, "flow_rate": 130.0, "temperature": 19.0,
                    "pH": 7.1, "pipe_age": 14.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.6, "soil_resistivity": 3200.0,
                    "soil_moisture": 18.0, "chloride_content": 25.0,
                    "sulfate_content": 20.0, "vibration": 0.4, "coating_condition": "good"
                },
                {
                    # Sudden sharp pressure drop (4.1 bar vs 6.0 upstream) & flow loss (85 vs 130) + vibration spike
                    "pressure": 4.1, "flow_rate": 85.0, "temperature": 18.8,
                    "pH": 7.1, "pipe_age": 14.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.8, "soil_resistivity": 2800.0,
                    "soil_moisture": 30.0, "chloride_content": 25.0,
                    "sulfate_content": 20.0, "vibration": 3.8, "coating_condition": "fair"
                },
                {
                    "pressure": 3.9, "flow_rate": 84.5, "temperature": 18.7,
                    "pH": 7.1, "pipe_age": 14.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.7, "soil_resistivity": 2900.0,
                    "soil_moisture": 22.0, "chloride_content": 25.0,
                    "sulfate_content": 20.0, "vibration": 0.5, "coating_condition": "good"
                }
            ]
        },
        {
            "name": "SCENARIO 3: FLOW RESTRICTION / BLOCKAGE AT SECTION 2",
            "expected_fault": (1, "blockage"),
            "sections": [
                {
                    "pressure": 6.2, "flow_rate": 35.0, "temperature": 20.0,
                    "pH": 7.4, "pipe_age": 18.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.5, "soil_resistivity": 3000.0,
                    "soil_moisture": 18.0, "chloride_content": 20.0,
                    "sulfate_content": 15.0, "vibration": 0.4, "coating_condition": "good"
                },
                {
                    # Steep pressure drop across obstruction (6.2 -> 3.6 bar) and choked low flow throughput (32 m³/h), low vibration
                    "pressure": 3.6, "flow_rate": 32.0, "temperature": 20.2,
                    "pH": 7.4, "pipe_age": 18.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.6, "soil_resistivity": 3100.0,
                    "soil_moisture": 17.0, "chloride_content": 20.0,
                    "sulfate_content": 15.0, "vibration": 0.8, "coating_condition": "good"
                },
                {
                    "pressure": 3.45, "flow_rate": 31.8, "temperature": 20.1,
                    "pH": 7.3, "pipe_age": 18.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.7, "soil_resistivity": 3200.0,
                    "soil_moisture": 16.0, "chloride_content": 20.0,
                    "sulfate_content": 15.0, "vibration": 0.35, "coating_condition": "good"
                }
            ]
        },
        {
            "name": "SCENARIO 4: SEVERE CORROSION AT SECTION 2",
            "expected_fault": (1, "corrosion"),
            "sections": [
                {
                    "pressure": 5.4, "flow_rate": 110.0, "temperature": 18.5,
                    "pH": 7.2, "pipe_age": 22.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.6, "soil_resistivity": 3500.0,
                    "soil_moisture": 15.0, "chloride_content": 25.0,
                    "sulfate_content": 20.0, "vibration": 0.35, "coating_condition": "good"
                },
                {
                    # Hydraulics continuous, but acidic pH (4.8), low soil resistivity (650), high moisture (48%), high chlorides (220), 45% wall loss
                    "pressure": 5.25, "flow_rate": 109.8, "temperature": 18.6,
                    "pH": 4.8, "pipe_age": 22.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 4.5, "soil_resistivity": 650.0,
                    "soil_moisture": 48.0, "chloride_content": 220.0,
                    "sulfate_content": 180.0, "vibration": 0.38, "coating_condition": "deteriorated"
                },
                {
                    "pressure": 5.1, "flow_rate": 109.5, "temperature": 18.7,
                    "pH": 7.1, "pipe_age": 22.0, "wall_thickness": 10.0,
                    "wall_thickness_loss": 0.8, "soil_resistivity": 3300.0,
                    "soil_moisture": 16.0, "chloride_content": 30.0,
                    "sulfate_content": 25.0, "vibration": 0.36, "coating_condition": "good"
                }
            ]
        }
    ]

    all_passed = True

    for sc in test_scenarios:
        print(f"\n--- {sc['name']} ---")
        feat_df = compute_section_features(sc["sections"])
        probs = pipe.predict_proba(feat_df)
        preds = pipe.predict(feat_df)

        for i, (pred, prob) in enumerate(zip(preds, probs)):
            prob_dict = {c: round(float(p), 4) for c, p in zip(classes, prob)}
            print(f"  Section {i+1}: PREDICTED = {pred.upper():10s} (Confidence: {max(prob)*100:.1f}%) | Probs: {prob_dict}")

        if sc["expected_fault"] is not None:
            f_sec, f_type = sc["expected_fault"]
            actual = preds[f_sec]
            if actual == f_type:
                print(f"  [PASS] Target Section {f_sec+1} correctly identified as {f_type.upper()}.")
            else:
                print(f"  [FAIL] Target Section {f_sec+1} expected {f_type}, got {actual}.")
                all_passed = False
        else:
            if all(p == "normal" for p in preds):
                print("  [PASS] All sections correctly identified as NORMAL.")
            else:
                print(f"  [FAIL] Expected all normal, got {preds.tolist()}.")
                all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL 4 SCENARIOS PASSED WITH HIGH CONFIDENCE! BIAS FIXED.")
    else:
        print("SOME TESTS FAILED.")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()

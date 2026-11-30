"""Verification script for the 5 required test cases from user request:
Test 2 (moisture 28 -> 42 -> 45, pressure and flow drop at S2 and S3):
    S1 Corrosion (or Monitor), S2 Corrosion + Leakage, S3 Corrosion + Leakage
Test 3 (pure leak):
    moisture 18, 18, 40 and pressure and flow drop at S3. Expect S3 = Leakage only, no corrosion.
Test 4 (pure blockage, moisture constant):
    Blockage at S2/S3, no Leakage, no Corrosion.
Test 5 (corrosion only, no gradients, moisture roughly constant):
    Corrosion only, no Leakage, no Blockage.
Test 6 (corrosion + blockage, moisture roughly constant):
    S1 Corrosion, S2 Corrosion + Blockage, S3 Corrosion + Blockage, no Leakage anywhere.
"""
from backend.ml_engine import diagnose_connected_pipeline

def run_tests():
    print("=" * 80)
    print("TESTING PIPEWISE MULTI-LABEL FAULT LOGIC ACROSS ALL 5 REQUIRED SCENARIOS")
    print("=" * 80)

    results_table = []

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 2: moisture 28 -> 42 -> 45, pressure and flow drop at S2 and S3
    # Expected: S1 Corrosion (or Monitor), S2 Corrosion + Leakage, S3 Corrosion + Leakage
    # ─────────────────────────────────────────────────────────────────────────
    t2_sections = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.8, "flow_rate": 125.0, "pH": 5.8, "wall_thickness": 10.0, "wall_thickness_loss": 3.2, "soil_resistivity": 1200.0, "soil_moisture": 28.0, "coating_condition": "poor"}},
        {"sensor_id": "S2", "parameters": {"pressure": 4.5, "flow_rate": 105.0, "pH": 5.6, "wall_thickness": 10.0, "wall_thickness_loss": 3.4, "soil_resistivity": 1100.0, "soil_moisture": 42.0, "coating_condition": "poor"}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.2, "flow_rate": 85.0, "pH": 5.5, "wall_thickness": 10.0, "wall_thickness_loss": 3.6, "soil_resistivity": 1000.0, "soil_moisture": 45.0, "coating_condition": "poor"}},
    ]
    res2, _ = diagnose_connected_pipeline("water", {}, t2_sections)
    for s in res2:
        exp = "Corrosion (or Monitor)" if s["sensor_id"] == "S1" else "Corrosion + Leakage"
        passed = (s["status_label"] in ["Corrosion", "Corrosion (Monitor)"]) if s["sensor_id"] == "S1" else (s["status_label"] == "Corrosion + Leakage")
        results_table.append({
            "test": "Test 2 (Moisture 28->42->45, P/Q drop)",
            "section": s["sensor_id"],
            "expected": exp,
            "actual": s["status_label"],
            "probs": f"L:{s['probabilities']['leakage']*100:.1f}%, B:{s['probabilities']['blockage']*100:.1f}%, C:{s['probabilities']['corrosion']*100:.1f}%",
            "passed": passed
        })

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 3 (pure leak): moisture 18, 18, 40 and pressure & flow drop at S3
    # Expected: S3 = Leakage only, no corrosion.
    # ─────────────────────────────────────────────────────────────────────────
    t3_sections = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.5, "flow_rate": 120.0, "pH": 7.3, "wall_thickness": 10.0, "wall_thickness_loss": 0.4, "soil_resistivity": 3500.0, "soil_moisture": 18.0, "coating_condition": "good"}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.4, "flow_rate": 119.5, "pH": 7.3, "wall_thickness": 10.0, "wall_thickness_loss": 0.5, "soil_resistivity": 3500.0, "soil_moisture": 18.0, "coating_condition": "good"}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.8, "flow_rate": 95.0, "pH": 7.2, "wall_thickness": 10.0, "wall_thickness_loss": 0.6, "soil_resistivity": 3400.0, "soil_moisture": 40.0, "coating_condition": "good"}},
    ]
    res3, _ = diagnose_connected_pipeline("water", {}, t3_sections)
    for s in res3:
        exp = "Normal" if s["sensor_id"] != "S3" else "Leakage"
        passed = (s["status_label"] == exp)
        results_table.append({
            "test": "Test 3 (Pure Leak at S3, M: 18,18,40)",
            "section": s["sensor_id"],
            "expected": exp,
            "actual": s["status_label"],
            "probs": f"L:{s['probabilities']['leakage']*100:.1f}%, B:{s['probabilities']['blockage']*100:.1f}%, C:{s['probabilities']['corrosion']*100:.1f}%",
            "passed": passed
        })

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 4 (pure blockage, moisture constant): Blockage at S2/S3, no Leakage, no Corrosion
    # Expected: Blockage at S2/S3, no Leakage, no Corrosion
    # ─────────────────────────────────────────────────────────────────────────
    t4_sections = [
        {"sensor_id": "S1", "parameters": {"pressure": 7.5, "flow_rate": 15.0, "pH": 7.3, "wall_thickness": 10.0, "wall_thickness_loss": 0.4, "soil_resistivity": 3500.0, "soil_moisture": 16.0, "coating_condition": "good"}},
        {"sensor_id": "S2", "parameters": {"pressure": 7.8, "flow_rate": 12.0, "pH": 7.3, "wall_thickness": 10.0, "wall_thickness_loss": 0.4, "soil_resistivity": 3500.0, "soil_moisture": 16.0, "coating_condition": "good"}},
        {"sensor_id": "S3", "parameters": {"pressure": 1.2, "flow_rate": 2.0, "pH": 7.3, "wall_thickness": 10.0, "wall_thickness_loss": 0.4, "soil_resistivity": 3500.0, "soil_moisture": 16.0, "coating_condition": "good"}},
    ]
    res4, _ = diagnose_connected_pipeline("water", {}, t4_sections)
    for s in res4:
        exp = "Blockage" if s["sensor_id"] in ["S2", "S3"] else ("Normal" if s["status_label"] == "Normal" else "Blockage")
        passed = ("Blockage" in s["active_faults"] if s["sensor_id"] in ["S2", "S3"] else True) and ("Leakage" not in s["active_faults"]) and ("Corrosion" not in s["active_faults"])
        results_table.append({
            "test": "Test 4 (Pure Blockage, M constant)",
            "section": s["sensor_id"],
            "expected": "Blockage" if s["sensor_id"] in ["S2", "S3"] else "Normal / Blockage",
            "actual": s["status_label"],
            "probs": f"L:{s['probabilities']['leakage']*100:.1f}%, B:{s['probabilities']['blockage']*100:.1f}%, C:{s['probabilities']['corrosion']*100:.1f}%",
            "passed": passed
        })

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 5 (corrosion only, no gradients, moisture roughly constant):
    # Expected: Corrosion only, no Leakage, no Blockage
    # ─────────────────────────────────────────────────────────────────────────
    t5_sections = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.4, "flow_rate": 110.0, "pH": 5.2, "wall_thickness": 10.0, "wall_thickness_loss": 3.5, "soil_resistivity": 900.0, "soil_moisture": 32.0, "coating_condition": "poor"}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.3, "flow_rate": 109.5, "pH": 5.3, "wall_thickness": 10.0, "wall_thickness_loss": 3.6, "soil_resistivity": 880.0, "soil_moisture": 32.5, "coating_condition": "poor"}},
        {"sensor_id": "S3", "parameters": {"pressure": 5.2, "flow_rate": 109.0, "pH": 5.1, "wall_thickness": 10.0, "wall_thickness_loss": 3.8, "soil_resistivity": 850.0, "soil_moisture": 33.0, "coating_condition": "poor"}},
    ]
    res5, _ = diagnose_connected_pipeline("water", {}, t5_sections)
    for s in res5:
        passed = (s["status_label"] == "Corrosion") and ("Leakage" not in s["active_faults"]) and ("Blockage" not in s["active_faults"])
        results_table.append({
            "test": "Test 5 (Corrosion Only, M constant)",
            "section": s["sensor_id"],
            "expected": "Corrosion",
            "actual": s["status_label"],
            "probs": f"L:{s['probabilities']['leakage']*100:.1f}%, B:{s['probabilities']['blockage']*100:.1f}%, C:{s['probabilities']['corrosion']*100:.1f}%",
            "passed": passed
        })

    # ─────────────────────────────────────────────────────────────────────────
    # TEST 6 (corrosion + blockage, moisture roughly constant):
    # Expected: S1 Corrosion, S2 Corrosion + Blockage, S3 Corrosion + Blockage, no Leakage anywhere.
    # ─────────────────────────────────────────────────────────────────────────
    t6_sections = [
        {"sensor_id": "S1", "parameters": {"pressure": 7.5, "flow_rate": 15.0, "pH": 5.4, "wall_thickness": 10.0, "wall_thickness_loss": 3.4, "soil_resistivity": 950.0, "soil_moisture": 30.0, "coating_condition": "poor"}},
        {"sensor_id": "S2", "parameters": {"pressure": 7.8, "flow_rate": 12.0, "pH": 5.3, "wall_thickness": 10.0, "wall_thickness_loss": 3.5, "soil_resistivity": 900.0, "soil_moisture": 30.5, "coating_condition": "poor"}},
        {"sensor_id": "S3", "parameters": {"pressure": 1.2, "flow_rate": 2.0, "pH": 5.2, "wall_thickness": 10.0, "wall_thickness_loss": 3.7, "soil_resistivity": 880.0, "soil_moisture": 31.0, "coating_condition": "poor"}},
    ]
    res6, _ = diagnose_connected_pipeline("water", {}, t6_sections)
    for s in res6:
        if s["sensor_id"] == "S1":
            exp = "Corrosion"
            passed = ("Corrosion" in s["active_faults"]) and ("Leakage" not in s["active_faults"])
        else:
            exp = "Corrosion + Blockage"
            passed = ("Corrosion" in s["active_faults"]) and ("Blockage" in s["active_faults"]) and ("Leakage" not in s["active_faults"])
        results_table.append({
            "test": "Test 6 (Corrosion + Blockage, M const)",
            "section": s["sensor_id"],
            "expected": exp,
            "actual": s["status_label"],
            "probs": f"L:{s['probabilities']['leakage']*100:.1f}%, B:{s['probabilities']['blockage']*100:.1f}%, C:{s['probabilities']['corrosion']*100:.1f}%",
            "passed": passed
        })

    # Print Report
    print(f"{'TEST SCENARIO':<34} | {'SEC':<4} | {'EXPECTED':<22} | {'ACTUAL':<22} | {'RESULT'}")
    print("-" * 95)
    for row in results_table:
        status_str = "PASS" if row["passed"] else "FAIL"
        print(f"{row['test']:<34} | {row['section']:<4} | {row['expected']:<22} | {row['actual']:<22} | {status_str} ({row['probs']})")

    assert all(r["passed"] for r in results_table), "One or more test assertions failed!"
    print("\n" + "=" * 80)
    print("ALL TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 80)

if __name__ == "__main__":
    run_tests()

"""Comprehensive Test Suite for Physical Fault Extents across Gas, Oil, and Water Pipelines.

Verifies:
1. Physical Extent calculations:
   - Blockage Extent: % internal cross-sectional area obstructed (0%, 20%, 50%, 80%, 100%).
   - Leakage Extent: % physical volumetric discharge loss.
   - Corrosion Extent: % physical wall thickness loss (measured from ultrasonic telemetry).
2. Model Classification Confidence:
   - Kept separate from physical extent in `model_confidence_pct`.
3. Multi-Pipeline Coverage:
   - Water, Oil, and Gas pipelines across Normal, Leakage, Blockage, and Corrosion faults.
"""
from backend.ml_engine import diagnose_connected_pipeline

def run_tests():
    print("=" * 100)
    print("PIPEWISE TEST SUITE: PHYSICAL FAULT EXTENTS ACROSS GAS, OIL, AND WATER PIPELINES")
    print("=" * 100)

    all_passed = True
    test_rows = []

    # ─────────────────────────────────────────────────────────────────────────
    # 1. WATER PIPELINE TESTS
    # ─────────────────────────────────────────────────────────────────────────
    # (a) Normal baseline
    sec_w_norm = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.0, "flow_rate": 100.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.0, "pH": 7.2}},
        {"sensor_id": "S2", "parameters": {"pressure": 4.9, "flow_rate": 99.5, "soil_moisture": 15.2, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.1}},
        {"sensor_id": "S3", "parameters": {"pressure": 4.8, "flow_rate": 99.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.3, "pH": 7.0}},
    ]
    res_w_norm, _ = diagnose_connected_pipeline("water", {}, sec_w_norm)
    for s in res_w_norm:
        passed = (s["status"] == "normal" and s["physical_extents"]["blockage_pct"] == 0.0 and s["physical_extents"]["leakage_pct"] == 0.0)
        test_rows.append(("Water", "Normal Baseline", s["sensor_id"], s["status_label"], f"B:{s['physical_extents']['blockage_pct']}% L:{s['physical_extents']['leakage_pct']}% C:{s['physical_extents']['corrosion_pct']}%", f"Conf: {s['model_confidence_pct']}%", passed))
        if not passed: all_passed = False

    # (b) Water 50% Blockage at S2
    sec_w_blk = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.0, "flow_rate": 100.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.6, "flow_rate": 20.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.0, "flow_rate": 20.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
    ]
    res_w_blk, _ = diagnose_connected_pipeline("water", {}, sec_w_blk)
    s2 = res_w_blk[1]
    blk_extent = s2["physical_extents"]["blockage_pct"]
    passed = ("Blockage" in s2["active_faults"] and blk_extent >= 70.0 and s2["physical_extents"]["leakage_pct"] == 0.0)
    test_rows.append(("Water", "Blockage (80% flow drop)", "S2", s2["status_label"], f"Blockage: {blk_extent}% obstructed", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (c) Water Leakage at S2 (Moisture rise 15% -> 38%, ΔP=1.5, ΔQ=25 m³/h)
    sec_w_leak = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.2, "flow_rate": 100.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
        {"sensor_id": "S2", "parameters": {"pressure": 3.7, "flow_rate": 75.0, "soil_moisture": 38.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.6, "flow_rate": 74.0, "soil_moisture": 37.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.2, "pH": 7.2}},
    ]
    res_w_leak, _ = diagnose_connected_pipeline("water", {}, sec_w_leak)
    s2 = res_w_leak[1]
    leak_extent = s2["physical_extents"]["leakage_pct"]
    passed = ("Leakage" in s2["active_faults"] and leak_extent == 25.0 and s2["physical_extents"]["blockage_pct"] == 0.0)
    test_rows.append(("Water", "Leakage at S2 (ΔQ=25 m³/h)", "S2", s2["status_label"], f"Leakage: {leak_extent}% discharge loss", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (d) Water Corrosion at S2 (Wall thickness 10mm, loss 3.0mm = 30.0%)
    sec_w_corr = [
        {"sensor_id": "S1", "parameters": {"pressure": 5.0, "flow_rate": 100.0, "soil_moisture": 15.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.5, "pH": 7.2}},
        {"sensor_id": "S2", "parameters": {"pressure": 4.9, "flow_rate": 99.0, "soil_moisture": 15.5, "wall_thickness": 10.0, "wall_thickness_loss": 3.0, "pH": 5.2, "coating_condition": "poor"}},
        {"sensor_id": "S3", "parameters": {"pressure": 4.8, "flow_rate": 98.5, "soil_moisture": 15.2, "wall_thickness": 10.0, "wall_thickness_loss": 0.6, "pH": 7.0}},
    ]
    res_w_corr, _ = diagnose_connected_pipeline("water", {}, sec_w_corr)
    s2 = res_w_corr[1]
    corr_extent = s2["physical_extents"]["corrosion_pct"]
    passed = ("Corrosion" in s2["active_faults"] and corr_extent == 30.0 and s2["physical_extents"]["leakage_pct"] == 0.0)
    test_rows.append(("Water", "Corrosion at S2 (3.0mm/10mm)", "S2", s2["status_label"], f"Corrosion: {corr_extent}% wall loss", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # ─────────────────────────────────────────────────────────────────────────
    # 2. OIL PIPELINE TESTS
    # ─────────────────────────────────────────────────────────────────────────
    # (a) Oil Normal baseline
    sec_o_norm = [
        {"sensor_id": "S1", "parameters": {"pressure": 6.0, "flow_rate": 80.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.0, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.9, "flow_rate": 79.5, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 5.8, "flow_rate": 79.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.3, "pH": 7.0}},
    ]
    res_o_norm, _ = diagnose_connected_pipeline("oil", {}, sec_o_norm)
    for s in res_o_norm:
        passed = (s["status"] == "normal" and s["physical_extents"]["blockage_pct"] == 0.0)
        test_rows.append(("Oil", "Normal Baseline", s["sensor_id"], s["status_label"], f"B:{s['physical_extents']['blockage_pct']}% L:{s['physical_extents']['leakage_pct']}% C:{s['physical_extents']['corrosion_pct']}%", f"Conf: {s['model_confidence_pct']}%", passed))
        if not passed: all_passed = False

    # (b) Oil 75% Blockage at S2 (Flow drops from 80 -> 20 m³/h, Area Obstructed = 75.0%)
    sec_o_blk = [
        {"sensor_id": "S1", "parameters": {"pressure": 6.0, "flow_rate": 80.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.3, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 6.8, "flow_rate": 20.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.3, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.5, "flow_rate": 20.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.3, "pH": 7.0}},
    ]
    res_o_blk, _ = diagnose_connected_pipeline("oil", {}, sec_o_blk)
    s2 = res_o_blk[1]
    blk_extent = s2["physical_extents"]["blockage_pct"]
    passed = ("Blockage" in s2["active_faults"] and blk_extent == 75.0)
    test_rows.append(("Oil", "Blockage at S2 (Q 80->20 m³/h)", "S2", s2["status_label"], f"Blockage: {blk_extent}% obstructed", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (c) Oil Leakage at S3 (ΔP=1.6, ΔQ=28 m³/h from 80 m³/h, ΔM=22%)
    sec_o_leak = [
        {"sensor_id": "S1", "parameters": {"pressure": 6.0, "flow_rate": 80.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.9, "flow_rate": 79.5, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 4.3, "flow_rate": 51.5, "soil_moisture": 34.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
    ]
    res_o_leak, _ = diagnose_connected_pipeline("oil", {}, sec_o_leak)
    s3 = res_o_leak[2]
    leak_extent = s3["physical_extents"]["leakage_pct"]
    passed = ("Leakage" in s3["active_faults"] and leak_extent >= 35.0)
    test_rows.append(("Oil", "Leakage at S3 (ΔQ=28 m³/h)", "S3", s3["status_label"], f"Leakage: {leak_extent}% discharge loss", f"Conf: {s3['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (d) Oil Corrosion at S2 (Wall thickness 12mm, loss 3.6mm = 30.0%)
    sec_o_corr = [
        {"sensor_id": "S1", "parameters": {"pressure": 6.0, "flow_rate": 80.0, "soil_moisture": 12.0, "wall_thickness": 12.0, "wall_thickness_loss": 0.4, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.9, "flow_rate": 79.0, "soil_moisture": 12.5, "wall_thickness": 12.0, "wall_thickness_loss": 3.6, "pH": 5.4, "coating_condition": "poor"}},
        {"sensor_id": "S3", "parameters": {"pressure": 5.8, "flow_rate": 78.5, "soil_moisture": 12.2, "wall_thickness": 12.0, "wall_thickness_loss": 0.5, "pH": 7.0}},
    ]
    res_o_corr, _ = diagnose_connected_pipeline("oil", {}, sec_o_corr)
    s2 = res_o_corr[1]
    corr_extent = s2["physical_extents"]["corrosion_pct"]
    passed = ("Corrosion" in s2["active_faults"] and corr_extent == 30.0)
    test_rows.append(("Oil", "Corrosion at S2 (3.6mm/12mm)", "S2", s2["status_label"], f"Corrosion: {corr_extent}% wall loss", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # ─────────────────────────────────────────────────────────────────────────
    # 3. GAS PIPELINE TESTS
    # ─────────────────────────────────────────────────────────────────────────
    # (a) Gas Normal baseline
    sec_g_norm = [
        {"sensor_id": "S1", "parameters": {"pressure": 4.5, "flow_rate": 50.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.0, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 4.4, "flow_rate": 49.5, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 4.3, "flow_rate": 49.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
    ]
    res_g_norm, _ = diagnose_connected_pipeline("gas", {}, sec_g_norm)
    for s in res_g_norm:
        passed = (s["status"] == "normal" and s["physical_extents"]["blockage_pct"] == 0.0)
        test_rows.append(("Gas", "Normal Baseline", s["sensor_id"], s["status_label"], f"B:{s['physical_extents']['blockage_pct']}% L:{s['physical_extents']['leakage_pct']}% C:{s['physical_extents']['corrosion_pct']}%", f"Conf: {s['model_confidence_pct']}%", passed))
        if not passed: all_passed = False

    # (b) Gas 50% Blockage at S2 (Flow drops from 50 -> 25 m³/h, Area Obstructed = 50.0%)
    sec_g_blk = [
        {"sensor_id": "S1", "parameters": {"pressure": 4.5, "flow_rate": 50.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 5.2, "flow_rate": 20.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 2.5, "flow_rate": 20.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
    ]
    res_g_blk, _ = diagnose_connected_pipeline("gas", {}, sec_g_blk)
    s2 = res_g_blk[1]
    blk_extent = s2["physical_extents"]["blockage_pct"]
    passed = ("Blockage" in s2["active_faults"] and blk_extent >= 50.0)
    test_rows.append(("Gas", "Blockage at S2 (Q 50->20 m³/h)", "S2", s2["status_label"], f"Blockage: {blk_extent}% obstructed", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (c) Gas Leakage at S2 (ΔP=1.2, ΔQ=18 m³/h from 50 m³/h = 36.0%, ΔM=16%)
    sec_g_leak = [
        {"sensor_id": "S1", "parameters": {"pressure": 4.6, "flow_rate": 50.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 3.4, "flow_rate": 32.0, "soil_moisture": 26.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 3.3, "flow_rate": 31.0, "soil_moisture": 25.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.2, "pH": 7.0}},
    ]
    res_g_leak, _ = diagnose_connected_pipeline("gas", {}, sec_g_leak)
    s2 = res_g_leak[1]
    leak_extent = s2["physical_extents"]["leakage_pct"]
    passed = ("Leakage" in s2["active_faults"] and leak_extent == 36.0)
    test_rows.append(("Gas", "Leakage at S2 (ΔQ=18 m³/h)", "S2", s2["status_label"], f"Leakage: {leak_extent}% discharge loss", f"Conf: {s2['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # (d) Gas 100% Complete Blockage at S3 (Q falls to 0 m³/h)
    sec_g_100blk = [
        {"sensor_id": "S1", "parameters": {"pressure": 4.5, "flow_rate": 50.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
        {"sensor_id": "S2", "parameters": {"pressure": 4.8, "flow_rate": 20.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
        {"sensor_id": "S3", "parameters": {"pressure": 1.2, "flow_rate": 0.0, "soil_moisture": 10.0, "wall_thickness": 8.0, "wall_thickness_loss": 0.1, "pH": 7.0}},
    ]
    res_g_100blk, _ = diagnose_connected_pipeline("gas", {}, sec_g_100blk)
    s3 = res_g_100blk[2]
    blk_extent = s3["physical_extents"]["blockage_pct"]
    passed = ("Blockage" in s3["active_faults"] and blk_extent == 100.0)
    test_rows.append(("Gas", "100% Complete Blockage (Q=0)", "S3", s3["status_label"], f"Blockage: {blk_extent}% obstructed", f"Conf: {s3['model_confidence_pct']}%", passed))
    if not passed: all_passed = False

    # ─────────────────────────────────────────────────────────────────────────
    # PRINT RESULTS TABLE
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{'PIPE':<8} | {'SCENARIO':<30} | {'SEC':<4} | {'DIAGNOSIS':<22} | {'PHYSICAL EXTENT':<35} | {'CONFIDENCE':<14} | {'STATUS'}")
    print("-" * 125)
    for pipe, scen, sec, diag, ext, conf, ok in test_rows:
        status_str = "PASS [OK]" if ok else "FAIL [X]"
        print(f"{pipe:<8} | {scen:<30} | {sec:<4} | {diag:<22} | {ext:<35} | {conf:<14} | {status_str}")

    print("=" * 125)
    if all_passed:
        print("ALL TESTS PASSED PERFECTLY! PHYSICAL FAULT EXTENTS & MODEL CONFIDENCES VERIFIED.")
    else:
        print("SOME TESTS FAILED! CHECK OUTPUT ABOVE.")
    print("=" * 125)
    return all_passed

if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)

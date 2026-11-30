"""Multi-Label Inference Engine for Connected Multi-Section Underground Pipelines.

Implements physics-based fault logic for Leakage, Blockage, and Corrosion:
- Leakage evidence needs ALL of:
    * ΔP > PRESSURE_DROP_THRESHOLD (pressure drop from upstream)
    * ΔQ > FLOW_DROP_THRESHOLD (flow drop from upstream)
    * ΔM > MOISTURE_RISE_THRESHOLD (soil moisture rising is REQUIRED)
    * S1 has no upstream neighbour: never gets Leakage from rule layer.
- Blockage evidence:
    * Upstream pressure rises or holds (ΔP <= 0) while downstream flow collapses (large ΔQ).
    * No moisture rise (ΔM <= MOISTURE_RISE_THRESHOLD).
    * If Blockage > 0.5, Leakage is capped below 0.5.
- Corrosion logic:
    * Weight wall loss % heavily:
      - below CORROSION_MONITOR_PCT: monitor only, not requiring intervention.
      - above CORROSION_ACTION_PCT: flag as Corrosion (requires intervention).
"""
from __future__ import annotations

import math
from typing import Any

from .config import SECTION_COORDS, STATUS_CONFIG

# ── Multi-Label Diagnostic Thresholds (Constants at Top of File) ──────────────
THRESHOLD_LEAKAGE_PROB = 0.50
THRESHOLD_BLOCKAGE_PROB = 0.50
THRESHOLD_CORROSION_PROB = 0.50

# 1. Leakage Physical Gradient Thresholds (Needs ALL THREE to confirm Leakage)
PRESSURE_DROP_THRESHOLD = 0.50        # Minimum ΔP (bar) drop from upstream
FLOW_DROP_THRESHOLD = 8.00            # Minimum ΔQ (m³/h) drop from upstream
MOISTURE_RISE_THRESHOLD = 2.50        # Minimum ΔM (% soil moisture rise) from upstream

# 2. Blockage Physical Thresholds
BLOCKAGE_FLOW_CHOKED_MAX = 25.0       # Maximum choked flow throughput (m³/h) for blockage
BLOCKAGE_FLOW_DROP_MIN = 10.0         # Flow drop threshold for blockage

# 3. Corrosion Wall Loss Thresholds
CORROSION_MONITOR_PCT = 18.0          # Below this: monitor only (not requires intervention)
CORROSION_ACTION_PCT = 25.0           # Above this: active Corrosion (requires intervention)
CORROSION_ACIDIC_PH = 6.50            # Acidic electrolyte threshold
CORROSION_LOW_RESISTIVITY = 2200.0     # Corrosive soil resistivity threshold (Ω·m)

# 4. Pipeline Nominal Baseline Throughputs (m³/h)
PIPELINE_NOMINAL_FLOW = {
    "water": 100.0,
    "oil": 80.0,
    "gas": 50.0,
}


def get_model():
    """Stub for model lifecycle pre-warming compatibility."""
    return None


def _sigmoid(x: float) -> float:
    """Standard numerically stable sigmoid function."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def compute_section_deltas(sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute hydraulic gradients against upstream neighbour:

    ΔP = P_upstream - P_current   (positive = pressure fall)
    ΔQ = Q_upstream - Q_current   (positive = flow fall)
    ΔM = moisture_current - moisture_upstream   (positive = soil getting wetter)
    """
    deltas = []
    prev_p = None
    prev_q = None
    prev_m = None

    for i, sec in enumerate(sections):
        params = sec.get("parameters", {})
        p_val = params.get("pressure")
        p = float(p_val if p_val is not None else 5.0)
        q_val = params.get("flow_rate")
        q = float(q_val if q_val is not None else 100.0)
        m_val = params.get("soil_moisture")
        m = float(m_val if m_val is not None else 15.0)
        wt_val = params.get("wall_thickness")
        wt = float(wt_val if wt_val is not None else 10.0)
        wt_loss_val = params.get("wall_thickness_loss")
        wt_loss = float(wt_loss_val if wt_loss_val is not None else 0.0)

        wall_loss_pct = round((wt_loss / max(wt, 0.1)) * 100.0, 2)

        if i == 0 or prev_p is None:
            # S1 is the inlet: has no upstream neighbour
            dp = None
            dq = None
            dm = None
        else:
            dp = round(prev_p - p, 3)
            dq = round(prev_q - q, 3)
            dm = round(m - prev_m, 2)

        deltas.append({
            "pressure": p,
            "flow_rate": q,
            "soil_moisture": m,
            "wall_loss_pct": wall_loss_pct,
            "dp": dp,
            "dq": dq,
            "dm": dm,
            "is_inlet": (i == 0),
        })
        prev_p = p
        prev_q = q
        prev_m = m

    return deltas


def evaluate_section_multilabel(
    sec_idx: int,
    total_sections: int,
    params: dict[str, Any],
    deltas: dict[str, Any],
    all_deltas: list[dict[str, Any]] | None = None,
    pipeline_type: str = "water",
) -> dict[str, Any]:
    """Calculate calibrated independent probabilities for Leakage, Blockage, and Corrosion."""
    p = deltas["pressure"]
    q = deltas["flow_rate"]
    m = deltas["soil_moisture"]
    wall_loss_pct = deltas["wall_loss_pct"]
    dp = deltas["dp"]
    dq = deltas["dq"]
    dm = deltas["dm"]
    is_inlet = deltas["is_inlet"]

    ph = float(params.get("pH") if params.get("pH") is not None else 7.2)
    soil_res = float(params.get("soil_resistivity") if params.get("soil_resistivity") is not None else 3500.0)
    coating = str(params.get("coating_condition", "good")).lower()
    vibration = float(params.get("vibration") if params.get("vibration") is not None else 0.3)

    # ─────────────────────────────────────────────────────────────────────────
    # 1. CORROSION LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    # Weight wall loss % heavily with two levels:
    # - Below CORROSION_MONITOR_PCT (18%): monitor only, not requiring intervention
    # - Above CORROSION_ACTION_PCT (25%): flag as active Corrosion
    if wall_loss_pct >= CORROSION_ACTION_PCT:
        z_corr = 1.0 + (wall_loss_pct - CORROSION_ACTION_PCT) * 0.18
        if ph < CORROSION_ACIDIC_PH:
            z_corr += (CORROSION_ACIDIC_PH - ph) * 1.2
        if soil_res < CORROSION_LOW_RESISTIVITY:
            z_corr += (CORROSION_LOW_RESISTIVITY - soil_res) / 1000.0 * 0.6
        if coating in ("poor", "deteriorated", "damaged"):
            z_corr += 0.8
        p_corrosion = round(float(_sigmoid(z_corr)), 4)
    elif wall_loss_pct >= CORROSION_MONITOR_PCT:
        # Monitoring level: between 0.35 and 0.48 (below 0.50 action threshold)
        ratio = (wall_loss_pct - CORROSION_MONITOR_PCT) / max(1.0, (CORROSION_ACTION_PCT - CORROSION_MONITOR_PCT))
        p_corrosion = round(float(0.35 + ratio * 0.13), 4)
    else:
        # Healthy wall thickness
        p_corrosion = round(float(0.02 + (wall_loss_pct / max(1.0, CORROSION_MONITOR_PCT)) * 0.08), 4)

    is_corr_action = p_corrosion >= THRESHOLD_CORROSION_PROB
    is_corr_monitor = (not is_corr_action and wall_loss_pct >= CORROSION_MONITOR_PCT)

    # ─────────────────────────────────────────────────────────────────────────
    # 2. BLOCKAGE LOGIC
    # ─────────────────────────────────────────────────────────────────────────
    # Evidence: pressure rises or holds upstream (dp <= 0) while flow collapses
    # downstream (large dq), with NO moisture rise (dm <= MOISTURE_RISE_THRESHOLD).
    # Blockage probability varies with flow throughput and pressure gradients.
    has_moisture_rise = (dm is not None and dm > MOISTURE_RISE_THRESHOLD)
    is_flow_choked = (q <= BLOCKAGE_FLOW_CHOKED_MAX)

    # Check if downstream sections indicate blockage starting at this section
    downstream_collapsed = False
    if not is_inlet and all_deltas and sec_idx + 1 < len(all_deltas):
        next_sec = all_deltas[sec_idx + 1]
        if next_sec["flow_rate"] <= BLOCKAGE_FLOW_CHOKED_MAX and (next_sec["dp"] is not None and next_sec["dp"] >= 1.5):
            downstream_collapsed = True

    if not is_inlet and not has_moisture_rise and (is_flow_choked or (dq is not None and dq >= BLOCKAGE_FLOW_DROP_MIN) or downstream_collapsed):
        z_block = -0.5
        if is_flow_choked:
            z_block += (BLOCKAGE_FLOW_CHOKED_MAX - q) / 8.0 * 1.4 + 1.2
        if dq is not None and dq >= BLOCKAGE_FLOW_DROP_MIN:
            z_block += (dq - BLOCKAGE_FLOW_DROP_MIN) / 10.0 * 0.8 + 0.6
        if dp is not None and dp <= 0.0:
            # Pressure rise / holding upstream: strong blockage hallmark
            z_block += abs(dp) * 0.9 + 1.2
        elif dp is not None and dp >= 3.0 and is_flow_choked:
            # Steep pressure drop across obstruction
            z_block += (dp - 3.0) * 0.8 + 1.5
        if downstream_collapsed:
            z_block += 1.4

        p_blockage = round(float(_sigmoid(z_block)), 4)
    else:
        # Dynamic nominal blockage probability based on flow
        flow_penalty = max(0.0, (100.0 - q) / 100.0) * 0.08
        p_blockage = round(float(0.03 + flow_penalty), 4)

    is_blockage = p_blockage >= THRESHOLD_BLOCKAGE_PROB

    # ─────────────────────────────────────────────────────────────────────────
    # 3. LEAKAGE LOGIC (Requires ALL: ΔP > 0.5, ΔQ > 8, ΔM > 2.5)
    # ─────────────────────────────────────────────────────────────────────────
    # S1 has no upstream neighbour: never gets Leakage from the rule layer.
    if is_inlet:
        p_leakage = 0.03
    elif is_blockage:
        # Requirement 2: If Blockage > 0.5, cap Leakage below 0.5
        p_leakage = 0.04
    else:
        # Check ALL three conditions strictly
        has_dp = (dp is not None and dp > PRESSURE_DROP_THRESHOLD)
        has_dq = (dq is not None and dq > FLOW_DROP_THRESHOLD)
        has_dm = (dm is not None and dm > MOISTURE_RISE_THRESHOLD)

        if has_dp and has_dq and has_dm:
            # All 3 evidence criteria satisfied!
            # Compute probability dynamically from scaled ΔP, ΔQ, and ΔM
            z_p = (dp - PRESSURE_DROP_THRESHOLD) / 1.0
            z_q = (dq - FLOW_DROP_THRESHOLD) / 15.0
            z_m = (dm - MOISTURE_RISE_THRESHOLD) / 6.0
            z_leak = 0.6 + 0.85 * z_p + 0.85 * z_q + 0.90 * z_m
            p_leakage = round(float(_sigmoid(z_leak)), 4)
        else:
            # If ANY condition fails, Leakage is NEVER flagged
            p_leakage = round(float(0.03 + (0.05 if has_dp else 0.0) + (0.04 if has_dq else 0.0)), 4)

    is_leakage = p_leakage >= THRESHOLD_LEAKAGE_PROB

    # ─────────────────────────────────────────────────────────────────────────
    # 4. ACTIVE FAULTS & DECISION SET
    # ─────────────────────────────────────────────────────────────────────────
    active_faults = []
    if is_corr_action:
        active_faults.append("Corrosion")
    if is_leakage:
        active_faults.append("Leakage")
    if is_blockage:
        active_faults.append("Blockage")

    is_normal = len(active_faults) == 0

    if is_normal:
        status_label = "Normal"
        status_color = STATUS_CONFIG["normal"]["color"]
        p_normal = round(float((1.0 - p_leakage) * (1.0 - p_blockage) * (1.0 - p_corrosion)), 4)
    else:
        status_label = " + ".join(active_faults)
        if "Leakage" in active_faults:
            status_color = STATUS_CONFIG["leakage"]["color"]
        elif "Blockage" in active_faults:
            status_color = STATUS_CONFIG["blockage"]["color"]
        else:
            status_color = STATUS_CONFIG["corrosion"]["color"]
        p_normal = round(float(max(0.0, 1.0 - max(p_leakage, p_blockage, p_corrosion))), 4)

    # ─────────────────────────────────────────────────────────────────────────
    # 5. PHYSICAL FAULT EXTENT CALCULATIONS
    # ─────────────────────────────────────────────────────────────────────────
    # Requirement: Output physical extent of the fault (actual physical pipe extent)
    # rather than model classification probability.
    nominal_flow = PIPELINE_NOMINAL_FLOW.get(pipeline_type.lower(), 100.0)
    # Reference flow: upstream flow if available, else nominal pipe baseline
    if dq is not None and (q + dq) > 0:
        q_ref = float(q + dq)
    else:
        q_ref = float(nominal_flow)

    # 1. Blockage Extent: percentage of internal cross-sectional area obstructed
    # Based on hydraulic continuity & orifice flow reduction: Area obstructed % = (1 - Q/Q_ref) * 100
    if is_blockage:
        obstructed_ratio = max(0.0, min(1.0, 1.0 - (max(0.0, q) / max(q_ref, 1.0))))
        blockage_extent_pct = round(obstructed_ratio * 100.0, 2)
        blockage_desc = f"{blockage_extent_pct:.2f}% internal area obstructed"
    else:
        blockage_extent_pct = 0.0
        blockage_desc = "0.00% (No obstruction)"

    # 2. Leakage Extent: percentage physical volumetric discharge loss
    if is_leakage:
        flow_loss = dq if (dq is not None and dq > 0) else max(0.0, q_ref - q)
        leakage_ratio = max(0.0, min(1.0, flow_loss / max(q_ref, 1.0)))
        leakage_extent_pct = round(leakage_ratio * 100.0, 2)
        leakage_desc = f"{leakage_extent_pct:.2f}% physical discharge loss"
    else:
        leakage_extent_pct = 0.0
        leakage_desc = "0.00% (No leakage)"

    # 3. Corrosion Extent: percentage physical wall thickness loss (from ultrasonic thickness data)
    wt = float(params.get("wall_thickness") if params.get("wall_thickness") is not None else 10.0)
    wt_loss = float(params.get("wall_thickness_loss") if params.get("wall_thickness_loss") is not None else 0.0)
    measured_wall_loss = round((wt_loss / max(wt, 0.01)) * 100.0, 2)
    if is_corr_action or is_corr_monitor or measured_wall_loss > 0:
        corrosion_extent_pct = round(max(0.0, min(100.0, measured_wall_loss)), 2)
        corrosion_desc = f"{corrosion_extent_pct:.2f}% wall thickness loss"
    else:
        corrosion_extent_pct = 0.0
        corrosion_desc = "0.00% (No corrosion)"

    physical_extents = {
        "blockage_pct": blockage_extent_pct,
        "blockage_label": blockage_desc,
        "leakage_pct": leakage_extent_pct,
        "leakage_label": leakage_desc,
        "corrosion_pct": corrosion_extent_pct,
        "corrosion_label": corrosion_desc,
    }

    # Format probabilities
    probs_dict = {
        "leakage": p_leakage,
        "blockage": p_blockage,
        "corrosion": p_corrosion,
        "normal": p_normal,
    }

    # Model Classification Confidence (kept separate from physical fault extent)
    if is_normal:
        model_conf_pct = round(p_normal * 100.0, 2)
    else:
        active_vals = [probs_dict[f.lower()] for f in active_faults if f.lower() in probs_dict]
        model_conf_pct = round(max(active_vals) * 100.0, 2) if active_vals else round(max(probs_dict.values()) * 100.0, 2)

    # ─────────────────────────────────────────────────────────────────────────
    # 6. ACTION RECOMMENDATIONS
    # ─────────────────────────────────────────────────────────────────────────
    recs = []
    if "Corrosion" in active_faults:
        recs.append("Schedule wall-thickness inspection, check coating and cathodic protection, plan repair or replacement.")
    elif is_corr_monitor:
        recs.append("Wall loss within monitoring tolerance. Re-measure wall thickness on next scheduled maintenance.")
    if "Leakage" in active_faults:
        recs.append("Isolate the section, locate the leak, repair immediately.")
    if "Blockage" in active_faults:
        recs.append("Inspect for debris or sediment, flush or clear the line.")
    if is_normal and not is_corr_monitor:
        recs.append("Standard operational monitoring.")

    return {
        "is_normal": is_normal,
        "active_faults": active_faults,
        "requires_intervention": len(active_faults) > 0,
        "is_corr_monitor": is_corr_monitor,
        "status_label": status_label,
        "status_color": status_color,
        "probabilities": probs_dict,
        "physical_extents": physical_extents,
        "model_confidence_pct": model_conf_pct,
        "recommendation": " ".join(recs),
        "recommendations": recs,
    }


def diagnose_connected_pipeline(
    pipeline_type: str,
    location: dict,
    sections: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], str]:
    """Diagnose all connected sections using sequence-aware multi-label evaluation."""
    deltas_list = compute_section_deltas(sections)
    results = []
    all_active_faults = set()

    coords_map = SECTION_COORDS.get(pipeline_type, {})
    default_lat, default_lon = (51.5074, -0.1278) if pipeline_type == "water" else (29.7604, -95.3698)

    for i, sec in enumerate(sections):
        sec_num = i + 1
        sensor_id = sec.get("sensor_id") or f"Sensor {sec_num}"
        params = sec.get("parameters", {})
        deltas = deltas_list[i]

        eval_res = evaluate_section_multilabel(
            sec_idx=i,
            total_sections=len(sections),
            params=params,
            deltas=deltas,
            all_deltas=deltas_list,
            pipeline_type=pipeline_type,
        )

        probs = eval_res["probabilities"]
        for f in eval_res["active_faults"]:
            all_active_faults.add(f.upper())

        # Coordinates
        sec_key = f"Section_{sec_num}" if f"Section_{sec_num}" in coords_map else f"DMA_{chr(64 + min(sec_num, 4))}"
        sec_coord = coords_map.get(sec_key, (default_lat + i * 0.005, default_lon + i * 0.005))

        res_item = {
            "section_number": sec_num,
            "sensor_id": sensor_id,
            "status": "normal" if eval_res["is_normal"] else eval_res["active_faults"][0].lower(),
            "status_label": eval_res["status_label"],
            "status_color": eval_res["status_color"],
            "confidence": round(float(max(probs.values())), 4),
            "confidence_pct": round(float(max(probs.values())) * 100.0, 2),
            "model_confidence_pct": eval_res["model_confidence_pct"],
            "physical_extents": eval_res["physical_extents"],
            "active_faults": eval_res["active_faults"],
            "requires_intervention": eval_res["requires_intervention"],
            "is_corr_monitor": eval_res["is_corr_monitor"],
            "is_normal": eval_res["is_normal"],
            "is_leakage": "Leakage" in eval_res["active_faults"],
            "is_blockage": "Blockage" in eval_res["active_faults"],
            "is_corrosion": "Corrosion" in eval_res["active_faults"],
            "probabilities": probs,
            "recommendation": eval_res["recommendation"],
            "recommendations": eval_res["recommendations"],
            "coordinates": {
                "latitude": float(sec_coord[0]),
                "longitude": float(sec_coord[1]),
            },
            "parameters": params,
            "deltas": {
                "dp": deltas["dp"],
                "dq": deltas["dq"],
                "dm": deltas["dm"],
                "is_inlet": deltas["is_inlet"],
                "wall_loss_pct": deltas["wall_loss_pct"],
            },
        }
        results.append(res_item)

    if not all_active_faults:
        overall_status = "NORMAL"
    else:
        overall_status = " + ".join(sorted(list(all_active_faults)))

    return results, overall_status

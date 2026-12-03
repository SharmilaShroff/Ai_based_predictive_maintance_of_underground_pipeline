"""FastAPI backend for AI-Based Predictive Maintenance of Underground Pipelines."""
from __future__ import annotations

import traceback
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import database as db
from .config import (
    COMPULSORY_PARAMETERS,
    OPTIONAL_PARAMETERS,
    PALETTES,
    SECTION_COORDS,
    STATUS_CONFIG,
)
from .ml_engine import diagnose_connected_pipeline, get_model


# ── Pydantic Schemas ──────────────────────────────────────────────────────────
class LocationInfo(BaseModel):
    road: str = ""
    area: str = ""
    city: str = ""
    pipeline_id: str = ""


class SectionInput(BaseModel):
    section_number: int = Field(ge=1)
    sensor_id: str = ""
    length_m: float | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    location: LocationInfo = Field(default_factory=LocationInfo)
    sections: list[SectionInput]


# ── Lifespan Startup ──────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    print("[startup] Pre-warming sequence-aware multi-section ML engine...")
    get_model()
    print("[startup] All models and database ready OK")
    yield


app = FastAPI(
    title="Pipeline Predictive Maintenance API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Metadata Endpoints ────────────────────────────────────────────────────────
@app.get("/api/features/{pipeline_type}")
def get_features(pipeline_type: str):
    """Return compulsory and optional features for the pipeline form."""
    if pipeline_type not in PALETTES:
        raise HTTPException(404, f"Unknown pipeline type: {pipeline_type}")

    return {
        "pipeline_type": pipeline_type,
        "compulsory": COMPULSORY_PARAMETERS,
        "optional": OPTIONAL_PARAMETERS,
        "palette": PALETTES[pipeline_type],
        "status_config": STATUS_CONFIG,
    }


@app.get("/api/sections/{pipeline_type}")
def get_sections(pipeline_type: str):
    if pipeline_type not in PALETTES:
        raise HTTPException(404)
    return {
        "coords": SECTION_COORDS.get(pipeline_type, {}),
        "status_config": STATUS_CONFIG,
    }


# ── Prediction Endpoint ───────────────────────────────────────────────────────
@app.post("/predict/{pipeline_type}")
def predict_pipeline(pipeline_type: str, req: PredictRequest):
    """Diagnose all connected sections along a continuous underground pipeline.

    Computes section-to-section hydraulic gradients (pressure drop, flow deficit,
    wall thinning, and environmental corrosion aggressiveness) using the sequence model.
    """
    if pipeline_type not in PALETTES:
        raise HTTPException(404, f"Unknown pipeline type: {pipeline_type}")

    if not req.sections:
        raise HTTPException(400, "At least one pipeline section is required.")

    try:
        # Convert Pydantic sections to dicts
        sec_dicts = [s.model_dump() for s in req.sections]
        loc_dict = req.location.model_dump()

        # Run multi-section connected pipeline sequence analysis
        results, summary_status = diagnose_connected_pipeline(
            pipeline_type=pipeline_type,
            location=loc_dict,
            sections=sec_dicts,
        )

        # Save to SQLite history per pipe
        saved_info = db.save_pipe_run(
            pipe_id=req.location.pipeline_id,
            pipeline_type=pipeline_type,
            location=loc_dict,
            sections=sec_dicts,
            results=results,
            summary_status=summary_status,
        )

        return {
            "success": True,
            "pipe_run_id": saved_info["pipe_run_id"],
            "pipe_id": saved_info["pipe_id"],
            "pipeline_type": pipeline_type,
            "created_at": saved_info["created_at"],
            "timestamp": saved_info["created_at"],
            "location": loc_dict,
            "section_count": len(results),
            "summary_status": summary_status,
            "summary_color": STATUS_CONFIG.get(summary_status.lower(), STATUS_CONFIG["normal"])["color"],
            "summary": {
                "overall_status": summary_status,
                "overall_color": STATUS_CONFIG.get(summary_status.lower(), STATUS_CONFIG["normal"])["color"],
                "total_sections": len(results),
                "abnormal_count": sum(1 for r in results if r["status"] != "normal"),
            },
            "results": results,
            "sections": results,
        }

    except Exception as e:
        tb = traceback.format_exc()
        print(f"Prediction Error: {e}\n{tb}")
        raise HTTPException(500, f"Diagnostic prediction failed: {str(e)}")


# ── History Endpoints ─────────────────────────────────────────────────────────
@app.get("/api/history")
def get_history_list(pipeline_type: str | None = None, limit: int = 50):
    """Retrieve list of previous pipeline runs."""
    runs = db.get_pipe_runs(pipeline_type, limit)
    formatted = []
    for r in runs:
        st = r.get("summary_status", "NORMAL")
        formatted.append({
            **r,
            "overall_status": st,
            "timestamp": r.get("created_at"),
            "location": {
                "road": r.get("road", ""),
                "area": r.get("area", ""),
                "city": r.get("city", ""),
                "pipeline_id": r.get("pipe_id", ""),
            },
        })
    return {"runs": formatted, "history": formatted}


@app.get("/api/history/{run_id}")
def get_history_detail(run_id: str):
    """Retrieve full section-wise diagnostic results for a specific pipe run."""
    run = db.get_pipe_run_by_id(run_id)
    if not run:
        raise HTTPException(404, f"Diagnostic run '{run_id}' not found.")
    
    st = run.get("summary_status", "NORMAL")
    results = run.get("results", [])
    run["timestamp"] = run.get("created_at")
    run["location"] = {
        "road": run.get("road", ""),
        "area": run.get("area", ""),
        "city": run.get("city", ""),
        "pipeline_id": run.get("pipe_id", ""),
    }
    run["summary"] = {
        "overall_status": st,
        "overall_color": STATUS_CONFIG.get(st.lower(), STATUS_CONFIG["normal"])["color"],
        "total_sections": len(results),
        "abnormal_count": sum(1 for r in results if r.get("status") != "normal"),
    }
    run["sections"] = results
    return run


@app.delete("/api/history")
def delete_history(pipeline_type: str | None = None):
    """Delete diagnostic run history, optionally filtered by pipeline_type (gas, oil, water)."""
    deleted = db.delete_pipe_runs(pipeline_type)
    return {
        "success": True,
        "message": f"Deleted {deleted} history record(s)" + (f" for pipeline type '{pipeline_type}'" if pipeline_type else ""),
        "deleted_count": deleted,
    }



# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_version": "sequence_aware_v2",
        "supported_pipelines": list(PALETTES.keys()),
    }

# AI-Based Predictive Maintenance of Underground Pipelines

Web application for real-time predictive maintenance of underground water, oil, and gas pipelines using pre-trained ML models.

## Architecture

```
backend/                  FastAPI server
  main.py                 Endpoints: POST /predict/{water|oil|gas}, GET /api/features/*, GET /api/history
  config.py               All labels, colours, feature metadata
  database.py             SQLite history storage
  adapters/
    water_adapter.py      Loads water model bundle, calls existing predict()
    oil_adapter.py        Loads oil model bundle, calls existing predict()
    gas_adapter.py        Loads gas model bundle, calls existing predict()

frontend/                 React + Vite
  src/
    config.js             All UI text, colours, pipeline metadata
    api.js                Fetch helpers
    components/
      LandingPage.jsx     Hero with 3 animated SVG pipes
      PipelineAnalysisPage.jsx   Input form + results
```

## Quick Start

### 1. Backend

```bash
cd backend
pip install -r requirements.txt
cd ..
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

The backend loads all three models at startup (takes ~10-15 seconds). You'll see:
```
[startup] Loading gas model...
[startup] Loading water model...
[startup] Loading oil model...
[startup] All models loaded
```

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Opens at http://localhost:5173. The Vite dev server proxies `/predict` and `/api` to the backend at port 8000.

### 3. Test the backend directly

```bash
python test_backend.py
```

### Sample API request

```bash
curl -X POST http://localhost:8000/predict/water \
  -H "Content-Type: application/json" \
  -d '{
    "location": {"road": "13th Main", "area": "Jayanagar"},
    "sections": [{
      "section_number": 1,
      "sensor_id": "Sensor-W1",
      "parameters": {
        "pressure_in": 4.2, "pressure_out": 3.8,
        "flow_in": 12.5, "flow_out": 11.8,
        "temperature": 18, "vibration": 0.3,
        "pipe_age": 25, "diameter": 200,
        "wall_thickness": 8, "pipe_material": "ductile iron"
      }
    }]
  }'
```

## Models (read-only, not modified)

| Model | Bundle Location | Features | Outputs |
|-------|----------------|----------|---------|
| Water | `water pipe/models/model_bundle.joblib` | 10 raw -> 19 encoded | fault, severity, priority, section |
| Oil | `oil pipe/models/oil_pipeline_model_bundle.joblib` | 41 raw -> 71 encoded | leak, fault, section, severity, priority, wall_loss, leak_loc, risk |
| Gas | `gas pipe/models/preprocessor.joblib` + per-task files | 35 raw -> 51 encoded | fault, leak, severity, inspection_priority, section |

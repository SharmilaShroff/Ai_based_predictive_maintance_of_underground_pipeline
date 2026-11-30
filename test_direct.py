from backend.main import predict_pipeline, PredictRequest, LocationInfo, SectionInput, get_history_detail
from backend.database import init_db

init_db()

req = PredictRequest(
    location=LocationInfo(road="MG Road", area="Sector 4", pipeline_id="WATER-001"),
    sections=[
        SectionInput(section_number=1, sensor_id="S1", parameters={"pressure": 5.8, "flow_rate": 120.0, "temperature": 18.0, "pH": 7.3, "pipe_age": 10.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.4, "soil_resistivity": 3800.0, "soil_moisture": 14.0, "chloride_content": 20.0, "coating_condition": "good"}),
        SectionInput(section_number=2, sensor_id="S2", parameters={"pressure": 4.1, "flow_rate": 85.0, "temperature": 18.8, "pH": 7.1, "pipe_age": 14.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.8, "soil_resistivity": 2800.0, "soil_moisture": 30.0, "chloride_content": 25.0, "coating_condition": "fair"}),
        SectionInput(section_number=3, sensor_id="S3", parameters={"pressure": 3.9, "flow_rate": 84.5, "temperature": 18.7, "pH": 7.1, "pipe_age": 14.0, "wall_thickness": 10.0, "wall_thickness_loss": 0.7, "soil_resistivity": 2900.0, "soil_moisture": 22.0, "chloride_content": 25.0, "coating_condition": "good"})
    ]
)

res = predict_pipeline("water", req)
print("PREDICT STATUS:", res["success"], "RUN ID:", res["pipe_run_id"])
print("OVERALL STATUS:", res["summary"]["overall_status"])
for s in res["sections"]:
    sec_num = s["section_number"]
    cond = s["status_label"]
    conf = s["confidence_pct"]
    probs = s["probabilities"]
    print(f"  Section {sec_num}: {cond} (Confidence {conf}%) | Probs: {probs}")

rec = get_history_detail(res["pipe_run_id"])
print("HISTORY DETAIL RETRIEVED OK! Pipe run id:", rec["pipe_run_id"], "Sections count:", len(rec["sections"]))
print("ALL DIRECT TESTS COMPLETED PERFECTLY!")

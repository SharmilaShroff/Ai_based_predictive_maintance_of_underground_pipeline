import sys
from pathlib import Path

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import predict

cases = [
    {
        "name": "1. Normal Operation (Daytime Nominal)",
        "data": {
            "timestamp": "2024-01-01 14:00:00",
            "pressure_in": 4.5,
            "pressure_out": 4.2,
            "flow_in": 55.0,
            "temperature": 18.5,
            "pipe_age": 5,
            "diameter": 200,
            "wall_thickness": 6.0,
            "pipe_material": "ductile iron"
        }
    },
    {
        "name": "2. Minor Leakage (Night Flow with Drop)",
        "data": {
            "timestamp": "2024-01-01 02:30:00",
            "pressure_in": 3.4,
            "pressure_out": 2.5,
            "flow_in": 48.0,
            "temperature": 16.0,
            "pipe_age": 18,
            "diameter": 150,
            "wall_thickness": 4.5,
            "pipe_material": "cast iron"
        }
    },
    {
        "name": "3. Major Leakage (Elevated Flow & High dP)",
        "data": {
            "timestamp": "2024-01-01 11:00:00",
            "pressure_in": 2.8,
            "pressure_out": 1.6,
            "flow_in": 110.0,
            "temperature": 19.0,
            "pipe_age": 25,
            "diameter": 200,
            "wall_thickness": 4.0,
            "pipe_material": "carbon steel"
        }
    },
    {
        "name": "4. Burst Damage (Catastrophic Pipe Failure)",
        "data": {
            "timestamp": "2024-01-01 15:45:00",
            "pressure_in": 1.2,
            "pressure_out": 0.3,
            "flow_in": 180.0,
            "temperature": 18.0,
            "pipe_age": 30,
            "diameter": 250,
            "wall_thickness": 3.5,
            "pipe_material": "cast iron"
        }
    },
    {
        "name": "5. Severe Corrosion (Aged Thinning Pipe)",
        "data": {
            "timestamp": "2024-01-01 09:00:00",
            "pressure_in": 3.6,
            "pressure_out": 2.7,
            "flow_in": 65.0,
            "temperature": 22.0,
            "pipe_age": 42,
            "diameter": 150,
            "wall_thickness": 2.1,
            "pipe_material": "carbon steel"
        }
    },
    {
        "name": "6. Missing Sensor Values (NaN temperature & pipe_age)",
        "data": {
            "timestamp": "2024-01-01 12:00:00",
            "pressure_in": 4.3,
            "pressure_out": 4.0,
            "flow_in": 58.0,
            "temperature": None,
            "pipe_age": None,
            "diameter": 200,
            "wall_thickness": 6.0,
            "pipe_material": "ductile iron"
        }
    },
    {
        "name": "7. Extreme Pressure Surge (> PN25 Rating)",
        "data": {
            "timestamp": "2024-01-01 16:00:00",
            "pressure_in": 28.5,
            "pressure_out": 27.8,
            "flow_in": 60.0,
            "temperature": 18.0,
            "pipe_age": 10,
            "diameter": 200,
            "wall_thickness": 6.0,
            "pipe_material": "ductile iron"
        }
    },
    {
        "name": "8. Negative Flow / Reverse Flow Out-of-Range",
        "data": {
            "timestamp": "2024-01-01 18:00:00",
            "pressure_in": 3.8,
            "pressure_out": 3.6,
            "flow_in": -15.0,
            "temperature": 18.0,
            "pipe_age": 10,
            "diameter": 200,
            "wall_thickness": 6.0,
            "pipe_material": "pvc"
        }
    }
]

def main():
    print("=" * 75)
    print("RUNNING 8 REALISTIC WATER PIPELINE INFERENCE SCENARIOS")
    print("=" * 75)
    cfg_path = Path(__file__).resolve().parent.parent / "config.yaml"
    for c in cases:
        res = predict(c["data"], config_path=str(cfg_path))
        print(f"\nScenario: {c['name']}")
        print(f"  * Fault Status        : {res.get('fault_status')}")
        print(f"  * Leak Probability    : {res.get('leak_probability'):.4f}")
        print(f"  * Target Section      : {res.get('section')}")
        print(f"  * Leak Severity       : {res.get('severity')}")
        print(f"  * Inspection Priority : {res.get('inspection_priority')}")
        print(f"  * Model Confidence    : {res.get('confidence')}")
        print(f"  * Alert Triggered     : {res.get('alert_triggered')}")
        print(f"  * Warnings            : {res.get('warnings')}")
        print(f"  * Imputed Sensors     : {res.get('imputed_values')}")
        rec_preview = " | ".join(res.get('recommendations', [])[:2])
        print(f"  * Recommendations     : {rec_preview}")

if __name__ == "__main__":
    main()

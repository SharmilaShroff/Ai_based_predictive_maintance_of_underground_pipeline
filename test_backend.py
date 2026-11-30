"""Test all three adapters together with correct load order."""
import sys, os
os.chdir(r"c:\Users\SHARMILA SHROFF\OneDrive\Desktop\mini project\code")
sys.path.insert(0, os.getcwd())

# Load in correct order: gas first, then water, then oil
print("=== Loading Gas (FIRST) ===")
from backend.adapters import gas_adapter
gas_adapter.init()
print("Gas loaded OK")

print("\n=== Loading Water (SECOND) ===")
from backend.adapters import water_adapter
water_adapter.init()
print("Water loaded OK")

print("\n=== Loading Oil (THIRD) ===")
from backend.adapters import oil_adapter
oil_adapter.init()
print("Oil loaded OK")

# Test Gas
print("\n=== Testing Gas ===")
res_g = gas_adapter.predict({
    "pressure_in":55,"pressure_out":52,"flow_in":5000,"flow_out":4980,
    "temperature":30,"vibration":1.2,"acoustic":58,"methane":950,
    "co2":15,"h2s":2,"moisture_content":8,"water_dew_point":-5,
    "gas_density":0.75,"gas_velocity":12,"humidity":60,
    "ambient_temperature":28,"rainfall":5,"salinity_or_chloride":50,
    "wall_thickness_loss":1.5,"soil_resistivity":2000,"pipe_age":15,
    "diameter":400,"wall_thickness":10,"wall_loss_pct":15,
    "pressure_sensor_1":54.8,"pressure_sensor_2":52.1,
    "accel_magnitude_g":0.12,"accel_x_g":0.05,"accel_y_g":0.04,"accel_z_g":0.09,
    "burial_depth_m":1.2,"capacity_utilization_pct":72,
    "compressor_status":"normal","coating_condition":"good",
    "pipe_material":"carbon steel","sensor_id":"G1","area":"Zone A"
})
print(f"  fault: {res_g.get('fault_type')}")
print(f"  display: {res_g.get('display_output')}")

# Test Water
print("\n=== Testing Water ===")
res_w = water_adapter.predict({
    "pressure_in":4.2,"pressure_out":3.8,"flow_in":12.5,"flow_out":11.8,
    "temperature":18,"vibration":0.3,"pipe_age":25,"diameter":200,
    "wall_thickness":8,"pipe_material":"ductile iron",
    "sensor_id":"W1","area":"13th Main"
})
print(f"  fault: {res_w.get('fault_type')}")
print(f"  display: {res_w.get('display_output')}")

# Test Oil
print("\n=== Testing Oil ===")
res_o = oil_adapter.predict({
    "pressure_in":45,"pressure_out":42,"pressure_diff":3,"pressure_ratio":1.07,
    "flow_in":850,"flow_out":845,"flow_velocity":1.8,"temperature":55,
    "fluid_density":850,"fluid_viscosity":12,"pressure_sensor_1":44.8,
    "pressure_sensor_2":42.1,"vibration":2.5,"vibration_peak":4.2,
    "vibration_dominant_frequency":120,"accel_magnitude_g":0.15,
    "accel_x_g":0.08,"accel_y_g":0.05,"accel_z_g":0.10,
    "acoustic":65,"pipe_age":20,"diameter":300,"wall_thickness":12,
    "segment_length_km":1.25,"distance_along_pipeline_km":3.5,
    "soil_moisture":35,"soil_resistivity":1500,"soil_ph":6.5,
    "burial_depth_m":1.5,"nearby_construction":0,"days_since_last_inspection":180,
    "past_repair_count":2,"pump_rpm":1200,"operational_hours":15000,
    "bsw_percent":2.5,"co2_mol_percent":0.3,
    "pipe_material":"Carbon Steel","steel_grade":"API 5L X52",
    "coating_condition":"Good","coating_type":"Fusion Bonded Epoxy (FBE)",
    "soil_type":"Sandy Loam","sensor_id":"O1","area":"Sector 7"
})
print(f"  fault: {res_o.get('diagnosed_fault_type')}")
print(f"  display: {res_o.get('display_output')}")

print("\n=== ALL THREE ADAPTERS WORKING TOGETHER ===")

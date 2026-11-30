"""Centralised configuration – all text, labels, colours, feature metadata in one place."""

# ── Accent Palettes ──────────────────────────────────────────────────────────
PALETTES = {
    "water": {"primary": "#0284C7", "light": "#E0F2FE", "gradient": "linear-gradient(135deg,#E0F7FA,#B2EBF2)"},
    "oil":   {"primary": "#D97706", "light": "#FEF3C7", "gradient": "linear-gradient(135deg,#FFF8E1,#FFE0B2)"},
    "gas":   {"primary": "#E11D48", "light": "#FFE4E6", "gradient": "linear-gradient(135deg,#FDE4EF,#E8DAEF)"},
}

# ── Status Labels & Colours (Strictly consistent across App, Results, History & Pipe Image) ──
STATUS_CONFIG = {
    "normal": {
        "label": "Normal",
        "color": "#10B981",          # Green
        "bgColor": "#ECFDF5",
        "borderColor": "#A7F3D0",
    },
    "leakage": {
        "label": "Leakage",
        "color": "#EF4444",          # Red
        "bgColor": "#FEF2F2",
        "borderColor": "#FECACA",
    },
    "blockage": {
        "label": "Blockage",
        "color": "#F59E0B",          # Orange/Amber
        "bgColor": "#FFFBEB",
        "borderColor": "#FDE68A",
    },
    "corrosion": {
        "label": "Corrosion",
        "color": "#B45309",          # Copper / Rust red-brown
        "bgColor": "#FFF7ED",
        "borderColor": "#FED7AA",
    },
    "uncertain": {
        "label": "Uncertain",
        "color": "#6B7280",          # Grey
        "bgColor": "#F3F4F6",
        "borderColor": "#E5E7EB",
    },
}

# ── Section Coordinates (Geospatial anchors) ─────────────────────────────────
SECTION_COORDS = {
    "water": {
        "DMA_A": (51.5074, -0.1278), "DMA_B": (51.5150, -0.1410),
        "DMA_C": (51.5220, -0.1180), "DMA_D": (51.5010, -0.1150),
    },
    "oil": {
        "Section_1": (29.7604, -95.3698), "Section_2": (29.8050, -95.3200),
        "Section_3": (29.8500, -95.2700), "Section_4": (29.8950, -95.2200),
        "Section_5": (29.9400, -95.1700),
    },
    "gas": {
        "SECTION_1": (29.7604, -95.3698), "SECTION_2": (29.8050, -95.3200),
        "SECTION_3": (29.8500, -95.2700), "SECTION_4": (29.8950, -95.2200),
        "SECTION_5": (29.9400, -95.1700),
    },
}

# ── Compulsory Parameters (Always visible, cannot be removed) ───────────────
COMPULSORY_PARAMETERS = [
    {
        "key": "pressure",
        "label": "Pressure",
        "unit": "bar",
        "type": "numeric",
        "placeholder": "e.g. 5.5",
        "required": True,
        "is_compulsory": True,
        "description": "Operating hydraulic pressure in this section."
    },
    {
        "key": "flow_rate",
        "label": "Flow Rate",
        "unit": "m³/h",
        "type": "numeric",
        "placeholder": "e.g. 115.0",
        "required": True,
        "is_compulsory": True,
        "description": "Volumetric fluid throughput through this section."
    },
    {
        "key": "temperature",
        "label": "Temperature",
        "unit": "°C",
        "type": "numeric",
        "placeholder": "e.g. 18.5",
        "required": True,
        "is_compulsory": True,
        "description": "Fluid / ambient temperature."
    },
    {
        "key": "pH",
        "label": "pH Level",
        "unit": "pH",
        "type": "numeric",
        "placeholder": "e.g. 7.2 (acidic < 6.5)",
        "required": True,
        "is_compulsory": True,
        "description": "Acidic or aggressive alkaline fluids accelerate electrochemical corrosion."
    },
    {
        "key": "pipe_material",
        "label": "Pipe Material",
        "unit": "—",
        "type": "categorical",
        "options": ["Carbon Steel", "Ductile Iron", "HDPE", "PVC", "Stainless Steel"],
        "required": True,
        "is_compulsory": True,
        "description": "Pipe metallurgy and structural composition."
    },
    {
        "key": "pipe_age",
        "label": "Pipe Age",
        "unit": "years",
        "type": "numeric",
        "placeholder": "e.g. 15",
        "required": True,
        "is_compulsory": True,
        "description": "Years since pipe installation and commissioning."
    },
    {
        "key": "wall_thickness",
        "label": "Wall Thickness",
        "unit": "mm",
        "type": "numeric",
        "placeholder": "e.g. 10.0",
        "required": True,
        "is_compulsory": True,
        "description": "Nominal designed wall thickness."
    },
    {
        "key": "wall_thickness_loss",
        "label": "Wall Thickness Loss",
        "unit": "mm",
        "type": "numeric",
        "placeholder": "e.g. 0.5",
        "required": True,
        "is_compulsory": True,
        "description": "Measured metal thickness loss from ultrasonic testing or smart pigging."
    },
    {
        "key": "soil_resistivity",
        "label": "Soil Resistivity",
        "unit": "Ω·m",
        "type": "numeric",
        "placeholder": "e.g. 3500 (<1000 = severe corrosion)",
        "required": True,
        "is_compulsory": True,
        "description": "Electrical resistivity of the surrounding soil (low indicates corrosive soil)."
    },
    {
        "key": "soil_moisture",
        "label": "Soil Moisture",
        "unit": "%",
        "type": "numeric",
        "placeholder": "e.g. 16.0",
        "required": True,
        "is_compulsory": True,
        "description": "Moisture content in backfill soil serving as an electrolyte."
    },
    {
        "key": "coating_condition",
        "label": "Coating Condition",
        "unit": "—",
        "type": "categorical",
        "options": ["Good", "Fair", "Deteriorated", "None"],
        "required": True,
        "is_compulsory": True,
        "description": "Physical integrity of external dielectric pipe coating."
    },
]

# ── Optional Parameters (Can be added and removed by user) ───────────────────
OPTIONAL_PARAMETERS = [
    {
        "key": "chloride_content",
        "label": "Chloride Content",
        "unit": "mg/L",
        "type": "numeric",
        "placeholder": "e.g. 25.0",
        "required": False,
        "is_compulsory": False,
        "description": "Chloride ions penetrate protective oxide films causing pitting corrosion."
    },
    {
        "key": "sulfate_content",
        "label": "Sulfate Content",
        "unit": "mg/L",
        "type": "numeric",
        "placeholder": "e.g. 20.0",
        "required": False,
        "is_compulsory": False,
        "description": "Sulfate concentration promoting sulfate-reducing bacteria (SRB) corrosion."
    },
    {
        "key": "dissolved_oxygen",
        "label": "Dissolved Oxygen",
        "unit": "mg/L",
        "type": "numeric",
        "placeholder": "e.g. 6.5",
        "required": False,
        "is_compulsory": False,
        "description": "Dissolved O2 acts as a cathodic depolarizer in internal corrosion."
    },
    {
        "key": "fluid_conductivity",
        "label": "Fluid Conductivity",
        "unit": "µS/cm",
        "type": "numeric",
        "placeholder": "e.g. 450",
        "required": False,
        "is_compulsory": False,
        "description": "Ionic electrical conductivity of transported fluid."
    },
    {
        "key": "cathodic_protection_potential",
        "label": "Cathodic Protection Potential",
        "unit": "mV",
        "type": "numeric",
        "placeholder": "e.g. -850",
        "required": False,
        "is_compulsory": False,
        "description": "Pipe-to-soil potential (CSE). Normal criterion is -850 mV or more negative."
    },
    {
        "key": "vibration",
        "label": "Vibration",
        "unit": "mm/s",
        "type": "numeric",
        "placeholder": "e.g. 0.35",
        "required": False,
        "is_compulsory": False,
        "description": "Acoustic and structural vibration velocity from transducer."
    },
    {
        "key": "acoustic",
        "label": "Acoustic Noise",
        "unit": "dB",
        "type": "numeric",
        "placeholder": "e.g. 45.0",
        "required": False,
        "is_compulsory": False,
        "description": "Ultrasonic noise sensor reading."
    },
    {
        "key": "diameter",
        "label": "Pipe Diameter",
        "unit": "mm",
        "type": "numeric",
        "placeholder": "e.g. 250",
        "required": False,
        "is_compulsory": False,
        "description": "Nominal internal pipe diameter."
    },
    {
        "key": "burial_depth_m",
        "label": "Burial Depth",
        "unit": "m",
        "type": "numeric",
        "placeholder": "e.g. 1.5",
        "required": False,
        "is_compulsory": False,
        "description": "Depth of pipe below ground surface."
    },
]

# Combined lookup map for backend validators
ALL_FEATURES_MAP = {f["key"]: f for f in COMPULSORY_PARAMETERS + OPTIONAL_PARAMETERS}

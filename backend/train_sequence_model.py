"""Train a multi-class sequence-aware pipeline diagnostic model.

Solves the model bias issue where single-section isolated models defaulted to 'leakage'.
Treats connected sections as a continuous physical pipeline, computing delta features:
  - pressure drop between consecutive sections
  - flow deficit between consecutive sections
  - pH anomaly, soil corrosion aggressiveness, and wall thickness loss %

Classes:
  0: normal
  1: leakage
  2: blockage
  3: corrosion
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)

COATING_MAP = {"none": 0, "deteriorated": 1, "fair": 2, "good": 3}
CLASS_NAMES = ["normal", "leakage", "blockage", "corrosion"]


def compute_section_features(sections: list[dict]) -> pd.DataFrame:
    """Compute local + sequence delta features for a list of connected sections along a pipe."""
    rows = []
    n_sec = len(sections)

    for i, sec in enumerate(sections):
        p = float(sec.get("pressure", 4.0))
        q = float(sec.get("flow_rate", 100.0))
        t = float(sec.get("temperature", 20.0))
        ph = float(sec.get("pH", 7.2))
        age = float(sec.get("pipe_age", 15.0))
        wt = max(float(sec.get("wall_thickness", 10.0)), 0.5)
        wt_loss = max(float(sec.get("wall_thickness_loss", 0.5)), 0.0)
        wt_loss_pct = (wt_loss / wt) * 100.0

        sr = float(sec.get("soil_resistivity", 3000.0))
        sm = float(sec.get("soil_moisture", 15.0))
        cl = float(sec.get("chloride_content", 25.0))
        so4 = float(sec.get("sulfate_content", 20.0))
        vib = float(sec.get("vibration", 0.4))

        coating_str = str(sec.get("coating_condition", "good")).lower().strip()
        coating_val = COATING_MAP.get(coating_str, 2)

        # Sequence delta features relative to upstream (i-1)
        if i == 0:
            # First section: upstream reference is nominal entrance
            p_prev = p + 0.15
            q_prev = q
        else:
            p_prev = float(sections[i - 1].get("pressure", p))
            q_prev = float(sections[i - 1].get("flow_rate", q))

        # Sequence delta features relative to downstream (i+1)
        if i == n_sec - 1:
            p_next = p - 0.15
            q_next = q
        else:
            p_next = float(sections[i + 1].get("pressure", p))
            q_next = float(sections[i + 1].get("flow_rate", q))

        dp_from_prev = p_prev - p          # normal is small positive (e.g. 0.05-0.3 bar)
        p_ratio = p / (p_prev + 1e-4)      # normal ~ 0.95 - 0.99
        dp_to_next = p - p_next

        dq_from_prev = q_prev - q          # normal ~ 0
        q_ratio = q / (q_prev + 1e-4)      # normal ~ 1.0

        ph_deviation = abs(ph - 7.0)

        # Environmental Corrosion Index (low resistivity + high moisture + low/high pH + chlorides)
        corr_env_idx = (
            (max(0, 2000.0 - sr) / 500.0) +
            (sm / 15.0) +
            (ph_deviation * 1.5) +
            (cl / 50.0) +
            (so4 / 50.0) +
            ((3 - coating_val) * 1.2) +
            (wt_loss_pct / 10.0)
        )

        row = {
            "pressure": p,
            "flow_rate": q,
            "temperature": t,
            "pH": ph,
            "pipe_age": age,
            "wall_thickness": wt,
            "wall_thickness_loss": wt_loss,
            "wall_loss_pct": wt_loss_pct,
            "soil_resistivity": sr,
            "soil_moisture": sm,
            "chloride_content": cl,
            "sulfate_content": so4,
            "vibration": vib,
            "coating_val": coating_val,
            # Sequence deltas
            "dp_from_prev": dp_from_prev,
            "p_ratio": p_ratio,
            "dp_to_next": dp_to_next,
            "dq_from_prev": dq_from_prev,
            "q_ratio": q_ratio,
            "ph_deviation": ph_deviation,
            "corr_env_idx": corr_env_idx,
            "section_idx": i,
            "total_sections": n_sec,
        }
        rows.append(row)

    return pd.DataFrame(rows)


def generate_synthetic_pipeline_data(n_pipes=1200):
    """Generate balanced, physically realistic pipeline scenarios."""
    all_rows = []
    all_labels = []

    for _ in range(n_pipes):
        n_sections = np.random.randint(3, 7)
        scenario_type = np.random.choice(["normal", "leakage", "blockage", "corrosion"], p=[0.25, 0.25, 0.25, 0.25])
        fault_sec = np.random.randint(0, n_sections) if scenario_type != "normal" else -1

        base_p = np.random.uniform(4.5, 7.5)
        base_q = np.random.uniform(80.0, 160.0)
        base_ph = np.random.uniform(6.8, 7.6)
        base_temp = np.random.uniform(16.0, 24.0)
        nominal_wt = np.random.uniform(8.0, 14.0)
        pipe_age = np.random.uniform(5.0, 28.0)

        sections = []
        labels = []

        curr_p = base_p
        curr_q = base_q

        for s in range(n_sections):
            # Normal section progression
            friction_dp = np.random.uniform(0.08, 0.22)
            curr_p = max(0.5, curr_p - friction_dp)

            sec_data = {
                "pressure": curr_p + np.random.normal(0, 0.02),
                "flow_rate": curr_q + np.random.normal(0, 0.5),
                "temperature": base_temp + np.random.normal(0, 0.3),
                "pH": base_ph + np.random.normal(0, 0.1),
                "pipe_age": pipe_age,
                "wall_thickness": nominal_wt,
                "wall_thickness_loss": np.random.uniform(0.2, 0.8),
                "soil_resistivity": np.random.uniform(2500, 5000),
                "soil_moisture": np.random.uniform(10, 22),
                "chloride_content": np.random.uniform(10, 35),
                "sulfate_content": np.random.uniform(10, 30),
                "vibration": np.random.uniform(0.2, 0.5),
                "coating_condition": "good",
            }

            if s == fault_sec:
                if scenario_type == "leakage":
                    # Leak: sudden sharp pressure drop & downstream flow deficit + acoustic vibration
                    curr_p = max(0.4, curr_p - np.random.uniform(1.2, 2.5))
                    leak_flow_loss = np.random.uniform(25.0, 55.0)
                    curr_q = max(10.0, curr_q - leak_flow_loss)
                    sec_data["pressure"] = curr_p
                    sec_data["flow_rate"] = curr_q
                    sec_data["vibration"] = np.random.uniform(1.8, 4.5)
                    labels.append("leakage")

                elif scenario_type == "blockage":
                    # Blockage at section s:
                    # Fluid encounters obstruction at section s.
                    # Severe pressure drop across section s (P_s is significantly lower than upstream),
                    # and flow rate is severely restricted/choked compared to normal throughput.
                    curr_p = max(0.4, curr_p - np.random.uniform(1.8, 3.5))       # steep drop across blockage
                    curr_q = max(5.0, curr_q * np.random.uniform(0.15, 0.45))     # massive throughput choke
                    sec_data["pressure"] = curr_p
                    sec_data["flow_rate"] = curr_q
                    sec_data["vibration"] = np.random.uniform(0.5, 1.2)
                    labels.append("blockage")

                elif scenario_type == "corrosion":
                    # Corrosion: steady hydraulics, but acidic pH, low soil resistivity, high moisture, large wall loss
                    sec_data["pH"] = np.random.uniform(4.0, 5.8)                  # acidic
                    sec_data["soil_resistivity"] = np.random.uniform(400, 1100)   # very corrosive soil
                    sec_data["soil_moisture"] = np.random.uniform(35, 55)         # wet electrolyte
                    sec_data["chloride_content"] = np.random.uniform(120, 300)
                    sec_data["sulfate_content"] = np.random.uniform(100, 250)
                    sec_data["wall_thickness_loss"] = np.random.uniform(2.5, 6.5) # heavy loss
                    sec_data["coating_condition"] = np.random.choice(["deteriorated", "none"])
                    labels.append("corrosion")
            else:
                # Upstream or downstream normal section
                labels.append("normal")

            sections.append(sec_data)

        feat_df = compute_section_features(sections)
        all_rows.append(feat_df)
        all_labels.extend(labels)

    X_all = pd.concat(all_rows, ignore_index=True)
    y_all = np.array(all_labels)

    return X_all, y_all


def train_and_evaluate():
    print("=" * 60)
    print("TRAINING SEQUENCE-AWARE MULTI-CLASS PIPELINE MODEL")
    print("=" * 60)

    X, y = generate_synthetic_pipeline_data(n_pipes=1500)
    print(f"Dataset shape: {X.shape}")
    print("Class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {u:12s}: {c:5d} ({c/len(y)*100:.1f}%)")

    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    clf = GradientBoostingClassifier(
        n_estimators=180,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.85,
        random_state=SEED,
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", clf),
    ])

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    print("\n--- TEST SET CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, digits=4))

    print("--- CONFUSION MATRIX ---")
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_NAMES)
    cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in CLASS_NAMES], columns=[f"Pred_{c}" for c in CLASS_NAMES])
    print(cm_df)

    out_path = os.path.join(os.path.dirname(__file__), "pipeline_sequence_model.joblib")
    bundle = {
        "model_pipeline": pipe,
        "feature_cols": feature_cols,
        "class_names": list(pipe.classes_),
    }
    joblib.dump(bundle, out_path)
    print(f"\nModel successfully saved to: {out_path}")


if __name__ == "__main__":
    train_and_evaluate()

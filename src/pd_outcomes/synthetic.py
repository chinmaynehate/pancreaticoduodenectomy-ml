import numpy as np
import pandas as pd

from pd_outcomes.data import load_schema

# Hand-picked round numbers (mean, spread, low, high, decimals), not estimated from patients.
NUMERIC = {
    "Age (at time of surgery) (years)": (65, 10, 30, 90, 0),
    "ASA Classification": (2.7, 0.7, 1, 4, 0),
    "BMI (kg/m^2)": (28, 6, 16, 45, 1),
    "CA 19-9 (Initial Diagnosis)": (150, 120, 1, 1000, 0),
    "Charlson Comorbidity Index": (4, 2, 0, 12, 0),
    "Dilation of Pancreatic Duct (mm)": (5, 3, 1, 20, 1),
    "Pre-op Tumor Size (cm)": (3, 1.2, 0.5, 9, 1),
    "T. Bili": (4, 4, 0.2, 25, 1),
    "Tampa Score": (14, 5, 0, 28, 0),
    "Operative Duration (minutes)": (400, 90, 180, 800, 0),
    "Intra-op Tumor size (cm) --> Primary Diameter": (3, 1.2, 0.5, 9, 1),
    "Lymph Nodes Harvested - Nodes Taken": (20, 8, 1, 50, 0),
}
EFFECTS = {
    "Age (at time of surgery) (years)": 0.5,
    "ASA Classification": 0.6,
    "BMI (kg/m^2)": 0.5,
    "T. Bili": 0.4,
    "Tampa Score": 0.4,
    "Smoking (Y/N)": 0.6,
    "Diabetes (Y/N)": 0.5,
}
UNKNOWN_RATE = 0.1


def make_cohort(patients=300, seed=0):
    """Random patients in the study's column layout, with outcomes driven by EFFECTS."""
    rng = np.random.default_rng(seed)
    schema = load_schema()
    table = pd.DataFrame({schema["id"]: [f"SYN-{i:04d}" for i in range(patients)]})
    severity = np.zeros(patients)

    for name, (mean, spread, low, high, decimals) in NUMERIC.items():
        values = rng.normal(mean, spread, patients).clip(low, high).round(decimals)
        severity += EFFECTS.get(name, 0) * (values - mean) / spread
        table[name] = values
    for group in schema["features"].values():
        for name in group["binary"]:
            present = rng.random(patients) < 0.3
            severity += EFFECTS.get(name, 0) * present
            table[name] = np.where(present, *(("M", "F") if name == "Sex (M/F)" else ("Y", "N")))

    def outcome():
        noisy = severity + rng.logistic(size=patients)
        return (noisy - noisy.mean()) / noisy.std()

    targets = schema["targets"]
    table[targets["blood_loss"]["column"]] = (250 * np.exp(0.5 * outcome())).round(-1)
    table[targets["length_of_stay"]["column"]] = (5.5 * np.exp(0.5 * outcome())).round()
    table[targets["major_complications"]["column"]] = np.where(outcome() > 0.85, "Y", "N")

    for name in ("CA 19-9 (Initial Diagnosis)", "Evidence of CT Nodal Disease"):
        hidden = rng.random(patients) < UNKNOWN_RATE
        table[name] = table[name].astype(object).mask(hidden, "Unknown")
    return table

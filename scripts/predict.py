import joblib
import pandas as pd
import numpy as np
import logging
from pathlib import Path

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
MODEL_PATH    = Path("models/model.pkl")
SCALER_PATH   = Path("models/scaler.pkl")
FEATURES_PATH = Path("models/features.pkl")


# ── Load artifacts ─────────────────────────────────────────────────────────
def load_artifacts():
    log.info("Loading model artifacts...")
    model    = joblib.load(MODEL_PATH)
    scaler   = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)
    log.info(f"Model ready — expects {len(features)} features")
    return model, scaler, features


# ── Predict ────────────────────────────────────────────────────────────────
def predict(input_dict: dict, model, scaler, features) -> dict:
    # Build a dataframe with all 71 features, defaulting missing ones to 0
    row = {f: 0 for f in features}
    row.update(input_dict)

    df = pd.DataFrame([row])[features]

    # Encode any string columns to numeric (same logic as train.py)
    for col in df.select_dtypes(include="object").columns:
        df[col] = 0

    df_scaled = scaler.transform(df)

    probability = model.predict_proba(df_scaled)[0][1]
    prediction  = int(probability >= 0.5)

    return {
        "default_probability": round(float(probability), 4),
        "risk_label":          "HIGH RISK" if prediction == 1 else "LOW RISK",
        "prediction":          prediction,
    }


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, scaler, features = load_artifacts()

    # Sample applicant — a typical low-risk profile
    sample = {
        "AMT_INCOME_TOTAL":   150000,
        "AMT_CREDIT":         300000,
        "AMT_ANNUITY":        15000,
        "AMT_GOODS_PRICE":    270000,
        "CODE_GENDER":        0,        # encoded: 0 = F, 1 = M
        "FLAG_OWN_CAR":       1,        # 1 = Yes
        "FLAG_OWN_REALTY":    1,        # 1 = Yes
        "CNT_CHILDREN":       0,
        "DAYS_BIRTH":         -12000,   # negative = days before app date
        "DAYS_EMPLOYED":      -2000,
    }

    result = predict(sample, model, scaler, features)

    print("\n── Prediction Result ──────────────────────")
    print(f"  Default probability : {result['default_probability']}")
    print(f"  Risk label          : {result['risk_label']}")
    print(f"  Raw prediction      : {result['prediction']}  (1 = default, 0 = no default)")
    print("───────────────────────────────────────────\n")
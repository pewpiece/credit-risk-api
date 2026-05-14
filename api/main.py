import joblib
import logging
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional
from sqlalchemy.orm import Session

from api.database import create_tables, get_db, Prediction

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
MODEL_PATH    = Path("models/model.pkl")
SCALER_PATH   = Path("models/scaler.pkl")
FEATURES_PATH = Path("models/features.pkl")

# ── Global artifacts ───────────────────────────────────────────────────────
artifacts = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Loading model artifacts...")
    artifacts["model"]    = joblib.load(MODEL_PATH)
    artifacts["scaler"]   = joblib.load(SCALER_PATH)
    artifacts["features"] = joblib.load(FEATURES_PATH)
    create_tables()
    log.info(f"Ready — {len(artifacts['features'])} features loaded")
    yield
    artifacts.clear()


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Credit Risk API",
    description="Predicts loan default probability using XGBoost",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request schema ─────────────────────────────────────────────────────────
class ApplicantFeatures(BaseModel):
    AMT_INCOME_TOTAL:  Optional[float] = Field(default=0, description="Annual income")
    AMT_CREDIT:        Optional[float] = Field(default=0, description="Loan amount")
    AMT_ANNUITY:       Optional[float] = Field(default=0, description="Monthly annuity")
    AMT_GOODS_PRICE:   Optional[float] = Field(default=0, description="Price of goods")
    CODE_GENDER:       Optional[int]   = Field(default=0, description="0=Female, 1=Male")
    FLAG_OWN_CAR:      Optional[int]   = Field(default=0, description="1=Owns car")
    FLAG_OWN_REALTY:   Optional[int]   = Field(default=0, description="1=Owns property")
    CNT_CHILDREN:      Optional[int]   = Field(default=0, description="Number of children")
    DAYS_BIRTH:        Optional[int]   = Field(default=-15000, description="Days before application (negative)")
    DAYS_EMPLOYED:     Optional[int]   = Field(default=-1000,  description="Days employed (negative)")

    class Config:
        json_schema_extra = {
            "example": {
                "AMT_INCOME_TOTAL": 150000,
                "AMT_CREDIT":       300000,
                "AMT_ANNUITY":      15000,
                "AMT_GOODS_PRICE":  270000,
                "CODE_GENDER":      0,
                "FLAG_OWN_CAR":     1,
                "FLAG_OWN_REALTY":  1,
                "CNT_CHILDREN":     0,
                "DAYS_BIRTH":       -12000,
                "DAYS_EMPLOYED":    -2000,
            }
        }


# ── Response schema ────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    id:                  int
    default_probability: float
    risk_label:          str
    prediction:          int
    message:             str


# ── Routes ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Credit Risk API is running"}


@app.get("/health")
def health():
    return {
        "status":         "ok",
        "model_loaded":   "model" in artifacts,
        "features_count": len(artifacts.get("features", [])),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantFeatures, db: Session = Depends(get_db)):
    try:
        model    = artifacts["model"]
        scaler   = artifacts["scaler"]
        features = artifacts["features"]

        # Build full feature row
        row = {f: 0 for f in features}
        row.update(applicant.model_dump())

        df = pd.DataFrame([row])[features]
        for col in df.select_dtypes(include="object").columns:
            df[col] = 0

        df_scaled   = scaler.transform(df)
        probability = float(model.predict_proba(df_scaled)[0][1])
        prediction  = int(probability >= 0.5)
        risk_label  = "HIGH RISK" if prediction == 1 else "LOW RISK"

        # ── Log to database ────────────────────────────────────────────────
        record = Prediction(
            amt_income_total    = applicant.AMT_INCOME_TOTAL,
            amt_credit          = applicant.AMT_CREDIT,
            amt_annuity         = applicant.AMT_ANNUITY,
            amt_goods_price     = applicant.AMT_GOODS_PRICE,
            code_gender         = applicant.CODE_GENDER,
            flag_own_car        = applicant.FLAG_OWN_CAR,
            flag_own_realty     = applicant.FLAG_OWN_REALTY,
            cnt_children        = applicant.CNT_CHILDREN,
            days_birth          = applicant.DAYS_BIRTH,
            days_employed       = applicant.DAYS_EMPLOYED,
            default_probability = round(probability, 4),
            risk_label          = risk_label,
            prediction          = prediction,
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        log.info(f"[ID {record.id}] {risk_label} — {probability:.4f}")

        return PredictionResponse(
            id                  = record.id,
            default_probability = round(probability, 4),
            risk_label          = risk_label,
            prediction          = prediction,
            message             = f"Applicant is {risk_label} with {round(probability * 100, 1)}% default probability",
        )

    except Exception as e:
        log.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/predictions")
def get_predictions(limit: int = 20, db: Session = Depends(get_db)):
    records = db.query(Prediction).order_by(Prediction.id.desc()).limit(limit).all()
    return [
        {
            "id":                  r.id,
            "timestamp":           r.timestamp,
            "amt_income_total":    r.amt_income_total,
            "amt_credit":          r.amt_credit,
            "default_probability": r.default_probability,
            "risk_label":          r.risk_label,
        }
        for r in records
    ]
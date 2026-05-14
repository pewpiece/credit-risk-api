# Credit Risk Prediction API

An end-to-end machine learning system that predicts loan default risk for credit applicants. Built with XGBoost, FastAPI, PostgreSQL, Prefect, and Docker — deployed on Railway.

**Live API:** https://credit-risk-api-production-60bf.up.railway.app  
**Interactive docs:** https://credit-risk-api-production-60bf.up.railway.app/docs

---

## What it does

Takes a loan applicant's financial profile and returns a default risk score and probability. Every prediction is logged to a PostgreSQL database. The model retrains automatically on a weekly schedule via Prefect.

---

## Results

| Metric | Score |
|--------|-------|
| ROC-AUC | 0.7554 |
| Default Recall | 0.64 |
| Training rows | 307,511 |
| Features used | 71 |

Accuracy is intentionally not the primary metric — the dataset has an 11:1 class imbalance (non-default vs default). ROC-AUC and recall are the correct metrics for this problem.

---

## Stack

| Layer | Technology |
|-------|-----------|
| Model | XGBoost with `scale_pos_weight` for class imbalance |
| API | FastAPI + Pydantic |
| Database | PostgreSQL + SQLAlchemy |
| Orchestration | Prefect 3 — weekly retrain pipeline |
| Container | Docker + docker-compose |
| Deployment | Railway |

---

## Project structure

```
credit_risk/
  data/
    raw/                    ← application_train.csv (not committed)
    clean/                  ← cleaned output
  models/
    model.pkl               ← trained XGBoost model
    scaler.pkl              ← fitted StandardScaler
    features.pkl            ← feature names
    versions/               ← timestamped model versions per retrain
  scripts/
    train.py                ← standalone training script
    predict.py              ← CLI predictor
  api/
    main.py                 ← FastAPI app
    database.py             ← SQLAlchemy models and DB connection
  pipeline/
    flow.py                 ← Prefect orchestration flow
  Dockerfile
  docker-compose.yml
  requirements.txt
```

---

## API endpoints

### `POST /predict`
Returns default risk score for a loan applicant.

**Request body:**
```json
{
  "AMT_INCOME_TOTAL": 150000,
  "AMT_CREDIT": 300000,
  "AMT_ANNUITY": 15000,
  "AMT_GOODS_PRICE": 270000,
  "CODE_GENDER": 0,
  "FLAG_OWN_CAR": 1,
  "FLAG_OWN_REALTY": 1,
  "CNT_CHILDREN": 0,
  "DAYS_BIRTH": -12000,
  "DAYS_EMPLOYED": -2000
}
```

**Response:**
```json
{
  "id": 1,
  "default_probability": 0.4933,
  "risk_label": "LOW RISK",
  "prediction": 0,
  "message": "Applicant is LOW RISK with 49.3% default probability"
}
```

### `GET /health`
Returns model status and feature count.

### `GET /predictions`
Returns the last 20 predictions from the database.

---

## Run locally

**Prerequisites:** Docker Desktop

```bash
git clone https://github.com/yourusername/credit-risk-api
cd credit-risk-api

# Add the dataset
# Download application_train.csv from kaggle.com/c/home-credit-default-risk
# Place it in data/raw/

# Train the model
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/train.py

# Start API + PostgreSQL
docker compose up --build
```

API will be available at `http://localhost:8000/docs`

---

## Model details

**Dataset:** Home Credit Default Risk (Kaggle)  
**Algorithm:** XGBoost classifier  
**Class imbalance handling:** `scale_pos_weight=11` — penalises missing a default 11x more than a false alarm  
**Features:** 71 features after dropping columns with >40% missing values  
**Preprocessing:** LabelEncoder for categoricals, StandardScaler for numerics, median imputation for remaining nulls  

---

## Retrain pipeline

The Prefect flow in `pipeline/flow.py` runs the full pipeline on a weekly schedule:

```
Load data → Clean → Split → Scale → Train → Evaluate → Save
```

Each run saves a versioned model to `models/versions/` with the timestamp and ROC-AUC score. The API automatically uses the latest model.

---

## Dataset

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) — 307,511 loan applications with 122 features. Not included in this repo due to size and Kaggle terms.
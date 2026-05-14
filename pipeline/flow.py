import logging
import joblib
import pandas as pd
from pathlib import Path
from datetime import datetime

from prefect import flow, task, get_run_logger
from prefect.schedules import Cron

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

# ── Paths ──────────────────────────────────────────────────────────────────
RAW_PATH      = Path("data/raw/application_train.csv")
MODEL_PATH    = Path("models/model.pkl")
SCALER_PATH   = Path("models/scaler.pkl")
FEATURES_PATH = Path("models/features.pkl")


# ── Tasks ──────────────────────────────────────────────────────────────────
@task(retries=2, retry_delay_seconds=10, name="Load Data")
def load_data():
    log = get_run_logger()
    log.info("Loading raw data...")
    df = pd.read_csv(RAW_PATH)
    log.info(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


@task(name="Clean Data")
def clean_data(df: pd.DataFrame):
    log = get_run_logger()
    log.info("Cleaning data...")

    # Drop high-null columns
    missing_ratio = df.isnull().mean()
    cols_to_drop  = missing_ratio[missing_ratio > 0.4].index.tolist()
    df = df.drop(columns=cols_to_drop)
    log.info(f"Dropped {len(cols_to_drop)} high-null columns — {df.shape[1]} remaining")

    target = df["TARGET"]
    df     = df.drop(columns=["TARGET", "SK_ID_CURR"])

    # Encode categoricals
    le = LabelEncoder()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("MISSING")
        df[col] = le.fit_transform(df[col].astype(str))

    # Fill numeric nulls
    df = df.fillna(df.median(numeric_only=True))

    log.info(f"Clean shape: {df.shape}")
    return df, target


@task(name="Split Data")
def split_data(df: pd.DataFrame, target: pd.Series):
    log = get_run_logger()
    log.info("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        df, target, test_size=0.2, random_state=42, stratify=target
    )
    log.info(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test


@task(name="Scale Data")
def scale_data(X_train, X_test):
    log = get_run_logger()
    log.info("Scaling features...")
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


@task(retries=1, name="Train Model")
def train_model(X_train, y_train):
    log = get_run_logger()
    imbalance_ratio = int((y_train == 0).sum() / (y_train == 1).sum())
    log.info(f"Training XGBoost — imbalance ratio: {imbalance_ratio}:1")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=imbalance_ratio,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    log.info("Training complete")
    return model


@task(name="Evaluate Model")
def evaluate_model(model, X_test, y_test):
    log    = get_run_logger()
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    log.info(f"ROC-AUC: {auc:.4f}")
    return auc


@task(name="Save Artifacts")
def save_artifacts(model, scaler, feature_names, auc):
    log = get_run_logger()

    # Version the model with timestamp
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    version_dir = Path(f"models/versions/{timestamp}_auc{auc:.4f}")
    version_dir.mkdir(parents=True, exist_ok=True)

    # Save versioned copy
    joblib.dump(model,         version_dir / "model.pkl")
    joblib.dump(scaler,        version_dir / "scaler.pkl")
    joblib.dump(feature_names, version_dir / "features.pkl")

    # Overwrite latest (what the API uses)
    joblib.dump(model,         MODEL_PATH)
    joblib.dump(scaler,        SCALER_PATH)
    joblib.dump(feature_names, FEATURES_PATH)

    log.info(f"Saved versioned model → {version_dir}")
    log.info(f"Updated latest model  → {MODEL_PATH}")
    return str(version_dir)


# ── Flow ───────────────────────────────────────────────────────────────────
@flow(name="Credit Risk Training Pipeline")
def training_pipeline():
    log = get_run_logger()
    log.info("Starting credit risk training pipeline...")

    df                               = load_data()
    df_clean, target                 = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(df_clean, target)
    X_train_s, X_test_s, scaler     = scale_data(X_train, X_test)
    model                           = train_model(X_train_s, y_train)
    auc                             = evaluate_model(model, X_test_s, y_test)
    version_path                    = save_artifacts(model, scaler, df_clean.columns.tolist(), auc)

    log.info(f"Pipeline complete — ROC-AUC: {auc:.4f} — saved to {version_path}")
    return auc


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Run once immediately, then on schedule every Sunday at midnight
    training_pipeline.serve(
        name="credit-risk-weekly-retrain",
        cron="0 0 * * 0",
    )
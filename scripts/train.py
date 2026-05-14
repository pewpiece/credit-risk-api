import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(message)s")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────
RAW_PATH      = Path("data/raw/application_train.csv")
CLEAN_PATH    = Path("data/clean/application_clean.csv")
MODEL_PATH    = Path("models/model.pkl")
SCALER_PATH   = Path("models/scaler.pkl")
FEATURES_PATH = Path("models/features.pkl")

CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# ── Step 1: Load ───────────────────────────────────────────────────────────
def load_data():
    log.info("Loading data...")
    df = pd.read_csv(RAW_PATH)
    log.info(f"Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df


# ── Step 2: Clean ──────────────────────────────────────────────────────────
def clean_data(df):
    log.info("Cleaning data...")

    # Drop columns with more than 40% missing
    threshold = 0.4
    missing_ratio = df.isnull().mean()
    cols_to_drop = missing_ratio[missing_ratio > threshold].index.tolist()
    df = df.drop(columns=cols_to_drop)
    log.info(f"Dropped {len(cols_to_drop)} high-null columns — {df.shape[1]} remaining")

    # Separate target
    target = df["TARGET"]
    df = df.drop(columns=["TARGET", "SK_ID_CURR"])

    # Encode categoricals
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = df[col].fillna("MISSING")
        df[col] = le.fit_transform(df[col].astype(str))

    # Fill remaining numeric nulls with median
    df = df.fillna(df.median(numeric_only=True))

    log.info(f"Clean shape: {df.shape}")
    return df, target


# ── Step 3: Split ──────────────────────────────────────────────────────────
def split_data(df, target):
    log.info("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        df, target,
        test_size=0.2,
        random_state=42,
        stratify=target       # keeps same class ratio in both splits
    )
    log.info(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    return X_train, X_test, y_train, y_test


# ── Step 4: Scale ──────────────────────────────────────────────────────────
def scale_data(X_train, X_test):
    log.info("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)    # never fit on test data
    return X_train_scaled, X_test_scaled, scaler


# ── Step 5: Train ──────────────────────────────────────────────────────────
def train_model(X_train, y_train):
    log.info("Training XGBoost model...")

    # scale_pos_weight handles the 11:1 imbalance without SMOTE
    imbalance_ratio = int((y_train == 0).sum() / (y_train == 1).sum())
    log.info(f"Class imbalance ratio: {imbalance_ratio}:1 — passing to XGBoost")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=imbalance_ratio,   # key parameter for imbalanced data
        eval_metric="auc",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    log.info("Training complete")
    return model


# ── Step 6: Evaluate ───────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    log.info("Evaluating model...")
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred  = model.predict(X_test)

    auc = roc_auc_score(y_test, y_proba)
    log.info(f"ROC-AUC: {auc:.4f}")
    log.info("\n" + classification_report(y_test, y_pred, target_names=["No Default", "Default"]))
    return auc


# ── Step 7: Save ───────────────────────────────────────────────────────────
def save_artifacts(model, scaler, feature_names):
    joblib.dump(model,         MODEL_PATH)
    joblib.dump(scaler,        SCALER_PATH)
    joblib.dump(feature_names, FEATURES_PATH)
    log.info(f"Model saved    → {MODEL_PATH}")
    log.info(f"Scaler saved   → {SCALER_PATH}")
    log.info(f"Features saved → {FEATURES_PATH}")


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df                               = load_data()
    df_clean, target                 = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(df_clean, target)
    X_train_s, X_test_s, scaler     = scale_data(X_train, X_test)
    model                           = train_model(X_train_s, y_train)
    auc                             = evaluate_model(model, X_test_s, y_test)
    save_artifacts(model, scaler, df_clean.columns.tolist())

    log.info(f"\nDone. Final ROC-AUC: {auc:.4f}")
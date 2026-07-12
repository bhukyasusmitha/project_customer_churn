"""Feature engineering for the churn dataset.

Turns the enriched Telco data into a model-ready feature matrix, with three
deliberate, leakage-safe choices:

* **One-hot encoding** for the categoricals. Every categorical here has at most
  a handful of levels, so one-hot keeps dimensionality reasonable, stays
  interpretable for SHAP, and - unlike target encoding - cannot leak the label.
* **TF-IDF** on the ticket text, fit on the training split only and then applied
  to test, so no test-set vocabulary bleeds into training.
* A **stratified** train/test split, because churn is imbalanced (~27%) and we
  want the same class ratio on both sides.

`basic_clean` and `build_preprocessor` are reused at inference time by the app,
so training and serving apply exactly the same transformations.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

TEXT_COL = "ticket_text"

NUMERIC_COLS = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "support_tickets_90d", "usage_trend_pct", "nps_score", "last_contact_days",
    "total_per_tenure",
]
CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod", "tenure_bucket",
]


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, drop the identifier, and add a couple of ratio/bucket
    features. Safe to call on raw or enriched frames (used at train and serve
    time)."""
    df = df.copy()

    # TotalCharges arrives as text due to blank values for tenure-0 customers.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Spend per month of tenure - a simple engagement/value ratio.
    df["total_per_tenure"] = df["TotalCharges"] / (df["tenure"] + 1)

    # Tenure buckets (kept as a categorical alongside raw tenure).
    df["tenure_bucket"] = pd.cut(
        df["tenure"], bins=[0, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"], include_lowest=True,
    ).astype(str)

    if config.TARGET_COLUMN in df.columns:
        df[config.TARGET_COLUMN] = (df[config.TARGET_COLUMN] == "Yes").astype(int)

    df = df.drop(columns=[c for c in ["customerID"] if c in df.columns])
    return df


def build_preprocessor() -> ColumnTransformer:
    """The fit-on-train transformer: scale numerics, one-hot categoricals,
    TF-IDF the ticket text. Dense output so downstream feature names line up
    with SHAP values."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_COLS),
            ("text", TfidfVectorizer(max_features=40, stop_words="english",
                                     min_df=5), TEXT_COL),
        ],
        sparse_threshold=0,
        remainder="drop",
    )


def make_dataset(save: bool = True):
    """Load enriched data, clean, split (stratified), fit the preprocessor on
    train, and transform both sides. Returns a dict of everything downstream
    phases need."""
    raw = pd.read_csv(config.RAW_DATA_DIR / "telco_enriched.csv")
    clean = basic_clean(raw)

    y = clean[config.TARGET_COLUMN]
    X = clean.drop(columns=[config.TARGET_COLUMN])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y,
        random_state=config.RANDOM_STATE,
    )

    pre = build_preprocessor()
    Xtr = pre.fit_transform(X_train)
    Xte = pre.transform(X_test)
    feat_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]

    Xtr = pd.DataFrame(Xtr, columns=feat_names, index=X_train.index)
    Xte = pd.DataFrame(Xte, columns=feat_names, index=X_test.index)

    if save:
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        # Human-readable cleaned splits (pre-transform) for reference / the app.
        X_train.assign(Churn=y_train).to_csv(
            config.PROCESSED_DATA_DIR / "train.csv", index=False)
        X_test.assign(Churn=y_test).to_csv(
            config.PROCESSED_DATA_DIR / "test.csv", index=False)
        # Transformed matrices used directly by the modeling phase.
        Xtr.assign(Churn=y_train.values).to_csv(
            config.PROCESSED_DATA_DIR / "train_transformed.csv", index=False)
        Xte.assign(Churn=y_test.values).to_csv(
            config.PROCESSED_DATA_DIR / "test_transformed.csv", index=False)
        joblib.dump(pre, config.MODELS_DIR / "preprocessor.joblib")
        with open(config.PROCESSED_DATA_DIR / "feature_names.json", "w") as f:
            json.dump(feat_names, f, indent=2)

    return {
        "X_train": Xtr, "X_test": Xte, "y_train": y_train, "y_test": y_test,
        "preprocessor": pre, "feature_names": feat_names,
        "X_train_raw": X_train, "X_test_raw": X_test,
    }


if __name__ == "__main__":
    d = make_dataset(save=True)
    ytr, yte = d["y_train"], d["y_test"]
    print(f"train: {d['X_train'].shape}   test: {d['X_test'].shape}")
    print(f"transformed feature count: {len(d['feature_names'])}")
    print(f"churn rate  train={ytr.mean():.4f}  test={yte.mean():.4f}  "
          f"(stratified - should match)")
    print(f"NaNs  train={int(d['X_train'].isna().sum().sum())}  "
          f"test={int(d['X_test'].isna().sum().sum())}")
    print(f"customerID dropped: {'customerID' not in d['X_train'].columns}")
    print("a few features:", d["feature_names"][:6], "...",
          [f for f in d["feature_names"] if f.islower() and len(f) < 12][:5])

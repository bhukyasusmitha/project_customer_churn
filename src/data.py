"""Load the base Telco Customer Churn dataset.

Tries a couple of stable public mirrors first. If the network is unavailable,
falls back to a schema-faithful synthetic generator so the rest of the pipeline
can still run. Whichever path is taken is recorded so the EDA notes can be
honest about the data's provenance.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from src import config

# Well-known public mirrors of the IBM/Kaggle Telco churn CSV.
TELCO_MIRRORS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/nssharish/Telco-Customer-Churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

# The canonical Telco schema (21 columns). Used to validate a download and to
# shape the synthetic fallback.
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]


def _fetch_from_mirror() -> pd.DataFrame | None:
    """Try each mirror in turn; return the first that yields a valid frame."""
    try:
        import requests
    except ImportError:
        return None
    for url in TELCO_MIRRORS:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            if set(EXPECTED_COLUMNS).issubset(df.columns):
                return df[EXPECTED_COLUMNS].copy()
        except Exception:
            continue
    return None


def _synthesize_telco(n: int = 7043) -> pd.DataFrame:
    """Generate a Telco-shaped dataset with realistic churn relationships.

    Only used when no mirror is reachable. Churn is driven by the same signals
    that matter in the real data (short tenure, month-to-month contracts,
    electronic-check payment, high monthly charges) plus noise, so downstream
    modeling stays meaningful without being trivially separable.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)

    def pick(options, p=None):
        return rng.choice(options, size=n, p=p)

    tenure = rng.integers(0, 73, size=n)
    contract = pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24])
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])
    payment = pick(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"], [0.34, 0.23, 0.22, 0.21])
    monthly = np.round(rng.uniform(18.25, 118.75, size=n), 2)

    df = pd.DataFrame({
        "customerID": [f"{i:04d}-SYNTH" for i in range(n)],
        "gender": pick(["Male", "Female"]),
        "SeniorCitizen": pick([0, 1], [0.84, 0.16]),
        "Partner": pick(["Yes", "No"]),
        "Dependents": pick(["Yes", "No"], [0.3, 0.7]),
        "tenure": tenure,
        "PhoneService": pick(["Yes", "No"], [0.9, 0.1]),
        "MultipleLines": pick(["Yes", "No", "No phone service"], [0.42, 0.48, 0.1]),
        "InternetService": internet,
        "OnlineSecurity": pick(["Yes", "No", "No internet service"], [0.29, 0.49, 0.22]),
        "OnlineBackup": pick(["Yes", "No", "No internet service"], [0.34, 0.44, 0.22]),
        "DeviceProtection": pick(["Yes", "No", "No internet service"], [0.34, 0.44, 0.22]),
        "TechSupport": pick(["Yes", "No", "No internet service"], [0.29, 0.49, 0.22]),
        "StreamingTV": pick(["Yes", "No", "No internet service"], [0.38, 0.4, 0.22]),
        "StreamingMovies": pick(["Yes", "No", "No internet service"], [0.39, 0.39, 0.22]),
        "Contract": contract,
        "PaperlessBilling": pick(["Yes", "No"], [0.59, 0.41]),
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
    })
    df["TotalCharges"] = np.round(df["MonthlyCharges"] * np.maximum(df["tenure"], 1)
                                  * rng.uniform(0.9, 1.05, size=n), 2)

    # Churn probability from real-world-ish drivers + noise.
    logit = (
        -1.2
        + 1.4 * (contract == "Month-to-month")
        - 0.03 * tenure
        + 0.9 * (payment == "Electronic check")
        + 0.012 * (monthly - 65)
        + 0.5 * (internet == "Fiber optic")
        + rng.normal(0, 0.6, size=n)
    )
    prob = 1 / (1 + np.exp(-logit))
    df["Churn"] = np.where(rng.uniform(size=n) < prob, "Yes", "No")

    # Mirror the real dataset's known quirk: a handful of blank TotalCharges
    # (customers with tenure 0). Kept so the EDA/cleaning step has something real
    # to catch.
    blanks = df.index[df["tenure"] == 0][:11]
    df.loc[blanks, "TotalCharges"] = " "
    return df[EXPECTED_COLUMNS].copy()


def load_telco_raw(save: bool = True):
    """Return (dataframe, source) where source is 'mirror' or 'synthetic'."""
    df = _fetch_from_mirror()
    source = "mirror"
    if df is None:
        df = _synthesize_telco()
        source = "synthetic"
    if save:
        config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        out = config.RAW_DATA_DIR / "telco_churn.csv"
        df.to_csv(out, index=False)
    return df, source


if __name__ == "__main__":
    df, source = load_telco_raw(save=True)
    print(f"source     : {source}")
    print(f"shape      : {df.shape}")
    print(f"columns ok : {list(df.columns) == EXPECTED_COLUMNS}")
    print(f"churn rate : {(df['Churn'] == 'Yes').mean():.3f}")
    print(f"saved to   : {config.RAW_DATA_DIR / 'telco_churn.csv'}")

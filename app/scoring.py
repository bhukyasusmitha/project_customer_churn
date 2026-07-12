"""Scoring pipeline behind the dashboard.

Framework-agnostic (no Streamlit import) so it can be tested directly. Takes a
raw customer dataframe and runs the whole chain: clean -> preprocess -> predict
-> SHAP -> insight layer, returning a table for the dashboard plus the
per-customer SHAP drivers for the drill-down.
"""
from __future__ import annotations

import joblib
import pandas as pd

from src import config, explain, features, insights


def load_bundle() -> dict:
    """Load the model, preprocessor, column maps, and a fitted SHAP explainer
    (background = the training data). Built once and reused."""
    model = joblib.load(config.MODELS_DIR / "best_model.pkl")
    pre = joblib.load(config.MODELS_DIR / "preprocessor.joblib")
    feat_names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    orig_cols = [explain.original_column(n) for n in pre.get_feature_names_out()]
    data = features.make_dataset(save=False)
    explainer = explain.make_explainer(model, data["X_train"])
    return {"model": model, "pre": pre, "feat_names": feat_names,
            "orig_cols": orig_cols, "explainer": explainer}


def missing_columns(raw_df: pd.DataFrame) -> list[str]:
    """Which required input columns are absent (for a friendly upload error)."""
    needed = ["tenure", "MonthlyCharges", "TotalCharges", "Contract",
              "InternetService", "PaymentMethod", "ticket_text",
              "support_tickets_90d", "nps_score"]
    return [c for c in needed if c not in raw_df.columns]


def score(raw_df: pd.DataFrame, bundle: dict, top_k: int = 6):
    """Return (results_df, explanations, X_transformed).

    results_df: one row per customer for the action table.
    explanations: per-customer SHAP drivers (for the drill-down).
    X_transformed: the model feature matrix (for aggregate SHAP)."""
    model, pre = bundle["model"], bundle["pre"]
    feat, orig = bundle["feat_names"], bundle["orig_cols"]
    explainer = bundle["explainer"]

    ids = (raw_df["customerID"].astype(str).tolist() if "customerID" in raw_df.columns
           else [f"row-{i}" for i in range(len(raw_df))])
    clean = features.basic_clean(raw_df)
    X = clean.drop(columns=[c for c in [config.TARGET_COLUMN] if c in clean.columns])
    Xt = pd.DataFrame(pre.transform(X), columns=feat, index=X.index)

    exps = explain.explain_dataframe(model, explainer, Xt, X, orig, top_k=top_k)
    ins_rows = insights.explain_batch(exps)

    rows = []
    for cid, e, ins in zip(ids, exps, ins_rows):
        e["customerID"] = cid  # tag so the drill-down can look this row up
        rows.append({
            "customerID": cid,
            "churn_probability": round(e["churn_probability"], 3),
            "risk_tier": e["risk_tier"],
            "reason": ins["risk_explanation"],
            "recommended_action": ins["recommended_action"],
        })
    results = pd.DataFrame(rows).sort_values("churn_probability", ascending=False)
    return results, exps, Xt


def aggregate_drivers(bundle: dict, X_transformed: pd.DataFrame, top_n: int = 10):
    """Base-wide driver ranking (mean |SHAP| by original feature)."""
    glob = explain.global_importance(bundle["explainer"], X_transformed,
                                     bundle["orig_cols"])
    return glob[:top_n]

"""SHAP explainability, shaped for the insight layer.

The model is trained on 90 transformed columns (scaled numerics, one-hot
categoricals, TF-IDF tokens), but a person wants explanations in
terms of the *original* features. So we compute SHAP on the transformed matrix
and then aggregate the contributions back to the original columns (all
`Contract_*` dummies collapse into one "Contract" driver, all TF-IDF tokens into
one "ticket_text" driver), each reported with the customer's actual value and the
direction it pushed risk.

`make_explainer` is model-agnostic: LinearExplainer for the logistic model,
TreeExplainer if the model is ever swapped for XGBoost.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import shap

from src import config, features, train

TOP_K = 6


def make_explainer(model, X_background):
    """Pick the right SHAP explainer for the model type."""
    tname = type(model).__name__
    if "XGB" in tname or hasattr(model, "get_booster"):
        return shap.TreeExplainer(model)
    if hasattr(model, "coef_"):
        return shap.LinearExplainer(model, X_background)
    return shap.Explainer(model, X_background)


def original_column(prefixed_name: str) -> str:
    """Map a transformed feature name back to its original column."""
    if prefixed_name.startswith("num__"):
        return prefixed_name[len("num__"):]
    if prefixed_name.startswith("text__"):
        return "ticket_text"
    if prefixed_name.startswith("cat__"):
        rest = prefixed_name[len("cat__"):]
        for col in sorted(features.CATEGORICAL_COLS, key=len, reverse=True):
            if rest.startswith(col + "_"):
                return col
        return rest
    return prefixed_name


def _direction(shap_value: float) -> str:
    return "increases risk" if shap_value > 0 else "reduces risk"


def risk_tier(prob: float) -> str:
    if prob >= 0.60:
        return "High"
    if prob >= 0.30:
        return "Medium"
    return "Low"


def aggregate_row(shap_row: np.ndarray, orig_cols: list[str]) -> dict:
    """Sum signed SHAP contributions by original column for one customer."""
    agg: dict[str, float] = {}
    for val, col in zip(shap_row, orig_cols):
        agg[col] = agg.get(col, 0.0) + float(val)
    return agg


def explain_dataframe(model, explainer, X_transformed: pd.DataFrame,
                      raw_df: pd.DataFrame, orig_cols: list[str],
                      top_k: int = TOP_K) -> list[dict]:
    """Return a per-customer explanation: churn probability, risk tier,
    and the top drivers (original feature, the customer's value, signed SHAP,
    direction)."""
    probs = model.predict_proba(X_transformed)[:, 1]
    sv = explainer(X_transformed)
    values = sv.values if hasattr(sv, "values") else np.asarray(sv)

    out = []
    for i in range(len(X_transformed)):
        agg = aggregate_row(values[i], orig_cols)
        ranked = sorted(agg.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        raw_row = raw_df.iloc[i]
        drivers = []
        for col, s in ranked:
            raw_val = raw_row[col] if col in raw_row.index else None
            if col == "ticket_text" and isinstance(raw_val, str) and len(raw_val) > 80:
                raw_val = raw_val[:77] + "..."
            drivers.append({
                "feature": col,
                "value": raw_val if not isinstance(raw_val, (np.integer, np.floating))
                         else round(float(raw_val), 2),
                "shap": round(float(s), 4),
                "direction": _direction(s),
            })
        out.append({
            "churn_probability": round(float(probs[i]), 4),
            "risk_tier": risk_tier(float(probs[i])),
            "top_drivers": drivers,
        })
    return out


def global_importance(explainer, X_transformed: pd.DataFrame,
                      orig_cols: list[str]) -> list[dict]:
    """Mean |SHAP| per original column across the dataset - the base-wide
    'what drives churn overall' ranking."""
    sv = explainer(X_transformed)
    values = sv.values if hasattr(sv, "values") else np.asarray(sv)
    mean_abs = np.abs(values).mean(axis=0)
    agg: dict[str, float] = {}
    for m, col in zip(mean_abs, orig_cols):
        agg[col] = agg.get(col, 0.0) + float(m)
    ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
    return [{"feature": c, "mean_abs_shap": round(v, 4)} for c, v in ranked]


def load_everything():
    """Load the model, preprocessor, data, and the transformed->original column
    map - everything the explanation functions need."""
    model = joblib.load(config.MODELS_DIR / "best_model.pkl")
    pre = joblib.load(config.MODELS_DIR / "preprocessor.joblib")
    data = train.load_data()
    orig_cols = [original_column(n) for n in pre.get_feature_names_out()]
    return model, pre, data, orig_cols


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")

    model, pre, data, orig_cols = load_everything()
    X_train, X_test = data["X_train"], data["X_test"]
    explainer = make_explainer(model, X_train)

    # --- consistency check: SHAP values must reconstruct the model output ---
    sv = explainer(X_test.iloc[:50])
    recon = sv.values.sum(axis=1) + np.asarray(sv.base_values).ravel()
    margin = model.decision_function(X_test.iloc[:50])
    max_err = float(np.max(np.abs(recon - margin)))
    print(f"SHAP reconstruction max error vs model log-odds: {max_err:.6f} "
          f"({'OK' if max_err < 1e-3 else 'FAIL'})")

    # --- global importance (original columns) ---
    glob = global_importance(explainer, X_test, orig_cols)
    with open(config.MODELS_DIR / "shap_global.json", "w") as f:
        json.dump(glob, f, indent=2)
    print("\ntop global drivers:")
    for row in glob[:8]:
        print(f"  {row['feature']:22} {row['mean_abs_shap']:.4f}")

    # --- per-customer explanations, saved for the insight layer ---
    expl = explain_dataframe(model, explainer, X_test, data["X_test_raw"], orig_cols)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.PROCESSED_DATA_DIR / "shap_explanations.json", "w") as f:
        json.dump(expl, f, indent=2)
    print(f"\nsaved {len(expl)} per-customer explanations")
    ex = max(expl, key=lambda e: e["churn_probability"])
    print(f"example (prob={ex['churn_probability']}, tier={ex['risk_tier']}):")
    for d in ex["top_drivers"]:
        print(f"  {d['feature']:22} value={d['value']}  shap={d['shap']:+.3f}  {d['direction']}")

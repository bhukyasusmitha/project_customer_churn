"""Model training, evaluation, and experiment tracking.

Trains a Logistic Regression baseline, compares imbalance-handling strategies,
then a tuned XGBoost model - logging every run to MLflow and saving the best
model plus a clean comparison table.

Metrics are chosen for an imbalanced problem: we care about recall (catching
churners) and ROC-AUC / PR-AUC far more than raw accuracy, which is misleading
when ~73% of customers don't churn.
"""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)

from src import config, features

EXPERIMENT = "churn-prediction"


def _setup_mlflow():
    mlflow.set_tracking_uri((config.PROJECT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Return the metrics that matter for imbalanced churn, at a given
    probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float((y_pred == y_true).mean()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def train_and_log(name: str, model, data: dict, params: dict | None = None,
                  sampler=None) -> dict:
    """Fit a model, evaluate on the held-out test set, and log the run to
    MLflow. Returns the metrics dict (with the model name attached).

    If a `sampler` (e.g. SMOTE) is given, it is applied to the *training* data
    only - never the test set - so we don't leak synthetic rows into evaluation.
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    with mlflow.start_run(run_name=name):
        if sampler is not None:
            X_train, y_train = sampler.fit_resample(X_train, y_train)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, y_prob)

        mlflow.log_param("model", name)
        for k, v in (params or {}).items():
            mlflow.log_param(k, v)
        mlflow.log_metrics({k: v for k, v in metrics.items()
                            if k in {"roc_auc", "pr_auc", "precision", "recall",
                                     "f1", "accuracy"}})

    metrics["name"] = name
    return metrics


def load_data() -> dict:
    return features.make_dataset(save=False)


def _print_table(rows: list[dict]):
    cols = ["name", "roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy"]
    print(f"{'model':22} " + " ".join(f"{c:>9}" for c in cols[1:]))
    for r in rows:
        print(f"{r['name']:22} " + " ".join(f"{r[c]:9.3f}" for c in cols[1:]))


def tune_xgboost(data: dict):
    """RandomizedSearch over XGBoost hyperparameters with 3-fold CV on ROC-AUC.
    Imbalance is handled with scale_pos_weight (the XGBoost analogue of
    class_weight='balanced'). Returns (best_params, cv_auc, scale_pos_weight)."""
    from sklearn.model_selection import RandomizedSearchCV
    from xgboost import XGBClassifier

    y = data["y_train"]
    spw = float((y == 0).sum() / (y == 1).sum())
    base = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                         tree_method="hist", n_jobs=1, scale_pos_weight=spw,
                         random_state=config.RANDOM_STATE)
    grid = {
        "n_estimators": [200, 300, 400, 600],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
        "gamma": [0, 0.1, 0.3],
    }
    search = RandomizedSearchCV(
        base, grid, n_iter=25, scoring="roc_auc", cv=3,
        random_state=config.RANDOM_STATE, n_jobs=-1, refit=True)
    search.fit(data["X_train"], data["y_train"])
    return search.best_params_, float(search.best_score_), spw


def build_xgb(best_params: dict, spw: float):
    from xgboost import XGBClassifier
    return XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                         tree_method="hist", n_jobs=1, scale_pos_weight=spw,
                         random_state=config.RANDOM_STATE, **best_params)


def run_all(data: dict) -> tuple[list[dict], object, dict]:
    """Train the baselines and the tuned XGBoost, log everything, and return
    (comparison rows, best fitted model, best-model info).

    Selection rule: the deployed model must handle imbalance, so we choose the
    best *imbalance-aware* model by test ROC-AUC (logreg_plain is kept only as a
    reference baseline). On this feature set XGBoost ties logistic regression, so
    the simpler, more interpretable balanced logistic regression tends to win.
    """
    rows, fitted = [], {}

    lr_plain = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)
    rows.append(train_and_log("logreg_plain", lr_plain, data))
    fitted["logreg_plain"] = lr_plain

    lr_bal = LogisticRegression(max_iter=1000, class_weight="balanced",
                                random_state=config.RANDOM_STATE)
    rows.append(train_and_log("logreg_balanced", lr_bal, data,
                              params={"class_weight": "balanced"}))
    fitted["logreg_balanced"] = lr_bal

    print("tuning XGBoost (RandomizedSearch, 3-fold CV)...")
    best_params, cv_auc, spw = tune_xgboost(data)
    xgb = build_xgb(best_params, spw)
    rows.append(train_and_log(
        "xgboost_tuned", xgb, data,
        params={**best_params, "scale_pos_weight": round(spw, 3),
                "cv_roc_auc": round(cv_auc, 4)}))
    fitted["xgboost_tuned"] = xgb

    deployable = {"logreg_balanced", "xgboost_tuned"}
    best_row = max((r for r in rows if r["name"] in deployable),
                   key=lambda r: r["roc_auc"])
    best_model = fitted[best_row["name"]]
    info = {"best_model": best_row["name"],
            "selection": "highest test ROC-AUC among imbalance-aware models",
            "xgb_cv_roc_auc": cv_auc, "xgb_best_params": best_params,
            "scale_pos_weight": spw, "n_features": data["X_train"].shape[1]}
    return rows, best_model, info


def save_artifacts(rows: list[dict], best_model, info: dict, data: dict):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump(best_model, config.MODELS_DIR / "best_model.pkl")
    pd.DataFrame(rows)[["name", "roc_auc", "pr_auc", "precision", "recall",
                        "f1", "accuracy"]].to_csv(
        config.MODELS_DIR / "model_comparison.csv", index=False)
    best_metrics = next(r for r in rows if r["name"] == info["best_model"])
    with open(config.MODELS_DIR / "metrics.json", "w") as f:
        json.dump({**info, "test_metrics": best_metrics}, f, indent=2)
    # log the saved model + comparison to MLflow too
    with mlflow.start_run(run_name="artifacts"):
        mlflow.log_artifact(str(config.MODELS_DIR / "best_model.pkl"))
        mlflow.log_artifact(str(config.MODELS_DIR / "model_comparison.csv"))


if __name__ == "__main__":
    _setup_mlflow()
    data = load_data()
    print(f"train {data['X_train'].shape}  test {data['X_test'].shape}\n")

    rows, best_model, info = run_all(data)
    save_artifacts(rows, best_model, info, data)

    print("\n=== model comparison (test set) ===")
    _print_table(rows)
    print(f"\nbest model : {info['best_model']}  "
          f"({info['selection']})")
    print(f"saved      : models/best_model.pkl, model_comparison.csv, metrics.json")

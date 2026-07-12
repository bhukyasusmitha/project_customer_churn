"""Churn Radar - a retention dashboard.

Upload a customer list (or use the bundled sample), and get a prioritised action
list: who's likely to churn, why (from SHAP), and what to do about it.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")  # render figures without a GUI (Streamlit runs off the main thread)
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app import scoring

st.set_page_config(page_title="Churn Radar", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    return scoring.load_bundle()


# --- Sidebar: data source ------------------------------------------------
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload a customer CSV", type=["csv"])
    st.caption("No file? The bundled sample customer list is used.")

st.title("Churn Radar")
st.caption("Predict which customers are likely to churn, why, and what to do about it.")

# --- Load data -----------------------------------------------------------
if uploaded is not None:
    raw = pd.read_csv(uploaded)
    source_label = f"uploaded file ({uploaded.name})"
else:
    raw = pd.read_csv(os.path.join(ROOT, "data", "sample_customers.csv"))
    source_label = "sample customer list"

missing = scoring.missing_columns(raw)
if missing:
    st.error("This file is missing required columns: " + ", ".join(missing))
    st.stop()

bundle = get_bundle()
results, explanations, X_transformed = scoring.score(raw, bundle)

# --- Summary metrics -----------------------------------------------------
n = len(results)
high = int((results["risk_tier"] == "High").sum())
pred_rate = float((results["churn_probability"] >= 0.5).mean())
avg_prob = float(results["churn_probability"].mean())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers scored", n)
m2.metric("High risk", high)
m3.metric("Predicted to churn", f"{pred_rate:.0%}")
m4.metric("Avg churn probability", f"{avg_prob:.0%}")

# --- Base overview -------------------------------------------------------
st.subheader("Base overview")
ov1, ov2 = st.columns([1, 1.4])

with ov1:
    st.markdown("**Risk tier breakdown**")
    tier_counts = (results["risk_tier"].value_counts()
                   .reindex(["High", "Medium", "Low"]).fillna(0).astype(int))
    st.bar_chart(tier_counts, color="#e45756")

with ov2:
    st.markdown("**Top churn drivers across this base** (mean \\|SHAP\\|)")
    drv = pd.DataFrame(scoring.aggregate_drivers(bundle, X_transformed, top_n=10))
    series = drv.set_index("feature")["mean_abs_shap"][::-1]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.barh(series.index, series.values, color="#4c78a8")
    ax.set_xlabel("mean |SHAP|")
    fig.tight_layout()
    st.pyplot(fig)

# --- Prioritised action list ---------------------------------------------
st.subheader("Prioritised action list")
st.caption(f"Scored from the {source_label} - highest risk first.")
_disp = results.copy()
_disp["churn_probability"] = (_disp["churn_probability"] * 100).round(1)
st.dataframe(
    _disp,
    use_container_width=True,
    hide_index=True,
    column_config={
        "customerID": "Customer",
        "churn_probability": st.column_config.ProgressColumn(
            "Churn risk", min_value=0.0, max_value=100.0, format="%.0f%%"),
        "risk_tier": "Tier",
        "reason": st.column_config.TextColumn("Why", width="large"),
        "recommended_action": st.column_config.TextColumn("Recommended action", width="large"),
    },
)

# --- Single-customer drill-down ------------------------------------------
st.subheader("Customer drill-down")
exp_by_id = {e["customerID"]: e for e in explanations}
choice = st.selectbox("Choose a customer", results["customerID"].tolist())
row = results[results["customerID"] == choice].iloc[0]
ex = exp_by_id[choice]

d1, d2 = st.columns([1.3, 1])
with d1:
    dd = pd.DataFrame(ex["top_drivers"])
    labels = [f"{r.feature} = {r.value}" for r in dd.itertuples()]
    colors = ["#e45756" if s > 0 else "#4c78a8" for s in dd["shap"]]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.barh(labels[::-1], dd["shap"][::-1], color=colors[::-1])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title("Top SHAP drivers for this customer (red = raises risk)")
    fig.tight_layout()
    st.pyplot(fig)

with d2:
    st.metric("Churn probability", f"{row['churn_probability']:.0%}")
    st.markdown(f"**Risk tier:** {row['risk_tier']}")
    st.markdown("**Why**")
    st.write(row["reason"])
    st.markdown("**Recommended action**")
    st.write(row["recommended_action"])

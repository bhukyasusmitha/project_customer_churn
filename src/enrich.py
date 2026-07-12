"""Enrich the base Telco data with a few engineered, operational-looking fields.

Real retention datasets carry signals the vanilla Telco file doesn't: how many
support tickets a customer raised recently, whether their usage is trending
down, an NPS score, how long since anyone talked to them, and free-text from
their tickets. We synthesize those here.

Two deliberate choices keep this honest:
  1. Every numeric signal is a *noisy* function of churn, so on its own it's only
     a moderate predictor (no single field leaks the label).
  2. The ticket text is generated from the engineered *features*, never directly
     from the churn flag, so it behaves like a second-order proxy rather than a
     relabelled target.

Which columns are original vs. engineered is spelled out in ENGINEERED_FIELDS
and surfaced in the EDA notes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Documentation of provenance - consumed by the EDA notes / README.
ENGINEERED_FIELDS = {
    "support_tickets_90d": "Support tickets raised in the last 90 days (count).",
    "usage_trend_pct": "Change in usage over the last 3 months, in percent "
                       "(negative = declining engagement).",
    "nps_score": "Most recent NPS response, 0-10.",
    "last_contact_days": "Days since the customer last had contact with support.",
    "ticket_text": "Short free-text snippet from the customer's recent tickets.",
}

_NEG_SNIPPETS = {
    "tickets": "Called support a few times this month and it's still not sorted.",
    "billing": "The monthly bill feels too high for what I actually use.",
    "fiber": "The internet keeps dropping and it's getting frustrating.",
    "month2month": "Been looking at what other providers are offering lately.",
    "nps": "Honestly not very happy with the service right now.",
    "neglect": "Nobody has reached out to check in for a long time.",
}
_NEUTRAL_SNIPPETS = [
    "No real issues, everything mostly works.",
    "Service has been fine for me so far.",
    "Happy enough with the current plan.",
    "Nothing to report, works as expected.",
]


def enrich_telco(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with the engineered fields added."""
    df = df.copy()
    n = len(df)
    rng = np.random.default_rng(config.RANDOM_STATE)

    y = (df["Churn"] == "Yes").to_numpy().astype(int)
    monthly = df["MonthlyCharges"].to_numpy(dtype=float)
    m2m = (df["Contract"] == "Month-to-month").to_numpy().astype(int)
    fiber = (df["InternetService"] == "Fiber optic").to_numpy().astype(int)

    # A shared "general dissatisfaction" latent, independent of the churn label.
    # It makes the signals correlate with each other for reasons other than churn
    # (a grumpy customer tends to score badly across the board) and, importantly,
    # stops the four fields from stacking into a near-perfect predictor. Effect
    # sizes are deliberately small so each field is only a moderate signal.
    u = rng.normal(0, 1, size=n)

    tickets = rng.poisson(lam=0.9 + 0.8 * y + 0.3 * m2m + 0.5 * np.clip(u, 0, None)).clip(0, 12)

    usage = (rng.normal(loc=2.0 - 6.0 * y, scale=16.0, size=n) - 5.0 * u).round(1)

    nps = (rng.normal(loc=7.4 - 1.7 * y, scale=2.4, size=n) - 1.0 * u).round().clip(0, 10).astype(int)

    last_contact = (rng.normal(loc=45 + 13 * y, scale=32, size=n) + 10.0 * u).round().clip(1, 180).astype(int)

    df["support_tickets_90d"] = tickets
    df["usage_trend_pct"] = usage
    df["nps_score"] = nps
    df["last_contact_days"] = last_contact

    # --- ticket text: built from the FEATURES above, not from the churn flag ---
    texts = []
    for i in range(n):
        parts = []
        if tickets[i] >= 3:
            parts.append(_NEG_SNIPPETS["tickets"])
        if monthly[i] > 85:
            parts.append(_NEG_SNIPPETS["billing"])
        if fiber[i] and usage[i] < 0:
            parts.append(_NEG_SNIPPETS["fiber"])
        if m2m[i] and nps[i] <= 5:
            parts.append(_NEG_SNIPPETS["month2month"])
        if nps[i] <= 4:
            parts.append(_NEG_SNIPPETS["nps"])
        if last_contact[i] > 90:
            parts.append(_NEG_SNIPPETS["neglect"])
        if not parts:
            parts.append(_NEUTRAL_SNIPPETS[int(rng.integers(len(_NEUTRAL_SNIPPETS)))])
        # keep it short - at most two sentences, in a stable order
        texts.append(" ".join(parts[:2]))
    df["ticket_text"] = texts
    return df


if __name__ == "__main__":
    raw_path = config.RAW_DATA_DIR / "telco_churn.csv"
    df = pd.read_csv(raw_path)
    enriched = enrich_telco(df)
    out = config.RAW_DATA_DIR / "telco_enriched.csv"
    enriched.to_csv(out, index=False)
    print(f"read      : {raw_path.name}  {df.shape}")
    print(f"enriched  : {enriched.shape}  (+{enriched.shape[1] - df.shape[1]} columns)")
    print(f"new cols  : {list(ENGINEERED_FIELDS)}")
    print(f"saved to  : {out}")

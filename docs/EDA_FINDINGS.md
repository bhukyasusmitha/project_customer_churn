# EDA Findings

Notes from exploring the data before modeling. Full detail (with charts) is in
[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb); this is the short version.

**Dataset:** 7,043 customers, Telco Customer Churn. The base 21 columns come
straight from the public Telco dataset; five operational fields are engineered on
top of it to make the data behave more like a real retention system. Nothing is
hidden - the split is below.

## Original vs. engineered fields

| Field | Source |
| --- | --- |
| customerID, gender, SeniorCitizen, Partner, Dependents, tenure | original |
| PhoneService, MultipleLines, InternetService | original |
| OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport | original |
| StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod | original |
| MonthlyCharges, TotalCharges, Churn *(target)* | original |
| `support_tickets_90d` | **engineered** - tickets raised in the last 90 days |
| `usage_trend_pct` | **engineered** - % change in usage over 3 months (neg = declining) |
| `nps_score` | **engineered** - most recent NPS response, 0-10 |
| `last_contact_days` | **engineered** - days since last support contact |
| `ticket_text` | **engineered** - short free-text from recent tickets |
| `total_per_tenure`, `tenure_bucket` | derived in the feature pipeline |

The engineered numeric fields are generated as *noisy* functions of churn plus a
shared "general dissatisfaction" latent, so each is only a moderate signal and no
single field leaks the label (verified below). The ticket text is built from
those engineered features, not from the churn flag directly.

## Class balance

- Churn: **1,869 yes / 5,174 no -> 26.5%** churn rate, roughly a **2.8 : 1**
  imbalance.
- Consequence: accuracy is a misleading metric here - always predicting "no
  churn" already scores ~73.5%. Modeling reports precision / recall / ROC-AUC
  instead, and handles the imbalance explicitly (class weights vs. SMOTE).

## Churn by segment

Churn rate within each group (higher = more likely to leave):

- **Contract:** month-to-month **42.7%**, one year 11.3%, two year **2.8%**.
- **Tenure:** 0-12 months **47.4%**, 13-24 28.7%, 25-48 20.4%, 49-72 **9.5%**.
- **Payment:** electronic check **45.3%**, mailed check 19.1%, bank transfer
  16.7%, credit card 15.2%.
- **Internet:** fiber optic **41.9%**, DSL 19.0%, none 7.4%.

The pattern is consistent and intuitive: customers leave early and on flexible
contracts, and lock in once they commit long-term. Tenure and contract type are
the two biggest structural drivers.

## Numeric signals - correlation & mutual information

Correlation with churn (sign matters):

- Negative (more of it -> less churn): `tenure` -0.35, `nps_score` -0.27,
  `TotalCharges` -0.20, `usage_trend_pct` -0.15.
- Positive (more of it -> more churn): `support_tickets_90d` +0.32,
  `MonthlyCharges` +0.19, `last_contact_days` +0.18.

Mutual information ranks `tenure` (0.072) and `support_tickets_90d` (0.051)
highest, with monthly/total charges and NPS close behind. No single feature
dominates.

## Leakage check

- No post-outcome columns (no cancellation date, end date, etc.) exist in the
  data.
- Highest single-feature AUC is **~0.74** (`tenure`) - a legitimate, well-known
  churn driver, not a label leak. The engineered fields top out around 0.69.
- `customerID` is a pure identifier and is dropped before modeling.

Verdict: no leakage. The only cleanup needed was 11 blank `TotalCharges` values
(all tenure-0 customers), coerced to 0.

## Implications for modeling

- Optimize for recall / ROC-AUC, not accuracy.
- Handle the ~27% imbalance explicitly.
- Expect tenure, contract type, payment method, and the engineered ticket/NPS
  signals to carry most of the weight.
- Stratify the train/test split on churn (done in `src/features.py`).

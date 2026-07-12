# Model Card - Churn Prediction

## Model

**Logistic Regression with balanced class weights.** It's the model that gets
saved to `models/best_model.pkl` and served by the app.

That might look like the boring choice, so here's the reasoning: I trained a
tuned XGBoost (RandomizedSearch, 3-fold CV) expecting it to win, and it didn't.
On this feature set the two are a statistical tie, and the logistic model is
simpler, fully interpretable, and actually catches more churners. When a simpler
model matches a complex one, the simpler one wins.

## Data & features

- 7,043 customers (Telco Churn + engineered operational fields - see
  [EDA_FINDINGS.md](EDA_FINDINGS.md)).
- 90 model features after preprocessing: scaled numerics, one-hot categoricals,
  and TF-IDF (top 40 tokens) on the ticket text.
- Stratified 80/20 train/test split (churn rate 26.5% on both sides). The TF-IDF
  vectorizer is fit on train only.

## Metrics (held-out test set)

| model | ROC-AUC | PR-AUC | precision | recall | F1 | accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| logistic regression (plain) | 0.893 | 0.764 | 0.695 | 0.620 | 0.655 | 0.827 |
| **logistic regression (balanced)** | **0.893** | **0.764** | 0.588 | **0.837** | **0.691** | 0.801 |
| XGBoost (tuned) | 0.888 | 0.761 | 0.590 | 0.805 | 0.681 | 0.800 |

XGBoost 3-fold CV ROC-AUC was 0.8875 - within noise of the logistic model.

### Why not accuracy?

Churn is imbalanced (~26.5%), so a model that predicts "nobody churns" already
scores ~73.5% accuracy while being useless. The metrics that matter here are
**recall** (are we catching the customers who will actually leave?) and
**ROC-AUC / PR-AUC** (how well are we ranking risk?). The balanced model trades
some precision for a big recall gain - 0.62 -> 0.84 - which is the right call for
a retention tool where a missed churner costs far more than an extra outreach
call.

## Imbalance handling

Compared three options on the logistic baseline: plain, `class_weight='balanced'`,
and SMOTE. Balanced weighting and SMOTE gave near-identical results (recall ~0.83,
F1 ~0.69); balanced weighting won because it's simpler, doesn't fabricate
synthetic rows, and - unlike SMOTE - never interpolates one-hot / TF-IDF columns
into meaningless fractional values. XGBoost uses the same idea via
`scale_pos_weight` (~ 2.77).

## Explainability

SHAP (LinearExplainer for the logistic model; TreeExplainer wired up in case the
model is swapped for XGBoost). SHAP values reconstruct the model's log-odds
exactly (max error ~1e-16), so the explanations reflect the real model rather
than a plausible-looking approximation. One-hot and TF-IDF contributions are
aggregated back to the original columns for readable, per-customer drivers.

Top global drivers (mean |SHAP|): spend-per-tenure, internet service type,
contract type, tenure, NPS, and support-ticket volume.

## Known limitations

- The engineered fields (tickets, usage trend, NPS, last contact, ticket text)
  are **synthetic**, generated as noisy functions of churn. They behave
  realistically but are not real customer behaviour.
- Evaluated on a single stratified test split (CV used only for XGBoost tuning).
- The 0.5 decision threshold is a sensible default, not tuned to a specific
  precision/recall target - that would depend on the retention team's capacity.
- Logistic regression assumes roughly linear log-odds; genuinely non-linear
  interactions would favour the tree model.
- Static snapshot - no concept drift handling (see the README's "at scale"
  notes).

## Intended use

A decision-support tool to help a retention team **prioritise** outreach, paired
with the SHAP-based insight layer that explains each flag. Not intended for
automated, un-reviewed actions on customers.

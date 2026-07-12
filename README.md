# Customer Churn Prediction with an Insight Layer

Most churn models stop at a probability. A retention team can't do much with
"0.82" on its own. They need to know who to call first, why each customer is at
risk, and what to actually offer them. This project covers all three: it
predicts churn, explains each prediction with SHAP, and turns that explanation
into a short recommendation a non-technical person can act on. It runs as a
Streamlit dashboard where you upload a customer list and get back a prioritised
action list.

## The problem

For a subscription business, losing a customer costs far more than the outreach
it takes to keep one. But a retention team only has so many hours, so the useful
question isn't "who might churn" in the abstract. It's "who do we call today, and
what do we say." A raw probability doesn't answer that. This tool is built to.

## What it does

1. Predicts how likely each customer is to churn, from their account and
   behaviour.
2. Explains every prediction with SHAP, so a risk score comes with the factors
   behind it.
3. Recommends a next step in plain English, grounded in those factors.

## How it works

```
customer data  ->  churn model  ->  SHAP explainer  ->  insight layer  ->  dashboard
```

The model scores each customer. SHAP breaks each score down into the features
that pushed it up or down. The insight layer is rule-based: it turns the top few
drivers plus the probability into a short reason and a recommended action, so the
same inputs always produce the same, auditable output.

## Key results

Measured on 1,409 held-out customers (churn rate 26.5%):

- ROC-AUC 0.89, and recall 0.84 at the default threshold. In plain terms, the
  model catches about 84% of the customers who actually churn while keeping
  ranking quality high.
- I optimised for recall over precision on purpose. For a retention team,
  missing a churner is more expensive than one extra outreach call, so it's
  worth accepting some false alarms to catch more of the real ones.
- I benchmarked a tuned XGBoost against a balanced logistic regression. They came
  out even in cross-validation (about 0.888 either way), so I shipped the
  logistic regression: it caught more churners, it's simpler, and its
  explanations are exact. Full details and limitations are in the
  [model card](docs/MODEL_CARD.md).

Metric choice matters here. Because only about 26% of customers churn, plain
accuracy is misleading. A model that predicts "nobody churns" already scores
around 74%. So the numbers above are recall and AUC, not accuracy.

## What the dashboard shows

Upload a CSV (or use the bundled sample) and you get a prioritised action list
(churn risk, tier, the reason, and a recommended action per customer), a base
overview (the risk-tier split and the biggest churn drivers across the list), and
a per-customer drill-down with the SHAP breakdown next to the written
explanation.

![Churn drivers across the base](docs/img/global_drivers.png)

![Why one customer is flagged](docs/img/customer_drivers.png)

<!-- Add a screenshot or short GIF of the running dashboard here once deployed. -->

## Live demo

<!-- Add the deployed link here after deploying (steps in docs/DEPLOY.md). -->

Not deployed yet. See "Run it locally" below, or the deploy steps in
[docs/DEPLOY.md](docs/DEPLOY.md).

## Run it locally

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt      # or requirements.txt for just the app
streamlit run app/streamlit_app.py
```

It opens with a bundled sample customer list, so there is nothing to configure.

To rebuild the data and model from scratch:

```bash
python -m src.data       # fetch the base dataset
python -m src.enrich     # add the engineered fields
python -m src.features   # build the train/test split and preprocessor
python -m src.train      # train, evaluate, log to MLflow, save the model
python -m src.explain    # SHAP values
```

## Project layout

```
data/         raw and processed datasets
notebooks/    01_eda, 02_modeling
src/          data, enrich, features, train, explain (SHAP), insights
app/          streamlit dashboard and scoring pipeline
models/       saved model, preprocessor, metrics
docs/         EDA findings, model card
```

## A note on the data

The base is the Telco Customer Churn dataset. On top of it I added a few fields a
real retention system would have (recent support tickets, a usage trend, an NPS
score, days since last contact, and short ticket text), because the vanilla
dataset doesn't carry those. Those fields are synthetic and generated as noisy
signals rather than real behaviour. The EDA notes list exactly which columns are
original and which are engineered, and the modelling deliberately keeps them from
leaking the answer.

## What I'd do next

- Monitor for drift and set a retraining cadence once real data flows in.
- Tune the decision threshold to the team's actual outreach capacity instead of a
  flat 0.5.
- A/B test the recommended actions to learn which offers actually retain.
- Expand the recommendation rules with input from the retention team, and score
  new customer lists on a schedule instead of on demand.

## Tech stack

pandas, scikit-learn, XGBoost, imbalanced-learn, SHAP, MLflow, Streamlit.

## License

MIT, see [LICENSE](LICENSE).

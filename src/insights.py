"""Insight layer.

Turns a customer's churn probability and top SHAP drivers into a plain-English
risk explanation and a concrete retention action, using deterministic rules over
the drivers. There are no external calls: the same drivers always produce the
same recommendation, which keeps the output auditable and reproducible.
"""
from __future__ import annotations


def _fmt_value(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


# Phrases follow the subject "they ..." so they compose into a sentence.
# up = the factor increases churn risk.
_PHRASE = {
    "Contract": lambda v, up: (
        "are on a flexible month-to-month contract" if str(v).startswith("Month")
        else f"are on a {v} contract"),
    "tenure": lambda v, up: ("are a relatively new customer" if up
                             else "have long tenure with us"),
    "nps_score": lambda v, up: (f"gave a low satisfaction score (NPS {_fmt_value(v)})"
                                if up else f"are satisfied (NPS {_fmt_value(v)})"),
    "support_tickets_90d": lambda v, up: (
        f"have logged {_fmt_value(v)} support tickets recently" if up
        else "have had few recent support issues"),
    "usage_trend_pct": lambda v, up: ("show declining usage" if up
                                      else "show steady or rising usage"),
    "last_contact_days": lambda v, up: (
        f"haven't been contacted in {_fmt_value(v)} days" if up
        else "were contacted recently"),
    "MonthlyCharges": lambda v, up: ("pay a high monthly bill" if up
                                     else "have a modest monthly bill"),
    "total_per_tenure": lambda v, up: ("have high spend relative to tenure" if up
                                       else "have low spend relative to tenure"),
    "InternetService": lambda v, up: f"are on {v} internet",
    "PaymentMethod": lambda v, up: f"pay by {v}",
}

_ACTION = {
    "Contract": "Offer a discounted annual or two-year contract to lock in commitment.",
    "support_tickets_90d": "Have a support lead proactively call to resolve their open issues.",
    "nps_score": "Trigger a proactive win-back call and a satisfaction follow-up.",
    "tenure": "Enroll them in an early-life onboarding and check-in program.",
    "usage_trend_pct": "Reach out with a usage review and highlight features they aren't using.",
    "last_contact_days": "Schedule a proactive check-in - they've gone quiet.",
    "MonthlyCharges": "Review their plan for a better-fit or discounted option.",
    "total_per_tenure": "Review pricing and value fit, and consider a loyalty offer.",
    "InternetService": "Proactively confirm service quality and offer a retention incentive.",
    "PaymentMethod": "Encourage a switch to autopay and confirm billing is smooth.",
}
_DEFAULT_ACTION = "Prioritise a proactive retention outreach for this customer."


def _phrase(driver: dict) -> str:
    up = driver["direction"] == "increases risk"
    fn = _PHRASE.get(driver["feature"])
    if fn:
        return fn(driver["value"], up)
    verb = "raises" if up else "lowers"
    return f"have {driver['feature']} = {_fmt_value(driver['value'])}, which {verb} risk"


def _join(parts: list[str]) -> str:
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"


def generate_insight(explanation: dict) -> dict:
    """Build the explanation and recommended action for one customer from its
    SHAP drivers."""
    tier = explanation["risk_tier"]
    drivers = explanation["top_drivers"]
    raising = [d for d in drivers if d["direction"] == "increases risk"]

    if tier == "Low":
        if raising:
            expl = (f"This customer is low risk overall, though a couple of "
                    f"factors are worth watching: they "
                    f"{_join([_phrase(d) for d in raising[:2]])}.")
        else:
            expl = (f"This customer is low risk - the main signals are "
                    f"reassuring: they {_join([_phrase(d) for d in drivers[:3]])}.")
        action = "Low priority - monitor and maintain normal engagement."
    else:
        top = (raising or drivers)[:3]
        expl = (f"This customer is flagged as {tier.lower()} churn risk mainly "
                f"because they {_join([_phrase(d) for d in top])}.")
        action = _ACTION.get(top[0]["feature"], _DEFAULT_ACTION)

    reasoning = "Top drivers: " + ", ".join(
        f"{d['feature']}={_fmt_value(d['value'])} ({d['direction']})"
        for d in drivers[:3])
    return {
        "risk_explanation": expl,
        "recommended_action": action,
        "risk_tier": tier,
        "reasoning": reasoning,
    }


def explain_batch(explanations: list[dict]) -> list[dict]:
    """Generate an insight for each customer in a list."""
    return [generate_insight(e) for e in explanations]


if __name__ == "__main__":
    sample = {
        "churn_probability": 0.89, "risk_tier": "High",
        "top_drivers": [
            {"feature": "nps_score", "value": 2, "shap": 0.71, "direction": "increases risk"},
            {"feature": "support_tickets_90d", "value": 5, "shap": 0.44, "direction": "increases risk"},
            {"feature": "tenure", "value": 1, "shap": 0.34, "direction": "increases risk"},
        ],
    }
    out = generate_insight(sample)
    for k, v in out.items():
        print(f"{k}: {v}")

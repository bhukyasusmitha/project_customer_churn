# Sample Insights

Example recommendations the insight layer produces across risk tiers.

## Customer 1 - High (84%)

- **Top drivers:** total_per_tenure=100.32 (reduces), InternetService=Fiber optic (increases), Contract=Month-to-month (increases), nps_score=5.0 (increases)
- **Explanation:** This customer is flagged as high churn risk mainly because they are on Fiber optic internet, are on a flexible month-to-month contract, and gave a low satisfaction score (NPS 5).
- **Recommended action:** Proactively confirm service quality and offer a retention incentive.

## Customer 2 - High (98%)

- **Top drivers:** support_tickets_90d=4.0 (increases), tenure=1.0 (increases), InternetService=Fiber optic (increases), Contract=Month-to-month (increases)
- **Explanation:** This customer is flagged as high churn risk mainly because they have logged 4 support tickets recently, are a relatively new customer, and are on Fiber optic internet.
- **Recommended action:** Have a support lead proactively call to resolve their open issues.

## Customer 3 - Medium (31%)

- **Top drivers:** total_per_tenure=15.36 (increases), tenure=3.0 (increases), Contract=Month-to-month (increases), InternetService=No (reduces)
- **Explanation:** This customer is flagged as medium churn risk mainly because they have high spend relative to tenure, are a relatively new customer, and are on a flexible month-to-month contract.
- **Recommended action:** Review pricing and value fit, and consider a loyalty offer.

## Customer 4 - Medium (52%)

- **Top drivers:** total_per_tenure=102.55 (reduces), tenure=55.0 (reduces), InternetService=Fiber optic (increases), TotalCharges=5743.05 (increases)
- **Explanation:** This customer is flagged as medium churn risk mainly because they are on Fiber optic internet and have TotalCharges = 5743.05, which raises risk.
- **Recommended action:** Proactively confirm service quality and offer a retention incentive.

## Customer 5 - Low (6%)

- **Top drivers:** Contract=Two year (reduces), tenure=70.0 (reduces), InternetService=DSL (reduces), support_tickets_90d=0.0 (reduces)
- **Explanation:** This customer is low risk - the main signals are reassuring: they are on a Two year contract, have long tenure with us, and are on DSL internet.
- **Recommended action:** Low priority - monitor and maintain normal engagement.

## Customer 6 - Low (2%)

- **Top drivers:** Contract=Two year (reduces), total_per_tenure=97.16 (reduces), tenure=63.0 (reduces), usage_trend_pct=48.6 (reduces)
- **Explanation:** This customer is low risk - the main signals are reassuring: they are on a Two year contract, have low spend relative to tenure, and have long tenure with us.
- **Recommended action:** Low priority - monitor and maintain normal engagement.

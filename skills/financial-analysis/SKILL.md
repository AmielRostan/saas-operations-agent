---
name: financial-analysis
description: >-
  Procedure for comparing two months of SaaS finances. Use it for how much, how or why
  revenue (MRR), customer metrics, operating costs, profit or margin changed between
  months, for cost anomalies, or for whether revenue growth covered higher costs. Not
  for a single figure from one month, definitions or other topics.
metadata:
  include_tools: compare_customer_metrics detect_cost_anomaly inspect_cost_category calculate_profitability
---

# Financial analysis

Reading this file unlocks four tools: `compare_customer_metrics`,
`detect_cost_anomaly`, `inspect_cost_category` and `calculate_profitability`.

## Procedure

Call one tool at a time and read its result before choosing the next step. Use the
same baseline (earlier) and target (later) month, as YYYY-MM, in every call.

1. **Revenue.** Call `compare_customer_metrics` for changes in MRR, signups,
   activation and conversion. Skip it if the question is only about costs.
2. **Costs.** Call `detect_cost_anomaly` for the change in total cost and in each
   category.
3. **Anomaly.** If step 2 returns `requires_investigation: true`, call
   `inspect_cost_category` with the category it names. Otherwise skip this step.
4. **Profitability.** Call `calculate_profitability` for operating profit and margin.
   Skip it if the question is only about costs.
5. **Report.** Write the answer in the format below.

## Interpreting the results

- Revenue growth covered a cost increase only if the MRR change in dollars is at least
  as large as the cost change in dollars. Compare dollars, not percentages.
- Profit can fall while revenue grows. Report the profit change the tool returned.
- A dominant category shows where the increase happened, not why it happened.

## Evidence limits

- Quote figures exactly as the tools return them. Do not calculate new ones.
- The data has monthly totals only. It cannot show whether usage, pricing or model
  choice caused a change, so never state a cause as fact.
- Retention, churn and customer satisfaction are not measured. Say so if asked.
- If a tool returns `month_not_found`, say which month has no data and stop.

## Report format

- **Confirmed data:** the changes, with figures and months.
- **Hypotheses:** possible explanations, marked as unverified, and the data that would
  test each one.
- **Limitations:** what this data cannot answer.

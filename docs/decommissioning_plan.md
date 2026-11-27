# Model Decommissioning Plan

## Scope

Covers the retirement of the `walmart_demand_forecast_champion` model
(registered in MLflow as version 1.0) and any successor model that inherits
this plan.

## Retirement Triggers

The model is retired if **any one** of the following holds:

1. **Sustained drift that retraining cannot correct.** Three consecutive
   quarterly retrainings fail to bring rolling WMAE within the Section 7 KPI
   envelope (10 percent of hold-out baseline) or fail to bring the Relative
   WMAE fairness gap under 10 percent.
2. **Regulatory invalidation of a training feature.** A legally binding ruling
   or policy change that bars use of a feature the model depends on materially
   (for example, a ban on the use of macroeconomic region level features for
   store level pricing decisions).
3. **Supersession.** A new candidate model beats the incumbent on **both**
   hold-out WMAE **and** Relative WMAE fairness by at least 5 percent, and
   passes the Module 4 explainability and Module 5 dashboard integration
   requirements.

## Decommissioning Procedure

Once a retirement trigger is confirmed by the AI Governance Working Group:

1. **Stakeholder Notice (Day 0).** Written notice posted on the corporate AI
   transparency page and emailed to all category managers using the dashboard,
   with a stated 30 day transition window.
2. **Transition (Days 0 to 30).** The replacement model (or the previous
   business process if no replacement exists) is stood up alongside the
   retiring model; both run in parallel and dashboard users are migrated
   progressively.
3. **Archival (Day 30).** The retired model artifact, Model Card, Explanation
   Store contents for the full retention period, and all monitoring reports
   are archived to immutable storage with 7 year retention.
4. **Endpoint Shutdown (Day 30).** The `/predict` endpoint for the retired
   model is taken down; requests return HTTP 410 Gone with a pointer to the
   replacement or the fallback process.
5. **Post Retirement Review (Day 60).** The AI Governance Working Group
   reviews the retirement and documents lessons learned for the next model.

## Responsibility Transfer

If no replacement model exists at retirement, weekly forecast responsibility
transfers back to the previous business process (category manager led
forecasting with Last Year Sales plus holiday adjustment as the quantitative
baseline). The transfer is documented in `docs/transition_runbook.md` and
signed off by the Director of Category Management.

## Rollback Contingency

If a catastrophic failure is detected in the replacement model within 30 days
of its promotion to production, the retiring model may be temporarily
reactivated for up to 14 days while the replacement is investigated. This
contingency may be exercised at most once; a second failure triggers a full
rollback to the previous business process.

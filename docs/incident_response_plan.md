# Incident Response Plan for Ethical Failures

## Scope

Covers any operational or ethical failure of the Walmart Demand Forecasting
model served by `src/api/main.py`. Operational failures that create no ethical
risk are handled by standard SRE procedures and are out of scope here.

## Severity Tiers

### Severity 1: Harmful Prediction in Production

A predicted action that disproportionately affects a store Type by more than 20
percent of expected markdown value, measured against the previous 4 week mean,
or any forecast that triggers a markdown action demonstrably biased against a
specific store Type or region.

**Response**

1. Pause the `/predict` endpoint within 30 minutes of detection via
   `docker compose stop api`.
2. Roll the API container back to the previous MLflow registered model version.
3. Open a Sev1 incident ticket; page the Director of Data Analytics.
4. Post a public notice on the Walmart corporate AI transparency page within
   24 hours.
5. Convene the AI Governance Working Group within 48 hours for a root cause
   review.

### Severity 2: Monitored Breach Without Harmful Action

A Relative WMAE fairness gap, feature drift signal, or bias drift signal that
exceeds the thresholds in Section 7 of the Final Project Report but has not
produced a harmful action in production.

**Response**

1. Open a Sev2 ticket within 24 hours of detection.
2. Launch a 48 hour investigation covering the breaching window.
3. Governance decides between: retraining with the next batch of data,
   temporary rollback to the previous model, or no action with justification
   recorded in the Model Card.

### Severity 3: Performance Breach Without Fairness Impact

A rolling 7 day WMAE breach (above 2,000 units) or a drift tripwire on the
prediction distribution, with no fairness breach.

**Response**

1. Open a Sev3 ticket and include in the next scheduled retraining cycle.
2. No immediate rollback or pause.

## Roles

| Role | Owner |
|---|---|
| Incident Commander (Sev1) | Director of Data Analytics |
| Investigation Lead | Lead Data Scientist |
| Public Communication | Head of Corporate Communications |
| Regulatory Communication | General Counsel |

## Post Incident Review

Every Sev1 and Sev2 incident produces a written post mortem within 10 business
days, published to `docs/incidents/YYYY-MM-DD-<slug>.md` and reviewed at the
next AI Governance Working Group meeting.

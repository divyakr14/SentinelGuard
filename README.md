# Monitoring
Useful Grafana / PromQL queries:
- Requests per second by decision: `sum by (decision) (rate(fraud_requests_total[1m]))`
- p95 latency (target < 0.1s): `histogram_quantile(0.95, sum(rate(fraud_inference_latency_seconds_bucket[5m])) by (le))`
- Flag rate: `sum(rate(fraud_requests_total{decision="FLAG"}[5m])) / sum(rate(fraud_requests_total[5m]))`
- Score drift (median): `histogram_quantile(0.5, sum(rate(fraud_score_bucket[1h])) by (le))`
Model drift (PSI/KS) is produced by `python -m src.drift`; schedule it daily (cron / EventBridge).

# Cloud Platform Engineering Handbook

## Service SLOs and Error Budgets
Checkout API operates under a 99.95% monthly SLO, allowing 21.6 minutes of downtime per 30-day window. Auth Gateway is Tier 0 with a 99.99% SLO (4.32 minutes allowed downtime). Billing Worker is Tier 2 with a 99.5% SLO (216 minutes allowed downtime). Teams must freeze non-critical feature releases whenever more than 80% of a service's monthly error budget is consumed.

## Error Code Reference
Code ERR-4092 indicates an upstream TLS certificate mismatch between the ingress gateway and payment proxy. Operators should verify certificate rotation logs in cert-manager before restarting pods. Code ERR-5118 indicates Postgres connection pool exhaustion; scale read replicas or reduce max idle connections before increasing pool size.

## Canary Rollouts and Safe Rollbacks
Every production deployment starts on a 5% canary slice for at least 15 minutes. Automated rollback triggers immediately if HTTP 5xx error rates exceed 1.5% or p99 latency doubles compared to baseline. Engineers can also abort a release manually using the rollback runbook and restore the previous immutable container tag without rebuilding artifacts.

## API Rate Limiting Tiers
Free-tier accounts are capped at 60 requests per minute with burst tolerance of 10 requests. Pro-tier accounts receive 600 requests per minute. Enterprise-tier limits are custom-negotiated per tenant contract and enforced via distributed token buckets at the edge gateway.

## Observability and Logging Standards
All production services must emit structured JSON logs containing trace_id, span_id, service_name, and HTTP status code. Readiness probes must verify downstream dependencies like Postgres and Redis, while liveness probes must only check whether the process event loop is responsive to avoid cascading restart storms.

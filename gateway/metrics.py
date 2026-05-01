"""
metrics.py — Prometheus observability instrumentation.
Tracks latency, errors, cache hits, and streaming metrics.
"""
from prometheus_client import Counter, Histogram, Gauge

# ── Gateway level metrics ──────────────────────────────────────────────────

gateway_requests_total = Counter(
    "gateway_requests_total",
    "Total requests processed by the gateway",
    ["method", "status_code"]
)

gateway_cache_hits_total = Counter(
    "gateway_cache_hits_total",
    "Total cache hits",
    ["layer"]  # "exact" or "semantic"
)

gateway_cache_misses_total = Counter(
    "gateway_cache_misses_total",
    "Total cache misses"
)

gateway_request_latency_seconds = Histogram(
    "gateway_request_latency_seconds",
    "End-to-end request latency as seen by the client",
    buckets=(0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
)

# ── Backend level metrics ──────────────────────────────────────────────────

gateway_backend_requests_total = Counter(
    "gateway_backend_requests_total",
    "Total requests sent to a backend",
    ["backend_url", "status"]  # status="success" or "error"
)

gateway_backend_latency_seconds = Histogram(
    "gateway_backend_latency_seconds",
    "Time to complete a full backend response (or until stream closes)",
    ["backend_url"],
    buckets=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)
)

gateway_backend_errors_total = Counter(
    "gateway_backend_errors_total",
    "Errors encountered when talking to a backend",
    ["backend_url", "error_type"]  # e.g., "network", "timeout", "http_5xx"
)

gateway_backend_circuit_state = Gauge(
    "gateway_backend_circuit_state",
    "Circuit breaker state (0=CLOSED, 1=HALF_OPEN, 2=OPEN)",
    ["backend_url"]
)

gateway_backend_ewma_score = Gauge(
    "gateway_backend_ewma_score",
    "Current Peak EWMA score for routing",
    ["backend_url"]
)

gateway_in_flight_requests = Gauge(
    "gateway_in_flight_requests",
    "Current number of requests in flight to the backend",
    ["backend_url"]
)

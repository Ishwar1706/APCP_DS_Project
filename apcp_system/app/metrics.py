"""
Prometheus Metrics Registry for A-PCP Shadow-Mode Service.
"""

from prometheus_client import Counter, Histogram, Gauge

# Total predictions counter partitioned by protocol and guardrail state
PREDICTIONS_TOTAL = Counter(
    "apcp_predictions_total",
    "Total protocol routing evaluations performed in shadow mode",
    ["protocol", "guardrail_applied"],
)

# Inference decision latency in nanoseconds
INFERENCE_LATENCY_NS = Histogram(
    "apcp_inference_latency_nanoseconds",
    "Hardware-emulated ONNX inference latency in nanoseconds",
    buckets=[
        1_000, 5_000, 10_000, 20_000, 35_000, 50_000, 75_000, 100_000, 250_000, 500_000, 1_000_000
    ],
)

# Telemetry age in nanoseconds observed at inference time
TELEMETRY_AGE_NS = Histogram(
    "apcp_telemetry_age_nanoseconds",
    "Staleness of incoming RDMA telemetry in nanoseconds",
    buckets=[50, 100, 250, 500, 1_000, 1_500, 2_000, 3_000, 5_000, 10_000],
)

# Telemetry dropped due to staleness exceeding SLA guardrail (> 2000 ns)
STALE_TELEMETRY_DROPS_TOTAL = Counter(
    "apcp_stale_telemetry_drops_total",
    "Total evaluations where telemetry staleness forced a fallback to RCP",
)

# Discrepancies between model recommendation and active baseline protocol
SHADOW_DISCREPANCIES_TOTAL = Counter(
    "apcp_shadow_discrepancies_total",
    "Total discrepancies between ML shadow recommendation and active baseline",
    ["model_recommendation", "baseline_protocol"],
)

# Critical safety metric: Model recommended PCP (fast path) but packet was dropped / NACKed
FALSE_SAFE_TOTAL = Counter(
    "apcp_false_safe_total",
    "Critical safety violation: Model recommended optimistic PCP but packet experienced drop/NACK",
)

# Current active collector mode gauge (0=mock, 1=soft_roce, 2=physical_rdma)
COLLECTOR_STATUS = Gauge(
    "apcp_collector_mode",
    "Current collector mode (0=mock, 1=soft_roce, 2=physical_rdma)",
)

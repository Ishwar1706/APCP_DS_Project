"""
Pydantic data schemas for A-PCP FastAPI service.
Supports telemetry ingestion, single/batch simulations, and shadow-mode evaluation with guardrails.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field


class TelemetryInput(BaseModel):
    """Telemetry metrics vector captured at sender RDMA NIC."""
    receiver_capacity: float = Field(256.0, description="Receiver queue descriptor capacity")
    receiver_context_utilization: float = Field(0.35, ge=0.0, le=1.0, description="Receiver context utilization ratio")
    free_contexts: float = Field(167.0, ge=0.0, description="Available free receiver contexts")
    receiver_state_busy: float = Field(0.0, ge=0.0, le=1.0, description="Receiver busy flag (0=idle/normal, 1=busy)")
    telemetry_reported_utilization: float = Field(0.33, ge=0.0, le=1.0, description="Utilization reported in last sync")
    predicted_effective_utilization: float = Field(0.40, ge=0.0, description="Drift-corrected predicted utilization")
    fan_in: float = Field(32.0, ge=1.0, description="Number of concurrent senders targeting receiver")
    active_senders: float = Field(24.0, ge=1.0, description="Active concurrent senders transmitting")
    message_size_bytes: float = Field(512.0, ge=1.0, description="Payload size in bytes")
    rtt_ns: float = Field(914.0, ge=100.0, description="Network round-trip time in nanoseconds")
    link_utilization: float = Field(0.53, ge=0.0, le=1.0, description="Current egress link utilization")
    queue_occupancy_ratio: float = Field(0.05, ge=0.0, le=1.0, description="Switch queue buffer occupancy")
    outstanding_descriptors: float = Field(52.0, ge=0.0, description="Number of outstanding descriptors")
    sender_injection_rate_mpps: float = Field(1.60, ge=0.0, description="Sender packet injection rate (Mpps)")
    burstiness_index: float = Field(0.17, ge=0.0, le=1.0, description="Traffic burstiness coefficient")
    credit_availability_ratio: float = Field(0.92, ge=0.0, le=1.0, description="Receiver credit buffer availability")
    path_congestion_level: float = Field(1.0, ge=0.0, le=3.0, description="Path congestion state (0-3)")
    recent_nack_rate: float = Field(0.0, ge=0.0, le=1.0, description="Recent NACK frequency [0, 1]")
    recent_pcp_success_rate: float = Field(1.0, ge=0.0, le=1.0, description="Recent PCP optimistic success rate")
    recent_avg_completion_ns: float = Field(994.0, ge=100.0, description="Recent flow completion time (ns)")
    telemetry_age_ns: float = Field(216.0, ge=0.0, description="Staleness of telemetry update in nanoseconds")

    class Config:
        json_schema_extra = {
            "example": {
                "receiver_capacity": 256.0,
                "receiver_context_utilization": 0.45,
                "free_contexts": 140.0,
                "receiver_state_busy": 0.0,
                "telemetry_reported_utilization": 0.42,
                "predicted_effective_utilization": 0.48,
                "fan_in": 64.0,
                "active_senders": 48.0,
                "message_size_bytes": 1024.0,
                "rtt_ns": 914.0,
                "link_utilization": 0.60,
                "queue_occupancy_ratio": 0.12,
                "outstanding_descriptors": 60.0,
                "sender_injection_rate_mpps": 2.2,
                "burstiness_index": 0.25,
                "credit_availability_ratio": 0.85,
                "path_congestion_level": 1.0,
                "recent_nack_rate": 0.05,
                "recent_pcp_success_rate": 0.95,
                "recent_avg_completion_ns": 950.0,
                "telemetry_age_ns": 350.0,
            }
        }


class PredictionResponse(BaseModel):
    """Output decision for single packet protocol routing."""
    recommended_class: int = Field(..., description="0=PCP, 1=Guarded PCP, 2=RCP")
    recommended_protocol: str = Field(..., description="Protocol Name")
    action_type: str = Field(..., description="Hardware routing action")
    probabilities: Dict[str, float] = Field(..., description="Confidence scores per class")
    inference_latency_ns: float = Field(..., description="ONNX decision time in nanoseconds")
    decision_rationale: str = Field(..., description="Domain reasoning for decision")


class ProtocolSimulationResult(BaseModel):
    """Simulation outcomes for an individual transmission strategy."""
    protocol_name: str
    completion_latency_ns: float
    nack_occurrences: int
    discarded_bytes: int
    transmission_status: str
    details: str


class SingleSimulationResponse(BaseModel):
    """Comparative simulation response for a single packet."""
    prediction: PredictionResponse
    reactive_pcp: ProtocolSimulationResult
    preemptive_rcp: ProtocolSimulationResult
    predictive_apcp: ProtocolSimulationResult
    comparison: Dict[str, Any]


class BatchSimulationRequest(BaseModel):
    """Batch simulation parameters across scenarios or synthesized packet bursts."""
    n_packets: int = Field(200, ge=10, le=5000, description="Number of packets to simulate")
    scenario: Optional[str] = Field("incast_burst", description="Dataset scenario or 'all'")
    override_fan_in: Optional[float] = Field(None, ge=1.0, le=512.0)
    override_utilization: Optional[float] = Field(None, ge=0.0, le=1.0)
    override_telemetry_age_ns: Optional[float] = Field(None, ge=0.0, le=5000.0)


class ScenarioAggregate(BaseModel):
    mean_latency_ns: float
    p95_latency_ns: float
    p99_latency_ns: float
    total_nacks: int
    total_discarded_bytes: int
    packet_loss_ratio: float


class BatchSimulationResponse(BaseModel):
    packets_evaluated: int
    scenario_selected: str
    reactive_pcp: ScenarioAggregate
    preemptive_rcp: ScenarioAggregate
    predictive_apcp: ScenarioAggregate
    protocol_distribution: Dict[str, int]
    latency_reduction_pct_vs_reactive: float
    latency_reduction_pct_vs_rcp: float
    total_discarded_bytes_saved: int
    total_nacks_avoided: int


# =========================================================================
# Shadow-Mode Schemas
# =========================================================================

class ShadowEvaluationRequest(BaseModel):
    """Evaluation request executed in passive observation shadow mode."""
    telemetry: Optional[TelemetryInput] = Field(None, description="Optional telemetry vector; if omitted, captures live from Linux collector")
    baseline_protocol: Optional[str] = Field("PCP", description="Active baseline protocol deployed on fabric")
    actual_nack_occurred: Optional[bool] = Field(None, description="Actual packet drop/NACK feedback for safety auditing")


class ShadowEvaluationResponse(BaseModel):
    """Result of shadow evaluation with safety guardrail audit trail."""
    event_id: str
    timestamp_ns: int
    telemetry_age_ns: float
    raw_model_recommendation: str
    raw_confidence: float
    probabilities: Dict[str, float]
    guardrail_tripped: bool
    guardrail_reason: Optional[str]
    effective_protocol: str
    is_shadow_mode: bool = True  # Never alters live traffic
    baseline_protocol: Optional[str]
    actual_nack_occurred: Optional[bool]
    is_false_safe: bool
    inference_latency_ns: float
    device_source: str


class ShadowSummaryResponse(BaseModel):
    """Aggregate statistics for shadow evaluation engine."""
    shadow_mode_active: bool
    observation_only: bool
    total_evaluations: int
    guardrails_tripped_total: int
    guardrail_trip_rate_pct: float
    stale_telemetry_drops: int
    low_confidence_fallbacks: int
    false_safe_count: int
    false_safe_rate_pct: float
    shadow_discrepancies_total: int
    discrepancy_rate_pct: float
    audit_buffer_capacity: int
    audit_buffer_occupancy: int


class LiveTelemetryResponse(BaseModel):
    """Direct live telemetry snapshot from Linux RDMA / NIC collector."""
    telemetry: Dict[str, float]
    source: str
    device_name: str
    capture_epoch_ms: float

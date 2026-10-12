"""
A-PCP Shadow-Mode Decision & Guardrail Engine.
Enforces observation-only rules, validates telemetry freshness SLAs, applies
safety fallbacks under uncertainty, and records false-safe safety discrepancies.
"""

import time
import uuid
from typing import Dict, List, Optional, Any
from collections import deque
from dataclasses import dataclass, asdict

from app.config import settings
from app.metrics import (
    PREDICTIONS_TOTAL,
    INFERENCE_LATENCY_NS,
    TELEMETRY_AGE_NS,
    STALE_TELEMETRY_DROPS_TOTAL,
    SHADOW_DISCREPANCIES_TOTAL,
    FALSE_SAFE_TOTAL,
)

PROTOCOL_NAMES = {0: "PCP", 1: "Guarded PCP", 2: "RCP"}


@dataclass
class ShadowEvent:
    """Record of an individual shadow-mode evaluation with guardrail audit trail."""
    event_id: str
    timestamp_ns: int
    telemetry_age_ns: float
    raw_model_class: int
    raw_model_protocol: str
    raw_confidence: float
    probabilities: Dict[str, float]
    guardrail_tripped: bool
    guardrail_reason: Optional[str]
    effective_protocol: str
    effective_class: int
    is_shadow_mode: bool  # Invariant: True (observation-only, never alters fabric state)
    baseline_protocol: Optional[str]
    actual_nack_occurred: Optional[bool]
    is_false_safe: bool
    inference_latency_ns: float
    device_source: str


class ShadowGuardrailEngine:
    """
    Core engine managing the shadow-mode lifecycle:
    1. Evaluates ONNX model predictions passively alongside live network traffic.
    2. Applies hard SLAs: discards stale telemetry (> 2000ns) and flags low confidence (< 0.85).
    3. Guarantees safe fallbacks to RCP without modifying production packets.
    4. Audits False Safe safety violations in real time.
    """

    def __init__(self, buffer_size: int = None):
        capacity = buffer_size or settings.AUDIT_BUFFER_SIZE
        self.audit_buffer: deque = deque(maxlen=capacity)

        # Operational counters
        self.total_evaluations: int = 0
        self.guardrails_tripped_total: int = 0
        self.stale_drops_total: int = 0
        self.low_confidence_fallbacks_total: int = 0
        self.false_safe_total: int = 0
        self.discrepancies_total: int = 0

    def evaluate(
        self,
        telemetry: Dict[str, float],
        predicted_class: int,
        probabilities: Dict[str, float],
        inference_latency_ns: float,
        baseline_protocol: Optional[str] = "PCP",
        actual_nack_occurred: Optional[bool] = None,
        device_source: str = "linux_sysfs",
    ) -> ShadowEvent:
        """
        Processes a telemetry sample and model prediction through the shadow guardrail pipeline.
        """
        self.total_evaluations += 1
        event_id = str(uuid.uuid4())[:8]
        timestamp_ns = time.time_ns()

        telemetry_age_ns = float(telemetry.get("telemetry_age_ns", 0.0))
        raw_protocol = PROTOCOL_NAMES.get(predicted_class, "RCP")
        confidence = float(probabilities.get(raw_protocol, 0.0))

        # Prometheus telemetry staleness tracking
        TELEMETRY_AGE_NS.observe(max(1.0, telemetry_age_ns))
        INFERENCE_LATENCY_NS.observe(max(1.0, inference_latency_ns))

        # Guardrail State
        guardrail_tripped = False
        guardrail_reason: Optional[str] = None
        effective_protocol = raw_protocol
        effective_class = predicted_class

        # -------------------------------------------------------------
        # Guardrail 1: Freshness SLA Check (Stale Telemetry > 2000ns)
        # -------------------------------------------------------------
        if telemetry_age_ns > settings.MAX_TELEMETRY_AGE_NS:
            guardrail_tripped = True
            guardrail_reason = "STALE_TELEMETRY"
            effective_protocol = settings.FALLBACK_PROTOCOL
            effective_class = settings.FALLBACK_PROTOCOL_CLASS
            self.stale_drops_total += 1
            self.guardrails_tripped_total += 1
            STALE_TELEMETRY_DROPS_TOTAL.inc()

        # -------------------------------------------------------------
        # Guardrail 2: Confidence Threshold Check (< 0.85)
        # -------------------------------------------------------------
        elif confidence < settings.MIN_CONFIDENCE_THRESHOLD:
            guardrail_tripped = True
            guardrail_reason = "LOW_CONFIDENCE"
            effective_protocol = settings.FALLBACK_PROTOCOL
            effective_class = settings.FALLBACK_PROTOCOL_CLASS
            self.low_confidence_fallbacks_total += 1
            self.guardrails_tripped_total += 1

        # -------------------------------------------------------------
        # Safety Metric: False Safe Detection
        # Model recommended optimistic PCP (Fast Path), but actual network
        # experienced contention, packet drop, or NACK!
        # -------------------------------------------------------------
        is_false_safe = False
        if actual_nack_occurred is not None and actual_nack_occurred is True:
            if raw_protocol == "PCP":
                is_false_safe = True
                self.false_safe_total += 1
                FALSE_SAFE_TOTAL.inc()

        # -------------------------------------------------------------
        # Discrepancy Tracking (Model Recommendation vs Active Baseline)
        # -------------------------------------------------------------
        if baseline_protocol and raw_protocol != baseline_protocol:
            self.discrepancies_total += 1
            SHADOW_DISCREPANCIES_TOTAL.labels(
                model_recommendation=raw_protocol.replace(" ", "_"),
                baseline_protocol=baseline_protocol.replace(" ", "_"),
            ).inc()

        # Prometheus predictions counter
        clean_proto = effective_protocol.replace(" ", "_")
        PREDICTIONS_TOTAL.labels(
            protocol=clean_proto,
            guardrail_applied=str(guardrail_tripped).lower(),
        ).inc()

        # Create immutable event record
        event = ShadowEvent(
            event_id=event_id,
            timestamp_ns=timestamp_ns,
            telemetry_age_ns=round(telemetry_age_ns, 1),
            raw_model_class=predicted_class,
            raw_model_protocol=raw_protocol,
            raw_confidence=round(confidence, 4),
            probabilities={k: round(v, 4) for k, v in probabilities.items()},
            guardrail_tripped=guardrail_tripped,
            guardrail_reason=guardrail_reason,
            effective_protocol=effective_protocol,
            effective_class=effective_class,
            is_shadow_mode=True,  # Invariant: Observation only
            baseline_protocol=baseline_protocol,
            actual_nack_occurred=actual_nack_occurred,
            is_false_safe=is_false_safe,
            inference_latency_ns=round(inference_latency_ns, 1),
            device_source=device_source,
        )

        self.audit_buffer.append(event)
        return event

    def get_audit_trail(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Returns the most recent shadow evaluations for visualization and compliance."""
        events = list(self.audit_buffer)
        sliced = events[-limit:] if len(events) > limit else events
        return [asdict(e) for e in reversed(sliced)]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Calculates real-time operational reliability statistics."""
        total = max(1, self.total_evaluations)
        return {
            "shadow_mode_active": True,
            "observation_only": True,
            "total_evaluations": self.total_evaluations,
            "guardrails_tripped_total": self.guardrails_tripped_total,
            "guardrail_trip_rate_pct": round((self.guardrails_tripped_total / total) * 100.0, 2),
            "stale_telemetry_drops": self.stale_drops_total,
            "low_confidence_fallbacks": self.low_confidence_fallbacks_total,
            "false_safe_count": self.false_safe_total,
            "false_safe_rate_pct": round((self.false_safe_total / total) * 100.0, 3),
            "shadow_discrepancies_total": self.discrepancies_total,
            "discrepancy_rate_pct": round((self.discrepancies_total / total) * 100.0, 2),
            "audit_buffer_capacity": self.audit_buffer.maxlen,
            "audit_buffer_occupancy": len(self.audit_buffer),
        }


# Global Singleton Shadow Engine instance
shadow_engine = ShadowGuardrailEngine()

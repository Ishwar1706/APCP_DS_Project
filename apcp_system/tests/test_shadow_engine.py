"""
Unit tests for ShadowGuardrailEngine.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.shadow_engine import ShadowGuardrailEngine


def test_shadow_mode_invariance():
    engine = ShadowGuardrailEngine(buffer_size=50)
    telemetry = {"telemetry_age_ns": 150.0}
    event = engine.evaluate(
        telemetry=telemetry,
        predicted_class=0,
        probabilities={"PCP": 0.95, "Guarded PCP": 0.03, "RCP": 0.02},
        inference_latency_ns=25000.0,
    )
    # Must be observation only
    assert event.is_shadow_mode is True
    assert event.effective_protocol == "PCP"
    assert event.guardrail_tripped is False


def test_stale_telemetry_guardrail():
    engine = ShadowGuardrailEngine(buffer_size=50)
    # Stale telemetry exceeding 2000ns SLA limit
    telemetry = {"telemetry_age_ns": 2500.0}
    event = engine.evaluate(
        telemetry=telemetry,
        predicted_class=0,  # Model wanted PCP
        probabilities={"PCP": 0.99, "Guarded PCP": 0.01, "RCP": 0.0},
        inference_latency_ns=25000.0,
    )
    assert event.guardrail_tripped is True
    assert event.guardrail_reason == "STALE_TELEMETRY"
    assert event.effective_protocol == "RCP"  # Fallback enforced!
    assert event.effective_class == 2


def test_low_confidence_guardrail():
    engine = ShadowGuardrailEngine(buffer_size=50)
    telemetry = {"telemetry_age_ns": 200.0}
    # Confidence below 0.85
    event = engine.evaluate(
        telemetry=telemetry,
        predicted_class=0,
        probabilities={"PCP": 0.60, "Guarded PCP": 0.30, "RCP": 0.10},
        inference_latency_ns=25000.0,
    )
    assert event.guardrail_tripped is True
    assert event.guardrail_reason == "LOW_CONFIDENCE"
    assert event.effective_protocol == "RCP"


def test_false_safe_detection():
    engine = ShadowGuardrailEngine(buffer_size=50)
    telemetry = {"telemetry_age_ns": 200.0}
    # Model recommended PCP (fast path), but actual network dropped packet
    event = engine.evaluate(
        telemetry=telemetry,
        predicted_class=0,
        probabilities={"PCP": 0.92, "Guarded PCP": 0.05, "RCP": 0.03},
        inference_latency_ns=25000.0,
        actual_nack_occurred=True,
    )
    assert event.is_false_safe is True
    stats = engine.get_summary_stats()
    assert stats["false_safe_count"] >= 1


def test_audit_trail_retrieval():
    engine = ShadowGuardrailEngine(buffer_size=10)
    for i in range(5):
        engine.evaluate(
            telemetry={"telemetry_age_ns": 100.0 * (i + 1)},
            predicted_class=0,
            probabilities={"PCP": 0.90, "Guarded PCP": 0.05, "RCP": 0.05},
            inference_latency_ns=20000.0,
        )
    trail = engine.get_audit_trail(limit=3)
    assert len(trail) == 3
    assert "event_id" in trail[0]

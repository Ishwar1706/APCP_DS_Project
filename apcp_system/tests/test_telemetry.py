"""
Unit tests for LinuxRDMATelemetryCollector.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.telemetry_collector import LinuxRDMATelemetryCollector, CollectedTelemetry


def test_collector_initialization():
    collector = LinuxRDMATelemetryCollector(rdma_dev="test_dev0", port=1, net_iface="eth0")
    status = collector.get_status()
    assert "mode" in status
    assert status["rdma_device"] == "test_dev0"


def test_collector_collection_and_features():
    collector = LinuxRDMATelemetryCollector()
    telemetry: CollectedTelemetry = collector.collect()

    assert isinstance(telemetry, CollectedTelemetry)
    assert telemetry.receiver_capacity == 256.0
    assert 0.0 <= telemetry.receiver_context_utilization <= 1.0
    assert telemetry.telemetry_age_ns >= 0.0
    assert telemetry.sender_injection_rate_mpps >= 0.0

    features = telemetry.to_feature_dict()
    assert len(features) == 21
    assert "source" not in features
    assert "fan_in" in features
    assert "active_senders" in features
    assert "recent_nack_rate" in features


def test_consecutive_collections_advance_time():
    collector = LinuxRDMATelemetryCollector()
    t1 = collector.collect()
    t2 = collector.collect()
    assert t2.capture_epoch_ms >= t1.capture_epoch_ms

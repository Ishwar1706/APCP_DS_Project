"""
Integration test suite for A-PCP Production Shadow-Mode API.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_healthz_and_readyz():
    with TestClient(app) as tc:
        r_health = tc.get("/healthz")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "alive"

        r_ready = tc.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["onnx_ready"] is True
        assert r_ready.json()["shadow_mode"] is True


def test_prometheus_metrics_endpoint():
    with TestClient(app) as tc:
        resp = tc.get("/metrics")
        assert resp.status_code == 200
        body = resp.text
        assert "apcp_predictions_total" in body
        assert "apcp_inference_latency_nanoseconds" in body
        assert "apcp_stale_telemetry_drops_total" in body


def test_live_telemetry_endpoint():
    with TestClient(app) as tc:
        resp = tc.get("/telemetry/live")
        assert resp.status_code == 200
        data = resp.json()
        assert "telemetry" in data
        assert len(data["telemetry"]) == 21
        assert "source" in data
        assert "device_name" in data


def test_shadow_evaluation_endpoint():
    with TestClient(app) as tc:
        # 1. Normal low congestion shadow evaluation
        req1 = {
            "telemetry": {
                "receiver_capacity": 256.0,
                "receiver_context_utilization": 0.10,
                "free_contexts": 230.0,
                "receiver_state_busy": 0.0,
                "telemetry_reported_utilization": 0.10,
                "predicted_effective_utilization": 0.10,
                "fan_in": 8.0,
                "active_senders": 4.0,
                "message_size_bytes": 1024.0,
                "rtt_ns": 914.0,
                "link_utilization": 0.20,
                "queue_occupancy_ratio": 0.01,
                "outstanding_descriptors": 6.0,
                "sender_injection_rate_mpps": 0.5,
                "burstiness_index": 0.10,
                "credit_availability_ratio": 0.90,
                "path_congestion_level": 0.0,
                "recent_nack_rate": 0.0,
                "recent_pcp_success_rate": 1.0,
                "recent_avg_completion_ns": 914.0,
                "telemetry_age_ns": 150.0,
            },
            "baseline_protocol": "PCP",
            "actual_nack_occurred": False,
        }
        r1 = tc.post("/shadow/evaluate", json=req1)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["is_shadow_mode"] is True
        assert d1["guardrail_tripped"] is False
        assert d1["effective_protocol"] in ["PCP", "Guarded PCP", "RCP"]

        # 2. Test Stale Telemetry Guardrail Trigger (>2000ns)
        req2 = {
            "telemetry": {
                **req1["telemetry"],
                "telemetry_age_ns": 3200.0,  # Stale
            },
            "baseline_protocol": "PCP",
        }
        r2 = tc.post("/shadow/evaluate", json=req2)
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["guardrail_tripped"] is True
        assert d2["guardrail_reason"] == "STALE_TELEMETRY"
        assert d2["effective_protocol"] == "RCP"

        # 3. Test False Safe condition: Model recommended PCP, but actual NACK occurred
        req3 = {
            "telemetry": req1["telemetry"],
            "baseline_protocol": "PCP",
            "actual_nack_occurred": True,
        }
        r3 = tc.post("/shadow/evaluate", json=req3)
        assert r3.status_code == 200
        d3 = r3.json()
        if d3["raw_model_recommendation"] == "PCP":
            assert d3["is_false_safe"] is True


def test_shadow_status_and_audit():
    with TestClient(app) as tc:
        # Check status
        r_stat = tc.get("/shadow/status")
        assert r_stat.status_code == 200
        s_data = r_stat.json()
        assert s_data["shadow_mode_active"] is True
        assert s_data["total_evaluations"] >= 1

        # Check audit trail
        r_audit = tc.get("/shadow/audit?limit=10")
        assert r_audit.status_code == 200
        a_data = r_audit.json()
        assert "audit_trail" in a_data
        assert len(a_data["audit_trail"]) >= 1


def test_simulation_endpoints():
    with TestClient(app) as tc:
        payload = {
            "receiver_capacity": 256.0,
            "receiver_context_utilization": 0.45,
            "free_contexts": 140.0,
            "receiver_state_busy": 0.0,
            "telemetry_reported_utilization": 0.42,
            "predicted_effective_utilization": 0.48,
            "fan_in": 32.0,
            "active_senders": 24.0,
            "message_size_bytes": 1024.0,
            "rtt_ns": 914.0,
            "link_utilization": 0.55,
            "queue_occupancy_ratio": 0.08,
            "outstanding_descriptors": 36.0,
            "sender_injection_rate_mpps": 1.6,
            "burstiness_index": 0.18,
            "credit_availability_ratio": 0.85,
            "path_congestion_level": 1.0,
            "recent_nack_rate": 0.0,
            "recent_pcp_success_rate": 1.0,
            "recent_avg_completion_ns": 920.0,
            "telemetry_age_ns": 200.0,
        }
        # Predict
        res_pred = tc.post("/predict", json=payload)
        assert res_pred.status_code == 200
        assert "recommended_protocol" in res_pred.json()

        # Simulate
        res_sim = tc.post("/simulate", json=payload)
        assert res_sim.status_code == 200
        assert "reactive_pcp" in res_sim.json()
        assert "preemptive_rcp" in res_sim.json()
        assert "predictive_apcp" in res_sim.json()


if __name__ == "__main__":
    print("[*] Running API integration tests...")
    test_healthz_and_readyz()
    test_prometheus_metrics_endpoint()
    test_live_telemetry_endpoint()
    test_shadow_evaluation_endpoint()
    test_shadow_status_and_audit()
    test_simulation_endpoints()
    print("[+] All integration tests passed successfully!")

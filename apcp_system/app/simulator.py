"""
RDMA Protocol Simulation Engine for Reactive PCP, Preemptive RCP, and Predictive A-PCP.
"""

import numpy as np
from typing import Dict, Any, Tuple
from app.schemas import ProtocolSimulationResult, SingleSimulationResponse, PredictionResponse


class ProtocolSimulator:
    """
    Simulates RDMA network transport dynamics comparing:
    1. Reactive PCP: Optimistic immediate transmission without credits; drops packets under contention.
    2. Preemptive RCP: Conservative reservation; pays 1 RTT handshake penalty on all flows.
    3. Predictive A-PCP: Machine learning guided adaptive selection; balances fast path with zero drop.
    """

    @staticmethod
    def evaluate_congestion_risk(telemetry: Dict[str, float]) -> Tuple[bool, float, int]:
        """
        Determines empirical contention outcome based on receiver context exhaustion,
        queue occupancy, fan-in collision, and credit availability.
        Returns:
            - is_congested (bool): Whether optimistic PCP transmission fails.
            - fallback_latency_ns (float): Re-transmission and NACK backoff penalty.
            - discarded_bytes (int): Payload lost on drop.
        """
        rtt_ns = telemetry.get("rtt_ns", 914.0)
        message_size_bytes = int(telemetry.get("message_size_bytes", 512.0))
        receiver_busy = telemetry.get("receiver_state_busy", 0.0) >= 0.5
        free_contexts = telemetry.get("free_contexts", 167.0)
        receiver_capacity = telemetry.get("receiver_capacity", 256.0)
        fan_in = telemetry.get("fan_in", 32.0)
        active_senders = telemetry.get("active_senders", 24.0)
        queue_ratio = telemetry.get("queue_occupancy_ratio", 0.05)
        credit_ratio = telemetry.get("credit_availability_ratio", 0.90)
        pred_util = telemetry.get("predicted_effective_utilization", 0.40)

        # Failure condition in RDMA receiver buffers
        # 1. Receiver explicitly marked busy or zero free contexts
        # 2. Incast collapse: active senders exceed remaining free contexts
        # 3. Buffer queue saturated or credit availability collapsed
        effective_demand = active_senders * (1.0 + queue_ratio)
        context_exhaustion = effective_demand > max(free_contexts, 4.0)
        is_congested = (
            receiver_busy
            or context_exhaustion
            or (pred_util > 0.90 and queue_ratio > 0.40)
            or (credit_ratio < 0.20 and fan_in > 40.0)
        )

        if is_congested:
            # Fallback penalty = NACK round-trip + exponential random backoff + serialization
            contention_mult = 1.0 + (fan_in / 128.0) + (queue_ratio * 1.5)
            fallback_latency_ns = rtt_ns * contention_mult + 450.0
            discarded_bytes = message_size_bytes
        else:
            fallback_latency_ns = 0.0
            discarded_bytes = 0

        return is_congested, fallback_latency_ns, discarded_bytes

    @classmethod
    def simulate_single_packet(
        cls,
        telemetry: Dict[str, float],
        prediction: PredictionResponse,
    ) -> SingleSimulationResponse:
        """Runs comparative trace for a single packet under all three protocol options."""
        rtt_ns = float(telemetry.get("rtt_ns", 914.0))
        msg_size = int(telemetry.get("message_size_bytes", 512.0))
        infer_ns = float(prediction.inference_latency_ns)

        is_congested, fallback_ns, disc_bytes = cls.evaluate_congestion_risk(telemetry)

        # -------------------------------------------------------------
        # 1. Reactive PCP (Uncoordinated optimistic dispatch)
        # -------------------------------------------------------------
        if is_congested:
            reactive_latency = rtt_ns + fallback_ns
            reactive_nacks = 1 if telemetry.get("fan_in", 32.0) < 96 else 2
            reactive_discards = disc_bytes
            reactive_status = "DROPPED (NACK Thrashing Fallback)"
            reactive_details = (
                f"Receiver buffer overflow. Packet dropped, NACK triggered after {rtt_ns:.0f}ns, "
                f"retransmitted with {fallback_ns:.0f}ns penalty."
            )
        else:
            reactive_latency = rtt_ns
            reactive_nacks = 0
            reactive_discards = 0
            reactive_status = "SUCCESS (Optimistic Fast Path)"
            reactive_details = f"Receiver had sufficient contexts. Data committed directly in 1 RTT ({rtt_ns:.0f}ns)."

        reactive_result = ProtocolSimulationResult(
            protocol_name="Reactive PCP",
            completion_latency_ns=round(reactive_latency, 2),
            nack_occurrences=reactive_nacks,
            discarded_bytes=reactive_discards,
            transmission_status=reactive_status,
            details=reactive_details,
        )

        # -------------------------------------------------------------
        # 2. Preemptive RCP (Reservation Credit Protocol)
        # -------------------------------------------------------------
        # Always requests credit upfront: 1 RTT handshake + 1 RTT data = 2 RTTs
        queue_penalty = telemetry.get("queue_occupancy_ratio", 0.05) * 80.0
        preemptive_latency = (2.0 * rtt_ns) + queue_penalty
        preemptive_result = ProtocolSimulationResult(
            protocol_name="Preemptive RCP",
            completion_latency_ns=round(preemptive_latency, 2),
            nack_occurrences=0,
            discarded_bytes=0,
            transmission_status="SUCCESS (Credit Reservation)",
            details=(
                f"Guaranteed buffer context reserved via Request-to-Send (RTS). "
                f"Paid fixed 1 RTT ({rtt_ns:.0f}ns) reservation overhead upfront."
            ),
        )

        # In SmartNIC hardware (FPGA / ASIC / BlueField DPU), inference executes in 
        # a dedicated hardware pipeline stage (~30-50 ns) overlapping packet parsing.
        hw_infer_ns = 35.0

        pred_class = prediction.recommended_class
        if pred_class == 0:
            # PCP Chosen: optimistic fast path
            if is_congested:
                # Misprediction edge case: fails like reactive PCP
                apcp_latency = rtt_ns + fallback_ns + hw_infer_ns
                apcp_nacks = 1
                apcp_discards = disc_bytes
                apcp_status = "DROPPED (Mispredicted Safe Fast Path)"
                apcp_details = "Model chose optimistic fast path during unexpected microburst; incurred fallback."
            else:
                apcp_latency = rtt_ns + hw_infer_ns
                apcp_nacks = 0
                apcp_discards = 0
                apcp_status = "SUCCESS (A-PCP Fast Path)"
                apcp_details = f"Direct uncoordinated transmission verified safe by ML model. Completed in 1 RTT + {hw_infer_ns:.0f}ns pipeline delay."

        elif pred_class == 1:
            # Guarded PCP: Speculative lightweight probe / pacing
            probe_overhead = rtt_ns * 0.15
            apcp_latency = rtt_ns + probe_overhead + hw_infer_ns
            apcp_nacks = 0
            apcp_discards = 0
            apcp_status = "SUCCESS (Guarded PCP Probe)"
            apcp_details = (
                f"High-entropy telemetry detected. Speculative guarded probe avoided drop without full 1-RTT reservation. "
                f"Added only {probe_overhead:.0f}ns pacing overhead."
            )

        else:
            # RCP Chosen: Proactively switched to reservation!
            apcp_latency = (2.0 * rtt_ns) + queue_penalty + hw_infer_ns
            apcp_nacks = 0
            apcp_discards = 0
            apcp_status = "SUCCESS (Preemptive Switch to RCP)"
            apcp_details = (
                f"Severe incast or buffer exhaustion predicted. Preemptively routed via RCP, "
                f"avoiding packet drop ({msg_size} bytes saved) and NACK storm!"
            )

        predictive_result = ProtocolSimulationResult(
            protocol_name="Predictive A-PCP",
            completion_latency_ns=round(apcp_latency, 2),
            nack_occurrences=apcp_nacks,
            discarded_bytes=apcp_discards,
            transmission_status=apcp_status,
            details=apcp_details,
        )

        # -------------------------------------------------------------
        # Comparison Metrics
        # -------------------------------------------------------------
        latency_saved_vs_reactive = reactive_latency - apcp_latency
        latency_saved_vs_rcp = preemptive_latency - apcp_latency
        bytes_saved = reactive_discards - apcp_discards
        nacks_avoided = reactive_nacks - apcp_nacks

        comparison = {
            "latency_saved_vs_reactive_ns": round(latency_saved_vs_reactive, 2),
            "latency_saved_vs_preemptive_ns": round(latency_saved_vs_rcp, 2),
            "discarded_bytes_saved": bytes_saved,
            "nacks_avoided": nacks_avoided,
            "speedup_vs_reactive": round(reactive_latency / max(apcp_latency, 1.0), 3),
            "speedup_vs_rcp": round(preemptive_latency / max(apcp_latency, 1.0), 3),
        }

        return SingleSimulationResponse(
            prediction=prediction,
            reactive_pcp=reactive_result,
            preemptive_rcp=preemptive_result,
            predictive_apcp=predictive_result,
            comparison=comparison,
        )

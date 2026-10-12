"""
FastAPI Backend for A-PCP (Adaptive Predictive Congestion Protocol).
Production-hardened shadow-mode decision engine with live Linux RDMA telemetry,
Prometheus observability, safety guardrails, and structured JSON logging.
"""

import os
import json
import time
from typing import Dict, Any, List, Optional, Tuple
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Security, Depends, status, Response, Request
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
import onnxruntime as ort
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
import structlog

from app.config import settings
from app.metrics import COLLECTOR_STATUS
from app.telemetry_collector import telemetry_collector, CollectedTelemetry
from app.shadow_engine import shadow_engine, ShadowEvent
from app.simulator import ProtocolSimulator
from app.schemas import (
    TelemetryInput,
    PredictionResponse,
    SingleSimulationResponse,
    BatchSimulationRequest,
    BatchSimulationResponse,
    ScenarioAggregate,
    ShadowEvaluationRequest,
    ShadowEvaluationResponse,
    ShadowSummaryResponse,
    LiveTelemetryResponse,
)

# Setup Structured Logging
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer(),
    ]
)
logger = structlog.get_logger("apcp.production")

# Global Inference State
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, settings.MODEL_PATH)
META_PATH = os.path.join(BASE_DIR, settings.META_PATH)
DATA_PATH = os.path.join(BASE_DIR, settings.DATASET_PATH)

onnx_session: Optional[ort.InferenceSession] = None
input_name: Optional[str] = None
model_meta: Dict[str, Any] = {}
cached_df: Optional[pd.DataFrame] = None

# API Key Security Definition
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)):
    """Enforces API Key authentication if enabled in settings."""
    if not settings.API_KEY_ENABLED:
        return True
    if api_key != settings.API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes ONNX inference runtime session and loads metadata on startup."""
    global onnx_session, input_name, model_meta, cached_df

    logger.info("service_startup", stage="initializing_apcp_engine", env=settings.ENVIRONMENT)

    if not os.path.exists(MODEL_PATH):
        logger.error("model_missing", path=MODEL_PATH)
        raise RuntimeError(f"ONNX model file not found at: {MODEL_PATH}. Please run train_model.py first.")

    # Initialize ONNX Runtime session
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    onnx_session = ort.InferenceSession(MODEL_PATH, opts, providers=["CPUExecutionProvider"])
    input_name = onnx_session.get_inputs()[0].name
    logger.info("onnx_initialized", model_file=MODEL_PATH, input_node=input_name)

    # Load metadata
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            model_meta = json.load(f)
        acc = model_meta.get("evaluation_metrics", {}).get("accuracy", 0.0)
        logger.info("metadata_loaded", accuracy=acc, features_count=len(model_meta.get("features", [])))

    # Warmup ONNX session with synthetic inferences
    features_count = len(model_meta.get("features", [])) or 21
    dummy_input = np.zeros((1, features_count), dtype=np.float32)
    for _ in range(50):
        _ = onnx_session.run(None, {input_name: dummy_input})
    logger.info("onnx_warmup_completed", iterations=50)

    # Probe live telemetry collector
    collector_status = telemetry_collector.get_status()
    mode = collector_status["mode"]
    logger.info("telemetry_collector_ready", mode=mode, rdma_dev=settings.RDMA_DEVICE)
    if "physical" in mode:
        COLLECTOR_STATUS.set(2)
    elif "soft_roce" in mode:
        COLLECTOR_STATUS.set(1)
    else:
        COLLECTOR_STATUS.set(0)

    # Cache dataset scenarios
    if os.path.exists(DATA_PATH):
        try:
            cached_df = pd.read_csv(DATA_PATH)
            logger.info("dataset_cached", total_rows=len(cached_df), scenarios=cached_df["scenario"].nunique())
        except Exception as e:
            logger.warning("dataset_cache_failed", error=str(e))

    yield
    logger.info("service_shutdown", stage="apcp_service_stopped")


app = FastAPI(
    title="A-PCP Production Shadow-Mode RDMA Platform",
    description="Low-latency ONNX-accelerated shadow-mode protocol evaluation, Linux telemetry ingestion, and Prometheus observability.",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS Policy
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def run_onnx_inference(feature_vector: np.ndarray) -> Tuple[int, Dict[str, float], float]:
    """
    Executes sub-microsecond ONNX inference on a single packet telemetry vector.
    Returns: (predicted_class, class_probabilities, inference_latency_ns)
    """
    global onnx_session, input_name
    if onnx_session is None or input_name is None:
        raise HTTPException(status_code=503, detail="ONNX inference engine not initialized")

    X = feature_vector.astype(np.float32).reshape(1, -1)

    t0 = time.perf_counter_ns()
    outputs = onnx_session.run(None, {input_name: X})
    t1 = time.perf_counter_ns()
    latency_ns = float(t1 - t0)

    pred_class = int(outputs[0][0])
    probs = outputs[1][0] if len(outputs) > 1 else [0.0, 0.0, 0.0]

    prob_dict = {
        "PCP": round(float(probs[0]), 4),
        "Guarded PCP": round(float(probs[1]), 4),
        "RCP": round(float(probs[2]), 4),
    }

    return pred_class, prob_dict, latency_ns


# =========================================================================
# Observability & Production Health Endpoints
# =========================================================================

@app.get("/metrics")
def prometheus_metrics():
    """Prometheus exposition format metrics scraper endpoint."""
    if not settings.PROMETHEUS_ENABLED:
        raise HTTPException(status_code=404, detail="Prometheus metrics disabled")
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/healthz")
def liveness_check():
    """Kubernetes liveness check."""
    return {"status": "alive", "timestamp": time.time()}


@app.get("/readyz")
def readiness_check():
    """Kubernetes readiness check: verifies ONNX session and model readiness."""
    ready = onnx_session is not None and input_name is not None
    if not ready:
        raise HTTPException(status_code=503, detail="ONNX inference session not ready")
    return {
        "status": "ready",
        "onnx_ready": True,
        "collector_mode": telemetry_collector.detected_mode,
        "shadow_mode": settings.SHADOW_MODE,
    }


@app.get("/")
def root():
    """Service overview, capabilities, and operational status."""
    return {
        "service": "A-PCP Production Shadow-Mode RDMA Telemetry Platform",
        "environment": settings.ENVIRONMENT,
        "shadow_mode": settings.SHADOW_MODE,
        "observation_only": True,
        "model_file": os.path.basename(MODEL_PATH),
        "accuracy": model_meta.get("evaluation_metrics", {}).get("accuracy"),
        "collector": telemetry_collector.get_status(),
        "guardrail_config": {
            "max_telemetry_age_ns": settings.MAX_TELEMETRY_AGE_NS,
            "min_confidence": settings.MIN_CONFIDENCE_THRESHOLD,
            "fallback_protocol": settings.FALLBACK_PROTOCOL,
        },
    }


# =========================================================================
# Live Linux Telemetry Endpoints
# =========================================================================

@app.get("/telemetry/live", response_model=LiveTelemetryResponse)
def get_live_telemetry():
    """Reads live hardware counters from Linux RDMA/NIC subsystem or fallback."""
    collected: CollectedTelemetry = telemetry_collector.collect()
    return LiveTelemetryResponse(
        telemetry=collected.to_feature_dict(),
        source=collected.source,
        device_name=collected.device_name,
        capture_epoch_ms=collected.capture_epoch_ms,
    )


# =========================================================================
# Shadow-Mode Evaluation Endpoints
# =========================================================================

@app.post("/shadow/evaluate", response_model=ShadowEvaluationResponse)
def evaluate_in_shadow_mode(
    req: ShadowEvaluationRequest,
    authenticated: bool = Depends(verify_api_key),
):
    """
    Evaluates packet telemetry in passive shadow mode:
    - Never modifies live network packets or fabric headers.
    - Applies safety guardrails: drops stale telemetry (> 2000ns), enforces fallback under low confidence (< 0.85).
    - Detects critical 'False Safe' conditions (PCP recommended but drop/NACK occurred).
    - Records evaluation to in-memory audit ring buffer and emits Prometheus counters.
    """
    # 1. Acquire telemetry: either provided or sampled live from Linux collector
    if req.telemetry is not None:
        telemetry_dict = req.telemetry.model_dump()
        source = "caller_payload"
    else:
        collected = telemetry_collector.collect()
        telemetry_dict = collected.to_feature_dict()
        source = collected.source

    # 2. Extract feature vector
    feature_names = model_meta.get("features", [])
    if not feature_names:
        feature_names = list(telemetry_dict.keys())
    vector = np.array([telemetry_dict.get(feat, 0.0) for feat in feature_names], dtype=np.float32)

    # 3. Execute ONNX inference
    pred_class, probs, latency_ns = run_onnx_inference(vector)

    # 4. Pass through Shadow Guardrail Engine
    event: ShadowEvent = shadow_engine.evaluate(
        telemetry=telemetry_dict,
        predicted_class=pred_class,
        probabilities=probs,
        inference_latency_ns=latency_ns,
        baseline_protocol=req.baseline_protocol,
        actual_nack_occurred=req.actual_nack_occurred,
        device_source=source,
    )

    logger.info(
        "shadow_evaluation_completed",
        event_id=event.event_id,
        raw_protocol=event.raw_model_protocol,
        effective_protocol=event.effective_protocol,
        guardrail_tripped=event.guardrail_tripped,
        is_false_safe=event.is_false_safe,
        telemetry_age_ns=event.telemetry_age_ns,
    )

    return ShadowEvaluationResponse(
        event_id=event.event_id,
        timestamp_ns=event.timestamp_ns,
        telemetry_age_ns=event.telemetry_age_ns,
        raw_model_recommendation=event.raw_model_protocol,
        raw_confidence=event.raw_confidence,
        probabilities=event.probabilities,
        guardrail_tripped=event.guardrail_tripped,
        guardrail_reason=event.guardrail_reason,
        effective_protocol=event.effective_protocol,
        is_shadow_mode=True,
        baseline_protocol=event.baseline_protocol,
        actual_nack_occurred=event.actual_nack_occurred,
        is_false_safe=event.is_false_safe,
        inference_latency_ns=event.inference_latency_ns,
        device_source=event.device_source,
    )


@app.get("/shadow/status", response_model=ShadowSummaryResponse)
def get_shadow_status():
    """Returns aggregated reliability metrics from the shadow guardrail engine."""
    stats = shadow_engine.get_summary_stats()
    return ShadowSummaryResponse(**stats)


@app.get("/shadow/audit")
def get_shadow_audit_trail(limit: int = 50):
    """Retrieves recent shadow events from the in-memory audit ring buffer."""
    return {"audit_trail": shadow_engine.get_audit_trail(limit=limit)}


# =========================================================================
# Single Packet Prediction & Simulation Endpoints
# =========================================================================

@app.post("/predict", response_model=PredictionResponse)
def predict(telemetry: TelemetryInput, authenticated: bool = Depends(verify_api_key)):
    """Single packet protocol routing via ONNX model."""
    feature_names = model_meta.get("features", [])
    if not feature_names:
        feature_names = list(telemetry.dict().keys())

    telemetry_dict = telemetry.model_dump()
    vector = np.array([telemetry_dict.get(feat, 0.0) for feat in feature_names], dtype=np.float32)

    pred_class, probs, latency_ns = run_onnx_inference(vector)

    class_names = ["PCP", "Guarded PCP", "RCP"]
    action_types = [
        "Fast Path Direct Dispatch (Zero Handshake Overhead)",
        "Speculative Guarded Probe / Paced Burst (Bounded Contention)",
        "Preemptive Credit Reservation (RTS/Grant to prevent Incast Collapse)",
    ]
    rationales = [
        "Receiver context utilization and buffer occupancy are safely below contention limits.",
        "Stale telemetry or moderate contention detected; guarded probe mitigates buffer overflow.",
        "Severe incast burst or receiver context exhaustion imminent; reservation eliminates packet drops.",
    ]

    return PredictionResponse(
        recommended_class=pred_class,
        recommended_protocol=class_names[pred_class],
        action_type=action_types[pred_class],
        probabilities=probs,
        inference_latency_ns=round(latency_ns, 2),
        decision_rationale=rationales[pred_class],
    )


@app.post("/simulate", response_model=SingleSimulationResponse)
def simulate(telemetry: TelemetryInput, authenticated: bool = Depends(verify_api_key)):
    """Runs a single packet comparative transport simulation."""
    pred_response = predict(telemetry, authenticated=True)
    telemetry_dict = telemetry.model_dump()
    sim_result = ProtocolSimulator.simulate_single_packet(telemetry_dict, pred_response)
    return sim_result


@app.post("/simulate/batch", response_model=BatchSimulationResponse)
def simulate_batch(request: BatchSimulationRequest, authenticated: bool = Depends(verify_api_key)):
    """Executes high-throughput batch simulation across traffic scenarios."""
    global cached_df, onnx_session, input_name
    if cached_df is None or cached_df.empty:
        raise HTTPException(status_code=503, detail="Dataset not loaded for batch simulation")

    df_pool = cached_df
    if request.scenario and request.scenario != "all":
        matched = cached_df[cached_df["scenario"] == request.scenario]
        if not matched.empty:
            df_pool = matched

    sample_size = min(len(df_pool), request.n_packets)
    samples = df_pool.sample(n=sample_size, random_state=42).copy()

    if request.override_fan_in is not None:
        samples["fan_in"] = request.override_fan_in
    if request.override_utilization is not None:
        samples["receiver_context_utilization"] = request.override_utilization
        samples["telemetry_reported_utilization"] = request.override_utilization
        samples["predicted_effective_utilization"] = request.override_utilization
    if request.override_telemetry_age_ns is not None:
        samples["telemetry_age_ns"] = request.override_telemetry_age_ns

    feature_names = model_meta.get("features", [])
    X = samples[feature_names].astype(np.float32).values

    t0 = time.perf_counter_ns()
    preds_out = onnx_session.run(None, {input_name: X})
    t1 = time.perf_counter_ns()
    batch_infer_ns = (t1 - t0) / sample_size

    predicted_classes = preds_out[0].astype(int)

    reactive_latencies: List[float] = []
    preemptive_latencies: List[float] = []
    apcp_latencies: List[float] = []

    reactive_nacks = 0
    reactive_discards = 0
    apcp_nacks = 0
    apcp_discards = 0

    class_distribution = {0: 0, 1: 0, 2: 0}

    for idx, (_, row) in enumerate(samples.iterrows()):
        telemetry_dict = row.to_dict()
        pred_cls = int(predicted_classes[idx])
        class_distribution[pred_cls] += 1

        pred_resp = PredictionResponse(
            recommended_class=pred_cls,
            recommended_protocol=["PCP", "Guarded PCP", "RCP"][pred_cls],
            action_type="Batch Execution",
            probabilities={"PCP": 0.0, "Guarded PCP": 0.0, "RCP": 0.0},
            inference_latency_ns=batch_infer_ns,
            decision_rationale="",
        )

        sim_res = ProtocolSimulator.simulate_single_packet(telemetry_dict, pred_resp)

        reactive_latencies.append(sim_res.reactive_pcp.completion_latency_ns)
        preemptive_latencies.append(sim_res.preemptive_rcp.completion_latency_ns)
        apcp_latencies.append(sim_res.predictive_apcp.completion_latency_ns)

        reactive_nacks += sim_res.reactive_pcp.nack_occurrences
        reactive_discards += sim_res.reactive_pcp.discarded_bytes
        apcp_nacks += sim_res.predictive_apcp.nack_occurrences
        apcp_discards += sim_res.predictive_apcp.discarded_bytes

    def make_aggregate(latencies, nacks, discards):
        arr = np.array(latencies)
        return ScenarioAggregate(
            mean_latency_ns=round(float(np.mean(arr)), 2),
            p95_latency_ns=round(float(np.percentile(arr, 95)), 2),
            p99_latency_ns=round(float(np.percentile(arr, 99)), 2),
            total_nacks=int(nacks),
            total_discarded_bytes=int(discards),
            packet_loss_ratio=round(float(nacks / max(len(latencies), 1)), 4),
        )

    reactive_agg = make_aggregate(reactive_latencies, reactive_nacks, reactive_discards)
    preemptive_agg = make_aggregate(preemptive_latencies, 0, 0)
    apcp_agg = make_aggregate(apcp_latencies, apcp_nacks, apcp_discards)

    lat_reduction_vs_reactive = max(
        0.0,
        ((reactive_agg.mean_latency_ns - apcp_agg.mean_latency_ns) / max(reactive_agg.mean_latency_ns, 1.0)) * 100.0,
    )
    lat_reduction_vs_rcp = max(
        0.0,
        ((preemptive_agg.mean_latency_ns - apcp_agg.mean_latency_ns) / max(preemptive_agg.mean_latency_ns, 1.0)) * 100.0,
    )

    return BatchSimulationResponse(
        packets_evaluated=sample_size,
        scenario_selected=request.scenario or "mixed",
        reactive_pcp=reactive_agg,
        preemptive_rcp=preemptive_agg,
        predictive_apcp=apcp_agg,
        protocol_distribution={
            "PCP": class_distribution[0],
            "Guarded PCP": class_distribution[1],
            "RCP": class_distribution[2],
        },
        latency_reduction_pct_vs_reactive=round(lat_reduction_vs_reactive, 2),
        latency_reduction_pct_vs_rcp=round(lat_reduction_vs_rcp, 2),
        total_discarded_bytes_saved=reactive_discards - apcp_discards,
        total_nacks_avoided=reactive_nacks - apcp_nacks,
    )


@app.get("/scenarios")
def get_scenarios():
    """Returns available RDMA traffic scenarios."""
    global cached_df
    if cached_df is not None:
        scenarios = cached_df["scenario"].dropna().unique().tolist()
        return {"scenarios": scenarios}
    return {"scenarios": ["incast_burst", "fixed_hotspot", "moving_hotspot", "uniform_low", "uniform_high"]}

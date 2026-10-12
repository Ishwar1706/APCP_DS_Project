#!/usr/bin/env python3
"""
A-PCP (Adaptive Predictive Congestion Protocol) Model Training Script
Trains an XGBoost telemetry classifier and exports to ONNX for sub-microsecond
RDMA line-rate inference emulation.
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any

import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import onnx
import onnxruntime as ort
from onnxmltools.convert import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

# Telemetry features available at sender NIC before packet dispatch
FEATURE_NAMES: List[str] = [
    "receiver_capacity",
    "receiver_context_utilization",
    "free_contexts",
    "receiver_state_busy",
    "telemetry_reported_utilization",
    "predicted_effective_utilization",
    "fan_in",
    "active_senders",
    "message_size_bytes",
    "rtt_ns",
    "link_utilization",
    "queue_occupancy_ratio",
    "outstanding_descriptors",
    "sender_injection_rate_mpps",
    "burstiness_index",
    "credit_availability_ratio",
    "path_congestion_level",
    "recent_nack_rate",
    "recent_pcp_success_rate",
    "recent_avg_completion_ns",
    "telemetry_age_ns",
]

TARGET_COL: str = "recommended_protocol_class"
CLASS_NAMES: List[str] = ["PCP", "Guarded PCP", "RCP"]


def load_and_split_data(data_path: str, chunksize: int = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads dataset and splits into train, validation, and test sets.
    Supports chunked loading or full in-memory read.
    """
    print(f"[*] Loading dataset from: {data_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset file not found at {data_path}")

    if chunksize:
        print(f"[*] Reading dataset in chunks of {chunksize} rows...")
        chunks = []
        for chunk in pd.read_csv(data_path, chunksize=chunksize):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
    else:
        df = pd.read_csv(data_path)

    print(f"[+] Loaded {len(df):,} total rows with {len(df.columns)} columns.")

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "validation"].copy()
    test_df = df[df["split"] == "test"].copy()

    print(f"[+] Split summary -> Train: {len(train_df):,}, Validation: {len(val_df):,}, Test: {len(test_df):,}")
    return train_df, val_df, test_df


def train_xgboost(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_estimators: int = 150,
    max_depth: int = 6,
    learning_rate: float = 0.08,
) -> xgb.XGBClassifier:
    """Trains an XGBoost multiclass classifier on telemetry features."""
    X_train = train_df[FEATURE_NAMES].astype(np.float32).values
    y_train = train_df[TARGET_COL].astype(np.int64).values

    X_val = val_df[FEATURE_NAMES].astype(np.float32).values
    y_val = val_df[TARGET_COL].astype(np.int64).values

    print("[*] Training XGBoost model for A-PCP protocol selection...")
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective="multi:softprob",
        num_class=3,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        random_state=42,
        eval_metric="mlogloss",
    )

    start_time = time.time()
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    elapsed = time.time() - start_time
    print(f"[+] Model training completed in {elapsed:.2f} seconds.")
    return clf


def export_to_onnx(model: xgb.XGBClassifier, output_path: str) -> None:
    """Exports trained XGBoost model to ONNX format for hardware emulation."""
    print(f"[*] Exporting trained model to ONNX at {output_path}...")
    initial_type = [("float_input", FloatTensorType([None, len(FEATURE_NAMES)]))]
    onnx_model = convert_xgboost(model, initial_types=initial_type, target_opset=15)

    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    # Verify model with onnx checker
    onnx_proto = onnx.load(output_path)
    onnx.checker.check_model(onnx_proto)
    size_kb = os.path.getsize(output_path) / 1024
    print(f"[+] ONNX model successfully exported and verified: {output_path} ({size_kb:.1f} KB)")


def benchmark_onnx_latency(onnx_path: str, sample_input: np.ndarray, iterations: int = 2000) -> Dict[str, float]:
    """
    Benchmarks single-packet ONNX inference latency in nanoseconds.
    Accurately measures per-packet routing decision overhead for NIC offloading.
    """
    print(f"[*] Benchmarking ONNX inference latency over {iterations} iterations...")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Warmup
    for _ in range(200):
        _ = sess.run(None, {input_name: sample_input})

    latencies_ns = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        _ = sess.run(None, {input_name: sample_input})
        t1 = time.perf_counter_ns()
        latencies_ns.append(t1 - t0)

    latencies_ns = np.array(latencies_ns)
    metrics = {
        "mean_ns": float(np.mean(latencies_ns)),
        "median_ns": float(np.median(latencies_ns)),
        "p90_ns": float(np.percentile(latencies_ns, 90)),
        "p99_ns": float(np.percentile(latencies_ns, 99)),
        "min_ns": float(np.min(latencies_ns)),
    }
    return metrics


def evaluate_onnx(onnx_path: str, test_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluates ONNX model predictions on the held-out test split."""
    print("[*] Evaluating ONNX model on held-out test split (6,000 samples)...")
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    X_test = test_df[FEATURE_NAMES].astype(np.float32).values
    y_test = test_df[TARGET_COL].astype(np.int64).values

    # Batched ONNX execution
    preds = sess.run(None, {input_name: X_test})
    y_pred = preds[0]

    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred).tolist()
    rep = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4)

    # Benchmark latency on a single packet
    single_packet = X_test[:1]
    latency_metrics = benchmark_onnx_latency(onnx_path, single_packet)

    print("\n" + "=" * 60)
    print("           A-PCP ONNX MODEL EVALUATION METRICS")
    print("=" * 60)
    print(f"Accuracy:         {acc * 100:.2f}%")
    print(f"F1-Score (Macro): {f1_macro:.4f}")
    print(f"F1-Score (Weight):{f1_weighted:.4f}")
    print("\nClassification Report:\n" + rep)
    print("Confusion Matrix (rows=actual, cols=pred):")
    print(np.array(cm))
    print("\nHardware Emulation Inference Latency:")
    print(f"  Mean:   {latency_metrics['mean_ns']:.1f} ns ({latency_metrics['mean_ns']/1000:.2f} µs)")
    print(f"  Median: {latency_metrics['median_ns']:.1f} ns ({latency_metrics['median_ns']/1000:.2f} µs)")
    print(f"  P99:    {latency_metrics['p99_ns']:.1f} ns ({latency_metrics['p99_ns']/1000:.2f} µs)")
    print("=" * 60 + "\n")

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm,
        "inference_latency_ns": latency_metrics,
    }


def compute_feature_defaults(df: pd.DataFrame) -> Dict[str, float]:
    """Computes median values for all telemetry features to serve as defaults."""
    medians = df[FEATURE_NAMES].median().to_dict()
    return {k: round(float(v), 4) for k, v in medians.items()}


def main():
    parser = argparse.ArgumentParser(description="Train A-PCP model and export to ONNX")
    parser.add_argument(
         "--data-path",
        default=r"C:\Users\Siddhesh\.gemini\antigravity\scratch\apcp_system\apcp_rdma_synthetic_dataset.csv",  # <-- Put full path here
        help="Path to apcp_rdma_synthetic_dataset.csv",
     )
    parser.add_argument(
        "--output-onnx",
        type=str,
        default="apcp_model.onnx",
        help="Destination path for apcp_model.onnx",
    )
    parser.add_argument(
        "--output-meta",
        type=str,
        default="model_meta.json",
        help="Destination path for model_meta.json",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=None,
        help="Optional chunk size for chunked loading",
    )
    args = parser.parse_args()

    # Fallback search if path doesn't exist
    data_path = args.data_path
    if not os.path.exists(data_path):
        candidate = os.path.join(r"C:\Users\Siddhesh\Downloads", "apcp_rdma_synthetic_dataset.csv")
        if os.path.exists(candidate):
            data_path = candidate

    train_df, val_df, test_df = load_and_split_data(data_path, chunksize=args.chunksize)

    # Train model
    clf = train_xgboost(train_df, val_df)

    # Export to ONNX
    export_to_onnx(clf, args.output_onnx)

    # Evaluate ONNX model
    eval_results = evaluate_onnx(args.output_onnx, test_df)

    # Feature importance
    feature_importances = dict(zip(FEATURE_NAMES, [float(x) for x in clf.feature_importances_]))
    sorted_importances = sorted(feature_importances.items(), key=lambda x: x[1], reverse=True)

    # Save metadata
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    meta = {
        "model_name": "A-PCP Adaptive Protocol Decision Engine",
        "onnx_file": os.path.basename(args.output_onnx),
        "target_column": TARGET_COL,
        "classes": {0: "PCP", 1: "Guarded PCP", 2: "RCP"},
        "features": FEATURE_NAMES,
        "feature_defaults": compute_feature_defaults(full_df),
        "feature_importances": dict(sorted_importances),
        "evaluation_metrics": eval_results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(args.output_meta, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[+] Model metadata and evaluation saved to {args.output_meta}")


if __name__ == "__main__":
    main()

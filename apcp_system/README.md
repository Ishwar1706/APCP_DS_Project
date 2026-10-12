# A-PCP: Production-Ready Shadow-Mode RDMA Telemetry & Evaluation Platform

An enterprise-grade, observation-only machine learning platform for datacenter RDMA (RoCEv2 & InfiniBand) congestion control. The system ingests live Linux kernel/NIC telemetry, executes sub-microsecond ONNX inference safely in **shadow mode**, enforces strict safety guardrails, exposes Prometheus operational metrics, and provides end-to-end observability via Grafana and Streamlit.

---

## 🛡️ Core Principles

### 1. Observation-Only Shadow Mode
In production environments, experimental machine learning controllers must **never directly modify live packet headers or switch credit states**. A-PCP runs strictly in shadow mode:
- Live telemetry is sampled passively.
- The model outputs an advisory decision (`PCP`, `Guarded PCP`, or `RCP`).
- Model recommendations are evaluated against active fabric behavior and ground truth feedback.
- Every decision is logged into an immutable in-memory audit ring buffer for continuous offline/online auditing.

### 2. Safety Guardrails & SLAs
1. **Telemetry Freshness SLA Rejection**: If `telemetry_age_ns > 2000 ns`, the observation is flagged as stale, triggering an immediate fallback to the safe baseline (**RCP / Class 2**), incrementing `apcp_stale_telemetry_drops_total`.
2. **Confidence Floor**: If prediction probability is `< 0.85`, the system falls back to **RCP** to prevent uncertain speculative packet dispatch.
3. **False Safe Detection (Critical Safety Metric)**: If the model recommends optimistic **PCP (Fast Path)**, but physical packet drop or receiver NACK occurs, a critical safety violation is recorded (`apcp_false_safe_total`).

---

## 🏗️ Architecture Overview

```
                                      +---------------------------------------------+
                                      |            Linux Kernel / RDMA NIC          |
                                      |  /sys/class/infiniband/<dev>/ports/counters |
                                      |  /proc/net/dev  |  Soft-RoCE (rdma_rxe)     |
                                      +---------------------------------------------+
                                                             |
                                                             v
+-----------------------+                    +-------------------------------+
|  Prometheus Scraper   | <--- /metrics ---- |     Linux Telemetry Collector |
|  (Scrapes every 1s)   |                    | (Rate derivatives, age in ns) |
+-----------------------+                    +-------------------------------+
            |                                                |
            v                                                v
+-----------------------+                    +-------------------------------+
|   Grafana Dashboard   |                    |      ONNX Hardware Session    |
| (Latency, Drops, NACK)|                    | (CPU/DPU Line-Rate Emulation) |
+-----------------------+                    +-------------------------------+
                                                             |
                                                             v
+-----------------------+                    +-------------------------------+
| Streamlit Monitoring  | <----------------- |     Shadow Guardrail Engine   |
| (Shadow vs Sim View)  |                    | (Freshness SLA, Safe Fallback)|
+-----------------------+                    +-------------------------------+
```

---

## 📂 Project Structure

```
apcp_system/
├── app/
│   ├── __init__.py
│   ├── config.py                 # Pydantic BaseSettings & environment variables
│   ├── main.py                   # Hardened FastAPI backend (Shadow & Sim APIs)
│   ├── metrics.py                # Prometheus metric registry (counters & histograms)
│   ├── schemas.py                # Pydantic schemas for telemetry, shadow events, & audits
│   ├── shadow_engine.py          # Safety guardrail engine, SLA checks & audit buffer
│   ├── simulator.py              # Comparative transport simulator (Reactive vs Preemptive vs A-PCP)
│   └── telemetry_collector.py    # Linux RDMA sysfs & /proc/net/dev hardware counter collector
├── frontend/
│   ├── __init__.py
│   └── app.py                    # Streamlit dashboard with "SHADOW MODE vs SIMULATED" toggle
├── tests/
│   ├── __init__.py
│   ├── test_api.py               # Integration tests for /healthz, /readyz, /metrics, /shadow
│   ├── test_shadow_engine.py     # Unit tests for guardrail triggers & false safe alerts
│   └── test_telemetry.py         # Unit tests for Linux counter rates and mock fallbacks
├── prometheus/
│   └── prometheus.yml            # Prometheus scrape configuration (1s interval)
├── grafana/
│   ├── provisioning/
│   │   ├── datasources/datasource.yml
│   │   └── dashboards/dashboards.yml
│   └── dashboards/
│       └── apcp_dashboard.json   # Pre-configured Grafana monitoring dashboard
├── .github/
│   └── workflows/ci.yml          # GitHub Actions CI workflow (linting, pytest, ONNX check)
├── train_model.py                # Synthetic dataset trainer
├── train_real_data.py            # Live telemetry recorder & run-based GroupShuffleSplit trainer
├── Dockerfile                    # Multi-stage production container
├── docker-compose.yml            # Multi-service stack (Service, Prometheus, Grafana, Frontend)
├── requirements.txt              # Pinned production dependencies
└── README.md
```

---

## 🚀 Quickstart & Execution

### 1. Run Automated Test Suite

```powershell
python -m pytest tests/ -v
```

### 2. Record Live Telemetry & Train Model with Run-Based Splitting

Collects real telemetry sessions, groups by `run_id` to eliminate temporal data leakage, trains XGBoost, evaluates tail latencies, and compiles to `apcp_model.onnx`:

```powershell
python train_real_data.py --runs 60 --samples-per-run 100
```

### 3. Launch the Backend Locally

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints available:
- **Interactive Swagger Docs**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:8000/metrics`
- **Liveness & Readiness**: `http://localhost:8000/healthz` and `http://localhost:8000/readyz`
- **Live Telemetry**: `http://localhost:8000/telemetry/live`
- **Shadow Status**: `http://localhost:8000/shadow/status`

### 4. Launch the Streamlit Frontend

```powershell
streamlit run frontend/app.py --server.port 8501
```

Access the UI at `http://localhost:8501`. Toggle between:
- **SHADOW MODE**: Real-time passive observation, live Linux counter telemetry, safety guardrail alerts, and audit ring buffer.
- **SIMULATION MODE**: Interactive parameter sweeps for Fan-in, Active Senders, Receiver Utilization, and comparative transport charts.

---

## 🐳 Production Deployment via Docker Compose

Launch the complete 4-service observability stack with a single command:

```powershell
docker-compose up --build
```

### Service Map:
| Service | URL | Purpose |
| :--- | :--- | :--- |
| **FastAPI Backend (`apcp-service`)** | `http://localhost:8000` | ONNX Shadow Engine, REST API, & Prometheus `/metrics` |
| **Prometheus** | `http://localhost:9090` | Time-series scraper (1s interval) |
| **Grafana Dashboard** | `http://localhost:3000` | Pre-provisioned operational dashboard (`admin / admin`) |
| **Streamlit Dashboard** | `http://localhost:8501` | Dual-mode operator interface |

---

## 📊 Prometheus Operational Metrics

| Metric Name | Type | Description |
| :--- | :---: | :--- |
| `apcp_predictions_total` | Counter | Total shadow decisions partitioned by `{protocol, guardrail_applied}` |
| `apcp_inference_latency_nanoseconds` | Histogram | Hardware-emulated ONNX inference latency in nanoseconds |
| `apcp_telemetry_age_nanoseconds` | Histogram | Telemetry staleness observed at decision time |
| `apcp_stale_telemetry_drops_total` | Counter | Count of evaluations where stale telemetry (>2000ns) forced fallback |
| `apcp_false_safe_total` | Counter | **Critical safety metric**: Model recommended PCP under actual NACK/drop |
| `apcp_shadow_discrepancies_total` | Counter | Discrepancies between model recommendation and active baseline |
| `apcp_collector_mode` | Gauge | Hardware mode: `0=Mock/Dev`, `1=Soft-RoCE`, `2=Physical RDMA` |

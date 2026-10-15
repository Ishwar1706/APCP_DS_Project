# A-PCP Complete Demonstration Guide

## Demonstration Objective

Demonstrate the A-PCP research prototype end to end: telemetry input, ONNX protocol recommendation, shadow-mode guardrails and audit events, comparative simulation, Prometheus scraping, and Grafana visualization. The implementation is observation-only. It does not modify real packets, configure RDMA hardware, or deploy a congestion-control protocol to a fabric.

The model maps telemetry to three classes: `PCP` (class 0), `Guarded PCP` (class 1), and `RCP` (class 2). Shadow evaluation applies a freshness limit of 2,000 ns and a minimum prediction confidence of 0.85; either guardrail makes the effective protocol `RCP`.

## Prerequisites

- Open the repository in GitHub Codespaces with Docker Compose available.
- Run commands from the workspace root unless a command first changes to `apcp_system`.
- The checked-in ONNX model and synthetic dataset are already used by the application. Do not retrain the model for this demonstration.
- Codespaces port forwarding should be enabled for ports 8000, 8501, 9090, and 3000.

In this Codespaces configuration, the containers are attached to `apcp-net`, but the application uses `host.docker.internal` for cross-container HTTP requests through published ports. Use the checked-in configuration; do not replace those URLs with Compose service names for this demo.

## 1. Start the Application

From the workspace root:

```sh
cd apcp_system
docker compose up --build -d
```

This starts the four existing Compose services and builds the backend and frontend images if needed. It does not train the model.

**Expected:** Compose reports the services started. Allow the backend readiness check and the monitoring services' health checks to complete before opening the dashboards.

## 2. Check Container Health

```sh
docker compose ps
```

Confirm these container names each show `Up` and `(healthy)`:

| Container | Compose service | Purpose |
| --- | --- | --- |
| `apcp-service` | `apcp-service` | FastAPI and ONNX backend |
| `apcp-frontend` | `frontend` | Streamlit dashboard |
| `apcp-prometheus` | `prometheus` | Metrics scraping and PromQL |
| `apcp-grafana` | `grafana` | Provisioned metrics dashboard |

If a container is still starting, wait a few seconds and run `docker compose ps` again. Do not proceed until all four report healthy.

**Expected:** All four containers are healthy. This is a process/endpoint health check, not a claim that physical RDMA hardware is present.

## 3. Open the Services in Codespaces

Open the **Ports** tab in VS Code or the Codespaces browser interface. Open the forwarded port links for:

| Port | Service | Page to open |
| --- | --- | --- |
| 8501 | Streamlit | A-PCP frontend dashboard |
| 8000 | FastAPI | Backend root; use `/docs` for interactive API docs |
| 9090 | Prometheus | Prometheus Graph page |
| 3000 | Grafana | Grafana; open **Dashboards** and select the provisioned A-PCP dashboard |

In the Codespaces browser, prefer the forwarded link shown in the Ports tab over typing `localhost` into the host browser. From the Codespace terminal, the following local URLs are useful for checks:

```text
http://localhost:8501
http://localhost:8000/docs
http://localhost:9090/graph
http://localhost:3000
```

**Expected:** Streamlit reports **Backend Ready** in its sidebar. FastAPI docs load. Prometheus and Grafana load in their respective forwarded tabs.

## 4. Verify the Prometheus Target

In Prometheus, open **Graph**, enter this expression, and select **Execute**:

```promql
up{job="apcp-service"}
```

**Expected:** One result with value `1`. A value of `1` means Prometheus successfully scraped the backend. The Prometheus page initially says **No data queried yet** until an expression is entered and executed.

## 5. Demonstrate Normal Shadow Evaluation

1. In Streamlit's sidebar, select **SHADOW MODE (Production Observation)**.
2. Review **Collector Mode** and the live telemetry table. The Codespace may use fallback telemetry because it does not expose an RDMA device to the container. A fallback source is not physical NIC telemetry.
3. Click **Run Shadow Inference & Audit**.
4. Review the **Latest Shadow Evaluation Snapshot** and **Recent Shadow-Mode Audit Trail**.
5. Note the model recommendation, confidence, telemetry age, source, guardrail status, effective protocol, event ID, and the audit row.

The UI also shows summary values for total evaluations, guardrail trips, stale drops, false-safe events, and discrepancies. Summary values are read before the current button action; allow the next Streamlit rerun/refresh for the summary to include the event just submitted. The latest evaluation and audit trail are fetched after the action.

The button labeled **Sample Live Linux Telemetry Now** is present, but its return value is not used by the current frontend code. The live telemetry endpoint is fetched when the page renders; use **Run Shadow Inference & Audit** to create a shadow event.

**Expected:** A response and audit event appear. The raw recommendation can be any model class; an unguarded event has the same effective protocol as its raw recommendation. A guarded event reports effective `RCP`.

[Insert screenshot: Shadow Mode telemetry, latest evaluation, and audit trail]

## 6. Demonstrate PCP, Guarded PCP, and RCP Recommendations

The frontend's Shadow Mode evaluates collector-provided telemetry; it has no controls for manually setting its 21 input features. For controlled recommendation examples, use FastAPI's existing `POST /predict` endpoint at `/docs` (or the `curl` examples below). These three feature vectors are representative rows from the bundled dataset labeled with the corresponding class. The actual response from the loaded ONNX model is authoritative; show its `recommended_protocol` and `probabilities`, not the dataset label if the response differs.

`POST /predict` accepts a telemetry object directly. Its output is an inference result and does not create a shadow audit event or increment the shadow counters.

### PCP: Low-Contention Example

```sh
curl -fsS -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"receiver_capacity":256,"receiver_context_utilization":0.029502,"free_contexts":248,"receiver_state_busy":0,"telemetry_reported_utilization":0,"predicted_effective_utilization":0.01712,"fan_in":6,"active_senders":2,"message_size_bytes":64,"rtt_ns":961,"link_utilization":0.295956,"queue_occupancy_ratio":0.289749,"outstanding_descriptors":2,"sender_injection_rate_mpps":0.172458,"burstiness_index":0.1984,"credit_availability_ratio":0.798784,"path_congestion_level":0,"recent_nack_rate":0,"recent_pcp_success_rate":1,"recent_avg_completion_ns":917.076,"telemetry_age_ns":356}'
```

**Expected:** Inspect `recommended_protocol` and its probability in `probabilities`. The bundled dataset labels this low-load profile as PCP; the endpoint response is the live model result.

### Guarded PCP: Moderate/Uncertain Example

```sh
curl -fsS -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"receiver_capacity":256,"receiver_context_utilization":0.549313,"free_contexts":115,"receiver_state_busy":0,"telemetry_reported_utilization":0.599913,"predicted_effective_utilization":0.658323,"fan_in":104,"active_senders":84,"message_size_bytes":65536,"rtt_ns":970,"link_utilization":0.737892,"queue_occupancy_ratio":0.417451,"outstanding_descriptors":99,"sender_injection_rate_mpps":1.501924,"burstiness_index":0.188129,"credit_availability_ratio":0.500408,"path_congestion_level":2,"recent_nack_rate":0.1056,"recent_pcp_success_rate":0.8944,"recent_avg_completion_ns":1194.925,"telemetry_age_ns":88}'
```

**Expected:** Inspect the actual `recommended_protocol` and class probabilities. This bundled row is labeled Guarded PCP. Do not describe the label as a guaranteed inference result without checking the response.

### RCP: Severe Incast Example

```sh
curl -fsS -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"receiver_capacity":256,"receiver_context_utilization":0.586397,"free_contexts":106,"receiver_state_busy":0,"telemetry_reported_utilization":0.628384,"predicted_effective_utilization":0.919649,"fan_in":507,"active_senders":368,"message_size_bytes":1024,"rtt_ns":1028,"link_utilization":0.63913,"queue_occupancy_ratio":0.511346,"outstanding_descriptors":502,"sender_injection_rate_mpps":5.659766,"burstiness_index":0.112982,"credit_availability_ratio":0.522742,"path_congestion_level":2,"recent_nack_rate":0.12,"recent_pcp_success_rate":0.88,"recent_avg_completion_ns":1202.332,"telemetry_age_ns":337}'
```

**Expected:** Inspect the actual model response. The bundled row is labeled RCP and represents a severe `incast_burst` sample. `/predict` does not apply shadow guardrails; use `/shadow/evaluate` for effective-protocol fallback demonstrations.

[Insert screenshot: FastAPI `/predict` response showing protocol and probabilities]

## 7. Demonstrate the Stale-Telemetry Guardrail

The Shadow Mode page has no manual telemetry editor. Use the existing `POST /shadow/evaluate` API, which accepts an optional telemetry object. Omitted feature fields receive the schema defaults; the supplied age is above the 2,000 ns limit.

```sh
curl -fsS -X POST http://localhost:8000/shadow/evaluate \
  -H 'Content-Type: application/json' \
  -d '{"telemetry":{"telemetry_age_ns":2500},"baseline_protocol":"PCP","actual_nack_occurred":false}'
```

**Expected:** The response reports `guardrail_tripped: true`, `guardrail_reason: "STALE_TELEMETRY"`, and `effective_protocol: "RCP"`. The raw model recommendation remains separately visible. This API event is included in the shadow audit and increments the stale-drop metric.

[Insert screenshot: API response showing stale guardrail and RCP fallback]

## 8. Low-Confidence Guardrail: Current UI Limitation

The current Shadow Mode UI does not provide manual feature inputs or a confidence slider. The API accepts telemetry but always calculates confidence from the ONNX model; it does not accept caller-supplied probabilities. Therefore there is no verified, deterministic UI action or telemetry payload in the current project that guarantees confidence below 0.85.

The guardrail's expected behavior is implemented and covered by `tests/test_shadow_engine.py`: a model confidence below 0.85 causes `LOW_CONFIDENCE` and effective `RCP`. That unit test supplies a synthetic probability directly to the engine; it is not an end-user UI/API input. In a live demo, state this limitation rather than claiming the UI can force the case.

If an independently verified telemetry vector produces a raw model confidence below 0.85 at `POST /predict`, submit that same vector inside the `telemetry` field of `POST /shadow/evaluate`. The response should identify `LOW_CONFIDENCE` and effective `RCP`. Do not present an unverified vector as a guaranteed trigger.

## 9. Demonstrate False-Safe Detection with NACK Injection

1. In Shadow Mode, check **Simulate Actual NACK (Test False Safe)**.
2. Click **Run Shadow Inference & Audit**.
3. Inspect **False Safe Violation** in the latest event and the **False Safe Events** summary/audit fields.
4. If the raw recommendation is not PCP, repeat with the checkbox enabled. The implementation flags a false-safe only when the raw recommendation is PCP and the submitted NACK flag is true.

The checkbox reports a synthetic NACK condition for the audit. It does not inject a packet loss, generate a real RDMA NACK, or alter network traffic.

For a controlled API example, first use the PCP telemetry profile in Section 6, confirm `POST /predict` returns PCP, then submit that exact telemetry object to `POST /shadow/evaluate` with `"actual_nack_occurred":true`. The event should set `is_false_safe` to true only if its raw recommendation is PCP.

**Expected:** A qualifying event marks the violation in the snapshot/audit and increments `apcp_false_safe_total`. A NACK paired with Guarded PCP or RCP is not counted as a false-safe by this implementation.

[Insert screenshot: NACK checkbox and a qualifying false-safe event]

## 10. Demonstrate Simulation Mode

1. In the sidebar select **SIMULATION MODE (Interactive Sandbox)**.
2. Under **Single Packet Routing Sandbox**, adjust the existing controls:
   - Fan-in: 1-512 senders; default 64.
   - Active Senders: 1 through selected fan-in; default is up to 32.
   - Receiver Context Utilization: 0-1; default 0.40.
   - Receiver State Busy: 0 or 1.
   - Telemetry Age: 20-3000 ns; default 200.
   - Queue Occupancy Ratio: 0-1; default 0.05.
   - Message Size: one of the listed select-slider values.
   - RTT: 500-1500 ns; default 914.
3. The page sends the current telemetry to `POST /simulate` as controls change; there is no separate single-packet Run button.
4. Review **Recommended Protocol**, **Completion Latency**, **Discarded Bytes**, and **NACK Retransmissions**.
5. Compare the charts for Reactive PCP, Preemptive RCP, and Predictive A-PCP.

The response contains separate `reactive_pcp`, `preemptive_rcp`, and `predictive_apcp` results, plus `comparison` values such as latency saved versus Reactive PCP, discarded bytes saved, and NACKs avoided. These are simulator outputs for the chosen synthetic telemetry, not measured network performance.

**Expected:** Changing telemetry changes the prediction and comparative simulation output. Exact results depend on the inputs and loaded model; record the displayed output rather than quoting an unrun value.

**Latency interpretation:** The sidebar/displayed prediction inference latency is measured around ONNX Runtime on the backend CPU using `time.perf_counter_ns`. The simulator separately adds a fixed 35 ns inference-stage assumption to its predictive path. That 35 ns is a simulation parameter, not a measured SmartNIC/FPGA/ASIC latency. The Grafana histogram is the backend's measured CPU ONNX call timing, despite the existing panel title saying "Hardware Inference Latency".

[Insert screenshot: Simulation Mode controls, metrics, and three-protocol charts]

## 11. Run Batch Scenario Simulation

1. In Simulation Mode, select the **Batch Scenario Simulation** tab.
2. Choose one of the UI's existing traffic patterns: `incast_burst`, `fixed_hotspot`, `stale_telemetry`, or `all`.
3. Select a packet count using the **Packets to Evaluate** slider (50-1000 in the UI).
4. Click **Run Batch Simulation**.

**Expected:** The frontend reports the number of packets evaluated and latency reduction versus Reactive PCP, then displays the protocol distribution. The API response also contains mean, P95, and P99 simulated completion latencies, NACKs, discarded bytes, and comparison values.

The scenario names are dataset labels. `all` samples across the cached dataset. `stale_telemetry` is a batch simulation data pattern; it does not execute the Shadow Guardrail Engine or increment the stale-telemetry guardrail counter. Use Section 7 to demonstrate the actual stale guardrail.

[Insert screenshot: Batch scenario selection and result distribution]

## 12. Generate Prometheus/Grafana Activity

Only calls to `POST /shadow/evaluate` update the custom shadow counters and inference/telemetry histograms. `/predict`, `/simulate`, and `/simulate/batch` do not record shadow events. To generate a time series, create multiple shadow evaluations over time using the Streamlit button or this terminal loop:

```sh
for i in $(seq 1 12); do
  curl -fsS -X POST http://localhost:8000/shadow/evaluate \
    -H 'Content-Type: application/json' \
    -d '{"baseline_protocol":"PCP","actual_nack_occurred":false}' >/dev/null
  sleep 2
done
```

This evaluates collector-provided telemetry and records shadow events; it does not create RDMA traffic. Prometheus scrapes every second. The dashboard's rate panel uses a 30-second range and its latency quantiles use a 1-minute range, so allow those windows to collect samples and refresh Grafana.

**Expected:** `apcp_predictions_total` increases; the latency and telemetry-age histogram counts increase; protocol rate and latency panels gain samples. Safety counters remain zero unless the corresponding stale or false-safe condition is actually submitted.

## 13. Prometheus Queries

Open the forwarded Prometheus port, enter a query in **Graph**, and click **Execute**.

| PromQL | Demonstrates |
| --- | --- |
| `up{job="apcp-service"}` | Backend scrape health; expected value is `1` when reachable. |
| `apcp_predictions_total` | Shadow evaluations by effective `protocol` and `guardrail_applied` labels. |
| `sum(apcp_predictions_total)` | Total shadow evaluations observed by Prometheus. |
| `sum by (protocol) (apcp_predictions_total)` | Count by effective protocol (`PCP`, `Guarded_PCP`, or `RCP`). |
| `sum by (protocol) (rate(apcp_predictions_total[30s]))` | Per-protocol shadow evaluation rate; requires samples over the range. |
| `apcp_inference_latency_nanoseconds_count` | Number of shadow ONNX inference timings observed. |
| `histogram_quantile(0.50, sum by (le) (rate(apcp_inference_latency_nanoseconds_bucket[1m])))` | P50 backend ONNX CPU inference time over the range. |
| `histogram_quantile(0.90, sum by (le) (rate(apcp_inference_latency_nanoseconds_bucket[1m])))` | P90 backend ONNX CPU inference time over the range. |
| `histogram_quantile(0.99, sum by (le) (rate(apcp_inference_latency_nanoseconds_bucket[1m])))` | P99 backend ONNX CPU inference time over the range. |
| `apcp_telemetry_age_nanoseconds_count` | Number of shadow telemetry-age observations. |
| `sum(apcp_stale_telemetry_drops_total)` | Stale-telemetry fallbacks; increases after the Section 7 request. |
| `sum(apcp_false_safe_total)` | False-safe events; increases only for raw PCP plus reported NACK. |
| `sum(apcp_shadow_discrepancies_total)` | Raw model recommendations differing from the requested baseline. |
| `apcp_collector_mode` | Collector mode gauge: 0 mock/fallback, 1 Soft-RoCE, 2 physical RDMA. |

Exact custom metric names exported by `app/metrics.py`:

- `apcp_predictions_total`
- `apcp_inference_latency_nanoseconds` (histogram: `_bucket`, `_count`, `_sum`)
- `apcp_telemetry_age_nanoseconds` (histogram: `_bucket`, `_count`, `_sum`)
- `apcp_stale_telemetry_drops_total`
- `apcp_shadow_discrepancies_total`
- `apcp_false_safe_total`
- `apcp_collector_mode`

Prometheus and the Python client may also expose their own process/runtime metrics; the list above is the project's custom application metrics.

[Insert screenshot: Prometheus `up` query and a populated shadow metric query]

## 14. Grafana Dashboard

1. Open the forwarded port 3000.
2. Sign in with the Compose-configured credentials: username `admin`, password `admin`.
3. Open **Dashboards** and select **A-PCP Production Shadow-Mode RDMA Dashboard**.
4. Set a time range that includes the generated evaluations. The provisioned dashboard refreshes automatically; use its refresh control if needed.

The existing dashboard contains these panels:

| Panel | Meaning |
| --- | --- |
| **False Safe Violations (Critical)** | Sum of false-safe NACK events. Zero is normal unless PCP was recommended while a NACK was reported. |
| **Stale Telemetry Drops (>2000ns)** | Count of shadow evaluations forced to RCP because telemetry age exceeded the limit. |
| **Shadow Discrepancies vs Baseline** | Count of model recommendations differing from the configured baseline protocol. |
| **Total Shadow Evaluations** | Sum of shadow prediction counters. The query is cumulative; its display unit may be formatted by Grafana. |
| **Prediction Throughput by Protocol (Rate)** | Per-protocol rate derived from `apcp_predictions_total` over 30 seconds. Needs repeated shadow evaluations. |
| **Hardware Inference Latency (P50, P90, P99)** | Quantiles from the inference histogram. In this implementation these are measured ONNX Runtime CPU timings in the backend, not physical RDMA/SmartNIC hardware timings. |

The three safety stat panels use `or vector(0)`, so they can show zero before any matching event has occurred. An empty time-series panel before enough samples is expected; generate shadow evaluations and allow its query range to fill. Simulation-mode runs alone do not populate these panels.

[Insert screenshot: Grafana A-PCP dashboard after shadow activity]

## 15. Recommended Live Presentation Order

1. Introduce the observation-only research prototype and its three protocol classes.
2. Start Compose and show all four containers healthy.
3. Open Streamlit, FastAPI docs, Prometheus, and Grafana through Codespaces forwarded ports.
4. Show the backend target as `UP` in Prometheus.
5. Run one normal Shadow Mode evaluation and explain telemetry source, raw recommendation, confidence, effective protocol, and audit event.
6. Use `/predict` examples to present the three class recommendations; distinguish them from guardrail fallbacks.
7. Trigger stale telemetry and explain why effective protocol becomes RCP.
8. Demonstrate the NACK checkbox and explain the raw-PCP condition for a false-safe event.
9. State that low-confidence fallback exists but has no deterministic UI trigger in this build.
10. Switch to Simulation Mode and compare the three simulated strategies for selected telemetry.
11. Run one batch scenario and show its protocol distribution and aggregate simulation metrics.
12. Generate repeated shadow events, run the PromQL examples, and finish on Grafana.
13. Capture the figures listed below, then stop Compose safely.

## 16. Screenshots for the Research Paper and Report

Capture only actual results from the running project; include the selected inputs or query where relevant.

- [Insert screenshot: `docker compose ps` showing all four healthy containers]
- [Insert screenshot: Codespaces Ports tab with the four forwarded application ports]
- [Insert screenshot: Streamlit Shadow Mode telemetry, collector/source, and a normal event]
- [Insert screenshot: PCP, Guarded PCP, and RCP `/predict` responses, with probabilities visible]
- [Insert screenshot: stale-telemetry API response showing the RCP fallback]
- [Insert screenshot: NACK injection and a qualifying false-safe event]
- [Insert screenshot: single-packet simulation inputs, three strategy charts, and comparisons]
- [Insert screenshot: batch scenario and protocol distribution]
- [Insert screenshot: Prometheus backend `up` result and populated custom metrics]
- [Insert screenshot: Grafana dashboard with generated time-series data]

Caption the simulator charts as simulated results. Caption ONNX latency as backend CPU inference timing, not measured hardware latency. State that fallback telemetry is not physical RDMA telemetry and that the prototype does not control real traffic.

## 17. Basic Demo Troubleshooting

- **A container is not healthy:** wait briefly and run `docker compose ps` again. Do not assume a started container is healthy.
- **A page does not open:** use the Codespaces Ports tab and open the forwarded link for the correct port. Check that the port is forwarded and the corresponding container is healthy.
- **Prometheus shows no query result:** enter a PromQL expression such as `up{job="apcp-service"}` and click **Execute**.
- **Grafana safety panels show zero:** this is the configured zero fallback until matching guardrail events occur. Generate a stale event or qualifying false-safe event for those counters.
- **Grafana time-series panels show no data:** `/predict` and simulation calls do not create shadow metrics. Run repeated `/shadow/evaluate` events and wait for the 30-second rate / 1-minute histogram windows to collect samples, then refresh.
- **No false-safe event appears:** the raw recommendation must be PCP as well as the NACK flag being true. Check the event's raw recommendation before presenting it as a false-safe.
- **Collector mode is fallback:** this Codespace may not expose `/sys/class/infiniband` hardware. Present the source as fallback/synthetic telemetry, not as a physical RDMA reading.

## 18. Stop the Application Safely

From `apcp_system`:

```sh
docker compose down
```

This stops and removes the Compose containers and network. It does not delete project files or built images. Do not add `-v`; it is not needed for normal shutdown.

**Expected:** `docker compose ps -a` shows no running project containers.








Results:
pip install pandas numpy onnxruntime scikit-learn
python reproduce_results.py
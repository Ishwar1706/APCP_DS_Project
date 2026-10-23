"""
A-PCP (Adaptive Predictive Congestion Protocol) Production Monitoring Dashboard.
Dual-mode: Real-Time Passive Shadow Mode (Observation-Only) & Interactive Simulation Mode.
"""

import os
import sys
import json
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="A-PCP Production Shadow-Mode Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
    }
    .stApp,
    [data-testid="stAppViewContainer"],
    .main {
        background-color: #ffffff;
        color: #1f2937;
    }
    [data-testid="stHeader"] {
        background-color: #ffffff;
    }
    [data-testid="stSidebar"] {
        background-color: #f3f6fb;
    }
    [data-testid="stSidebar"] * {
        color: #1f2937;
    }
    [data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        border: 1px solid #dbe3ee;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }
    .shadow-banner {
        background: linear-gradient(90deg, #eff6ff 0%, #ecfdf5 100%);
        border: 1px solid #bfdbfe;
        border-radius: 8px;
        padding: 12px 18px;
        color: #1e3a5f;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 20px;
    }
    .sim-banner {
        background: linear-gradient(90deg, #f1f5f9 0%, #f8fafc 100%);
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 12px 18px;
        color: #334155;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 20px;
    }
    .status-badge-pcp {
        background-color: #dcfce7;
        color: #166534;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .status-badge-guarded {
        background-color: #fef3c7;
        color: #92400e;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .status-badge-rcp {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 13px;
        display: inline-block;
    }
    .badge-guardrail {
        background-color: #ede9fe;
        color: #5b21b6;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Constants & Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META_PATH = os.path.join(BASE_DIR, "model_meta.json")
DEFAULT_API_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")


@st.cache_data
def load_metadata():
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            return json.load(f)
    return {}


meta_data = load_metadata()
eval_metrics = meta_data.get("evaluation_metrics", {})


# Sidebar Controls & System Status
with st.sidebar:
    st.image("https://img.shields.io/badge/RDMA-Production%20Shadow%20Mode-blue?style=for-the-badge", use_container_width=True)
    st.title("⚡ A-PCP Platform")
    st.caption("Adaptive Predictive Congestion Protocol Engine")

    api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)

    # Operational Mode Toggle
    st.divider()
    st.subheader("Operational Mode")
    system_mode = st.radio(
        "Select Active Dashboard View:",
        options=["SHADOW MODE (Production Observation)", "SIMULATION MODE (Interactive Sandbox)"],
        index=0,
        help="Shadow Mode monitors live Linux telemetry and runs passive ONNX evaluation with safety guardrails. Simulation Mode allows parameter sweeps.",
    )
    is_shadow_view = "SHADOW MODE" in system_mode

    st.divider()

    # Health & Readiness Probe
    backend_online = False
    collector_info = "Unknown"
    try:
        r_ready = requests.get(f"{api_url}/readyz", timeout=1.0)
        if r_ready.status_code == 200:
            backend_online = True
            collector_info = r_ready.json().get("collector_mode", "N/A")
            st.success(f"🟢 Backend Ready ({collector_info})")
        else:
            st.warning("🟠 Backend Initializing")
    except Exception:
        st.error("🔴 Backend Unreachable")

    st.markdown(f"**Collector Mode:** `{collector_info}`")
    st.markdown(f"**Prometheus Metrics:** [View /metrics]({api_url}/metrics)")
    st.markdown(f"**Model Accuracy:** `{eval_metrics.get('accuracy', 1.0)*100:.2f}%`")
    st.markdown(f"**False Safe Rate:** `{eval_metrics.get('false_safe_rate', 0.0)*100:.3f}%`")

    st.divider()
    st.caption("A-PCP v2.0 | Observation-Only Safety Guaranteed")


# Main Header Banner
if is_shadow_view:
    st.markdown(
        """
        <div class="shadow-banner">
            🛡️ <b>SHADOW MODE ACTIVE:</b> Live observation-only execution. Predictions are logged passively alongside live network traffic. 
            No RDMA packet headers or switch states are modified. Safety guardrails enforce SLA staleness (< 2000ns) and confidence (> 0.85).
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="sim-banner">
            🧪 <b>SIMULATION SANDBOX ACTIVE:</b> Manually inject synthetic congestion signals, analyze tail latency differences, and explore failure scenarios.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================================
# SHADOW MODE DASHBOARD VIEW
# =========================================================================
if is_shadow_view:
    st.title("🛡️ Production Shadow-Mode Observability & Guardrails")
    st.markdown(
        """
        The **Shadow Engine** samples live Linux RDMA/NIC telemetry (`/sys/class/infiniband` or fallback), executes 
        line-rate ONNX inference, and applies safety guardrails without interfering with production traffic.
        """
    )

    # Polling & Evaluation Action Bar
    sh_c1, sh_c2, sh_c3 = st.columns([1.5, 1.5, 1])

    with sh_c1:
        st.markdown("#### Live Telemetry Polling")
        poll_live_btn = st.button("📡 Sample Live Linux Telemetry Now", use_container_width=True, type="primary")

    with sh_c2:
        st.markdown("#### Shadow Evaluation Trigger")
        run_shadow_eval_btn = st.button("⚡ Run Shadow Inference & Audit", use_container_width=True)

    with sh_c3:
        st.markdown("#### Test Synthetic Drops")
        inject_drop_nack = st.checkbox("Simulate Actual NACK (Test False Safe)", value=False)

    # Fetch Shadow Summary Stats from Backend
    shadow_summary = None
    try:
        s_resp = requests.get(f"{api_url}/shadow/status", timeout=1.5)
        if s_resp.status_code == 200:
            shadow_summary = s_resp.json()
    except Exception:
        pass

    # Top KPI Metrics Cards
    st.markdown("---")
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    if shadow_summary:
        kpi1.metric("Shadow Inferences", f"{shadow_summary['total_evaluations']:,}", "Observation-Only")
        kpi2.metric(
            "Guardrail Trip Rate",
            f"{shadow_summary['guardrail_trip_rate_pct']:.1f}%",
            f"{shadow_summary['guardrails_tripped_total']} Fallbacks",
            delta_color="inverse",
        )
        kpi3.metric(
            "Stale Drops (>2000ns)",
            f"{shadow_summary['stale_telemetry_drops']}",
            "SLA Enforced",
            delta_color="inverse",
        )
        kpi4.metric(
            "False Safe Events",
            f"{shadow_summary['false_safe_count']}",
            f"{shadow_summary['false_safe_rate_pct']:.3f}% Rate",
            delta_color="inverse",
        )
        kpi5.metric(
            "Shadow Discrepancies",
            f"{shadow_summary['shadow_discrepancies_total']}",
            f"{shadow_summary['discrepancy_rate_pct']:.1f}% vs Baseline",
            delta_color="normal",
        )

    # Execute manual live evaluation if requested
    latest_event = None
    if run_shadow_eval_btn:
        with st.spinner("Executing shadow-mode inference & guardrail check..."):
            try:
                payload = {
                    "baseline_protocol": "PCP",
                    "actual_nack_occurred": inject_drop_nack,
                }
                ev_resp = requests.post(f"{api_url}/shadow/evaluate", json=payload, timeout=2.0)
                if ev_resp.status_code == 200:
                    latest_event = ev_resp.json()
                    st.toast("Shadow evaluation recorded successfully!", icon="✅")
                else:
                    st.error(f"Shadow evaluation failed: {ev_resp.text}")
            except Exception as e:
                st.error(f"API error: {e}")

    # Display Latest Shadow Evaluation Card if available
    if latest_event:
        st.markdown("---")
        st.subheader("Latest Shadow Evaluation Snapshot")

        ec1, ec2, ec3 = st.columns([1.2, 1.8, 1.0])

        with ec1:
            raw_badge = {
                "PCP": "status-badge-pcp",
                "Guarded PCP": "status-badge-guarded",
                "RCP": "status-badge-rcp",
            }.get(latest_event["raw_model_recommendation"], "status-badge-pcp")

            eff_badge = {
                "PCP": "status-badge-pcp",
                "Guarded PCP": "status-badge-guarded",
                "RCP": "status-badge-rcp",
            }.get(latest_event["effective_protocol"], "status-badge-pcp")

            st.markdown(
                f"""
                <div class="metric-card">
                    <span style="font-size: 12px; color: #64748b; text-transform: uppercase;">Model Recommendation</span>
                    <div style="margin-top: 6px;"><span class="{raw_badge}">{latest_event['raw_model_recommendation']}</span></div>
                    <div style="margin-top: 14px; font-size: 12px; color: #64748b; text-transform: uppercase;">Effective Safe Protocol</div>
                    <div style="margin-top: 6px;"><span class="{eff_badge}">{latest_event['effective_protocol']}</span></div>
                    <div style="margin-top: 10px; font-size: 12px; color: #475569;">Confidence: <b>{latest_event['raw_confidence']*100:.1f}%</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ec2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <span style="font-size: 12px; color: #64748b; text-transform: uppercase;">Safety Guardrail Status</span>
                    <div style="margin-top: 8px;">
                        {"<span class='badge-guardrail'>GUARDRAIL TRIPPED: " + str(latest_event['guardrail_reason']) + "</span>" if latest_event['guardrail_tripped'] else "<span style='color: #10b981; font-weight: 700;'>✓ No Guardrails Tripped (Safe)</span>"}
                    </div>
                    <div style="margin-top: 12px; font-size: 13px; color: #334155;">
                        Telemetry Age: <b>{latest_event['telemetry_age_ns']:.1f} ns</b> (SLA Limit: 2000.0 ns)<br>
                        Source Device: <code>{latest_event['device_source']}</code><br>
                        False Safe Violation: <b>{'⚠️ YES (PCP given under NACK)' if latest_event['is_false_safe'] else 'None'}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with ec3:
            probs = latest_event["probabilities"]
            fig_p = go.Figure(
                data=[
                    go.Bar(
                        x=list(probs.values()),
                        y=list(probs.keys()),
                        orientation="h",
                        marker_color=["#10b981", "#f59e0b", "#ef4444"],
                        text=[f"{v*100:.1f}%" for v in probs.values()],
                        textposition="auto",
                    )
                ]
            )
            fig_p.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                height=140,
                template="plotly_white",
                xaxis=dict(range=[0, 1], visible=False),
                yaxis=dict(autorange="reversed"),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_p, use_container_width=True)

    # Real-Time Live Telemetry Feature Snapshot
    st.markdown("---")
    st.subheader("📡 Live Linux RDMA / NIC Telemetry Vector")
    try:
        t_live = requests.get(f"{api_url}/telemetry/live", timeout=1.5).json()
        telemetry_df = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in t_live["telemetry"].items()]
        )
        t_col1, t_col2 = st.columns([1, 1])
        with t_col1:
            st.dataframe(telemetry_df.iloc[:11], use_container_width=True, hide_index=True)
        with t_col2:
            st.dataframe(telemetry_df.iloc[11:], use_container_width=True, hide_index=True)
    except Exception as e:
        st.info("Live telemetry endpoint currently unreachable.")

    # Rolling Audit Ring Buffer Trail
    st.markdown("---")
    st.subheader("📜 Recent Shadow-Mode Audit Trail (Ring Buffer)")
    try:
        audit_data = requests.get(f"{api_url}/shadow/audit?limit=25", timeout=1.5).json()
        events = audit_data.get("audit_trail", [])
        if events:
            audit_table = pd.DataFrame(events)[[
                "event_id",
                "raw_model_protocol",
                "raw_confidence",
                "guardrail_tripped",
                "guardrail_reason",
                "effective_protocol",
                "telemetry_age_ns",
                "is_false_safe",
                "device_source",
            ]]
            st.dataframe(audit_table, use_container_width=True, hide_index=True)
        else:
            st.info("No shadow events recorded in memory buffer yet. Click 'Run Shadow Inference' above!")
    except Exception as e:
        st.warning(f"Could not fetch audit trail: {e}")


# =========================================================================
# SIMULATION MODE DASHBOARD VIEW
# =========================================================================
else:
    st.title("🧪 Interactive RDMA Congestion & Simulation Sandbox")
    st.markdown(
        """
        Synthetically sweep RDMA network parameters (Fan-in, Active Senders, Receiver Utilization, Telemetry Age)
        and compare **Reactive PCP** (packet drop & NACK thrashing), **Preemptive RCP** (1-RTT overhead), 
        and **Predictive A-PCP**.
        """
    )

    tab_single, tab_batch = st.tabs([
        "🎯 Single Packet Routing Sandbox",
        "📊 Batch Scenario Simulation",
    ])

    with tab_single:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            fan_in = st.slider("Fan-in (Senders)", 1, 512, 64)
            active_senders = st.slider("Active Senders", 1, int(fan_in), min(32, int(fan_in)))
        with c2:
            receiver_util = st.slider("Receiver Context Utilization", 0.0, 1.0, 0.40, 0.01)
            receiver_busy = st.selectbox("Receiver State Busy", [0, 1])
        with c3:
            telemetry_age = st.slider("Telemetry Age (ns)", 20, 3000, 200, 10)
            queue_occupancy = st.slider("Queue Occupancy Ratio", 0.0, 1.0, 0.05, 0.01)
        with c4:
            message_size = st.select_slider("Message Size (Bytes)", [32, 64, 128, 512, 1024, 4096, 16384, 65536], value=1024)
            rtt_ns = st.slider("RTT (ns)", 500, 1500, 914, 10)

        # Assemble input
        sim_payload = {
            "receiver_capacity": 256.0,
            "receiver_context_utilization": float(receiver_util),
            "free_contexts": float(max(0, int(256.0 * (1.0 - receiver_util)))),
            "receiver_state_busy": float(receiver_busy),
            "telemetry_reported_utilization": float(receiver_util),
            "predicted_effective_utilization": float(receiver_util * (1.0 + (telemetry_age / 2000.0))),
            "fan_in": float(fan_in),
            "active_senders": float(active_senders),
            "message_size_bytes": float(message_size),
            "rtt_ns": float(rtt_ns),
            "link_utilization": 0.55,
            "queue_occupancy_ratio": float(queue_occupancy),
            "outstanding_descriptors": float(active_senders * 1.5),
            "sender_injection_rate_mpps": 1.8,
            "burstiness_index": 0.20,
            "credit_availability_ratio": float(max(0.05, 1.0 - receiver_util)),
            "path_congestion_level": 1.0 if receiver_util < 0.6 else 2.0,
            "recent_nack_rate": 0.0,
            "recent_pcp_success_rate": 1.0,
            "recent_avg_completion_ns": float(rtt_ns),
            "telemetry_age_ns": float(telemetry_age),
        }

        try:
            s_res = requests.post(f"{api_url}/simulate", json=sim_payload, timeout=2.0).json()
            pred = s_res["prediction"]
            react = s_res["reactive_pcp"]
            rcp = s_res["preemptive_rcp"]
            apcp = s_res["predictive_apcp"]
            comp = s_res["comparison"]

            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recommended Protocol", pred["recommended_protocol"], f"{pred['inference_latency_ns']:.1f} ns Decision")
            m2.metric("Completion Latency", f"{apcp['completion_latency_ns']:.0f} ns", f"{comp['latency_saved_vs_reactive_ns']:+.0f} ns vs Reactive")
            m3.metric("Discarded Bytes", f"{apcp['discarded_bytes']} B", f"-{comp['discarded_bytes_saved']} B Saved")
            m4.metric("NACK Retransmissions", f"{apcp['nack_occurrences']}", f"-{comp['nacks_avoided']} NACKs Avoided")

            ch1, ch2 = st.columns(2)
            with ch1:
                lat_df = pd.DataFrame({
                    "Protocol": ["Reactive PCP", "Preemptive RCP", "Predictive A-PCP"],
                    "Latency (ns)": [react["completion_latency_ns"], rcp["completion_latency_ns"], apcp["completion_latency_ns"]],
                })
                fig_l = px.bar(lat_df, x="Protocol", y="Latency (ns)", color="Protocol", text="Latency (ns)",
                               color_discrete_map={"Reactive PCP": "#64748b", "Preemptive RCP": "#3b82f6", "Predictive A-PCP": "#10b981"},
                               template="plotly_white")
                fig_l.update_traces(texttemplate="%{text:.0f} ns", textposition="outside")
                st.plotly_chart(fig_l, use_container_width=True)

            with ch2:
                disc_df = pd.DataFrame({
                    "Protocol": ["Reactive PCP", "Preemptive RCP", "Predictive A-PCP"],
                    "Discarded Bytes": [react["discarded_bytes"], rcp["discarded_bytes"], apcp["discarded_bytes"]],
                })
                fig_d = px.bar(disc_df, x="Protocol", y="Discarded Bytes", color="Protocol", text="Discarded Bytes",
                               color_discrete_map={"Reactive PCP": "#ef4444", "Preemptive RCP": "#3b82f6", "Predictive A-PCP": "#10b981"},
                               template="plotly_white")
                fig_d.update_traces(texttemplate="%{text} B", textposition="outside")
                st.plotly_chart(fig_d, use_container_width=True)

        except Exception as e:
            st.error(f"Simulation failed: {e}")

    with tab_batch:
        st.subheader("Batch Traffic Scenario Evaluation")
        scen = st.selectbox("Select Traffic Pattern", ["incast_burst", "fixed_hotspot", "stale_telemetry", "all"])
        num_pkts = st.slider("Packets to Evaluate", 50, 1000, 200, 50)
        if st.button("Run Batch Simulation", type="primary"):
            with st.spinner("Simulating batch throughput..."):
                try:
                    b_res = requests.post(f"{api_url}/simulate/batch", json={"n_packets": num_pkts, "scenario": scen}, timeout=10.0).json()
                    st.success(f"Simulated {b_res['packets_evaluated']} packets. Latency reduction vs Reactive: {b_res['latency_reduction_pct_vs_reactive']:.1f}%")
                    st.json(b_res["protocol_distribution"])
                except Exception as e:
                    st.error(f"Batch evaluation error: {e}")

st.markdown("---")
st.caption("A-PCP: Adaptive Prioritized Credit Protocol | Production Shadow-Mode RDMA Telemetry Platform")

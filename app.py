from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from phantomgrid_core import (
    load_scaler_stats,
    load_world_model,
    predict_k_step_rollout,
)

st.set_page_config(page_title="PhantomGrid AI | SOC Dashboard", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
    .main { background-color: #0b0f19; }
    .stMetric { background-color: #161f30; padding: 12px; border-radius: 8px; border: 1px solid #233554; }
    .mitre-box { background: linear-gradient(135deg, #d97706, #b45309); padding: 18px; border-radius: 10px; text-align: center; color: white; }
    .ebpf-box { background: linear-gradient(135deg, #065f46, #047857); padding: 18px; border-radius: 10px; color: white; margin-top: 15px; border-left: 5px solid #10b981; }
</style>
""",
    unsafe_allow_html=True,
)

st.title("PhantomGrid AI — Autonomous Cyber Defense")
st.caption("World Model-Driven Predictive Threat Rollout & Explainability (XAI) | NTRO PS ID: 26153")

SAMPLE_CSV = Path("timeseries_5sec.csv")
uploaded_file = st.file_uploader("Upload Network Traffic CSV (e.g., timeseries_5sec.csv)", type=["csv"])
use_sample = st.checkbox("Run on bundled timeseries_5sec.csv sample stream", value=SAMPLE_CSV.exists() and uploaded_file is None)

telemetry_df: pd.DataFrame | None = None
if uploaded_file is not None:
    telemetry_df = pd.read_csv(uploaded_file)
elif use_sample and SAMPLE_CSV.exists():
    telemetry_df = pd.read_csv(SAMPLE_CSV)

if telemetry_df is not None:
    try:
        model, loaded_weights = load_world_model("world_model.pth")
        fallback_df = pd.read_csv(SAMPLE_CSV) if SAMPLE_CSV.exists() else telemetry_df
        mean, std = load_scaler_stats("scaler_stats.json", fallback_df=fallback_df)
        result = predict_k_step_rollout(model, telemetry_df, mean, std, horizon=5)
    except ValueError as exc:
        st.error(f"Telemetry schema error: {exc}")
        st.stop()

    weight_badge = "Loaded trained weights (world_model.pth)" if loaded_weights else "Model fallback active"
    st.success(f"Evaluated {len(telemetry_df):,} telemetry slices via PyTorch WorldModelLSTM ({weight_badge}).")

    current_risk = result["current_risk_pct"]
    peak_risk = result["peak_risk_pct"]
    delta_pct = round(peak_risk - current_risk, 2)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Window Risk", f"{current_risk:.2f}%")
    m2.metric("Predicted Peak Risk (K=5)", f"{peak_risk:.2f}%", f"{delta_pct:+.2f}%", delta_color="inverse")
    m3.metric("Pre-Compromise Lead Time", f"{result['lead_time_seconds']}.0s Ahead", "Horizon Forecast")
    m4.metric("Threat Trajectory", result["trajectory"], delta_color="inverse")

    st.markdown("---")
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Forward Infiltration Curve (K-Step Predictive Rollout)")
        steps = result["steps"]
        probs = result["probabilities_pct"]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=probs,
                mode="lines+markers+text",
                text=[f"{p:.1f}%" for p in probs],
                textposition="top center",
                line=dict(color="#ff4b4b", width=3),
                marker=dict(size=9, color="#fbbf24"),
                name="Compromise Risk",
            )
        )
        fig.add_hline(y=50, line_dash="dot", line_color="#f59e0b", annotation_text="Warning Threshold (50%)")
        fig.add_hline(y=75, line_dash="dash", line_color="#ef4444", annotation_text="Compromise Threshold (75%)")
        fig.update_layout(
            template="plotly_dark",
            height=370,
            yaxis=dict(range=[0, 100], title="Compromise Probability (%)"),
            xaxis=dict(title="Forward Rollout Steps (5-Second Windows)"),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("MITRE ATT&CK Phase")
        st.markdown(
            f"""
        <div class="mitre-box">
            <h4 style="margin:0; font-size: 11pt; text-transform: uppercase; letter-spacing: 1px;">Forecasted Stage (Step 5 Ahead)</h4>
            <h2 style="margin:8px 0 0 0; font-size: 17pt; color: #fff;">{result['mitre_stage']}</h2>
            <p style="margin:5px 0 0 0; font-size: 9pt; opacity: 0.9;">Model Risk: {peak_risk:.2f}% | Mode: Real PyTorch Rollout</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        mitigation_status = (
            "Pre-emptive eBPF/XDP Rate-Limit Policy Staged"
            if peak_risk >= 70.0
            else "Passive Flow Telemetry Monitoring Active"
        )
        st.subheader("Autonomous Kernel Policy Recommendation")
        st.markdown(
            f"""
        <div class="ebpf-box">
            <div style="font-weight: bold; font-size: 10.5pt;">{mitigation_status}</div>
            <div style="font-size: 9.2pt; margin-top: 5px; opacity: 0.95;">
                • Trigger Peak Risk: <b>{peak_risk:.2f}%</b><br>
                • Evaluation Mode: <b>Offline / Air-Gapped Telemetry</b>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Explainable AI (XAI) — Input Gradient Feature Attribution")
    st.caption("Computed via PyTorch backprop saliency over the live input sequence.")

    xai_data = pd.DataFrame(result["attribution"]).sort_values(by="weight_pct", ascending=True)
    fig_xai = px.bar(
        xai_data,
        x="weight_pct",
        y="feature",
        orientation="h",
        text="weight_pct",
        template="plotly_dark",
        color="weight_pct",
        color_continuous_scale="Reds",
        labels={"weight_pct": "Attribution Weight (%)", "feature": "Traffic Telemetry Feature"},
    )
    fig_xai.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    fig_xai.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(fig_xai, use_container_width=True)
else:
    st.info("Upload `timeseries_5sec.csv` or enable the sample checkbox to run WorldModelLSTM rollout inference.")

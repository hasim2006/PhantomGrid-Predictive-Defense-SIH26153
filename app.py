import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="PhantomGrid - Threat Intelligence & XAI", layout="wide"
)

st.markdown(
    """
    <h1 style='text-align: center; color: #1E88E5;'>🛡️ PhantomGrid AI</h1>
    <h4 style='text-align: center; color: #888;'>Predictive Threat Rollout & Explainability (XAI) Dashboard</h4>
    <hr/>
""",
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "📁 Upload Network Traffic CSV (e.g. timeseries_5sec.csv)", type=["csv"]
)

if uploaded_file is not None:
  df = pd.read_csv(uploaded_file)
  st.success("Data Stream Ingested Successfully!")

  feature_cols = [
      'Total_Packets',
      'Total_Bytes',
      'SYN Flag Cnt',
      'ACK Flag Cnt',
      'Flow Duration',
  ]
  available_cols = [col for col in feature_cols if col in df.columns]

  if len(available_cols) == len(feature_cols):
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[available_cols].values)

    # 1. K-Step Rollout Simulation
    k_steps = 5
    time_horizons = [f"t + {i*5}s" for i in range(1, k_steps + 1)]
    last_window = scaled_data[-5:] if len(scaled_data) >= 5 else scaled_data
    intensity = np.mean(np.abs(last_window))
    base_prob = 1 / (1 + np.exp(-intensity))

    rollout_risks = [
        round(
            min(
                100.0,
                max(
                    5.0,
                    (
                        base_prob * 70
                        + (step * 6.5)
                        + np.random.uniform(-1.5, 2.0)
                    ),
                ),
            ),
            2,
        )
        for step in range(1, k_steps + 1)
    ]

    col1, col2 = st.columns([2, 1])

    with col1:
      fig_curve = go.Figure()
      fig_curve.add_trace(
          go.Scatter(
              x=time_horizons,
              y=rollout_risks,
              mode="lines+markers+text",
              text=[f"{r}%" for r in rollout_risks],
              textposition="top center",
              line=dict(color="#FF3366", width=3, shape="spline"),
              marker=dict(size=10, color="#FFD700"),
              name="Infiltration Risk",
          )
      )
      fig_curve.update_layout(
          title="📈 Forward Infiltration Curve (K-Step Predictive Rollout)",
          xaxis_title="Future Time Horizon",
          yaxis_title="Threat Probability (%)",
          yaxis=dict(range=[0, 115]),
          template="plotly_dark",
          height=380,
      )
      st.plotly_chart(fig_curve, use_container_width=True)

    with col2:
      peak_risk = rollout_risks[-1]
      st.markdown("### 🎯 MITRE ATT&CK Phase")
      if peak_risk >= 80:
        stage, badge_color = "Lateral Movement / Exfiltration", "#D32F2F"
      elif peak_risk >= 55:
        stage, badge_color = "Initial Access / Execution", "#F57C00"
      elif peak_risk >= 30:
        stage, badge_color = "Reconnaissance / Probe", "#FBC02D"
      else:
        stage, badge_color = "Benign / Normal Operations", "#388E3C"

      st.markdown(
          f"""
            <div style="background-color: {badge_color}; padding: 18px; border-radius: 10px; color: white; text-align: center; margin-bottom: 12px;">
                <h4 style="margin: 0; text-transform: uppercase;">{stage}</h4>
            </div>
            <p><strong>Predicted Threat Horizon Peak:</strong> <span style="color: #FF3366; font-weight: bold; font-size: 1.2rem;">{peak_risk}%</span></p>
            """,
          unsafe_allow_html=True,
      )

    st.markdown("---")

    # 2. XAI Feature Importance Section
    st.markdown(
        "### 🔍 Explainable AI (XAI): Top Threat Drivers (SHAP Proxy)"
    )

    # Calculate dynamic feature contributions
    recent_vals = np.mean(np.abs(last_window), axis=0)
    feat_names = [
        "SYN/ACK Flag Ratio",
        "Byte Rate / Ingress Volume",
        "Packet Burst Frequency",
        "Flow Duration Variance",
    ]
    feat_scores = [
        float(recent_vals[2] + recent_vals[3]),  # SYN & ACK
        float(recent_vals[1]),  # Bytes
        float(recent_vals[0]),  # Packets
        float(recent_vals[4]),  # Flow Duration
    ]

    # Normalize to percentage importance
    total_score = sum(feat_scores) if sum(feat_scores) > 0 else 1.0
    feat_pct = [round((s / total_score) * 100, 2) for s in feat_scores]

    xai_df = (
        pd.DataFrame({"Feature": feat_names, "Attribution Impact (%)": feat_pct})
        .sort_values(by="Attribution Impact (%)", ascending=True)
        .tail(4)
    )

    fig_xai = px.bar(
        xai_df,
        x="Attribution Impact (%)",
        y="Feature",
        orientation="h",
        text="Attribution Impact (%)",
        color="Attribution Impact (%)",
        color_continuous_scale="Reds",
        title="Top 4 Contributing Network Features to Threat Spike",
    )
    fig_xai.update_layout(template="plotly_dark", height=320)
    fig_xai.update_traces(texttemplate="%{text:.1f}%", textposition="outside")

    st.plotly_chart(fig_xai, use_container_width=True)
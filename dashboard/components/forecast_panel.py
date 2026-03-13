"""
dashboard/components/forecast_panel.py
========================================
Streamlit component for the Demand Forecast page.
Renders interactive time-series charts, model selector, and export controls.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def _load_or_generate_forecast(city: str, category: str, model: str, horizon: int) -> pd.DataFrame:
    """Load pre-computed forecast if available; otherwise generate from synthetic data."""
    fc_path = ROOT / f"data/processed/forecasts_{city}_{category}.parquet"
    if fc_path.exists():
        df = pd.read_parquet(fc_path)
        df = df[(df["city"] == city) & (df["category_id"] == category)]
        if model != "ensemble":
            df = df[df["model_name"] == model]
        return df.tail(horizon)

    # Fallback: generate synthetic demo data
    import sys
    sys.path.insert(0, str(ROOT))
    from synthetic.generator import SyntheticDemandGenerator
    gen = SyntheticDemandGenerator(seed=42)
    df  = gen.generate("diwali", city, category, year=2024, save=False)
    df.rename(columns={"synthetic_demand": "demand"}, inplace=True)

    # Mock forecast
    last_n = df.tail(horizon).copy()
    noise  = np.random.default_rng(0).normal(0, 0.05, len(last_n))
    last_n["forecast_demand"]   = last_n["demand"] * (1 + noise)
    last_n["forecast_lower_90"] = last_n["forecast_demand"] * 0.88
    last_n["forecast_upper_90"] = last_n["forecast_demand"] * 1.12
    last_n["model_name"]        = model
    return last_n


def _load_history(city: str, category: str) -> pd.DataFrame:
    hist_path = ROOT / f"data/processed/demand_{city}_{category}.parquet"
    if hist_path.exists():
        return pd.read_parquet(hist_path)
    # Fallback synthetic
    import sys
    sys.path.insert(0, str(ROOT))
    from synthetic.generator import SyntheticDemandGenerator
    gen = SyntheticDemandGenerator(seed=42)
    df  = gen.generate("diwali", city, category, year=2024, save=False)
    df.rename(columns={"synthetic_demand": "demand"}, inplace=True)
    return df.tail(90)


def render_forecast_panel(city: str, category: str):
    st.subheader("📈 Demand Forecast")

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        model = st.selectbox(
            "Forecasting Model",
            ["ensemble", "prophet", "lstm", "arima", "xgboost"],
            key="fc_model",
        )
    with col2:
        horizon = st.slider("Forecast Horizon (days)", 7, 60, 30, key="fc_horizon")
    with col3:
        show_ci = st.checkbox("Show 90% CI", value=True, key="fc_ci")

    history = _load_history(city, category)
    forecast = _load_or_generate_forecast(city, category, model, horizon)

    # ── Build Figure ──────────────────────────────────────────────────────────
    fig = go.Figure()

    # Historical actual
    fig.add_trace(go.Scatter(
        x=history["date"], y=history["demand"],
        name="Historical Demand",
        line=dict(color="#1A535C", width=2),
        mode="lines",
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast["date"], y=forecast["forecast_demand"],
        name=f"Forecast ({model})",
        line=dict(color="#FF6B35", width=2.5, dash="dot"),
    ))

    if show_ci and "forecast_lower_90" in forecast.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast["date"], forecast["date"].iloc[::-1]]),
            y=pd.concat([forecast["forecast_upper_90"], forecast["forecast_lower_90"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(255,107,53,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="90% Confidence Interval",
            showlegend=True,
        ))

    # Vertical "today" line
    today = history["date"].max()
    fig.add_vline(
        x=str(today), line_dash="dash", line_color="#9E9E9E",
        annotation_text="Today", annotation_position="top right",
    )

    fig.update_layout(
        height=400,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Date",
        yaxis_title="Daily Demand (Units)",
        margin=dict(l=60, r=30, t=60, b=60),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── KPI Row ───────────────────────────────────────────────────────────────
    st.markdown("**Forecast Summary**")
    k1, k2, k3, k4 = st.columns(4)
    fc_vals = forecast["forecast_demand"]
    with k1:
        st.metric("Peak Forecast", f"{int(fc_vals.max()):,}")
    with k2:
        st.metric("Avg Forecast", f"{int(fc_vals.mean()):,}")
    with k3:
        hist_avg = history["demand"].tail(horizon).mean()
        delta    = (fc_vals.mean() - hist_avg) / hist_avg * 100
        st.metric("vs. Prior Period", f"{delta:+.1f}%")
    with k4:
        if "mape" in forecast.columns:
            st.metric("MAPE", f"{forecast['mape'].mean():.1f}%")
        else:
            st.metric("Model", model.upper())

    # ── Export ────────────────────────────────────────────────────────────────
    with st.expander("⬇️ Export Forecast"):
        csv = forecast[["date", "forecast_demand", "forecast_lower_90", "forecast_upper_90"]].to_csv(index=False)
        st.download_button(
            "Download CSV",
            data=csv,
            file_name=f"forecast_{city}_{category}_{model}.csv",
            mime="text/csv",
        )

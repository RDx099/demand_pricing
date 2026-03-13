"""
dashboard/components/metrics_panel.py
=======================================
KPI summary cards and evaluation charts for the Overview and Evaluation pages.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def _demo_kpis(city: str, category: str) -> dict:
    """Return demo KPI values when real metrics are unavailable."""
    rng = np.random.default_rng(abs(hash(city + category)) % 2**32)
    return {
        "mape_7d":          round(rng.uniform(8, 18), 1),
        "mape_30d":         round(rng.uniform(10, 22), 1),
        "revenue_lift_pct": round(rng.uniform(4, 12), 1),
        "stockout_rate":    round(rng.uniform(1, 6), 1),
        "margin_delta_pp":  round(rng.uniform(1.5, 5.5), 1),
        "churn_proxy_delta": round(-rng.uniform(0.2, 1.8), 1),
        "directional_acc":  round(rng.uniform(72, 88), 1),
    }


def _demo_mape_trend(city: str, category: str) -> pd.DataFrame:
    """Generate a demo MAPE trend series."""
    dates = pd.date_range("2024-08-01", periods=90, freq="D")
    rng   = np.random.default_rng(42)
    base  = 14.0
    trend = base - np.linspace(0, 4, 90) + rng.normal(0, 1.2, 90)
    return pd.DataFrame({
        "date":    dates,
        "mape":    np.clip(trend, 5, 30),
        "model":   "ensemble",
        "city":    city,
        "category": category,
    })


def render_kpi_cards(city: str, category: str):
    """Top-level KPI card row."""
    kpis = _demo_kpis(city, category)

    st.markdown("#### Key Performance Indicators")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("MAPE (7-day)",  f"{kpis['mape_7d']:.1f}%",
                  delta=f"{kpis['mape_7d'] - kpis['mape_30d']:+.1f}pp vs 30-day")
    with c2:
        st.metric("Revenue Lift",  f"+{kpis['revenue_lift_pct']:.1f}%",
                  help="Dynamic vs. static pricing, trailing 30 days")
    with c3:
        st.metric("Stockout Rate", f"{kpis['stockout_rate']:.1f}%")
    with c4:
        st.metric("Margin Delta",  f"+{kpis['margin_delta_pp']:.1f}pp",
                  help="Gross margin improvement from dynamic pricing")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.metric("Directional Accuracy", f"{kpis['directional_acc']:.1f}%",
                  help="% of days where forecast direction (up/down) was correct")
    with c6:
        st.metric("Churn Proxy Δ", f"{kpis['churn_proxy_delta']:.1f}%",
                  delta_color="inverse")
    with c7:
        st.metric("MAPE (30-day)", f"{kpis['mape_30d']:.1f}%")
    with c8:
        st.metric("City / Category", f"{city} / {category.upper()}")


def render_mape_trend(city: str, category: str):
    """Rolling MAPE trend chart."""
    df = _demo_mape_trend(city, category)
    df["mape_7d_avg"] = df["mape"].rolling(7).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["mape"],
        name="Daily MAPE", line=dict(color="#BBBBBB", width=1),
        opacity=0.5,
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["mape_7d_avg"],
        name="7-Day Rolling MAPE", line=dict(color="#2196F3", width=2),
    ))
    fig.add_hline(y=15, line_dash="dot", line_color="#FF6B35",
                  annotation_text="Target (15%)", annotation_position="bottom right")

    fig.update_layout(
        height=300, template="plotly_white",
        xaxis_title="Date", yaxis_title="MAPE (%)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=40, b=50),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_model_comparison(city: str, category: str):
    """Bar chart comparing MAPE across models."""
    models   = ["ARIMA", "Prophet", "LSTM", "XGBoost", "Ensemble"]
    mape_vals = [18.4, 13.2, 11.8, 12.5, 10.9]  # demo values

    fig = px.bar(
        x=models, y=mape_vals,
        color=mape_vals,
        color_continuous_scale="RdYlGn_r",
        labels={"x": "Model", "y": "MAPE (%)"},
        text=[f"{v:.1f}%" for v in mape_vals],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=320, template="plotly_white",
        showlegend=False, coloraxis_showscale=False,
        title=f"Model MAPE Comparison — {city} | {category.upper()}",
        margin=dict(l=60, r=30, t=60, b=50),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_evaluation_page(city: str, category: str):
    """Full evaluation page with all metric components."""
    st.subheader("📊 Model Evaluation & Metrics")
    render_kpi_cards(city, category)
    st.markdown("---")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("**MAPE Trend (Trailing 90 Days)**")
        render_mape_trend(city, category)
    with col2:
        st.markdown("**Model Comparison**")
        render_model_comparison(city, category)

    # ── Feature Importance placeholder ────────────────────────────────────────
    with st.expander("📌 Feature Importance (SHAP — XGBoost)"):
        features = [
            "rolling_7d_mean", "lag_7d", "festival_intensity",
            "stock_level_ratio", "day_of_week_sin", "rainfall_mm",
            "competitor_price_index", "temperature_celsius", "is_cricket_match",
        ]
        importance = sorted(
            zip(features, np.abs(np.random.default_rng(7).normal(0, 1, len(features)))),
            key=lambda x: x[1], reverse=True,
        )
        feat_df = pd.DataFrame(importance, columns=["Feature", "SHAP Value"])
        fig = px.bar(feat_df, x="SHAP Value", y="Feature", orientation="h",
                     color="SHAP Value", color_continuous_scale="Blues",
                     title="Mean |SHAP| Feature Importance")
        fig.update_layout(height=320, showlegend=False,
                          coloraxis_showscale=False, template="plotly_white",
                          margin=dict(l=180, r=30, t=60, b=40))
        st.plotly_chart(fig, use_container_width=True)

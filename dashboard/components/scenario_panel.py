"""
dashboard/components/scenario_panel.py
========================================
Streamlit component for the Scenario Simulator page.
Allows users to select Indian event scenarios, adjust intensity,
and visualize demand + pricing adaptation in real time.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

SCENARIO_META = {
    "diwali":           {"label": "🪔 Diwali Festival",      "emoji": "🪔"},
    "holi":             {"label": "🎨 Holi Festival",         "emoji": "🎨"},
    "ipl_cricket_match":{"label": "🏏 IPL / Cricket Match",   "emoji": "🏏"},
    "monsoon_season":   {"label": "🌧️ Monsoon Season",        "emoji": "🌧️"},
    "navratri_garba":   {"label": "💃 Navratri / Garba",      "emoji": "💃"},
    "new_year_eve":     {"label": "🎆 New Year's Eve",        "emoji": "🎆"},
    "supply_disruption":{"label": "⛔ Supply Disruption",     "emoji": "⛔"},
    "end_of_season_sale":{"label": "🛍️ End-of-Season Sale",   "emoji": "🛍️"},
}


def _run_scenario(scenario_id: str, city: str, category: str,
                  intensity: float, year: int = 2024) -> pd.DataFrame:
    from synthetic.generator import SyntheticDemandGenerator
    gen = SyntheticDemandGenerator(seed=42)
    return gen.generate(
        scenario_id=scenario_id, city=city, category_id=category,
        year=year, intensity=intensity, save=False,
    )


def _make_demand_chart(df_real: pd.DataFrame, df_synth: pd.DataFrame) -> go.Figure:
    """Overlay real vs. synthetic demand for comparison."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35], vertical_spacing=0.05)

    fig.add_trace(go.Scatter(
        x=df_real["date"], y=df_real["base_demand"],
        name="Baseline (no scenario)", line=dict(color="#9E9E9E", dash="dash"),
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df_synth["date"], y=df_synth["synthetic_demand"],
        name="Synthetic (with scenario)", line=dict(color="#E63946", width=2),
        fill="tonexty", fillcolor="rgba(230,57,70,0.12)",
    ), row=1, col=1)

    # Highlight stockout days
    so = df_synth[df_synth["is_stockout"]]
    if len(so):
        fig.add_trace(go.Scatter(
            x=so["date"], y=so["synthetic_demand"],
            name="Stockout Risk", mode="markers",
            marker=dict(color="red", symbol="x", size=9),
        ), row=1, col=1)

    # Price adjustment
    fig.add_trace(go.Bar(
        x=df_synth["date"], y=df_synth["price_adjustment_pct"],
        name="Price Adjustment (%)", marker_color=np.where(
            df_synth["price_adjustment_pct"] >= 0, "#2196F3", "#F44336"
        ),
    ), row=2, col=1)

    fig.update_layout(
        height=480, template="plotly_white", hovermode="x unified",
        margin=dict(l=60, r=30, t=50, b=50),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    fig.update_yaxes(title_text="Daily Demand (Units)", row=1, col=1)
    fig.update_yaxes(title_text="Price Adj. (%)", row=2, col=1)
    return fig


def _make_revenue_chart(df_synth: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_synth["date"],
        y=df_synth["static_revenue_inr"].cumsum() / 1e6,
        name="Cumulative Revenue (Static Pricing)",
        line=dict(color="#9E9E9E", dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=df_synth["date"],
        y=df_synth["dynamic_revenue_inr"].cumsum() / 1e6,
        name="Cumulative Revenue (Dynamic Pricing)",
        line=dict(color="#4CAF50", width=2),
        fill="tonexty", fillcolor="rgba(76,175,80,0.12)",
    ))
    fig.update_layout(
        height=300, template="plotly_white",
        xaxis_title="Date", yaxis_title="Cumulative Revenue (₹M)",
        margin=dict(l=60, r=30, t=40, b=50),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    return fig


def render_scenario_panel(city: str, category: str):
    st.subheader("🎭 Scenario Simulator")
    st.caption("Simulate Indian market events and see how dynamic pricing adapts in real time.")

    # ── Controls ──────────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns([3, 2, 1])
    with c1:
        scenario_id = st.selectbox(
            "Select Scenario",
            options=list(SCENARIO_META.keys()),
            format_func=lambda x: SCENARIO_META[x]["label"],
            key="scenario_id",
        )
    with c2:
        intensity = st.slider(
            "Event Intensity", min_value=0.3, max_value=2.5, value=1.0, step=0.1,
            help="1.0 = historical average; 2.0 = extreme event",
            key="scenario_intensity",
        )
    with c3:
        year = st.selectbox("Year", [2022, 2023, 2024], index=2, key="scenario_year")

    run_btn = st.button("▶ Run Simulation", type="primary")

    if run_btn or "scenario_df" in st.session_state:
        with st.spinner("Running scenario simulation..."):
            try:
                df = _run_scenario(scenario_id, city, category, intensity, year)
                st.session_state["scenario_df"] = df
            except Exception as e:
                st.error(f"Simulation error: {e}")
                return

        df = st.session_state["scenario_df"]
        meta = SCENARIO_META.get(scenario_id, {})

        st.markdown(f"#### {meta.get('emoji', '')} {meta.get('label', scenario_id)} — {city} | {category.upper()}")

        # ── KPI Row ───────────────────────────────────────────────────────────
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.metric("Peak Demand", f"{df['synthetic_demand'].max():,}")
        with k2:
            peak_mult = df['demand_multiplier'].max()
            st.metric("Peak Multiplier", f"{peak_mult:.2f}×")
        with k3:
            stockout_days = df['is_stockout'].sum()
            st.metric("Stockout Days", int(stockout_days),
                      delta=f"{'⚠️ Risk' if stockout_days > 5 else '✅ Low'}", delta_color="off")
        with k4:
            avg_lift = df['revenue_lift_pct'].mean()
            st.metric("Avg Revenue Lift", f"{avg_lift:+.1f}%")
        with k5:
            total_dynamic = df["dynamic_revenue_inr"].sum() / 1e6
            st.metric("Total Revenue (₹M)", f"₹{total_dynamic:.2f}M")

        # ── Charts ────────────────────────────────────────────────────────────
        st.plotly_chart(_make_demand_chart(df, df), use_container_width=True)

        with st.expander("📊 Cumulative Revenue Comparison"):
            st.plotly_chart(_make_revenue_chart(df), use_container_width=True)

        # ── Raw Data ──────────────────────────────────────────────────────────
        with st.expander("🗃️ Scenario Data Table"):
            display_cols = ["date", "synthetic_demand", "demand_multiplier",
                            "base_price_inr", "dynamic_price_inr",
                            "price_adjustment_pct", "revenue_lift_pct", "is_stockout"]
            st.dataframe(
                df[display_cols].rename(columns={
                    "synthetic_demand": "demand",
                    "demand_multiplier": "multiplier",
                    "base_price_inr": "base_price",
                    "dynamic_price_inr": "dynamic_price",
                    "price_adjustment_pct": "price_adj_%",
                    "revenue_lift_pct": "rev_lift_%",
                }),
                use_container_width=True,
                height=250,
            )
            csv = df[display_cols].to_csv(index=False)
            st.download_button("⬇️ Download Scenario CSV", csv,
                               f"scenario_{scenario_id}_{city}_{year}.csv", "text/csv")
    else:
        st.info("👆 Configure a scenario above and click **Run Simulation** to begin.")

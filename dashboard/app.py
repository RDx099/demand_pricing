"""
dashboard/app.py
================
Main Streamlit application for the Demand Prediction & Dynamic Pricing platform.
Run with: streamlit run dashboard/app.py

Pages:
  1. Overview          — City heatmap + KPI summary
  2. Demand Forecast   — Time-series forecasting with model selector
  3. Dynamic Pricing   — Pricing recommendations and margin calculator
  4. Scenario Simulator — Indian event scenario simulation
  5. Evaluation        — Model metrics and feature importance
"""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Demand & Pricing Intelligence — India",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Overrides ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar background */
    [data-testid="stSidebar"] { background-color: #1A1A2E; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #F8F9FA;
        border: 1px solid #E0E0E0;
        border-radius: 8px;
        padding: 12px 16px;
    }

    /* Primary button */
    .stButton > button[kind="primary"] {
        background-color: #FF6B35;
        border: none;
        color: white;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #E55A28;
    }

    /* Page title */
    .page-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1A1A2E;
        margin-bottom: 4px;
    }
    .page-subtitle {
        color: #666;
        font-size: 0.9rem;
        margin-bottom: 24px;
    }

    /* Hide Streamlit footer */
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## 📊 India Demand & Pricing")
        st.markdown("*ML-Powered Market Intelligence*")
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["🏠 Overview", "📈 Demand Forecast",
             "💰 Dynamic Pricing", "🎭 Scenario Simulator", "📊 Evaluation"],
            key="nav_page",
        )

        st.markdown("---")
        st.markdown("**Global Filters**")

        city = st.selectbox(
            "City",
            ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata",
             "Hyderabad", "Pune", "Ahmedabad"],
            key="global_city",
        )
        category = st.selectbox(
            "Product Category",
            ["fmcg", "electronics", "apparel", "food_delivery",
             "transport", "fresh_produce"],
            format_func=lambda x: {
                "fmcg":         "🛒 FMCG",
                "electronics":  "📱 Electronics",
                "apparel":      "👕 Apparel",
                "food_delivery":"🍔 Food Delivery",
                "transport":    "🚖 Transport",
                "fresh_produce":"🥬 Fresh Produce",
            }.get(x, x),
            key="global_category",
        )

        st.markdown("---")
        st.markdown("**Data Mode**")
        data_mode = st.radio(
            "",
            ["📂 Real Dataset", "🔮 Synthetic Demo"],
            index=1,
            key="data_mode",
            help="Real dataset requires processed parquet files in data/processed/",
        )

        st.markdown("---")
        st.caption("v1.0.0 | Anthropic Claude · Feb 2026")

    return page, city, category, data_mode


# ── Pages ──────────────────────────────────────────────────────────────────────

def page_overview(city: str, category: str):
    st.markdown('<div class="page-title">🏠 Overview Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-subtitle">Demand & Pricing Intelligence for '
        f'<strong>{city}</strong> · <strong>{category.upper()}</strong></div>',
        unsafe_allow_html=True,
    )

    from dashboard.components.metrics_panel import render_kpi_cards
    render_kpi_cards(city, category)

    st.markdown("---")
    col_map, col_bar = st.columns([2, 1])

    with col_map:
        st.markdown("**City-Level Demand Index (Last 7 Days)**")
        _render_india_map(category)

    with col_bar:
        st.markdown("**Top Categories by Demand Today**")
        import plotly.express as px
        import pandas as pd
        cats  = ["FMCG", "Electronics", "Apparel", "Food Del.", "Transport", "Produce"]
        vals  = [1840, 950, 710, 2300, 3100, 680]
        fig = px.bar(x=vals, y=cats, orientation="h",
                     color=vals, color_continuous_scale="Oranges",
                     labels={"x": "Units", "y": ""},
                     text=[f"{v:,}" for v in vals])
        fig.update_traces(textposition="outside")
        fig.update_layout(height=280, showlegend=False,
                          coloraxis_showscale=False,
                          template="plotly_white",
                          margin=dict(l=100, r=60, t=20, b=40))
        st.plotly_chart(fig, use_container_width=True)


def _render_india_map(category: str):
    """Simple scatter-geo city map with demand bubbles."""
    import plotly.express as px
    import pandas as pd

    city_data = pd.DataFrame({
        "city":      ["Mumbai", "Delhi", "Bangalore", "Chennai",
                      "Kolkata", "Hyderabad", "Pune", "Ahmedabad"],
        "lat":       [19.076, 28.614, 12.972, 13.083, 22.573, 17.385, 18.520, 23.023],
        "lon":       [72.878, 77.209, 77.595, 80.271, 88.364, 78.487, 73.857, 72.571],
        "demand_index": [1.45, 1.38, 1.22, 1.10, 1.18, 1.15, 1.08, 1.05],
        "label":     [f"{c}: {v:.2f}×" for c, v in zip(
            ["Mumbai", "Delhi", "Bangalore", "Chennai",
             "Kolkata", "Hyderabad", "Pune", "Ahmedabad"],
            [1.45, 1.38, 1.22, 1.10, 1.18, 1.15, 1.08, 1.05]
        )],
    })

    fig = px.scatter_geo(
        city_data, lat="lat", lon="lon", size="demand_index",
        color="demand_index", hover_name="city", text="city",
        color_continuous_scale="YlOrRd",
        size_max=40,
        scope="asia",
        center={"lat": 22, "lon": 80},
        fitbounds="locations",
        labels={"demand_index": "Demand Index"},
    )
    fig.update_traces(textposition="top center")
    fig.update_geos(
        showland=True, landcolor="#F5F5F5",
        showocean=True, oceancolor="#D6EAF8",
        showcountries=True, countrycolor="white",
    )
    fig.update_layout(
        height=340,
        geo=dict(projection_scale=4),
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_forecast(city: str, category: str):
    st.markdown('<div class="page-title">📈 Demand Forecast</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-subtitle">{city} · {category.upper()}</div>',
        unsafe_allow_html=True,
    )
    from dashboard.components.forecast_panel import render_forecast_panel
    render_forecast_panel(city, category)


def page_pricing(city: str, category: str):
    st.markdown('<div class="page-title">💰 Dynamic Pricing Engine</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="page-subtitle">{city} · {category.upper()}</div>',
        unsafe_allow_html=True,
    )
    from dashboard.components.pricing_panel import render_pricing_panel
    render_pricing_panel(city, category)


def page_scenario(city: str, category: str):
    st.markdown('<div class="page-title">🎭 Scenario Simulator</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Simulate Indian festival, cricket, and weather scenarios</div>',
        unsafe_allow_html=True,
    )
    from dashboard.components.scenario_panel import render_scenario_panel
    render_scenario_panel(city, category)


def page_evaluation(city: str, category: str):
    from dashboard.components.metrics_panel import render_evaluation_page
    render_evaluation_page(city, category)


# ── Main Router ────────────────────────────────────────────────────────────────

def main():
    page, city, category, data_mode = render_sidebar()

    # Store data mode globally
    st.session_state["data_mode"] = data_mode

    if page == "🏠 Overview":
        page_overview(city, category)
    elif page == "📈 Demand Forecast":
        page_forecast(city, category)
    elif page == "💰 Dynamic Pricing":
        page_pricing(city, category)
    elif page == "🎭 Scenario Simulator":
        page_scenario(city, category)
    elif page == "📊 Evaluation":
        page_evaluation(city, category)


if __name__ == "__main__":
    main()

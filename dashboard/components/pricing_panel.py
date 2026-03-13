"""
dashboard/components/pricing_panel.py
=======================================
Streamlit component for the Dynamic Pricing page.
Shows current recommendation, price history, competitor overlay, and margin calculator.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def _get_recommendation(city: str, category: str, engine: str) -> dict:
    """Get a live or demo pricing recommendation."""
    try:
        from models.pricing_engine.elasticity_model import ElasticityPricingEngine, PricingContext
        from synthetic.generator import SyntheticDemandGenerator

        gen = SyntheticDemandGenerator(seed=42)
        df  = gen.generate("diwali", city, category, year=2024, save=False)

        tail      = df.tail(14)
        base_dem  = float(tail["base_demand"].mean())
        fc_dem    = float(tail["synthetic_demand"].tail(7).mean())
        base_price = float(tail["base_price_inr"].mean())
        cur_price  = float(tail["dynamic_price_inr"].iloc[-1])

        ctx = PricingContext(
            city=city,
            category_id=category,
            current_price_inr=cur_price,
            base_price_inr=base_price,
            demand_forecast_7d=fc_dem,
            demand_baseline_7d=base_dem,
            stock_level_ratio=0.8,
            competitor_price_index=1.05,
            is_festival=True,
            festival_intensity=0.7,
            event_label="Diwali",
        )
        eng = ElasticityPricingEngine()
        rec = eng.recommend(ctx)
        return rec.__dict__
    except Exception as e:
        st.warning(f"Using demo pricing data ({e})")
        return {
            "city": city, "category_id": category,
            "current_price_inr": 499.0,
            "recommended_price_inr": 549.0,
            "price_change_pct": 10.0,
            "price_change_direction": "increase",
            "engine_type": engine,
            "trigger_event": "Diwali festival demand surge",
            "confidence_score": 0.82,
            "expected_revenue_lift_pct": 6.5,
            "guardrail_applied": False,
            "guardrail_reason": "",
            "breakdown": {"demand_component": 0.12, "inventory_component": 0.02,
                          "competitor_component": 0.03, "event_boost": 0.05},
        }


def _load_price_history(city: str, category: str) -> pd.DataFrame:
    """Load price history or generate demo data."""
    path = ROOT / f"data/processed/prices_{city}_{category}.parquet"
    if path.exists():
        return pd.read_parquet(path).tail(60)

    from synthetic.generator import SyntheticDemandGenerator
    gen = SyntheticDemandGenerator(seed=42)
    df  = gen.generate("diwali", city, category, year=2024, save=False)
    return df[["date", "base_price_inr", "dynamic_price_inr"]].tail(60).rename(
        columns={"base_price_inr": "listed_price_inr",
                 "dynamic_price_inr": "dynamic_price_inr"}
    )


def render_pricing_panel(city: str, category: str):
    st.subheader("💰 Dynamic Pricing Engine")

    col1, col2 = st.columns([2, 1])
    with col1:
        engine = st.radio(
            "Pricing Engine",
            ["elasticity", "rl_agent"],
            horizontal=True,
            key="pricing_engine",
        )
    with col2:
        st.caption(
            "**Elasticity**: Rule-based formula  \n"
            "**RL Agent**: PPO learned policy"
        )

    rec = _get_recommendation(city, category, engine)

    # ── Recommendation Card ───────────────────────────────────────────────────
    st.markdown("---")
    r1, r2, r3, r4 = st.columns(4)
    direction_emoji = {"increase": "📈", "decrease": "📉", "hold": "➡️"}.get(
        rec["price_change_direction"], "—"
    )
    with r1:
        st.metric("Current Price (₹)", f"₹{rec['current_price_inr']:.2f}")
    with r2:
        st.metric(
            "Recommended Price (₹)",
            f"₹{rec['recommended_price_inr']:.2f}",
            delta=f"{rec['price_change_pct']:+.1f}% {direction_emoji}",
        )
    with r3:
        st.metric("Expected Revenue Lift", f"{rec['expected_revenue_lift_pct']:+.1f}%")
    with r4:
        st.metric("Confidence", f"{rec['confidence_score']:.0%}")

    if rec.get("guardrail_applied"):
        st.warning(f"⚠️ Guard rail applied: {rec['guardrail_reason']}")

    st.info(f"**Trigger:** {rec['trigger_event']}  |  **Engine:** {rec['engine_type'].upper()}")

    # ── Breakdown expander ─────────────────────────────────────────────────────
    with st.expander("Price Adjustment Breakdown"):
        bd = rec.get("breakdown", {})
        cols = st.columns(len(bd))
        labels = {
            "demand_component":     "Demand Signal",
            "inventory_component":  "Inventory",
            "competitor_component": "Competitor",
            "event_boost":          "Event Boost",
        }
        for i, (k, v) in enumerate(bd.items()):
            with cols[i]:
                st.metric(labels.get(k, k), f"{v:+.2%}")

    # ── Price History Chart ────────────────────────────────────────────────────
    st.markdown("**Price History (Last 60 Days)**")
    hist = _load_price_history(city, category)

    fig = go.Figure()
    if "listed_price_inr" in hist.columns:
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["listed_price_inr"],
            name="Static / Base Price", line=dict(color="#9E9E9E", dash="dash"),
        ))
    if "dynamic_price_inr" in hist.columns:
        fig.add_trace(go.Scatter(
            x=hist["date"], y=hist["dynamic_price_inr"],
            name="Dynamic Price", line=dict(color="#2196F3", width=2),
        ))

    # Recommended price as horizontal dashed line
    fig.add_hline(
        y=rec["recommended_price_inr"],
        line_dash="dot", line_color="#FF6B35",
        annotation_text=f"Recommended ₹{rec['recommended_price_inr']:.0f}",
        annotation_position="top right",
    )

    fig.update_layout(
        height=320, template="plotly_white",
        xaxis_title="Date", yaxis_title="Price (₹)",
        hovermode="x unified",
        margin=dict(l=60, r=30, t=40, b=50),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Margin Calculator ──────────────────────────────────────────────────────
    with st.expander("💹 Margin Calculator"):
        mc1, mc2 = st.columns(2)
        with mc1:
            cost_price = st.number_input(
                "Your Cost Price (₹)", min_value=1.0,
                value=float(rec["current_price_inr"] * 0.60), step=1.0,
            )
        with mc2:
            units_sold = st.number_input("Estimated Daily Units", min_value=1, value=500, step=10)

        col_a, col_b, col_c = st.columns(3)
        current_margin = (rec["current_price_inr"] - cost_price) / rec["current_price_inr"] * 100
        rec_margin     = (rec["recommended_price_inr"] - cost_price) / rec["recommended_price_inr"] * 100
        daily_rev_lift = (rec["recommended_price_inr"] - rec["current_price_inr"]) * units_sold

        with col_a:
            st.metric("Current Margin", f"{current_margin:.1f}%")
        with col_b:
            st.metric("Margin at Recommended Price", f"{rec_margin:.1f}%",
                      delta=f"{rec_margin - current_margin:+.1f}pp")
        with col_c:
            st.metric("Daily Revenue Δ", f"₹{daily_rev_lift:+,.0f}")

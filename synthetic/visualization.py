"""
synthetic/visualization.py
===========================
Visualization utilities for synthetic demand and pricing scenarios.
Produces Plotly figures suitable for Streamlit embedding or standalone HTML export.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger("synthetic.visualization")

# ── Colour palette (Indian-market themed) ─────────────────────────────────────
COLORS = {
    "primary":    "#FF6B35",   # Saffron
    "secondary":  "#1A535C",   # Teal
    "accent":     "#FFD700",   # Gold
    "demand":     "#E63946",   # Red
    "price":      "#2196F3",   # Blue
    "revenue":    "#4CAF50",   # Green
    "baseline":   "#9E9E9E",   # Grey
    "festival":   "#FF9800",   # Orange
    "competitor": "#9C27B0",   # Purple
    "bg":         "#FAFAFA",
    "grid":       "#E0E0E0",
}

PLOTLY_TEMPLATE = "plotly_white"


def _base_layout(title: str, height: int = 450) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color="#1A1A2E")),
        template=PLOTLY_TEMPLATE,
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=80, b=60),
        plot_bgcolor=COLORS["bg"],
        paper_bgcolor=COLORS["bg"],
    )


# ── 1. Demand Curve with Scenario Overlay ─────────────────────────────────────

def plot_demand_scenario(
    df: pd.DataFrame,
    title: Optional[str] = None,
    show_price: bool = True,
    show_multiplier: bool = False,
) -> go.Figure:
    """
    Plot synthetic demand vs. baseline with optional price and multiplier overlays.

    Parameters
    ----------
    df           : Output from SyntheticDemandGenerator.generate()
    title        : Plot title (auto-generated if None)
    show_price   : Overlay dynamic vs. base price on secondary y-axis
    show_multiplier : Overlay the demand multiplier curve
    """
    city     = df["city"].iloc[0]
    cat      = df["category_id"].iloc[0]
    scenario = df["scenario_name"].iloc[0]
    if title is None:
        title = f"Synthetic Demand — {scenario.replace('_', ' ').title()} | {city} | {cat.upper()}"

    rows = 2 if show_price else 1
    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35] if show_price else [1.0],
        vertical_spacing=0.05,
    )

    # Baseline demand
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["base_demand"],
        name="Baseline Demand",
        line=dict(color=COLORS["baseline"], width=1.5, dash="dash"),
        fill=None,
    ), row=1, col=1)

    # Synthetic demand
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["synthetic_demand"],
        name="Synthetic Demand",
        line=dict(color=COLORS["demand"], width=2),
        fill="tonexty",
        fillcolor=f"rgba(230,57,70,0.15)",
    ), row=1, col=1)

    if show_multiplier:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["demand_multiplier"],
            name="Demand Multiplier",
            line=dict(color=COLORS["festival"], width=1.5, dash="dot"),
            yaxis="y3",
        ), row=1, col=1)

    # Stockout markers
    stockouts = df[df["is_stockout"]]
    if len(stockouts):
        fig.add_trace(go.Scatter(
            x=stockouts["date"], y=stockouts["synthetic_demand"],
            name="Stockout Risk",
            mode="markers",
            marker=dict(color="red", symbol="x", size=8),
        ), row=1, col=1)

    if show_price:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["base_price_inr"],
            name="Base Price (₹)",
            line=dict(color=COLORS["baseline"], width=1.5, dash="dash"),
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["dynamic_price_inr"],
            name="Dynamic Price (₹)",
            line=dict(color=COLORS["price"], width=2),
            fill="tonexty",
            fillcolor="rgba(33,150,243,0.1)",
        ), row=2, col=1)

    layout = _base_layout(title, height=550 if show_price else 420)
    layout.update(
        xaxis=dict(showgrid=True, gridcolor=COLORS["grid"]),
        yaxis=dict(title="Daily Demand (Units)", showgrid=True, gridcolor=COLORS["grid"]),
    )
    if show_price:
        layout.update(
            yaxis2=dict(title="Price (₹)", showgrid=False),
        )
    fig.update_layout(**layout)
    return fig


# ── 2. Revenue Comparison (Static vs. Dynamic) ─────────────────────────────────

def plot_revenue_comparison(
    df: pd.DataFrame,
    rolling_window: int = 7,
) -> go.Figure:
    """
    Compare cumulative and rolling revenue under static vs. dynamic pricing.
    """
    city     = df["city"].iloc[0]
    cat      = df["category_id"].iloc[0]
    scenario = df["scenario_name"].iloc[0]

    df = df.copy()
    df["static_rev_rolling"]  = df["static_revenue_inr"].rolling(rolling_window).mean()
    df["dynamic_rev_rolling"] = df["dynamic_revenue_inr"].rolling(rolling_window).mean()
    df["cumulative_static"]   = df["static_revenue_inr"].cumsum() / 1e6
    df["cumulative_dynamic"]  = df["dynamic_revenue_inr"].cumsum() / 1e6

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        subplot_titles=(
            f"{rolling_window}-Day Rolling Revenue (₹)",
            "Cumulative Revenue (₹ Millions)",
        ),
        vertical_spacing=0.12,
        row_heights=[0.55, 0.45],
    )

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["static_rev_rolling"],
        name="Static Pricing", line=dict(color=COLORS["baseline"], width=2, dash="dash"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["dynamic_rev_rolling"],
        name="Dynamic Pricing", line=dict(color=COLORS["revenue"], width=2),
        fill="tonexty", fillcolor="rgba(76,175,80,0.15)",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["cumulative_static"],
        name="Cumulative Static", line=dict(color=COLORS["baseline"], width=1.5, dash="dash"),
        showlegend=False,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["cumulative_dynamic"],
        name="Cumulative Dynamic", line=dict(color=COLORS["revenue"], width=2),
        fill="tonexty", fillcolor="rgba(76,175,80,0.15)",
        showlegend=False,
    ), row=2, col=1)

    total_lift = (
        df["dynamic_revenue_inr"].sum() - df["static_revenue_inr"].sum()
    ) / df["static_revenue_inr"].sum() * 100

    fig.update_layout(
        **_base_layout(
            f"Revenue: Static vs. Dynamic Pricing — {scenario.title()} | {city} | {cat.upper()} "
            f"[Total Lift: {total_lift:.1f}%]",
            height=520,
        )
    )
    return fig


# ── 3. City Heatmap — Demand Index ─────────────────────────────────────────────

def plot_city_demand_heatmap(
    dfs: dict[str, pd.DataFrame],
    metric: str = "demand_multiplier",
) -> go.Figure:
    """
    Plot a heatmap of peak demand multipliers across cities for a given scenario.

    Parameters
    ----------
    dfs    : Dict keyed by city name, values are scenario DataFrames
    metric : Column to aggregate (default: demand_multiplier)
    """
    cities, values = [], []
    for city, df in dfs.items():
        cities.append(city)
        values.append(df[metric].max())

    sorted_pairs = sorted(zip(values, cities), reverse=True)
    values_s, cities_s = zip(*sorted_pairs)

    fig = go.Figure(go.Bar(
        x=list(cities_s),
        y=list(values_s),
        marker=dict(
            color=list(values_s),
            colorscale="YlOrRd",
            showscale=True,
            colorbar=dict(title=metric.replace("_", " ").title()),
        ),
        text=[f"{v:.2f}x" for v in values_s],
        textposition="outside",
    ))

    scenario = list(dfs.values())[0]["scenario_name"].iloc[0]
    fig.update_layout(
        **_base_layout(f"Peak {metric.replace('_', ' ').title()} by City — {scenario.title()}", height=400),
        xaxis_title="City",
        yaxis_title=metric.replace("_", " ").title(),
        bargap=0.3,
    )
    return fig


# ── 4. Scenario Comparison (Multiple Scenarios Side by Side) ───────────────────

def plot_scenario_comparison(
    dfs: dict[str, pd.DataFrame],
    city: str,
    category_id: str,
) -> go.Figure:
    """
    Compare demand multiplier curves for multiple scenarios in the same city/category.

    Parameters
    ----------
    dfs         : Dict keyed by scenario_id, values are DataFrames
    city        : City to label in title
    category_id : Category to label in title
    """
    palette = px.colors.qualitative.Set2
    fig = go.Figure()

    for i, (scenario_id, df) in enumerate(dfs.items()):
        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["demand_multiplier"],
            name=scenario_id.replace("_", " ").title(),
            line=dict(color=palette[i % len(palette)], width=2),
        ))

    fig.add_hline(y=1.0, line_dash="dot", line_color="grey",
                  annotation_text="Baseline (1x)", annotation_position="bottom right")

    fig.update_layout(
        **_base_layout(f"Demand Multiplier by Scenario — {city} | {category_id.upper()}", height=420),
        xaxis_title="Date",
        yaxis_title="Demand Multiplier (×)",
    )
    return fig


# ── 5. Revenue Lift Distribution ───────────────────────────────────────────────

def plot_revenue_lift_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of daily revenue lift percentages."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["revenue_lift_pct"],
        nbinsx=40,
        marker_color=COLORS["revenue"],
        opacity=0.75,
        name="Revenue Lift %",
    ))
    fig.add_vline(
        x=df["revenue_lift_pct"].mean(),
        line_dash="dash",
        line_color=COLORS["demand"],
        annotation_text=f"Mean: {df['revenue_lift_pct'].mean():.1f}%",
        annotation_position="top",
    )
    scenario = df["scenario_name"].iloc[0]
    city = df["city"].iloc[0]
    fig.update_layout(
        **_base_layout(f"Revenue Lift Distribution — {scenario.title()} | {city}", height=380),
        xaxis_title="Revenue Lift (%)",
        yaxis_title="Days",
        bargap=0.05,
    )
    return fig


# ── 6. Price Adjustment Timeline ──────────────────────────────────────────────

def plot_price_adjustment(df: pd.DataFrame) -> go.Figure:
    """
    Visualise how the dynamic pricing engine adjusts prices over the scenario.
    """
    city     = df["city"].iloc[0]
    scenario = df["scenario_name"].iloc[0]

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["price_adjustment_pct"],
        name="Price Adjustment (%)",
        fill="tozeroy",
        fillcolor="rgba(33,150,243,0.2)",
        line=dict(color=COLORS["price"], width=2),
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=df["date"], y=df["demand_multiplier"],
        name="Demand Multiplier",
        line=dict(color=COLORS["demand"], width=1.5, dash="dot"),
    ), secondary_y=True)

    fig.add_hline(y=0, line_dash="dot", line_color="grey")

    fig.update_layout(
        **_base_layout(f"Dynamic Price Adjustments — {scenario.title()} | {city}", height=380),
    )
    fig.update_yaxes(title_text="Price Adjustment (%)", secondary_y=False)
    fig.update_yaxes(title_text="Demand Multiplier (×)", secondary_y=True)
    return fig


# ── Export Helpers ─────────────────────────────────────────────────────────────

def save_figure(fig: go.Figure, path: str, fmt: str = "html"):
    """Save a Plotly figure to file (html, png, or both)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt in ("html", "both"):
        fig.write_html(str(p.with_suffix(".html")))
    if fmt in ("png", "both"):
        fig.write_image(str(p.with_suffix(".png")), scale=2)
    logger.info("Figure saved → %s", p)


def generate_all_plots(df: pd.DataFrame, output_dir: str = "data/synthetic/plots"):
    """Generate and save all standard plots for a scenario DataFrame."""
    scenario = df["scenario_name"].iloc[0]
    city     = df["city"].iloc[0]
    cat      = df["category_id"].iloc[0]
    stem     = f"{output_dir}/{scenario}_{city.lower()}_{cat}"

    save_figure(plot_demand_scenario(df),            f"{stem}_demand")
    save_figure(plot_revenue_comparison(df),         f"{stem}_revenue")
    save_figure(plot_revenue_lift_distribution(df),  f"{stem}_lift_dist")
    save_figure(plot_price_adjustment(df),           f"{stem}_price_adj")
    logger.info("All plots saved for %s | %s | %s", scenario, city, cat)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from synthetic.generator import SyntheticDemandGenerator

    gen = SyntheticDemandGenerator(seed=42)

    print("Generating Diwali scenario for Mumbai (fmcg)...")
    df = gen.generate("diwali", "Mumbai", "fmcg", year=2024, save=False)

    fig1 = plot_demand_scenario(df)
    fig2 = plot_revenue_comparison(df)

    fig1.show()
    fig2.show()

    print("\nGenerating IPL scenario across cities...")
    city_dfs = {}
    for city in ["Mumbai", "Delhi", "Bangalore", "Kolkata", "Chennai"]:
        city_dfs[city] = gen.generate("ipl_cricket_match", city, "food_delivery",
                                       year=2024, save=False)
    fig3 = plot_city_demand_heatmap(city_dfs)
    fig3.show()

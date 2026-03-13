"""
tests/test_elasticity_model.py
================================
Unit tests for the elasticity-based pricing engine.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.pricing_engine.elasticity_model import (
    ElasticityPricingEngine,
    PricingContext,
    PricingRecommendation,
)


@pytest.fixture
def engine():
    return ElasticityPricingEngine()


def make_ctx(**overrides) -> PricingContext:
    defaults = dict(
        city="Mumbai",
        category_id="fmcg",
        current_price_inr=500.0,
        base_price_inr=500.0,
        demand_forecast_7d=1200.0,
        demand_baseline_7d=1000.0,
        stock_level_ratio=1.0,
        competitor_price_index=1.0,
        is_festival=False,
        festival_intensity=0.0,
        is_cricket_match=False,
        rainfall_mm=0.0,
        event_label="",
    )
    defaults.update(overrides)
    return PricingContext(**defaults)


# ── Basic API ──────────────────────────────────────────────────────────────────

def test_recommend_returns_recommendation(engine):
    ctx = make_ctx()
    rec = engine.recommend(ctx)
    assert isinstance(rec, PricingRecommendation)


def test_demand_surge_increases_price(engine):
    ctx = make_ctx(demand_forecast_7d=2000.0, demand_baseline_7d=1000.0)
    rec = engine.recommend(ctx)
    assert rec.price_change_direction == "increase"
    assert rec.recommended_price_inr > ctx.current_price_inr


def test_inventory_surplus_decreases_price(engine):
    ctx = make_ctx(stock_level_ratio=3.5, demand_forecast_7d=900.0)
    rec = engine.recommend(ctx)
    assert rec.recommended_price_inr <= ctx.current_price_inr


def test_festival_increases_price(engine):
    ctx_no = make_ctx(is_festival=False, festival_intensity=0.0)
    ctx_yes = make_ctx(is_festival=True, festival_intensity=0.9, event_label="Diwali",
                       demand_forecast_7d=1800.0)
    rec_no  = engine.recommend(ctx_no)
    rec_yes = engine.recommend(ctx_yes)
    assert rec_yes.recommended_price_inr >= rec_no.recommended_price_inr


def test_guard_rail_caps_price(engine):
    ctx = make_ctx(
        demand_forecast_7d=9999.0,
        is_festival=True,
        festival_intensity=1.0,
        category_id="fmcg",
    )
    rec = engine.recommend(ctx)
    assert rec.recommended_price_inr <= ctx.base_price_inr * 1.40
    if rec.guardrail_applied:
        assert len(rec.guardrail_reason) > 0


def test_confidence_in_range(engine):
    ctx = make_ctx()
    rec = engine.recommend(ctx)
    assert 0.0 <= rec.confidence_score <= 1.0


def test_revenue_lift_is_float(engine):
    ctx = make_ctx()
    rec = engine.recommend(ctx)
    assert isinstance(rec.expected_revenue_lift_pct, float)


def test_breakdown_keys(engine):
    ctx = make_ctx()
    rec = engine.recommend(ctx)
    assert "demand_component" in rec.breakdown
    assert "inventory_component" in rec.breakdown
    assert "competitor_component" in rec.breakdown


# ── Elasticity estimation ──────────────────────────────────────────────────────

def test_estimate_elasticity_negative(engine):
    import numpy as np
    prices  = np.linspace(100, 200, 50)
    demands = 1000 - 3 * prices + np.random.default_rng(0).normal(0, 10, 50)
    ped = ElasticityPricingEngine.estimate_elasticity(
        pd.Series(prices), pd.Series(demands)
    )
    assert ped < 0  # demand falls as price rises


def test_estimate_elasticity_insufficient_data(engine):
    import pandas as pd
    ped = ElasticityPricingEngine.estimate_elasticity(
        pd.Series([100, 110]), pd.Series([900, 870])
    )
    assert ped == -1.0  # fallback default


import pandas as pd

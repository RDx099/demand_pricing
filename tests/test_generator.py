"""
tests/test_generator.py
========================
Unit tests for the synthetic demand data generator.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from synthetic.generator import SyntheticDemandGenerator


@pytest.fixture(scope="module")
def gen():
    return SyntheticDemandGenerator(seed=42)


# ── Basic API tests ────────────────────────────────────────────────────────────

def test_generate_returns_dataframe(gen):
    df = gen.generate("diwali", "Mumbai", "fmcg", year=2024, save=False)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 365


def test_required_columns_present(gen):
    df = gen.generate("diwali", "Mumbai", "fmcg", year=2024, save=False)
    required = [
        "date", "city", "category_id", "scenario_name",
        "base_demand", "synthetic_demand", "demand_multiplier",
        "base_price_inr", "dynamic_price_inr", "is_stockout",
        "static_revenue_inr", "dynamic_revenue_inr", "revenue_lift_pct",
    ]
    for col in required:
        assert col in df.columns, f"Missing column: {col}"


def test_demand_multiplier_positive(gen):
    df = gen.generate("diwali", "Mumbai", "fmcg", year=2024, save=False)
    assert (df["demand_multiplier"] > 0).all()


def test_synthetic_demand_non_negative(gen):
    df = gen.generate("monsoon_season", "Delhi", "fresh_produce", year=2024, save=False)
    assert (df["synthetic_demand"] >= 0).all()


def test_peak_demand_exceeds_baseline_for_festival(gen):
    df = gen.generate("diwali", "Mumbai", "electronics", year=2024, save=False)
    assert df["synthetic_demand"].max() > df["base_demand"].mean()


def test_ipl_scenario(gen):
    df = gen.generate("ipl_cricket_match", "Mumbai", "food_delivery", save=False)
    assert len(df) > 0
    assert df["scenario_name"].iloc[0] == "ipl_cricket_match"


# ── Validation tests ───────────────────────────────────────────────────────────

def test_invalid_scenario_raises(gen):
    with pytest.raises(ValueError, match="Unknown scenario"):
        gen.generate("nonexistent_event", "Mumbai", "fmcg", save=False)


def test_invalid_city_raises(gen):
    with pytest.raises(ValueError, match="Unknown city"):
        gen.generate("diwali", "Atlantis", "fmcg", save=False)


def test_invalid_category_raises(gen):
    with pytest.raises(ValueError, match="Unknown category"):
        gen.generate("diwali", "Mumbai", "unknown_cat", save=False)


# ── Intensity scaling tests ────────────────────────────────────────────────────

def test_intensity_increases_peak_multiplier(gen):
    df_low  = gen.generate("diwali", "Mumbai", "fmcg", intensity=0.5, save=False)
    df_high = gen.generate("diwali", "Mumbai", "fmcg", intensity=2.0, save=False)
    assert df_high["demand_multiplier"].max() > df_low["demand_multiplier"].max()


def test_intensity_zero_point_three_valid(gen):
    df = gen.generate("holi", "Delhi", "apparel", intensity=0.3, save=False)
    assert len(df) > 0


# ── Summary stats tests ────────────────────────────────────────────────────────

def test_summary_stats_keys(gen):
    df = gen.generate("ipl_cricket_match", "Delhi", "food_delivery", save=False)
    stats = gen.summary_stats(df)
    expected_keys = [
        "total_days", "mean_demand", "peak_demand", "peak_date",
        "total_static_rev_inr", "total_dynamic_rev_inr",
        "avg_revenue_lift_pct", "stockout_days",
    ]
    for k in expected_keys:
        assert k in stats, f"Missing stat key: {k}"


def test_dynamic_revenue_gte_or_lte_static(gen):
    """Dynamic revenue should differ from static (pricing engine is active)."""
    df = gen.generate("diwali", "Mumbai", "fmcg", year=2024, save=False)
    assert not (df["dynamic_revenue_inr"] == df["static_revenue_inr"]).all()


# ── City coverage tests ────────────────────────────────────────────────────────

@pytest.mark.parametrize("city", ["Mumbai", "Delhi", "Bangalore", "Kolkata"])
def test_all_major_cities(gen, city):
    df = gen.generate("diwali", city, "fmcg", save=False)
    assert df["city"].iloc[0] == city
    assert len(df) == 365

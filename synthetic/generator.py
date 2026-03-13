"""
synthetic/generator.py
======================
Synthetic demand data generator for Indian city-specific scenarios.
Uses statistical distributions (Negative Binomial for counts,
Truncated Normal for price variations) calibrated to real Indian market patterns.

Usage:
    python synthetic/generator.py --scenario diwali --city Mumbai --year 2024
    python synthetic/generator.py --scenario all --city all --year 2024
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from scipy import stats

# ── Setup ─────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("synthetic.generator")

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
SCENARIOS_PATH = ROOT / "synthetic" / "scenarios.json"
OUTPUT_DIR = ROOT / "data" / "synthetic"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_scenarios() -> dict:
    with open(SCENARIOS_PATH) as f:
        return json.load(f)


# ── Demand Curve Shapes ───────────────────────────────────────────────────────

def _bell_curve(days: np.ndarray, peak_day: int, sigma: float = 5.0) -> np.ndarray:
    """Gaussian bell curve centred on peak_day."""
    return np.exp(-0.5 * ((days - peak_day) / sigma) ** 2)


def _bell_with_tail(days: np.ndarray, peak_day: int,
                    sigma: float = 5.0, tail_decay: float = 0.15) -> np.ndarray:
    """Asymmetric bell with exponential right tail (post-festival decline)."""
    curve = _bell_curve(days, peak_day, sigma)
    tail_mask = days > peak_day
    tail = np.where(tail_mask, np.exp(-tail_decay * (days - peak_day)), 0)
    return np.clip(curve + 0.3 * tail, 0, 1)


def _sharp_spike(days: np.ndarray, peak_day: int, width: int = 2) -> np.ndarray:
    """Triangular spike for short events."""
    half = max(width, 1)
    dist = np.abs(days - peak_day)
    return np.clip(1 - dist / half, 0, 1)


def _plateau(days: np.ndarray, start: int, end: int,
             ramp_days: int = 3) -> np.ndarray:
    """Flat plateau with ramp up/down (for multi-day festivals)."""
    curve = np.zeros(len(days))
    for i, d in enumerate(days):
        if start <= d <= end:
            curve[i] = 1.0
        elif start - ramp_days <= d < start:
            curve[i] = (d - (start - ramp_days)) / ramp_days
        elif end < d <= end + ramp_days:
            curve[i] = 1 - (d - end) / ramp_days
    return curve


def _seasonal_step(days: np.ndarray, onset: int, end: int,
                   ramp_days: int = 7) -> np.ndarray:
    """Gradual ramp to plateau, then ramp down (monsoon)."""
    return _plateau(days, onset, end, ramp_days)


def _cliff_and_hangover(days: np.ndarray, start: int, end: int) -> np.ndarray:
    """Sale effect: sharp rise, flat peak, then demand hangover below baseline."""
    curve = np.zeros(len(days))
    for i, d in enumerate(days):
        if start <= d <= end:
            curve[i] = 1.0
        elif end < d <= end + 3:
            curve[i] = -0.3  # hangover — demand below normal
    return curve


def get_intensity_curve(shape: str, days: np.ndarray, scenario: dict, anchor: int) -> np.ndarray:
    """Dispatch to the right curve shape based on scenario config."""
    dur = scenario.get("duration", {})
    buildup = dur.get("buildup_days", 7)
    peak = dur.get("peak_days", 1)

    if shape == "bell":
        return _bell_curve(days, anchor, sigma=buildup / 2)
    elif shape == "bell_with_tail":
        return _bell_with_tail(days, anchor, sigma=buildup / 2)
    elif shape == "sharp_spike":
        return _sharp_spike(days, anchor, width=peak + 1)
    elif shape == "plateau":
        return _plateau(days, anchor - buildup, anchor + peak + dur.get("tail_days", 2))
    elif shape == "seasonal_step":
        return _seasonal_step(days, anchor, anchor + dur.get("peak_days", 90))
    elif shape == "cliff_and_hangover":
        return _cliff_and_hangover(days, anchor - buildup, anchor + peak)
    else:
        return _bell_curve(days, anchor, sigma=buildup / 2)


# ── Core Generator ────────────────────────────────────────────────────────────

class SyntheticDemandGenerator:
    """
    Generates synthetic daily demand and pricing data for Indian cities
    based on configured festival / event scenarios.
    """

    def __init__(self, seed: int = 42):
        self.cfg = load_config()
        self.scenarios_cfg = load_scenarios()
        self.rng = np.random.default_rng(seed)
        self.global_cfg = self.scenarios_cfg["global_settings"]
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        logger.info("SyntheticDemandGenerator initialised (seed=%d)", seed)

    # ── Baseline demand ───────────────────────────────────────────────────────

    def _baseline_demand(self, n_days: int, base: float, category_id: str) -> np.ndarray:
        """
        Generate a noisy but realistic baseline demand series.
        Uses weekly seasonality + small trend + Negative Binomial noise.
        """
        t = np.arange(n_days)

        # Weekly seasonality (weekends ~30% higher for retail)
        weekly = 1.0 + 0.15 * np.sin(2 * np.pi * t / 7) + 0.10 * np.cos(2 * np.pi * t / 7)

        # Mild upward trend (~5% annual growth)
        trend = 1.0 + 0.05 * t / 365

        # Annual seasonality (Q4 higher for retail)
        annual = 1.0 + 0.08 * np.sin(2 * np.pi * t / 365 - np.pi / 2)

        mu = base * weekly * trend * annual

        # Negative Binomial: mean=mu, overdispersion=r
        r = 1 / self.global_cfg["overdispersion"]  # shape parameter
        p = r / (r + mu)
        demand = self.rng.negative_binomial(r, p, n_days).astype(float)
        return np.clip(demand, 0, None)

    # ── Price variation ───────────────────────────────────────────────────────

    def _base_price_series(self, n_days: int, base_price: float) -> np.ndarray:
        """Truncated Normal daily price walk around base price."""
        std = base_price * self.global_cfg["price_variation_std"]
        changes = stats.truncnorm.rvs(
            -3, 3, loc=0, scale=std, size=n_days, random_state=int(self.rng.integers(1e6))
        )
        prices = base_price + np.cumsum(changes) * 0.1  # slow drift
        return np.clip(prices, base_price * 0.70, base_price * 1.40)

    # ── Scenario application ──────────────────────────────────────────────────

    def _apply_scenario(
        self,
        dates: pd.DatetimeIndex,
        baseline_demand: np.ndarray,
        base_prices: np.ndarray,
        scenario: dict,
        category_id: str,
        city: str,
        anchor_date: str,
        intensity: float = 1.0,
    ) -> pd.DataFrame:
        """
        Apply a scenario's demand multiplier curve to the baseline series.
        Returns a DataFrame with synthetic demand + pricing columns.
        """
        n = len(dates)
        days = np.arange(n)

        anchor_dt = pd.Timestamp(anchor_date)
        anchor_idx = np.searchsorted(dates, anchor_dt)

        # Get intensity curve
        curve = get_intensity_curve(
            scenario.get("curve_shape", "bell"), days, scenario, anchor_idx
        )

        # Category-level multiplier
        cat_cfg = scenario.get("category_effects", {}).get(category_id, {})
        base_mult = cat_cfg.get("multiplier", 1.0)
        price_pressure = cat_cfg.get("price_pressure", 0.0)

        # City modifier
        city_mod = scenario.get("city_multiplier_modifier", {}).get(city, 1.0)

        # Final demand multiplier (1.0 at off-peak, base_mult at peak)
        demand_multiplier = 1.0 + (base_mult - 1.0) * curve * intensity * city_mod

        # Clamp multiplier
        max_mult = self.global_cfg["max_price_increase_pct"] / 10
        demand_multiplier = np.clip(demand_multiplier, 0.1, max_mult)

        # Synthetic demand (Negative Binomial noise around multiplied baseline)
        mu_scenario = baseline_demand * demand_multiplier
        r = 1 / self.global_cfg["overdispersion"]
        p_arr = r / (r + mu_scenario)
        synthetic_demand = np.array([
            self.rng.negative_binomial(r, max(p, 1e-6))
            for p in p_arr
        ], dtype=int)

        # Dynamic price adjustment
        dynamic_price_multiplier = 1.0 + price_pressure * curve * intensity * city_mod
        dynamic_price_multiplier = np.clip(
            dynamic_price_multiplier,
            1 - abs(price_pressure),
            1 + self.global_cfg["max_price_increase_pct"] / 100,
        )
        dynamic_prices = base_prices * dynamic_price_multiplier

        # Revenue calculation
        static_revenue = synthetic_demand * base_prices
        dynamic_revenue = synthetic_demand * dynamic_prices

        df = pd.DataFrame({
            "date":                 dates,
            "city":                 city,
            "category_id":          category_id,
            "scenario_name":        scenario["id"],
            "base_demand":          baseline_demand,
            "synthetic_demand":     synthetic_demand,
            "demand_multiplier":    demand_multiplier,
            "scenario_intensity":   intensity,
            "base_price_inr":       base_prices,
            "dynamic_price_inr":    dynamic_prices,
            "price_adjustment_pct": (dynamic_price_multiplier - 1) * 100,
            "static_revenue_inr":   static_revenue,
            "dynamic_revenue_inr":  dynamic_revenue,
            "revenue_lift_pct":     (dynamic_revenue - static_revenue) / (static_revenue + 1e-9) * 100,
            "is_stockout":          synthetic_demand > (baseline_demand * 1.5),
        })
        return df

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        scenario_id: str,
        city: str,
        category_id: str,
        year: int = 2024,
        intensity: float = 1.0,
        anchor_date: Optional[str] = None,
        n_days: int = 365,
        base_demand: Optional[float] = None,
        base_price_inr: Optional[float] = None,
        save: bool = True,
    ) -> pd.DataFrame:
        """
        Generate a synthetic demand dataset for a given scenario, city, and category.

        Parameters
        ----------
        scenario_id   : ID from scenarios.json (e.g. "diwali")
        city          : City name (e.g. "Mumbai")
        category_id   : Category ID (e.g. "fmcg")
        year          : Simulation year
        intensity     : Multiplier on scenario effect (0.5=mild, 1.0=default, 2.0=extreme)
        anchor_date   : Override for festival peak date (YYYY-MM-DD)
        n_days        : Number of simulation days
        base_demand   : Override for baseline demand level
        base_price_inr: Override for base price in INR
        save          : Save output to data/synthetic/
        """
        # Load scenario config
        scenario_map = {s["id"]: s for s in self.scenarios_cfg["scenarios"]}
        if scenario_id not in scenario_map:
            raise ValueError(f"Unknown scenario '{scenario_id}'. "
                             f"Available: {list(scenario_map.keys())}")
        scenario = scenario_map[scenario_id]

        # Validate city
        all_cities = [c["name"] for tier in self.cfg["cities"].values() for c in tier]
        if city not in all_cities:
            raise ValueError(f"Unknown city '{city}'. Available: {all_cities}")

        # Validate category
        cat_ids = [c["id"] for c in self.cfg["product_categories"]]
        if category_id not in cat_ids:
            raise ValueError(f"Unknown category '{category_id}'. Available: {cat_ids}")

        # Date range
        start = pd.Timestamp(f"{year}-01-01")
        dates = pd.date_range(start, periods=n_days, freq="D")

        # Anchor date for the scenario
        if anchor_date is None:
            typical = scenario.get("typical_dates", {})
            anchor_date = typical.get(str(year)) or typical.get(str(year - 1))
            if anchor_date is None:
                # Default to middle of year for seasonal events
                anchor_date = f"{year}-07-01"
            logger.info("Using anchor date: %s", anchor_date)

        # Base demand and price from config
        cfg_base_demand = self.cfg["synthetic"]["default_base_demand"]
        cfg_base_price = self.cfg["synthetic"]["default_base_price_inr"]
        base_demand = base_demand or cfg_base_demand
        base_price_inr = base_price_inr or cfg_base_price

        # Generate series
        baseline = self._baseline_demand(n_days, base_demand, category_id)
        prices = self._base_price_series(n_days, base_price_inr)

        df = self._apply_scenario(
            dates, baseline, prices, scenario, category_id, city, anchor_date, intensity
        )

        logger.info(
            "Generated %d rows | scenario=%s city=%s category=%s year=%d",
            len(df), scenario_id, city, category_id, year,
        )

        if save:
            fname = f"{scenario_id}_{city.lower()}_{category_id}_{year}.parquet"
            out_path = OUTPUT_DIR / fname
            df.to_parquet(out_path, index=False)
            logger.info("Saved → %s", out_path)

        return df

    def generate_all(
        self,
        cities: Optional[list] = None,
        categories: Optional[list] = None,
        year: int = 2024,
    ) -> dict[str, pd.DataFrame]:
        """
        Generate all scenarios for all cities × categories.
        Returns dict keyed by '{scenario}_{city}_{category}'.
        """
        all_cities = cities or [c["name"] for tier in self.cfg["cities"].values() for c in tier]
        all_cats = categories or [c["id"] for c in self.cfg["product_categories"]]
        results = {}

        for scenario in self.scenarios_cfg["scenarios"]:
            sid = scenario["id"]
            applicable = scenario.get("applicable_cities", all_cities)
            for city in all_cities:
                if city not in applicable:
                    continue
                for cat in all_cats:
                    key = f"{sid}_{city}_{cat}"
                    try:
                        df = self.generate(
                            scenario_id=sid,
                            city=city,
                            category_id=cat,
                            year=year,
                            save=True,
                        )
                        results[key] = df
                    except Exception as e:
                        logger.warning("Skipped %s: %s", key, e)

        logger.info("Generated %d scenario datasets.", len(results))
        return results

    def summary_stats(self, df: pd.DataFrame) -> dict:
        """Return summary statistics for a generated scenario DataFrame."""
        peak_row = df.loc[df["synthetic_demand"].idxmax()]
        return {
            "total_days":           len(df),
            "mean_demand":          df["synthetic_demand"].mean().round(1),
            "peak_demand":          int(df["synthetic_demand"].max()),
            "peak_date":            str(peak_row["date"].date()),
            "peak_multiplier":      peak_row["demand_multiplier"].round(3),
            "total_static_rev_inr": df["static_revenue_inr"].sum().round(2),
            "total_dynamic_rev_inr":df["dynamic_revenue_inr"].sum().round(2),
            "avg_revenue_lift_pct": df["revenue_lift_pct"].mean().round(2),
            "stockout_days":        int(df["is_stockout"].sum()),
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Synthetic demand data generator")
    parser.add_argument("--scenario",  default="diwali",  help="Scenario ID or 'all'")
    parser.add_argument("--city",      default="Mumbai",  help="City name or 'all'")
    parser.add_argument("--category",  default="fmcg",    help="Category ID or 'all'")
    parser.add_argument("--year",      type=int, default=2024)
    parser.add_argument("--intensity", type=float, default=1.0)
    parser.add_argument("--anchor",    default=None, help="Override anchor date YYYY-MM-DD")
    parser.add_argument("--no-save",   action="store_true")
    args = parser.parse_args()

    gen = SyntheticDemandGenerator(seed=42)

    if args.scenario == "all" or args.city == "all" or args.category == "all":
        results = gen.generate_all(year=args.year)
        print(f"\n✅ Generated {len(results)} synthetic datasets in data/synthetic/")
    else:
        df = gen.generate(
            scenario_id=args.scenario,
            city=args.city,
            category_id=args.category,
            year=args.year,
            intensity=args.intensity,
            anchor_date=args.anchor,
            save=not args.no_save,
        )
        stats = gen.summary_stats(df)
        print("\n📊 Summary Statistics:")
        for k, v in stats.items():
            print(f"   {k:<30} {v}")

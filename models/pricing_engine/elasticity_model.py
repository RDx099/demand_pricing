"""
models/pricing_engine/elasticity_model.py
==========================================
Rule-based dynamic pricing engine using demand elasticity, inventory levels,
and competitor price signals. Designed for Indian retail and service markets.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("pricing.elasticity")
ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Data Structures ────────────────────────────────────────────────────────────

@dataclass
class PricingContext:
    """Snapshot of market conditions used to make a pricing decision."""
    city:                    str
    category_id:             str
    current_price_inr:       float
    base_price_inr:          float
    demand_forecast_7d:      float     # next-7-day average demand forecast
    demand_baseline_7d:      float     # average demand in calm periods
    stock_level_ratio:       float     # inventory / avg_weekly_demand
    competitor_price_index:  float     # competitor_price / our_base_price
    is_festival:             bool = False
    festival_intensity:      float = 0.0
    is_cricket_match:        bool = False
    rainfall_mm:             float = 0.0
    event_label:             str = ""


@dataclass
class PricingRecommendation:
    """Output from the pricing engine."""
    city:                       str
    category_id:                str
    current_price_inr:          float
    recommended_price_inr:      float
    price_change_pct:           float
    price_change_direction:     str   # "increase" | "decrease" | "hold"
    engine_type:                str
    trigger_event:              str
    confidence_score:           float
    expected_revenue_lift_pct:  float
    guardrail_applied:          bool = False
    guardrail_reason:           str = ""
    breakdown:                  Dict = field(default_factory=dict)


# ── Elasticity Pricing Engine ─────────────────────────────────────────────────

class ElasticityPricingEngine:
    """
    Rule-based dynamic pricing engine.

    Pricing formula:
    ----------------
    adjusted_price = base_price
        × (1 + alpha × demand_deviation)     ← demand pressure
        × (1 - beta  × inventory_surplus)    ← inventory pressure
        × (1 + gamma × competitor_premium)   ← competitive response

    All adjustments are bounded by category-level min/max price guards.
    """

    ENGINE_TYPE = "elasticity"

    def __init__(self, category_id: Optional[str] = None):
        self.cfg       = load_config()
        self.pcfg      = self.cfg["pricing"]["elasticity"]
        self.alpha     = self.pcfg["alpha"]
        self.beta      = self.pcfg["beta"]
        self.gamma     = self.pcfg["gamma"]
        self._cat_cfgs = {c["id"]: c for c in self.cfg["product_categories"]}
        self.category_id = category_id

    # ── Core Pricing Logic ────────────────────────────────────────────────────

    def _demand_component(self, ctx: PricingContext) -> float:
        """
        Positive when demand forecast > baseline → upward price pressure.
        Returns signed float; multiply by (1 + value) to get multiplier.
        """
        if ctx.demand_baseline_7d <= 0:
            return 0.0
        deviation = (ctx.demand_forecast_7d - ctx.demand_baseline_7d) / ctx.demand_baseline_7d
        return self.alpha * np.clip(deviation, -1.0, 3.0)

    def _inventory_component(self, ctx: PricingContext) -> float:
        """
        High stock → discount; low stock → premium.
        Returns signed float; subtract from price multiplier.
        """
        # stock_level_ratio > 1.5 → surplus; < 0.5 → scarcity
        surplus = ctx.stock_level_ratio - 1.0
        return self.beta * np.clip(surplus, -0.8, 2.0)

    def _competitor_component(self, ctx: PricingContext) -> float:
        """
        If competitors are priced higher → we can nudge up.
        Returns signed float; add to price multiplier.
        """
        # competitor_price_index > 1 → competitor is more expensive than us
        premium = ctx.competitor_price_index - 1.0
        return self.gamma * np.clip(premium, -0.5, 0.5)

    def _event_boost(self, ctx: PricingContext) -> float:
        """Additional festival/event multiplier on top of demand signal."""
        boost = 0.0
        if ctx.is_festival:
            boost += 0.05 * ctx.festival_intensity
        if ctx.is_cricket_match:
            boost += 0.04  # small transport/food surge during matches
        if ctx.rainfall_mm > 20:
            boost += 0.03  # rain → food delivery / umbrella surge
        return boost

    def recommend(self, ctx: PricingContext) -> PricingRecommendation:
        """
        Compute a pricing recommendation for the given market context.
        """
        cat = self._cat_cfgs.get(ctx.category_id, {})
        elasticity = cat.get("base_elasticity", -1.0)

        d_comp = self._demand_component(ctx)
        i_comp = self._inventory_component(ctx)
        c_comp = self._competitor_component(ctx)
        e_comp = self._event_boost(ctx)

        # Price multiplier
        multiplier = (1 + d_comp) * (1 - i_comp) * (1 + c_comp) * (1 + e_comp)

        # Apply elasticity attenuation: very elastic categories get smaller adjustments
        # e.g. electronics (ε=-1.4) → attenuate increase to avoid demand cliff
        if multiplier > 1.0 and elasticity < -1.0:
            excess = (multiplier - 1.0) * (1 / abs(elasticity))
            multiplier = 1.0 + excess

        raw_price = ctx.base_price_inr * multiplier

        # Guard rails
        guardrail_applied = False
        guardrail_reason  = ""

        min_p = ctx.base_price_inr * cat.get("min_price_pct", 0.80)
        max_p = ctx.base_price_inr * cat.get("max_price_pct", 1.30)

        # Global guard: max +25% increase
        global_max = ctx.current_price_inr * (1 + self.pcfg["max_price_increase_pct"] / 100)
        max_p = min(max_p, global_max)

        if raw_price < min_p:
            raw_price = min_p
            guardrail_applied = True
            guardrail_reason  = f"Minimum price floor ({cat.get('min_price_pct', 0.80)*100:.0f}% of base)"
        elif raw_price > max_p:
            raw_price = max_p
            guardrail_applied = True
            guardrail_reason  = f"Maximum price ceiling ({cat.get('max_price_pct', 1.30)*100:.0f}% of base)"

        change_pct = (raw_price - ctx.current_price_inr) / ctx.current_price_inr * 100
        direction  = "increase" if change_pct > 0.5 else ("decrease" if change_pct < -0.5 else "hold")

        # Expected revenue lift (simplified): demand × price × elasticity correction
        if direction == "increase":
            demand_adj = 1 + elasticity * (change_pct / 100)
            rev_lift   = (1 + change_pct / 100) * max(demand_adj, 0) - 1
        else:
            demand_adj = 1 + abs(elasticity) * (abs(change_pct) / 100)
            rev_lift   = (1 - abs(change_pct) / 100) * demand_adj - 1
        rev_lift_pct = round(rev_lift * 100, 2)

        # Confidence: lower when inventory is extreme or data is sparse
        confidence = 0.85
        if ctx.stock_level_ratio < 0.3 or ctx.stock_level_ratio > 3:
            confidence -= 0.10
        if ctx.demand_baseline_7d < 10:
            confidence -= 0.15
        confidence = max(0.30, min(1.0, confidence))

        # Trigger label
        triggers = []
        if ctx.is_festival:
            triggers.append(f"festival({ctx.event_label or 'event'})")
        if ctx.is_cricket_match:
            triggers.append("cricket_match")
        if ctx.rainfall_mm > 20:
            triggers.append("heavy_rain")
        if abs(d_comp) > 0.05:
            triggers.append(f"demand_{'surge' if d_comp > 0 else 'drop'}")
        if abs(i_comp) > 0.03:
            triggers.append(f"inventory_{'surplus' if i_comp > 0 else 'scarcity'}")
        trigger = ", ".join(triggers) or "baseline_adjustment"

        return PricingRecommendation(
            city=ctx.city,
            category_id=ctx.category_id,
            current_price_inr=round(ctx.current_price_inr, 2),
            recommended_price_inr=round(raw_price, 2),
            price_change_pct=round(change_pct, 3),
            price_change_direction=direction,
            engine_type=self.ENGINE_TYPE,
            trigger_event=trigger,
            confidence_score=round(confidence, 3),
            expected_revenue_lift_pct=rev_lift_pct,
            guardrail_applied=guardrail_applied,
            guardrail_reason=guardrail_reason,
            breakdown={
                "demand_component":     round(d_comp, 4),
                "inventory_component":  round(i_comp, 4),
                "competitor_component": round(c_comp, 4),
                "event_boost":          round(e_comp, 4),
                "raw_multiplier":       round(multiplier, 4),
            },
        )

    # ── Batch Recommendations ─────────────────────────────────────────────────

    def recommend_batch(self, ctx_df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply pricing recommendations to a DataFrame of PricingContext rows.
        ctx_df columns must match PricingContext fields.
        """
        recs = []
        for _, row in ctx_df.iterrows():
            ctx = PricingContext(**{k: row[k] for k in PricingContext.__dataclass_fields__
                                    if k in row})
            rec = self.recommend(ctx)
            recs.append(rec.__dict__)
        return pd.DataFrame(recs)

    # ── Elasticity Estimation from Historical Data ────────────────────────────

    @staticmethod
    def estimate_elasticity(
        price_series: pd.Series,
        demand_series: pd.Series,
        method: str = "log_log_ols",
    ) -> float:
        """
        Estimate price elasticity of demand from historical price-demand pairs.

        Methods:
        - log_log_ols: Simple log-log OLS regression (standard PED estimator)
        - arc:         Arc elasticity (midpoint method)
        """
        from sklearn.linear_model import LinearRegression

        df = pd.DataFrame({"price": price_series.values, "demand": demand_series.values})
        df = df.dropna()
        df = df[(df["price"] > 0) & (df["demand"] > 0)]

        if len(df) < 10:
            logger.warning("Too few data points for elasticity estimation (%d). Using -1.0.", len(df))
            return -1.0

        if method == "log_log_ols":
            X = np.log(df["price"]).values.reshape(-1, 1)
            y = np.log(df["demand"]).values
            reg = LinearRegression().fit(X, y)
            ped = float(reg.coef_[0])
        elif method == "arc":
            pct_chg_p = df["price"].pct_change().dropna()
            pct_chg_d = df["demand"].pct_change().dropna()
            ped = (pct_chg_d / pct_chg_p.replace(0, np.nan)).median()
        else:
            raise ValueError(f"Unknown method: {method}")

        ped = max(-5.0, min(5.0, ped))  # clamp to realistic range
        logger.info("Estimated elasticity: %.3f", ped)
        return round(ped, 4)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    engine = ElasticityPricingEngine()

    ctx = PricingContext(
        city="Mumbai",
        category_id="food_delivery",
        current_price_inr=250.0,
        base_price_inr=250.0,
        demand_forecast_7d=1850.0,
        demand_baseline_7d=1000.0,
        stock_level_ratio=0.6,
        competitor_price_index=1.08,
        is_festival=True,
        festival_intensity=0.85,
        is_cricket_match=True,
        rainfall_mm=0.0,
        event_label="Diwali",
    )

    rec = engine.recommend(ctx)
    print("\n📊 Pricing Recommendation:")
    print(f"   City / Category    : {rec.city} / {rec.category_id}")
    print(f"   Current Price (₹)  : {rec.current_price_inr}")
    print(f"   Recommended (₹)    : {rec.recommended_price_inr}")
    print(f"   Change             : {rec.price_change_pct:+.1f}% [{rec.price_change_direction}]")
    print(f"   Trigger            : {rec.trigger_event}")
    print(f"   Expected Rev Lift  : {rec.expected_revenue_lift_pct:+.1f}%")
    print(f"   Confidence         : {rec.confidence_score:.0%}")
    if rec.guardrail_applied:
        print(f"   ⚠️  Guard rail      : {rec.guardrail_reason}")
    print(f"\n   Breakdown: {rec.breakdown}")

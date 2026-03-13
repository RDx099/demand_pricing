# Data Dictionary
## Demand Prediction & Dynamic Pricing — Indian Cities

> **Version:** 1.0.0 | **Last Updated:** February 2026  
> This document describes all dataset fields used across raw, processed, and synthetic data layers.

---

## Table of Contents
1. [Core Demand Dataset](#1-core-demand-dataset)
2. [Price History Dataset](#2-price-history-dataset)
3. [Inventory Dataset](#3-inventory-dataset)
4. [Competitor Dataset](#4-competitor-dataset)
5. [Contextual Features Dataset](#5-contextual-features-dataset)
6. [Synthetic Scenario Dataset](#6-synthetic-scenario-dataset)
7. [Processed Feature Matrix](#7-processed-feature-matrix)
8. [Model Output Schema](#8-model-output-schema)
9. [Pricing Recommendation Schema](#9-pricing-recommendation-schema)
10. [Source Dataset Registry](#10-source-dataset-registry)

---

## 1. Core Demand Dataset
**File:** `data/processed/demand_{city}_{category}.parquet`  
**Granularity:** Daily, per city, per product category

| Field | Type | Unit | Range | Description |
|-------|------|------|-------|-------------|
| `date` | `date` | — | 2018-01-01 to present | Calendar date (ISO 8601) |
| `city` | `string` | — | See city list | Canonical city name (e.g., "Mumbai") |
| `state` | `string` | — | — | Indian state name |
| `category_id` | `string` | — | fmcg, electronics, apparel, food_delivery, transport, fresh_produce | Product category identifier |
| `category_name` | `string` | — | — | Human-readable category name |
| `demand` | `int64` | Units/orders | ≥ 0 | Actual demand count for the day |
| `demand_value_inr` | `float64` | INR | ≥ 0 | Total sales value in Indian Rupees |
| `transaction_count` | `int64` | Count | ≥ 0 | Number of individual transactions |
| `avg_basket_size` | `float64` | Units | ≥ 0 | Average items per transaction |
| `is_imputed` | `bool` | — | True/False | Whether demand was imputed (missing data) |
| `data_source` | `string` | — | — | Source dataset name (see Section 10) |

---

## 2. Price History Dataset
**File:** `data/processed/prices_{city}_{category}.parquet`  
**Granularity:** Daily, per city, per product category

| Field | Type | Unit | Range | Description |
|-------|------|------|-------|-------------|
| `date` | `date` | — | — | Calendar date |
| `city` | `string` | — | — | City name |
| `category_id` | `string` | — | — | Product category |
| `sku_id` | `string` | — | — | Product SKU identifier (or 'CATEGORY_AVG') |
| `base_price_inr` | `float64` | INR | > 0 | Reference/cost-based price |
| `listed_price_inr` | `float64` | INR | > 0 | Actual listed/selling price |
| `discounted_price_inr` | `float64` | INR | > 0 | Price after discount (equals listed if none) |
| `discount_pct` | `float64` | % | 0–100 | Discount percentage applied |
| `price_index` | `float64` | Ratio | > 0 | listed_price / base_price (1.0 = parity) |
| `margin_pct` | `float64` | % | — | (price - cost) / price × 100 |

---

## 3. Inventory Dataset
**File:** `data/processed/inventory_{city}_{category}.parquet`  
**Granularity:** Daily, per city, per product category

| Field | Type | Unit | Range | Description |
|-------|------|------|-------|-------------|
| `date` | `date` | — | — | Calendar date |
| `city` | `string` | — | — | City name |
| `category_id` | `string` | — | — | Product category |
| `stock_units` | `int64` | Units | ≥ 0 | Current inventory on hand |
| `stock_value_inr` | `float64` | INR | ≥ 0 | Total inventory value |
| `reorder_point` | `int64` | Units | ≥ 0 | Units at which reorder is triggered |
| `days_of_supply` | `float64` | Days | ≥ 0 | stock_units / avg_daily_demand |
| `stock_level_ratio` | `float64` | Ratio | 0–5 | stock_units / avg_weekly_demand |
| `stockout_flag` | `bool` | — | True/False | True if stock_units = 0 |
| `overstock_flag` | `bool` | — | True/False | True if stock_level_ratio > 3.0 |

---

## 4. Competitor Dataset
**File:** `data/processed/competitors_{city}_{category}.parquet`  
**Granularity:** Daily, per city, per product category

| Field | Type | Unit | Range | Description |
|-------|------|------|-------|-------------|
| `date` | `date` | — | — | Calendar date |
| `city` | `string` | — | — | City name |
| `category_id` | `string` | — | — | Product category |
| `competitor_id` | `string` | — | — | Anonymised competitor identifier (C1, C2, ...) |
| `competitor_price_inr` | `float64` | INR | > 0 | Competitor's observed price |
| `competitor_price_index` | `float64` | Ratio | > 0 | Competitor price / our base price (1.0 = parity) |
| `price_gap_pct` | `float64` | % | — | (our_price - competitor_price) / competitor_price × 100 |
| `market_avg_price_inr` | `float64` | INR | > 0 | Average across all competitors |
| `our_price_rank` | `int32` | Rank | 1–N | 1 = lowest price in market |
| `data_freshness_hours` | `int32` | Hours | 0–48 | Age of competitor data at time of capture |

---

## 5. Contextual Features Dataset
**File:** `data/processed/context_{city}.parquet`  
**Granularity:** Daily, per city

| Field | Type | Unit | Range | Description |
|-------|------|------|-------|-------------|
| `date` | `date` | — | — | Calendar date |
| `city` | `string` | — | — | City name |
| `day_of_week` | `int32` | — | 0–6 | 0=Monday, 6=Sunday |
| `day_of_week_sin` | `float64` | — | -1 to 1 | Cyclical encoding: sin(2π × dow / 7) |
| `day_of_week_cos` | `float64` | — | -1 to 1 | Cyclical encoding: cos(2π × dow / 7) |
| `week_of_year` | `int32` | — | 1–53 | ISO week number |
| `week_of_year_sin` | `float64` | — | -1 to 1 | Cyclical encoding: sin(2π × woy / 52) |
| `week_of_year_cos` | `float64` | — | -1 to 1 | Cyclical encoding: cos(2π × woy / 52) |
| `month` | `int32` | — | 1–12 | Calendar month |
| `quarter` | `int32` | — | 1–4 | Calendar quarter |
| `is_weekend` | `bool` | — | True/False | Saturday or Sunday |
| `is_public_holiday` | `bool` | — | True/False | National or state public holiday |
| `holiday_name` | `string` | — | — | Name of public holiday (null if none) |
| `is_festival` | `bool` | — | True/False | Within festival window (±2 days of festival) |
| `festival_name` | `string` | — | — | Diwali / Holi / Eid / Navratri / Onam / Durga Puja / Pongal / etc. |
| `days_to_festival` | `int32` | Days | -30 to 30 | Signed days relative to festival peak (negative = before) |
| `festival_intensity` | `float64` | Score | 0–1 | 0=none, 1=peak day; bell curve around festival date |
| `is_cricket_match` | `bool` | — | True/False | IPL or international match on this date |
| `cricket_venue_city` | `bool` | — | True/False | Match is hosted in this city |
| `cricket_team_popularity` | `float64` | Score | 0–1 | Local team fan base index for the match |
| `temperature_celsius` | `float64` | °C | 5–48 | Daily average temperature (IMD) |
| `rainfall_mm` | `float64` | mm | 0–300 | Daily total rainfall (IMD) |
| `is_monsoon` | `bool` | — | True/False | June–September monsoon season flag |
| `humidity_pct` | `float64` | % | 10–100 | Daily average relative humidity |
| `aqi` | `float64` | Index | 0–500 | Air Quality Index (CPCB) |
| `city_tier` | `int32` | — | 1–3 | 1=Delhi/Mumbai/Bangalore/Hyderabad, 2=Chennai/Kolkata/Pune, 3=others |

---

## 6. Synthetic Scenario Dataset
**File:** `data/synthetic/{scenario_name}_{city}_{year}.parquet`

| Field | Type | Unit | Description |
|-------|------|------|-------------|
| `date` | `date` | — | Calendar date |
| `city` | `string` | — | City name |
| `category_id` | `string` | — | Product category |
| `scenario_name` | `string` | — | Scenario identifier (e.g., "diwali_2024") |
| `base_demand` | `float64` | Units | Baseline demand without scenario effect |
| `synthetic_demand` | `int64` | Units | Demand with scenario multiplier applied |
| `demand_multiplier` | `float64` | Ratio | synthetic / base demand ratio |
| `scenario_intensity` | `float64` | 0–1 | User-set intensity (1.0 = default scenario) |
| `base_price_inr` | `float64` | INR | Price before dynamic adjustment |
| `dynamic_price_inr` | `float64` | INR | Price after dynamic pricing engine |
| `price_adjustment_pct` | `float64` | % | % change from base to dynamic price |
| `synthetic_revenue_inr` | `float64` | INR | synthetic_demand × dynamic_price_inr |
| `static_revenue_inr` | `float64` | INR | synthetic_demand × base_price_inr |
| `revenue_lift_pct` | `float64` | % | (synthetic - static) / static × 100 |
| `is_stockout` | `bool` | — | Whether demand exceeded available inventory |

---

## 7. Processed Feature Matrix
**File:** `data/processed/features_{city}_{category}.parquet`  
*Combined dataset fed into ML models (join of demand + context + price + inventory)*

| Field Group | Fields | Notes |
|-------------|--------|-------|
| **Target** | `demand`, `demand_log1p` | log1p transform for LSTM/LGBM |
| **Date features** | `day_of_week_sin/cos`, `week_of_year_sin/cos`, `month_sin/cos` | Cyclical encoding |
| **Festival** | `is_festival`, `festival_intensity`, `days_to_festival` | From contextual dataset |
| **Cricket** | `is_cricket_match`, `cricket_venue_city`, `cricket_team_popularity` | From contextual dataset |
| **Weather** | `temperature_celsius`, `rainfall_mm`, `is_monsoon`, `humidity_pct` | From IMD |
| **Price** | `price_index`, `competitor_price_index`, `price_gap_pct` | From price + competitor datasets |
| **Inventory** | `stock_level_ratio`, `days_of_supply`, `stockout_flag` | From inventory dataset |
| **Lagged demand** | `lag_1d`, `lag_2d`, `lag_3d`, `lag_7d`, `lag_14d`, `lag_30d` | Previous day demand |
| **Rolling stats** | `rolling_7d_mean`, `rolling_7d_std`, `rolling_14d_mean`, `rolling_30d_mean` | Moving averages |
| **YoY** | `yoy_demand_ratio` | demand / demand same week last year |

---

## 8. Model Output Schema
**File:** `data/processed/forecasts_{city}_{category}.parquet`

| Field | Type | Description |
|-------|------|-------------|
| `forecast_date` | `date` | Date the forecast was generated |
| `target_date` | `date` | Date being forecast |
| `horizon_days` | `int32` | Days ahead (1, 2, ..., 30) |
| `city` | `string` | City name |
| `category_id` | `string` | Product category |
| `model_name` | `string` | arima / prophet / lstm / xgboost / ensemble |
| `forecast_demand` | `float64` | Point forecast |
| `forecast_lower_90` | `float64` | 90% prediction interval lower bound |
| `forecast_upper_90` | `float64` | 90% prediction interval upper bound |
| `actual_demand` | `float64` | Actual (filled in after the date passes) |
| `mape` | `float64` | |actual - forecast| / actual × 100 |
| `rmse_contribution` | `float64` | (actual - forecast)² (for rolling RMSE calculation) |
| `mlflow_run_id` | `string` | MLflow run ID for model traceability |

---

## 9. Pricing Recommendation Schema
**File:** `data/processed/pricing_recommendations_{city}_{category}.parquet`

| Field | Type | Description |
|-------|------|-------------|
| `recommendation_ts` | `datetime` | Timestamp of recommendation (IST) |
| `city` | `string` | City name |
| `category_id` | `string` | Product category |
| `sku_id` | `string` | Product SKU (or CATEGORY_AVG) |
| `current_price_inr` | `float64` | Current listed price |
| `recommended_price_inr` | `float64` | Recommended new price |
| `price_change_pct` | `float64` | % change from current to recommended |
| `price_change_direction` | `string` | increase / decrease / hold |
| `engine_type` | `string` | elasticity / rl_agent / ensemble |
| `demand_forecast_7d` | `float64` | Demand forecast used in pricing decision |
| `stock_level_ratio` | `float64` | Inventory level at time of recommendation |
| `competitor_price_index` | `float64` | Competitor price relative to our base |
| `trigger_event` | `string` | Event triggering the change (festival, match, weather, etc.) |
| `confidence_score` | `float64` | 0–1 model confidence in the recommendation |
| `expected_revenue_lift_pct` | `float64` | Projected revenue uplift from this recommendation |
| `guardrail_applied` | `bool` | Whether a pricing guard rail clipped the recommendation |
| `guardrail_reason` | `string` | Reason if guard rail applied |

---

## 10. Source Dataset Registry

| Dataset | Source | URL | License | Update Frequency | Rows (est.) |
|---------|--------|-----|---------|-----------------|-------------|
| Delhivery Logistics Dataset | Kaggle | kaggle.com/datasets/delhivery | CC BY 4.0 | Static | ~150K |
| Flipkart Products Dataset | Kaggle | kaggle.com/flipkart-products | CC BY 4.0 | Static | ~20K |
| Amazon India Reviews | UCSD / Kaggle | cseweb.ucsd.edu/~jmcauley | Research | Static | ~5M |
| Retail Price Index | MOSPI | mospi.gov.in | Govt. Open | Monthly | ~10K |
| Consumer Price Index | MOSPI / data.gov.in | data.gov.in | Govt. Open | Monthly | ~5K |
| Delhi Metro Ridership | DMRC | data.gov.in | Govt. Open | Annual | ~10K |
| BEST Bus Ridership | MCGM | mcgm.gov.in | Govt. Open | Annual | ~8K |
| IMD Weather Data | India Met Dept | imd.gov.in | Govt. Open | Daily | ~1M |
| Indian Public Holidays | MoHFW | holidays.gov.in | Public Domain | Annual | ~30/yr |
| IPL & Cricket Schedule | ESPN Cricinfo | espncricinfo.com | Scrape/Public | Per season | ~70/yr |
| Google Trends India | Google | trends.google.com | CC BY-SA | Weekly | Varies |
| Census City Population | Registrar General | censusindia.gov.in | Govt. Open | Decennial | ~5K |

---

## Encoding Standards

| Field Type | Convention | Example |
|------------|-----------|---------|
| City names | Title Case, canonical | "Mumbai" (not "Bombay") |
| Dates | ISO 8601 | "2024-10-31" |
| Currency | INR float, 2 decimal places | 1499.99 |
| Percentages | Decimal (not fraction) | 12.5 (not 0.125) |
| Boolean flags | Python bool | True / False |
| Null/missing | pandas NA / NaN | pd.NA |
| String IDs | snake_case | "food_delivery" |
| Timestamps | UTC stored, IST displayed | "2024-10-31T18:30:00Z" |

---

*For questions about field definitions, contact the data team or raise a GitHub issue.*

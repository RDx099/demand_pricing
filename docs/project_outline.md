# Project Outline
## Demand Prediction & Dynamic Pricing for Local Markets in Indian Cities

> **Version:** 1.0.0 | **Date:** February 2026 | **Status:** Active Development

---

## 1. Executive Summary

This project builds an end-to-end machine learning platform for **demand forecasting** and **dynamic pricing** tailored specifically to Indian urban markets. The system ingests publicly available retail, e-commerce, transport, and FMCG data from Indian cities, augments it with culturally relevant signals (Diwali, IPL matches, monsoon season), and delivers actionable pricing recommendations via an interactive dashboard.

The platform addresses a critical gap: sophisticated pricing intelligence previously available only to large enterprises (Flipkart, Swiggy, Ola) is now accessible to local businesses — kirana stores, regional e-commerce sellers, urban transport operators, and FMCG distributors.

---

## 2. Objectives

| # | Objective | Success Metric |
|---|-----------|---------------|
| 1 | Predict product/service demand for Indian cities | MAPE < 15% on 7-day horizon |
| 2 | Implement dynamic pricing based on demand, inventory, and competition | Revenue lift > 8% vs. static pricing |
| 3 | Generate synthetic scenarios for testing and demo | 6+ Indian-specific scenarios covered |
| 4 | Deliver interactive dashboard for business users | All 5 pages functional on Streamlit |
| 5 | Ensure scalability to 8+ cities × 6 categories | Pipeline runs in < 30 min on CPU |

---

## 3. Scope

### In Scope
- **Cities:** Delhi, Mumbai, Bangalore, Chennai, Kolkata, Hyderabad, Pune, Ahmedabad
- **Categories:** FMCG, Electronics, Apparel, Food Delivery, Urban Transport, Fresh Produce
- **Forecasting models:** ARIMA/SARIMA, Facebook Prophet, Bidirectional LSTM, XGBoost/LightGBM, Ensemble
- **Pricing models:** Elasticity-based rule engine, PPO Reinforcement Learning agent
- **Synthetic scenarios:** Diwali, Holi, Eid, Navratri, Durga Puja, IPL cricket, Monsoon, New Year's Eve, Supply disruption, End-of-season sale
- **Dashboard:** 5-page Streamlit app with real/synthetic data toggle

### Out of Scope
- Real-time proprietary data feeds (Flipkart/Swiggy APIs)
- Segment-level pricing (demographic-based differentiation)
- Supply chain optimization (only demand signal provided to logistics teams)
- Hyperlocal (sub-city) demand modeling

---

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA LAYER                                  │
│  Public Datasets → Preprocessing → Feature Engineering         │
│  (MOSPI, IMD, DMRC, Kaggle, Census India)                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Processed Parquet Files
┌──────────────────────────▼──────────────────────────────────────┐
│                   SYNTHETIC DATA LAYER                          │
│  scenarios.json → generator.py → Scenario DataFrames           │
│  (Diwali / IPL / Monsoon / Supply Shock / Sale Events)         │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   FORECASTING LAYER                             │
│  ARIMA  │  Prophet  │  LSTM  │  XGBoost  │  Ensemble           │
│  ↓ Demand Forecast DataFrames + Confidence Intervals           │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Forecasts + Context
┌──────────────────────────▼──────────────────────────────────────┐
│                   PRICING ENGINE                                │
│  Elasticity Model (rule-based) │ RL PPO Agent                  │
│  ↓ PricingRecommendation objects                               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   DASHBOARD (Streamlit)                         │
│  Overview │ Forecast │ Pricing │ Scenarios │ Evaluation        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 5. Data Sources

| Dataset | Source | Key Fields | Use |
|---------|--------|-----------|-----|
| Delhivery Logistics | Kaggle | city, order_count, date | Demand proxy |
| MOSPI Retail Price Index | mospi.gov.in | commodity, city, price_index | Price normalization |
| Delhi Metro Ridership | data.gov.in | station, date, ridership | Transport demand |
| IMD Weather Data | imd.gov.in | city, date, rainfall_mm, temp | Contextual feature |
| Indian Public Holidays | MoHFW | date, holiday_name | Festival signals |
| IPL Schedule | ESPN Cricinfo | date, city, teams | Cricket event feature |
| Consumer Price Index | MOSPI | city, category, cpi | Inflation adjustment |

---

## 6. Methodology

### 6.1 Demand Forecasting

1. **Preprocessing:** Handle missing values (forward-fill ≤ 3 days, median otherwise), add cyclical date encodings, derive lag and rolling features.
2. **Model training:** Train city × category models independently. Use time-series cross-validation (walk-forward, 5+ folds).
3. **Ensemble:** Weighted blend of Prophet (0.35), LSTM (0.35), XGBoost (0.30).
4. **Evaluation:** MAPE, RMSE, MAE, and directional accuracy on held-out test set.

### 6.2 Dynamic Pricing

**Elasticity Engine (Rule-Based):**
```
price = base × (1 + α·demand_deviation)
              × (1 − β·inventory_surplus)
              × (1 + γ·competitor_premium)
              × (1 + event_boost)
```
Where α=0.15, β=0.08, γ=0.05 (tunable per category).

**RL Agent (PPO):**
- State: demand_forecast, current_price, competitor_price, stock_ratio, day_of_week, festival_intensity, cricket_flag, rainfall
- Action: discrete price change from −10% to +10% in 2% steps (11 actions)
- Reward: normalised revenue − stockout penalty − churn penalty
- Training: 1M timesteps per city-category on simulated market environment

### 6.3 Synthetic Data Generation

Events are parameterised in `synthetic/scenarios.json`. The generator:
1. Creates a realistic baseline using Negative Binomial distribution (handles overdispersion in retail counts)
2. Applies a scenario intensity curve (bell, sharp spike, plateau, or seasonal step)
3. Scales by city modifier and category effect multiplier
4. Adds price adjustment via Truncated Normal variation

---

## 7. Evaluation Framework

| Metric | Definition | Target |
|--------|-----------|--------|
| MAPE | Mean Absolute Percentage Error | < 15% (7-day), < 12% (ensemble) |
| RMSE | Root Mean Squared Error | Minimised per city-category |
| Directional Accuracy | % correct up/down predictions | > 75% |
| Revenue Lift | Dynamic vs. static pricing | > 8% over 30 days |
| Stockout Rate | % periods demand > stock | < 5% |
| Churn Proxy | Repeat purchase rate change | < 2% decline |
| PI Coverage | Actuals within 90% CI | 85–95% |

---

## 8. Technology Stack

| Layer | Technology |
|-------|-----------|
| Data Processing | pandas, polars, pyarrow |
| Statistical Models | statsmodels, pmdarima |
| ML Forecasting | prophet, tensorflow/keras, lightgbm |
| RL Pricing | stable-baselines3, gymnasium |
| Explainability | shap |
| Synthetic Data | scipy.stats, numpy |
| Visualization | plotly, folium |
| Dashboard | streamlit |
| Experiment Tracking | mlflow |
| Configuration | pyyaml |
| Testing | pytest |

---

## 9. Project Timeline

| Phase | Duration | Key Deliverables |
|-------|----------|-----------------|
| 1. Data & Infrastructure | Weeks 1–2 | Preprocessing pipeline, data_dictionary.md |
| 2. Baseline Models | Weeks 3–4 | ARIMA + Prophet trained, initial MAPE metrics |
| 3. Advanced Models | Weeks 5–7 | LSTM, XGBoost, ensemble with SHAP |
| 4. Pricing Engine | Weeks 6–8 | Elasticity model + RL agent |
| 5. Synthetic Layer | Weeks 7–8 | All 10 scenarios, visualizations |
| 6. Dashboard | Weeks 9–11 | 5-page Streamlit app deployed |
| 7. Testing & Docs | Weeks 11–12 | Full test suite, README, docs |

---

*For architecture diagram, see `docs/architecture_diagram.md`. For future work, see `docs/future_work.md`.*

# Demand Prediction & Dynamic Pricing for Indian Cities

> **ML-powered demand forecasting and dynamic pricing platform tailored to Indian urban markets**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF6B35)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🌟 Overview

This project provides an end-to-end platform to:

- **Predict demand** for products and services in 8+ Indian cities using ARIMA, Prophet, LSTM, and XGBoost
- **Recommend dynamic prices** based on demand elasticity, inventory levels, and competitor actions — via both rule-based and reinforcement learning engines
- **Simulate Indian market scenarios** including Diwali, IPL cricket nights, monsoon season, Holi, and supply disruptions
- **Visualize everything** through an interactive 5-page Streamlit dashboard

---

## 📁 Project Structure

```
demand_pricing_india/
├── data/
│   ├── raw/                    # Original datasets (download instructions below)
│   ├── processed/              # Cleaned, feature-engineered Parquet files
│   └── synthetic/              # Synthetically generated scenario datasets
│
├── models/
│   ├── demand_forecasting/
│   │   ├── arima_model.py      # ARIMA + Prophet forecasters
│   │   └── lstm_model.py       # BiLSTM + Ensemble forecasters
│   └── pricing_engine/
│       ├── elasticity_model.py # Rule-based elasticity pricing
│       └── reinforcement_pricing.py  # PPO RL pricing agent
│
├── synthetic/
│   ├── generator.py            # Synthetic demand data generator
│   ├── scenarios.json          # Indian city-specific event configs
│   └── visualization.py        # Scenario plot utilities
│
├── dashboard/
│   ├── app.py                  # Main Streamlit application
│   └── components/             # Modular UI panels
│       ├── forecast_panel.py
│       ├── pricing_panel.py
│       ├── scenario_panel.py
│       └── metrics_panel.py
│
├── docs/
│   ├── project_outline.md      # Full project methodology
│   ├── architecture_diagram.md # ASCII architecture diagram
│   └── future_work.md          # Limitations and roadmap
│
├── config.yaml                 # Central project configuration
├── data_dictionary.md          # All dataset field definitions
├── requirements.txt            # Python dependencies
├── run_pipeline.py             # End-to-end pipeline orchestration
└── README.md                   # This file
```

---

## 🚀 Quick Start

### 1. Clone and Setup Environment

```bash
git clone https://github.com/your-org/demand-pricing-india.git
cd demand-pricing-india

# Create virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

pip install -r requirements.txt
```

### 2. Run the Pipeline (Synthetic Data Mode — No Downloads Required)

```bash
# Generate synthetic data + train baseline models
python run_pipeline.py --stage synthetic

# Or run the full pipeline (includes RL training — slower)
python run_pipeline.py
```

### 3. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501 in your browser. Select **🔮 Synthetic Demo** in the sidebar to explore without real data.

---

## 📊 Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 **Overview** | City heatmap on India map + KPI cards (MAPE, revenue lift, stockout rate) |
| 📈 **Demand Forecast** | Interactive time-series with model selector, CI toggle, CSV export |
| 💰 **Dynamic Pricing** | Real-time recommendation card, price history chart, margin calculator |
| 🎭 **Scenario Simulator** | Select Diwali/IPL/Monsoon, adjust intensity slider, see demand + pricing adaptation |
| 📊 **Evaluation** | MAPE trend, model comparison bar chart, SHAP feature importance |

---

## 🧪 Using the Synthetic Data Generator

```python
from synthetic.generator import SyntheticDemandGenerator

gen = SyntheticDemandGenerator(seed=42)

# Generate Diwali scenario for Mumbai (fmcg), 2024
df = gen.generate(
    scenario_id="diwali",
    city="Mumbai",
    category_id="fmcg",
    year=2024,
    intensity=1.5,    # 1.5× the historical average event magnitude
    save=True,        # saves to data/synthetic/
)

print(gen.summary_stats(df))
```

**Available Scenarios:** `diwali`, `holi`, `eid_ul_fitr`, `navratri_garba`, `durga_puja`, `ipl_cricket_match`, `monsoon_season`, `new_year_eve`, `supply_disruption`, `end_of_season_sale`

---

## 🤖 Forecasting Models

```python
from models.demand_forecasting.arima_model import ARIMAForecaster, ProphetForecaster

# ARIMA
forecaster = ARIMAForecaster(city="Delhi", category_id="electronics")
forecaster.fit(demand_series)  # pd.Series with DatetimeIndex
forecast_df = forecaster.predict(n_periods=30, last_date=pd.Timestamp("2024-12-31"))
metrics = forecaster.evaluate(df, horizon=7)

# Prophet
prophet = ProphetForecaster(city="Delhi", category_id="electronics")
prophet.add_regressor("festival_intensity")
prophet.add_regressor("rainfall_mm")
prophet.fit(df)
forecast = prophet.predict(horizon_days=30)
```

---

## 💰 Pricing Engine

```python
from models.pricing_engine.elasticity_model import ElasticityPricingEngine, PricingContext

engine = ElasticityPricingEngine()

ctx = PricingContext(
    city="Mumbai",
    category_id="food_delivery",
    current_price_inr=250.0,
    base_price_inr=250.0,
    demand_forecast_7d=1850.0,
    demand_baseline_7d=1000.0,
    stock_level_ratio=0.7,
    competitor_price_index=1.08,
    is_festival=True,
    festival_intensity=0.9,
    is_cricket_match=True,
    event_label="Diwali + IPL",
)

rec = engine.recommend(ctx)
print(f"Recommended: ₹{rec.recommended_price_inr:.2f} ({rec.price_change_pct:+.1f}%)")
print(f"Expected revenue lift: {rec.expected_revenue_lift_pct:+.1f}%")
print(f"Trigger: {rec.trigger_event}")
```

---

## ⚙️ Configuration

All settings live in `config.yaml`. Key sections:

| Section | Description |
|---------|-------------|
| `cities` | Tier 1 / Tier 2 city list with lat/lon |
| `product_categories` | Category IDs with elasticity and price bounds |
| `models.arima` | ARIMA hyperparameter ranges |
| `models.prophet` | Prophet seasonality and changepoint settings |
| `models.lstm` | LSTM architecture, epochs, batch size |
| `pricing.elasticity` | α, β, γ coefficients and guard rail limits |
| `pricing.rl_agent` | PPO hyperparameters and reward weights |
| `synthetic` | Default base demand, distribution, seed |

---

## 🗃️ Adding Real Datasets

1. Download dataset to `data/raw/` (see `data_dictionary.md` Section 10 for URLs)
2. Write a preprocessing script in `scripts/` that outputs a Parquet file to `data/processed/demand_{city}_{category}.parquet`
3. The processed file must contain at minimum: `date`, `city`, `category_id`, `demand` columns
4. Switch the dashboard to **📂 Real Dataset** mode

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=models --cov=synthetic --cov-report=term-missing
```

---

## 📖 Documentation

| Document | Location |
|----------|----------|
| Data field definitions | `data_dictionary.md` |
| Project methodology | `docs/project_outline.md` |
| Architecture diagram | `docs/architecture_diagram.md` |
| Limitations & roadmap | `docs/future_work.md` |

---

## 🛣️ Pipeline CLI Reference

```bash
python run_pipeline.py --help

# Individual stages
python run_pipeline.py --stage setup        # create directories
python run_pipeline.py --stage synthetic    # generate synthetic data
python run_pipeline.py --stage train        # train forecasting models
python run_pipeline.py --stage evaluate     # evaluate + log to MLflow
python run_pipeline.py --stage rl           # train RL pricing agent

# Targeted run
python run_pipeline.py --city Mumbai --category fmcg --stage train

# Launch dashboard after pipeline
python run_pipeline.py --dashboard
```

---

## 🏙️ Supported Cities & Categories

**Cities:** Delhi · Mumbai · Bangalore · Chennai · Kolkata · Hyderabad · Pune · Ahmedabad

**Categories:** FMCG · Electronics · Apparel · Food Delivery · Urban Transport · Fresh Produce

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Add tests for new functionality
4. Submit a pull request with a clear description

For major changes (new cities, new model architectures, new scenarios), please open an issue first.

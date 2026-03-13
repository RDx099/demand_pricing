# Architecture Diagram
## Demand Prediction & Dynamic Pricing — Indian Cities

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                         DATA INGESTION LAYER                                ║
║                                                                              ║
║  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐    ║
║  │  Retail /   │  │  Transport  │  │   Weather   │  │  Festival /     │    ║
║  │  FMCG Data  │  │  Ridership  │  │  (IMD API)  │  │  Cricket Sched  │    ║
║  │  (Kaggle /  │  │  (DMRC /    │  │             │  │  (Public Cals / │    ║
║  │  data.gov)  │  │  BEST)      │  │  temp/rain  │  │  BCCI/ESPN)     │    ║
║  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └────────┬────────┘    ║
║         │                │                │                   │             ║
║         └────────────────┴────────────────┴───────────────────┘             ║
║                                      │                                       ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │ Raw CSVs → data/raw/
                                       ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                         PREPROCESSING LAYER                                 ║
║                                                                              ║
║  scripts/preprocess.py                                                       ║
║  ┌──────────────────────────────────────────────────────────────────────┐   ║
║  │ 1. Schema normalisation   4. Lag / rolling features                  │   ║
║  │ 2. Missing value handling 5. Cyclical date encoding                  │   ║
║  │ 3. Outlier capping        6. Festival / event flag join              │   ║
║  └──────────────────────────────────────────────────────────────────────┘   ║
║                                      │                                       ║
║                          data/processed/*.parquet                            ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │
                    ┌──────────────────┴──────────────────┐
                    │                                     │
                    ▼                                     ▼
╔═══════════════════════════════╗   ╔════════════════════════════════════════╗
║    SYNTHETIC DATA LAYER       ║   ║      DEMAND FORECASTING LAYER          ║
║                               ║   ║                                        ║
║  synthetic/scenarios.json     ║   ║  ┌──────────┐  ┌──────────────────┐   ║
║         │                     ║   ║  │  ARIMA / │  │    Facebook      │   ║
║         ▼                     ║   ║  │  SARIMA  │  │    Prophet       │   ║
║  synthetic/generator.py       ║   ║  │ (pmdarima│  │  (+ IN holidays) │   ║
║  ┌────────────────────────┐   ║   ║  └────┬─────┘  └───────┬──────────┘   ║
║  │ Negative Binomial      │   ║   ║       │                │              ║
║  │ demand distribution    │   ║   ║  ┌────┴─────┐  ┌───────┴──────────┐   ║
║  │ Scenario intensity     │   ║   ║  │  BiLSTM  │  │  XGBoost/LGBM   │   ║
║  │ curves (bell/spike/    │   ║   ║  │  (Keras) │  │  + Optuna HPO   │   ║
║  │  plateau/step)         │   ║   ║  └────┬─────┘  └───────┬──────────┘   ║
║  └────────────────────────┘   ║   ║       │                │              ║
║         │                     ║   ║       └───────┬────────┘              ║
║  data/synthetic/*.parquet     ║   ║               ▼                       ║
║                               ║   ║    Weighted Ensemble (0.35/0.35/0.30) ║
╚═══════════════════════════════╝   ║               │                       ║
              │                     ║    Forecast + 90% CI                  ║
              │                     ╚═══════════════╪════════════════════════╝
              └─────────────────────────────────────┘
                                                    │
                                                    ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                         PRICING ENGINE LAYER                                ║
║                                                                              ║
║  ┌─────────────────────────────┐   ┌──────────────────────────────────┐    ║
║  │   ELASTICITY MODEL          │   │    RL PRICING AGENT (PPO)        │    ║
║  │   (Rule-Based)              │   │    (stable-baselines3)           │    ║
║  │                             │   │                                  │    ║
║  │ price = base                │   │  State:  demand_fc, price,       │    ║
║  │   × (1 + α·demand_dev)      │   │          competitor, stock,      │    ║
║  │   × (1 − β·inv_surplus)     │   │          festival, cricket, rain │    ║
║  │   × (1 + γ·comp_premium)    │   │                                  │    ║
║  │   × (1 + event_boost)       │   │  Action: ΔPrice ∈ {-10%..+10%}  │    ║
║  │                             │   │  Reward: revenue − penalties     │    ║
║  │  ✓ Guard rails applied      │   │  Env:    IndianMarketEnv         │    ║
║  └──────────────┬──────────────┘   └───────────────┬──────────────────┘    ║
║                 └───────────────────┬───────────────┘                      ║
║                                     ▼                                       ║
║                       PricingRecommendation                                 ║
║                   (city, category, sku, price, reason)                      ║
╚══════════════════════════════════════╪══════════════════════════════════════╝
                                       │
╔══════════════════════════════════════╪══════════════════════════════════════╗
║                         DASHBOARD LAYER (Streamlit)                         ║
║                                                                              ║
║  ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌──────────┐ ║
║  │  Overview  │ │  Demand    │ │  Dynamic   │ │ Scenario   │ │ Metrics/ ║ ║
║  │            │ │  Forecast  │ │  Pricing   │ │ Simulator  │ │ Eval     │ ║
║  │ City map   │ │            │ │            │ │            │ │          │ ║
║  │ KPI cards  │ │ Time-series│ │ Rec card   │ │ Scenario   │ │ MAPE     │ ║
║  │ Category   │ │ Model sel. │ │ Price hist │ │ selector   │ │ Revenue  │ ║
║  │ demand bar │ │ CI toggle  │ │ Competitor │ │ Intensity  │ │ lift     │ ║
║  │            │ │ CSV export │ │ Margin calc│ │ slider     │ │ SHAP     │ ║
║  └────────────┘ └────────────┘ └────────────┘ └────────────┘ └──────────┘ ║
║                                                                              ║
║  Toggle: 📂 Real Dataset  ←→  🔮 Synthetic Demo                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

                              ┌─────────────────┐
                              │   MLflow Track. │
                              │  Run metrics,   │
                              │  params, models │
                              └─────────────────┘
```

---

## Component Data Flow

```
run_pipeline.py
     │
     ├─► stage_setup()          → mkdir data/, models/, logs/
     ├─► stage_synthetic()      → generator.py → data/synthetic/*.parquet
     ├─► stage_train()          → arima_model.py, lstm_model.py → models/artifacts/
     ├─► stage_evaluate()       → walk-forward CV → MLflow metrics
     ├─► stage_rl_train()       → reinforcement_pricing.py → models/artifacts/rl/
     └─► stage_export_scenarios()→ visualization.py → data/synthetic/plots/
```

## Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Time series CV | Walk-forward expanding window | Prevents data leakage |
| Demand distribution | Negative Binomial | Handles overdispersion in retail count data |
| Price action space | Discrete 11-action | Stable training; interpretable actions |
| Festival modeling | Explicit calendar + intensity curve | Better than learned patterns for sparse events |
| City separation | Train separate models per city | Captures local market heterogeneity |
| Ensemble weighting | Static (0.35/0.35/0.30) | Simple, interpretable; can be learned in v2 |

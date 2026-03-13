"""
run_pipeline.py
===============
End-to-end pipeline orchestration for the Demand Prediction & Dynamic Pricing project.
Runs all stages sequentially: data generation → model training → evaluation → export.

Usage:
    python run_pipeline.py                        # full pipeline
    python run_pipeline.py --stage synthetic      # only synthetic data
    python run_pipeline.py --stage train          # only model training
    python run_pipeline.py --stage evaluate       # only evaluation
    python run_pipeline.py --city Mumbai --category fmcg   # specific city/cat
    python run_pipeline.py --dashboard            # launch dashboard after pipeline
"""

import argparse
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ROOT / "logs" / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log",
                            mode="w") if (ROOT / "logs").exists() else logging.NullHandler(),
    ],
)
logger = logging.getLogger("pipeline")


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


# ── Stage Functions ────────────────────────────────────────────────────────────

def stage_setup():
    """Create all required directories."""
    logger.info("── Stage: Setup ──────────────────────────────")
    dirs = [
        "data/raw", "data/processed", "data/synthetic",
        "models/artifacts/arima", "models/artifacts/prophet",
        "models/artifacts/lstm", "models/artifacts/xgboost",
        "models/artifacts/rl_pricing",
        "logs", "mlruns",
    ]
    for d in dirs:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    logger.info("✅ Directory structure ready.")


def stage_synthetic(cities: list, categories: list, year: int = 2024):
    """Generate synthetic demand datasets for all configured scenarios."""
    logger.info("── Stage: Synthetic Data Generation ──────────")
    from synthetic.generator import SyntheticDemandGenerator

    gen = SyntheticDemandGenerator(seed=42)
    results = gen.generate_all(cities=cities, categories=categories, year=year)
    logger.info("✅ Generated %d synthetic datasets → data/synthetic/", len(results))
    return results


def stage_train(cities: list, categories: list):
    """Train all configured forecasting models."""
    logger.info("── Stage: Model Training ──────────────────────")
    cfg = load_config()
    trained = {}

    for city in cities:
        for cat in categories:
            key = f"{city}_{cat}"
            logger.info("Training models | city=%s category=%s", city, cat)

            try:
                # Load synthetic data as proxy for real data
                from synthetic.generator import SyntheticDemandGenerator
                gen = SyntheticDemandGenerator(seed=42)
                df  = gen.generate("diwali", city, cat, year=2023, save=False)
                df.rename(columns={"synthetic_demand": "demand"}, inplace=True)

                # ── ARIMA ────────────────────────────────────────────────────
                try:
                    from models.demand_forecasting.arima_model import ARIMAForecaster
                    arima = ARIMAForecaster(city=city, category_id=cat)
                    arima.fit(df.set_index("date")["demand"])
                    arima.save()
                    trained[f"arima_{key}"] = "✅"
                    logger.info("  ARIMA trained and saved.")
                except Exception as e:
                    logger.warning("  ARIMA training failed: %s", e)
                    trained[f"arima_{key}"] = f"❌ {e}"

                # ── Prophet ──────────────────────────────────────────────────
                try:
                    from models.demand_forecasting.arima_model import ProphetForecaster
                    prophet = ProphetForecaster(city=city, category_id=cat)
                    prophet.fit(df[["date", "demand"]])
                    prophet.save()
                    trained[f"prophet_{key}"] = "✅"
                    logger.info("  Prophet trained and saved.")
                except Exception as e:
                    logger.warning("  Prophet training failed: %s", e)
                    trained[f"prophet_{key}"] = f"❌ {e}"

                # ── LSTM (optional, compute-intensive) ───────────────────────
                if cfg.get("pipeline", {}).get("train_lstm", False):
                    try:
                        from models.demand_forecasting.lstm_model import LSTMForecaster
                        lstm = LSTMForecaster(city=city, category_id=cat)
                        lstm.fit(df)
                        lstm.save()
                        trained[f"lstm_{key}"] = "✅"
                    except Exception as e:
                        logger.warning("  LSTM training failed: %s", e)
                        trained[f"lstm_{key}"] = f"❌ {e}"

            except Exception as e:
                logger.error("Training failed for %s: %s", key, e)

    logger.info("✅ Training complete. Summary:")
    for k, v in trained.items():
        logger.info("  %-35s %s", k, v)
    return trained


def stage_evaluate(cities: list, categories: list):
    """Evaluate forecasting models and log metrics to MLflow."""
    logger.info("── Stage: Evaluation ─────────────────────────")
    all_metrics = {}

    for city in cities:
        for cat in categories:
            key = f"{city}_{cat}"
            logger.info("Evaluating | city=%s category=%s", city, cat)

            try:
                from synthetic.generator import SyntheticDemandGenerator
                from models.demand_forecasting.arima_model import ARIMAForecaster

                gen = SyntheticDemandGenerator(seed=99)
                df  = gen.generate("diwali", city, cat, year=2024, save=False)
                df.rename(columns={"synthetic_demand": "demand"}, inplace=True)

                arima   = ARIMAForecaster(city=city, category_id=cat)
                metrics = arima.evaluate(df[["date", "demand"]], horizon=7, n_splits=3)
                all_metrics[key] = metrics
                logger.info("  MAPE=%.2f%%  RMSE=%.2f  DirAcc=%.1f%%",
                            metrics.get("mape", 0),
                            metrics.get("rmse", 0),
                            metrics.get("directional_accuracy", 0))

            except Exception as e:
                logger.warning("Evaluation skipped for %s: %s", key, e)

    logger.info("✅ Evaluation complete.")
    return all_metrics


def stage_rl_train(cities: list, categories: list, timesteps: int = 50_000):
    """Train RL pricing agents for specified city-category pairs."""
    logger.info("── Stage: RL Pricing Agent Training ─────────")
    from models.pricing_engine.reinforcement_pricing import IndianMarketEnv, RLPricingAgent

    for city in cities:
        for cat in categories:
            logger.info("Training RL agent | city=%s category=%s steps=%d", city, cat, timesteps)
            try:
                env   = IndianMarketEnv(city=city, category_id=cat, episode_length=90)
                agent = RLPricingAgent(city=city, category_id=cat, env=env)
                agent.train(total_timesteps=timesteps)
                agent.save()
                metrics = agent.evaluate(n_episodes=5)
                logger.info("  RL metrics: %s", metrics)
            except Exception as e:
                logger.warning("  RL training failed for %s/%s: %s", city, cat, e)

    logger.info("✅ RL training complete.")


def stage_export_scenarios(cities: list, categories: list):
    """Export all scenario visualizations to data/synthetic/plots/."""
    logger.info("── Stage: Scenario Visualization Export ──────")
    from synthetic.generator import SyntheticDemandGenerator
    from synthetic.visualization import generate_all_plots

    gen = SyntheticDemandGenerator(seed=42)
    scenario_ids = ["diwali", "ipl_cricket_match", "monsoon_season"]

    for scenario_id in scenario_ids:
        for city in cities[:2]:           # limit for speed
            for cat in categories[:2]:
                try:
                    df = gen.generate(scenario_id, city, cat, year=2024, save=False)
                    generate_all_plots(df, output_dir="data/synthetic/plots")
                except Exception as e:
                    logger.warning("Plot export skipped %s/%s/%s: %s",
                                   scenario_id, city, cat, e)

    logger.info("✅ Scenario plots exported → data/synthetic/plots/")


def launch_dashboard():
    """Launch the Streamlit dashboard."""
    import subprocess
    logger.info("Launching Streamlit dashboard...")
    subprocess.Popen([
        sys.executable, "-m", "streamlit", "run",
        str(ROOT / "dashboard" / "app.py"),
        "--server.port", "8501",
        "--server.headless", "true",
    ])
    logger.info("Dashboard running at http://localhost:8501")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Demand Pricing India — Pipeline Runner")
    parser.add_argument("--stage", choices=["all", "setup", "synthetic", "train",
                                             "evaluate", "rl", "export"],
                        default="all")
    parser.add_argument("--city",       default=None, help="Single city override")
    parser.add_argument("--category",   default=None, help="Single category override")
    parser.add_argument("--year",       type=int, default=2024)
    parser.add_argument("--rl-steps",   type=int, default=50_000,
                        dest="rl_steps")
    parser.add_argument("--dashboard",  action="store_true",
                        help="Launch Streamlit dashboard after pipeline")
    return parser.parse_args()


def main():
    args   = parse_args()
    cfg    = load_config()
    t0     = time.time()

    # Resolve city / category lists
    all_cities = [c["name"] for tier in cfg["cities"].values() for c in tier]
    all_cats   = [c["id"] for c in cfg["product_categories"]]

    cities     = [args.city]     if args.city     else all_cities[:3]   # default: first 3
    categories = [args.category] if args.category else all_cats[:2]     # default: first 2

    logger.info("=" * 60)
    logger.info("Demand Pricing India — Pipeline v1.0.0")
    logger.info("Cities: %s  |  Categories: %s", cities, categories)
    logger.info("Stage:  %s  |  Year: %d", args.stage, args.year)
    logger.info("=" * 60)

    # ── Create log dir ────────────────────────────────────────────────────────
    (ROOT / "logs").mkdir(exist_ok=True)

    try:
        if args.stage in ("all", "setup"):
            stage_setup()

        if args.stage in ("all", "synthetic"):
            stage_synthetic(cities, categories, year=args.year)

        if args.stage in ("all", "train"):
            stage_train(cities, categories)

        if args.stage in ("all", "evaluate"):
            stage_evaluate(cities, categories)

        if args.stage in ("all", "rl"):
            stage_rl_train(cities, categories, timesteps=args.rl_steps)

        if args.stage in ("all", "export"):
            stage_export_scenarios(cities, categories)

    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.exception("Pipeline failed: %s", e)
        sys.exit(1)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("✅ Pipeline complete in %.1f seconds.", elapsed)
    logger.info("=" * 60)

    if args.dashboard:
        launch_dashboard()


if __name__ == "__main__":
    main()

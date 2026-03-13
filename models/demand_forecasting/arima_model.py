"""
models/demand_forecasting/arima_model.py
=========================================
ARIMA / SARIMA demand forecasting model with auto-hyperparameter tuning via pmdarima.
Supports city × category combinations and outputs forecast DataFrames compatible
with the standard model output schema defined in data_dictionary.md.
"""

import logging
import pickle
import warnings
from pathlib import Path
from typing import Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
import pmdarima as pm
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logger = logging.getLogger("models.arima")
ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Metrics ───────────────────────────────────────────────────────────────────

def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    mask = actual != 0
    return float(np.mean(np.abs((actual[mask] - forecast[mask]) / actual[mask])) * 100)


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(actual, forecast)))


def directional_accuracy(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual_dir  = np.diff(actual)  > 0
    forecast_dir = np.diff(forecast) > 0
    return float(np.mean(actual_dir == forecast_dir) * 100)


# ── ARIMA Model Class ─────────────────────────────────────────────────────────

class ARIMAForecaster:
    """
    Auto-ARIMA / SARIMA forecaster for daily demand time series.

    Workflow:
        1. fit(series)      — auto-searches ARIMA orders using AIC
        2. predict(n)       — returns n-step ahead forecast with CI
        3. evaluate(df)     — walk-forward validation on a DataFrame
        4. save / load      — persist fitted model to disk
    """

    MODEL_NAME = "arima"

    def __init__(
        self,
        city: str,
        category_id: str,
        seasonal: bool = True,
        m: int = 7,
    ):
        self.city        = city
        self.category_id = category_id
        self.seasonal    = seasonal
        self.m           = m
        self.model_      = None  # fitted pmdarima AutoARIMA object
        self.fitted_values_ = None
        self.cfg         = load_config()
        self.arima_cfg   = self.cfg["models"]["arima"]

        # MLflow
        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

    # ── Fitting ───────────────────────────────────────────────────────────────

    def fit(
        self,
        series: pd.Series,
        exog: Optional[pd.DataFrame] = None,
        log_to_mlflow: bool = True,
    ) -> "ARIMAForecaster":
        """
        Fit Auto-ARIMA on a univariate demand series (or with exogenous regressors).

        Parameters
        ----------
        series  : pd.Series with DatetimeIndex, values = daily demand
        exog    : Optional DataFrame of exogenous regressors (aligned to series)
        """
        logger.info(
            "Fitting Auto-ARIMA | city=%s category=%s seasonal=%s m=%d",
            self.city, self.category_id, self.seasonal, self.m,
        )

        # Apply log1p to stabilise variance
        y = np.log1p(series.values.astype(float))

        with mlflow.start_run(run_name=f"arima_{self.city}_{self.category_id}") as run:
            self.run_id_ = run.info.run_id

            self.model_ = pm.auto_arima(
                y,
                X=exog.values if exog is not None else None,
                start_p=1, start_q=1,
                max_p=self.arima_cfg["max_p"],
                max_q=self.arima_cfg["max_q"],
                max_d=self.arima_cfg["max_d"],
                seasonal=self.seasonal,
                m=self.m,
                information_criterion=self.arima_cfg["information_criterion"],
                trace=False,
                error_action="ignore",
                suppress_warnings=True,
                stepwise=True,
                n_jobs=self.arima_cfg["n_jobs"],
            )

            order    = self.model_.order
            s_order  = self.model_.seasonal_order
            aic      = self.model_.aic()
            self.fitted_values_ = np.expm1(self.model_.predict_in_sample())

            logger.info("Best order: ARIMA%s×%s  AIC=%.2f", order, s_order, aic)

            if log_to_mlflow:
                mlflow.log_params({
                    "city": self.city,
                    "category": self.category_id,
                    "order": str(order),
                    "seasonal_order": str(s_order),
                    "seasonal": self.seasonal,
                    "m": self.m,
                })
                mlflow.log_metric("train_aic", aic)

        return self

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict(
        self,
        n_periods: int,
        last_date: pd.Timestamp,
        exog_future: Optional[np.ndarray] = None,
        alpha: float = 0.10,
    ) -> pd.DataFrame:
        """
        Produce n-step ahead forecast with 90% prediction interval.

        Returns
        -------
        pd.DataFrame with columns: date, forecast_demand, lower_90, upper_90
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        fc, ci = self.model_.predict(
            n_periods=n_periods,
            X=exog_future,
            return_conf_int=True,
            alpha=alpha,
        )

        # Invert log1p
        fc_orig = np.expm1(fc)
        lo_orig = np.expm1(ci[:, 0])
        hi_orig = np.expm1(ci[:, 1])

        dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=n_periods, freq="D")

        return pd.DataFrame({
            "date":              dates,
            "city":              self.city,
            "category_id":       self.category_id,
            "model_name":        self.MODEL_NAME,
            "horizon_days":      np.arange(1, n_periods + 1),
            "forecast_demand":   np.clip(fc_orig, 0, None),
            "forecast_lower_90": np.clip(lo_orig, 0, None),
            "forecast_upper_90": np.clip(hi_orig, 0, None),
        })

    # ── Walk-Forward Validation ───────────────────────────────────────────────

    def evaluate(
        self,
        df: pd.DataFrame,
        horizon: int = 7,
        n_splits: int = 5,
        target_col: str = "demand",
        date_col: str = "date",
    ) -> dict:
        """
        Walk-forward cross-validation.
        Trains on expanding window, forecasts horizon days ahead.
        Returns dict of aggregated metrics.
        """
        logger.info("Running walk-forward CV | horizon=%d splits=%d", horizon, n_splits)

        series = df.set_index(date_col)[target_col].sort_index()
        n = len(series)
        test_size = n // (n_splits + 1)

        all_actuals, all_forecasts = [], []

        for split in range(n_splits):
            train_end = test_size * (split + 1)
            test_end  = min(train_end + horizon, n)

            train_series = series.iloc[:train_end]
            test_series  = series.iloc[train_end:test_end]

            if len(train_series) < 30 or len(test_series) == 0:
                continue

            y_train = np.log1p(train_series.values.astype(float))
            try:
                m = pm.auto_arima(
                    y_train,
                    seasonal=self.seasonal,
                    m=self.m,
                    trace=False,
                    error_action="ignore",
                    suppress_warnings=True,
                    stepwise=True,
                )
                fc, _ = m.predict(len(test_series), return_conf_int=True)
                fc_inv = np.expm1(fc)
                all_actuals.extend(test_series.values.tolist())
                all_forecasts.extend(fc_inv.tolist())
                logger.debug("Split %d/%d  MAPE=%.2f%%", split + 1, n_splits,
                             mape(test_series.values, fc_inv))
            except Exception as e:
                logger.warning("Split %d failed: %s", split + 1, e)

        if not all_actuals:
            return {}

        actual_arr   = np.array(all_actuals)
        forecast_arr = np.array(all_forecasts)

        metrics = {
            "mape":                 round(mape(actual_arr, forecast_arr), 4),
            "rmse":                 round(rmse(actual_arr, forecast_arr), 2),
            "mae":                  round(float(mean_absolute_error(actual_arr, forecast_arr)), 2),
            "directional_accuracy": round(directional_accuracy(actual_arr, forecast_arr), 2),
            "n_eval_points":        len(all_actuals),
        }
        logger.info("Evaluation results: %s", metrics)

        with mlflow.start_run(run_name=f"arima_eval_{self.city}_{self.category_id}"):
            mlflow.log_metrics(metrics)
            mlflow.log_params({"city": self.city, "category": self.category_id,
                               "horizon": horizon, "n_splits": n_splits})

        return metrics

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Optional[str] = None) -> str:
        if self.model_ is None:
            raise RuntimeError("No fitted model to save.")
        if path is None:
            artifact_dir = ROOT / self.cfg["data"]["model_artifacts_dir"] / "arima"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = str(artifact_dir / f"arima_{self.city}_{self.category_id}.pkl")
        with open(path, "wb") as f:
            pickle.dump({"model": self.model_, "city": self.city,
                         "category_id": self.category_id, "m": self.m}, f)
        logger.info("Model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: str) -> "ARIMAForecaster":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(city=data["city"], category_id=data["category_id"], m=data["m"])
        obj.model_ = data["model"]
        logger.info("Model loaded ← %s", path)
        return obj


# ── Prophet Model (bundled here for convenience) ──────────────────────────────

class ProphetForecaster:
    """
    Facebook Prophet forecaster with Indian holiday calendar and external regressors.
    """

    MODEL_NAME = "prophet"

    def __init__(self, city: str, category_id: str):
        from prophet import Prophet

        self.city        = city
        self.category_id = category_id
        self.cfg         = load_config()
        p_cfg            = self.cfg["models"]["prophet"]
        self._p_cfg      = p_cfg

        self.model_ = Prophet(
            changepoint_prior_scale=p_cfg["changepoint_prior_scale"],
            seasonality_prior_scale=p_cfg["seasonality_prior_scale"],
            holidays_prior_scale=p_cfg["holidays_prior_scale"],
            seasonality_mode=p_cfg["seasonality_mode"],
            weekly_seasonality=p_cfg["weekly_seasonality"],
            yearly_seasonality=p_cfg["yearly_seasonality"],
        )
        if p_cfg.get("add_country_holidays"):
            self.model_.add_country_holidays(country_name=p_cfg["add_country_holidays"])

        self._regressors: list[str] = []
        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

    def add_regressor(self, name: str, **kwargs):
        self.model_.add_regressor(name, **kwargs)
        self._regressors.append(name)
        return self

    def fit(self, df: pd.DataFrame, target_col: str = "demand",
            date_col: str = "date") -> "ProphetForecaster":
        """
        Fit Prophet on daily demand data.
        df must have at minimum: date (ds) and demand (y) columns.
        Any additional columns in self._regressors are used as extra regressors.
        """
        prophet_df = df[[date_col, target_col] + self._regressors].copy()
        prophet_df.rename(columns={date_col: "ds", target_col: "y"}, inplace=True)
        prophet_df["y"] = np.log1p(prophet_df["y"].astype(float))

        logger.info("Fitting Prophet | city=%s category=%s regressors=%s",
                    self.city, self.category_id, self._regressors)

        with mlflow.start_run(run_name=f"prophet_{self.city}_{self.category_id}") as run:
            self.run_id_ = run.info.run_id
            self.model_.fit(prophet_df)
            mlflow.log_params({
                "city": self.city,
                "category": self.category_id,
                "regressors": str(self._regressors),
                "seasonality_mode": self._p_cfg["seasonality_mode"],
            })
        return self

    def predict(self, horizon_days: int,
                future_regressors: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate horizon_days forecast."""
        if future_regressors is not None:
            future = future_regressors.rename(columns={"date": "ds"})
        else:
            future = self.model_.make_future_dataframe(periods=horizon_days)

        forecast = self.model_.predict(future)
        last_hist_date = self.model_.history["ds"].max()
        fc = forecast[forecast["ds"] > last_hist_date].copy()

        return pd.DataFrame({
            "date":              fc["ds"].dt.date,
            "city":              self.city,
            "category_id":       self.category_id,
            "model_name":        self.MODEL_NAME,
            "horizon_days":      np.arange(1, len(fc) + 1),
            "forecast_demand":   np.clip(np.expm1(fc["yhat"].values), 0, None),
            "forecast_lower_90": np.clip(np.expm1(fc["yhat_lower"].values), 0, None),
            "forecast_upper_90": np.clip(np.expm1(fc["yhat_upper"].values), 0, None),
        })

    def plot_components(self):
        """Return Prophet component figure."""
        if not hasattr(self, "model_") or self.model_ is None:
            raise RuntimeError("Model not fitted.")
        future = self.model_.make_future_dataframe(periods=30)
        fc = self.model_.predict(future)
        return self.model_.plot_components(fc)

    def save(self, path: Optional[str] = None) -> str:
        import json
        from prophet.serialize import model_to_json
        if path is None:
            artifact_dir = ROOT / self.cfg["data"]["model_artifacts_dir"] / "prophet"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = str(artifact_dir / f"prophet_{self.city}_{self.category_id}.json")
        with open(path, "w") as f:
            f.write(model_to_json(self.model_))
        logger.info("Prophet model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: str, city: str, category_id: str) -> "ProphetForecaster":
        from prophet.serialize import model_from_json
        obj = cls(city=city, category_id=category_id)
        with open(path) as f:
            obj.model_ = model_from_json(f.read())
        logger.info("Prophet model loaded ← %s", path)
        return obj


# ── CLI Demo ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    from synthetic.generator import SyntheticDemandGenerator

    print("=== ARIMA Forecaster Demo ===")
    gen = SyntheticDemandGenerator(seed=42)
    df  = gen.generate("diwali", "Mumbai", "fmcg", year=2023, save=False)
    df.rename(columns={"synthetic_demand": "demand"}, inplace=True)

    arima = ARIMAForecaster(city="Mumbai", category_id="fmcg")
    arima.fit(df[["date", "demand"]].set_index("date")["demand"])
    fc = arima.predict(n_periods=30, last_date=df["date"].max())
    print(fc.head())

    metrics = arima.evaluate(df[["date", "demand"]], horizon=7)
    print("\nEvaluation:", metrics)

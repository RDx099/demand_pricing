"""
models/demand_forecasting/lstm_model.py
========================================
Bidirectional LSTM forecasting model for multi-variate demand prediction.
Handles feature scaling, sequence construction, and multi-step horizon output.
"""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import mlflow
import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("models.lstm")
ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT / "config.yaml"

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Feature list used by LSTM ──────────────────────────────────────────────────
LSTM_FEATURES = [
    "demand_log1p",
    "day_of_week_sin", "day_of_week_cos",
    "week_of_year_sin", "week_of_year_cos",
    "is_festival", "festival_intensity",
    "is_cricket_match",
    "temperature_celsius", "rainfall_mm",
    "price_index", "stock_level_ratio",
    "lag_7d", "lag_14d",
    "rolling_7d_mean",
]


def _add_lag_features(df: pd.DataFrame, target: str = "demand") -> pd.DataFrame:
    """Add lag and rolling features to the feature DataFrame."""
    df = df.copy()
    df["demand_log1p"] = np.log1p(df[target].astype(float))
    for lag in [1, 2, 3, 7, 14, 30]:
        df[f"lag_{lag}d"] = df["demand_log1p"].shift(lag)
    df["rolling_7d_mean"] = df["demand_log1p"].rolling(7).mean()
    df["rolling_7d_std"]  = df["demand_log1p"].rolling(7).std()
    df = df.dropna()
    return df


def _cyclical(series: pd.Series, period: int) -> Tuple[pd.Series, pd.Series]:
    s = np.sin(2 * np.pi * series / period)
    c = np.cos(2 * np.pi * series / period)
    return pd.Series(s, index=series.index), pd.Series(c, index=series.index)


def _build_sequences(
    data: np.ndarray,
    lookback: int,
    horizon: int,
    target_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a 2-D feature matrix into (X, y) sequences for LSTM training.
    X shape: (samples, lookback, n_features)
    y shape: (samples, horizon)
    """
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i : i + lookback])
        y.append(data[i + lookback : i + lookback + horizon, target_idx])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


class LSTMForecaster:
    """
    Bidirectional LSTM demand forecaster.

    Usage
    -----
    forecaster = LSTMForecaster("Mumbai", "fmcg")
    forecaster.fit(df)
    preds = forecaster.predict(df_recent)
    """

    MODEL_NAME = "lstm"

    def __init__(self, city: str, category_id: str, features: Optional[List[str]] = None):
        self.city        = city
        self.category_id = category_id
        self.features    = features or LSTM_FEATURES
        self.cfg         = load_config()
        self.lstm_cfg    = self.cfg["models"]["lstm"]
        self.model_      = None
        self.scaler_X_   = None
        self.scaler_y_   = None

        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

    # ── Pre-processing ────────────────────────────────────────────────────────

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add required features and fill gaps."""
        df = df.copy().sort_values("date")

        if "demand_log1p" not in df.columns:
            df = _add_lag_features(df, target="demand")

        # Cyclical date features
        if "day_of_week_sin" not in df.columns:
            dow = pd.to_datetime(df["date"]).dt.dayofweek
            df["day_of_week_sin"], df["day_of_week_cos"] = _cyclical(dow, 7)
        if "week_of_year_sin" not in df.columns:
            woy = pd.to_datetime(df["date"]).dt.isocalendar().week.astype(int)
            df["week_of_year_sin"], df["week_of_year_cos"] = _cyclical(woy, 52)

        # Fill optional features with zeros if absent
        for col in self.features:
            if col not in df.columns:
                df[col] = 0.0

        return df

    def _scale(self, X: np.ndarray, y: np.ndarray,
               fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        from sklearn.preprocessing import MinMaxScaler
        if fit:
            self.scaler_X_ = MinMaxScaler()
            self.scaler_y_ = MinMaxScaler()
            n, t, f = X.shape
            X_scaled = self.scaler_X_.fit_transform(X.reshape(-1, f)).reshape(n, t, f)
            y_scaled = self.scaler_y_.fit_transform(y)
        else:
            n, t, f = X.shape
            X_scaled = self.scaler_X_.transform(X.reshape(-1, f)).reshape(n, t, f)
            y_scaled = self.scaler_y_.transform(y)
        return X_scaled, y_scaled

    # ── Model Architecture ────────────────────────────────────────────────────

    def _build_model(self, n_features: int) -> "tf.keras.Model":
        import tensorflow as tf
        from tensorflow.keras import layers, models

        lc = self.lstm_cfg
        inp = layers.Input(shape=(lc["lookback_days"], n_features))
        x   = layers.Bidirectional(layers.LSTM(lc["units"][0], return_sequences=True))(inp)
        x   = layers.Dropout(lc["dropout"])(x)
        x   = layers.Bidirectional(layers.LSTM(lc["units"][1], return_sequences=False))(x)
        x   = layers.Dropout(lc["dropout"])(x)
        x   = layers.Dense(32, activation="relu")(x)
        out = layers.Dense(lc["forecast_days"])(x)

        model = models.Model(inp, out)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lc["learning_rate"]),
            loss="huber",
            metrics=["mae"],
        )
        return model

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "demand",
        val_split: float = 0.15,
    ) -> "LSTMForecaster":
        import tensorflow as tf

        lc    = self.lstm_cfg
        df    = self._prepare(df)
        feat  = df[self.features].values
        n     = len(feat)

        X, y = _build_sequences(feat, lc["lookback_days"], lc["forecast_days"], target_idx=0)

        # Train/val split (time-aware)
        split = int(len(X) * (1 - val_split))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        X_train_s, y_train_s = self._scale(X_train, y_train, fit=True)
        X_val_s,   y_val_s   = self._scale(X_val,   y_val,   fit=False)

        self.model_ = self._build_model(len(self.features))

        logger.info(
            "Training LSTM | city=%s category=%s shapes: X=%s y=%s",
            self.city, self.category_id, X_train_s.shape, y_train_s.shape,
        )

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=lc["patience"], restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        ]

        with mlflow.start_run(run_name=f"lstm_{self.city}_{self.category_id}") as run:
            self.run_id_ = run.info.run_id
            hist = self.model_.fit(
                X_train_s, y_train_s,
                validation_data=(X_val_s, y_val_s),
                epochs=lc["epochs"],
                batch_size=lc["batch_size"],
                callbacks=callbacks,
                verbose=0,
            )
            best_val_loss = min(hist.history["val_loss"])
            best_val_mae  = min(hist.history["val_mae"])
            mlflow.log_params({
                "city": self.city, "category": self.category_id,
                "lookback": lc["lookback_days"], "horizon": lc["forecast_days"],
                "units": lc["units"], "dropout": lc["dropout"],
            })
            mlflow.log_metrics({
                "best_val_loss": best_val_loss,
                "best_val_mae":  best_val_mae,
                "epochs_trained": len(hist.history["loss"]),
            })
            logger.info("Training complete. val_loss=%.4f val_mae=%.4f",
                        best_val_loss, best_val_mae)

        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(
        self,
        df_recent: pd.DataFrame,
        last_date: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """
        Produce a forecast using the last `lookback_days` rows of df_recent.
        """
        if self.model_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        lc   = self.lstm_cfg
        df   = self._prepare(df_recent)
        tail = df[self.features].values[-lc["lookback_days"]:]

        if len(tail) < lc["lookback_days"]:
            raise ValueError(
                f"Need at least {lc['lookback_days']} rows; got {len(tail)}"
            )

        X = tail.reshape(1, lc["lookback_days"], len(self.features)).astype(np.float32)
        n, t, f = X.shape
        X_scaled = self.scaler_X_.transform(X.reshape(-1, f)).reshape(n, t, f)

        y_scaled = self.model_.predict(X_scaled, verbose=0)
        y_pred   = self.scaler_y_.inverse_transform(y_scaled)[0]
        demand   = np.expm1(np.clip(y_pred, 0, None))

        if last_date is None:
            last_date = pd.Timestamp(df["date"].max())

        dates = pd.date_range(last_date + pd.Timedelta(days=1),
                              periods=lc["forecast_days"], freq="D")

        return pd.DataFrame({
            "date":              dates,
            "city":              self.city,
            "category_id":       self.category_id,
            "model_name":        self.MODEL_NAME,
            "horizon_days":      np.arange(1, lc["forecast_days"] + 1),
            "forecast_demand":   demand,
            "forecast_lower_90": demand * 0.85,
            "forecast_upper_90": demand * 1.15,
        })

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Optional[str] = None) -> str:
        import pickle
        if self.model_ is None:
            raise RuntimeError("No fitted model to save.")
        if path is None:
            artifact_dir = ROOT / self.cfg["data"]["model_artifacts_dir"] / "lstm"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            path = str(artifact_dir / f"lstm_{self.city}_{self.category_id}")
        self.model_.save(path + ".keras")
        with open(path + "_scalers.pkl", "wb") as f:
            import pickle as pkl
            pkl.dump({"scaler_X": self.scaler_X_, "scaler_y": self.scaler_y_,
                      "features": self.features}, f)
        logger.info("LSTM model saved → %s", path)
        return path

    @classmethod
    def load(cls, path: str, city: str, category_id: str) -> "LSTMForecaster":
        import pickle
        from tensorflow import keras
        obj = cls(city=city, category_id=category_id)
        obj.model_ = keras.models.load_model(path + ".keras")
        with open(path + "_scalers.pkl", "rb") as f:
            data = pickle.load(f)
        obj.scaler_X_ = data["scaler_X"]
        obj.scaler_y_ = data["scaler_y"]
        obj.features  = data["features"]
        logger.info("LSTM model loaded ← %s", path)
        return obj


# ── Ensemble Helper (XGBoost + Prophet + LSTM) ────────────────────────────────

class EnsembleForecaster:
    """
    Weighted ensemble combining ARIMA, Prophet, and LSTM forecast outputs.
    Takes pre-computed forecast DataFrames and blends them.
    """

    MODEL_NAME = "ensemble"

    def __init__(self, city: str, category_id: str):
        self.city        = city
        self.category_id = category_id
        cfg = load_config()
        w = cfg["models"]["ensemble"]["weights"]
        self.weights = w

    def combine(self, forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Parameters
        ----------
        forecasts : dict mapping model_name → forecast DataFrame
                    (all must cover the same dates and have forecast_demand column)
        """
        base = None
        for name, df in forecasts.items():
            if base is None:
                base = df.copy()
                base["forecast_demand"]   = 0.0
                base["forecast_lower_90"] = 0.0
                base["forecast_upper_90"] = 0.0

            w = self.weights.get(name, 1 / len(forecasts))
            base["forecast_demand"]   += w * df["forecast_demand"].values
            base["forecast_lower_90"] += w * df["forecast_lower_90"].values
            base["forecast_upper_90"] += w * df["forecast_upper_90"].values

        base["model_name"] = self.MODEL_NAME
        return base

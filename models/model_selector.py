"""
Model Selector
Trains all models on a state's data, evaluates on validation set,
and selects the best model by MAPE. Returns predictions and comparison table.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings("ignore")

from models.arima_model import ARIMAModel
from models.prophet_model import ProphetModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel
from utils.data_preprocessing import compute_metrics


VAL_WEEKS = 8  # Validation window (same as forecast horizon)
FORECAST_HORIZON = 8


class ForecastingPipeline:
    """
    Orchestrates training, evaluation, and selection of the best forecasting model
    for a single state. Exposes final 8-week forecast using the winner.
    """

    def __init__(self, state: str):
        self.state = state
        self.best_model_name = None
        self.best_model = None
        self.results_table = None
        self._fitted_models = {}
        self._val_metrics = {}

    def run(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
    ) -> "ForecastingPipeline":
        """
        Train all models, evaluate on val_df, select best, refit on full data.
        """
        # Extract state-level series
        state_train = train_df[train_df["State"] == self.state].copy().sort_values("Date")
        state_val = val_df[val_df["State"] == self.state].copy().sort_values("Date")
        full_df = pd.concat([state_train, state_val]).sort_values("Date")

        train_series = state_train.set_index("Date")["Total"]
        val_actual = state_val["Total"].values
        full_series = full_df.set_index("Date")["Total"]

        models_to_train = [
            ("SARIMA", ARIMAModel(seasonal=True)),
            ("Prophet", ProphetModel()),
            ("XGBoost", XGBoostModel()),
            ("LSTM", LSTMModel(seq_len=12, epochs=60)),
        ]

        metrics_list = []

        for model_name, model in models_to_train:
            try:
                print(f"  [{self.state}] Training {model_name}...")

                if model_name == "XGBoost":
                    model.fit(state_train)
                    val_pred = model.predict_in_sample(VAL_WEEKS)
                    # Align lengths
                    min_len = min(len(val_actual), len(val_pred))
                    metrics = compute_metrics(val_actual[-min_len:], val_pred[-min_len:])
                else:
                    model.fit(train_series)
                    val_pred = model.predict(VAL_WEEKS)
                    min_len = min(len(val_actual), len(val_pred))
                    metrics = compute_metrics(val_actual[-min_len:], val_pred[-min_len:])

                self._fitted_models[model_name] = model
                self._val_metrics[model_name] = metrics
                metrics_list.append({"Model": model_name, **metrics})
                print(f"    MAPE={metrics['MAPE']:.2f}%  RMSE={metrics['RMSE']:,.0f}")

            except Exception as e:
                print(f"  [{self.state}] {model_name} failed: {e}")
                metrics_list.append({"Model": model_name, "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan})

        self.results_table = pd.DataFrame(metrics_list)

        # Select best model by MAPE
        valid = self.results_table.dropna(subset=["MAPE"])
        if len(valid) == 0:
            raise RuntimeError(f"All models failed for state: {self.state}")

        best_row = valid.loc[valid["MAPE"].idxmin()]
        self.best_model_name = best_row["Model"]
        self.best_model = self._fitted_models[self.best_model_name]

        print(f"  [{self.state}] Best model: {self.best_model_name} (MAPE={best_row['MAPE']:.2f}%)")

        # Refit best model on full data for final forecast
        print(f"  [{self.state}] Refitting {self.best_model_name} on full data...")
        if self.best_model_name == "XGBoost":
            self.best_model.fit(full_df)
        else:
            self.best_model.fit(full_series)

        return self

    def forecast(self, steps: int = FORECAST_HORIZON) -> np.ndarray:
        """Return the final forecast for `steps` weeks ahead."""
        return self.best_model.predict(steps)

    def forecast_with_dates(
        self, last_date: pd.Timestamp, steps: int = FORECAST_HORIZON
    ) -> pd.DataFrame:
        """Return forecast as a DataFrame with future dates."""
        preds = self.forecast(steps)
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(weeks=1), periods=steps, freq="W"
        )
        return pd.DataFrame({
            "State": self.state,
            "Date": future_dates,
            "Forecasted_Sales": np.round(preds, 2),
            "Best_Model": self.best_model_name,
        })

    def get_comparison_table(self) -> pd.DataFrame:
        """Return validation metrics for all models."""
        return self.results_table.copy()

"""
Facebook Prophet Forecasting Model
Handles seasonality, trend, and holiday effects automatically.
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from typing import Dict, Any
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)


class ProphetModel:
    """
    Prophet-based forecaster with weekly + yearly seasonality and US holidays.
    """

    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = True):
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.model = None
        self._last_train_date = None

    def _build_model(self) -> Prophet:
        model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10,
        )
        model.add_country_holidays(country_name="US")
        return model

    def fit(self, series: pd.Series) -> "ProphetModel":
        """
        Fit Prophet on a pandas Series with DatetimeIndex.
        Converts to Prophet's required ds/y DataFrame format.
        """
        df = pd.DataFrame({"ds": series.index, "y": series.values})
        self.model = self._build_model()
        self.model.fit(df)
        self._last_train_date = series.index[-1]
        self._train_df = df
        return self

    def predict(self, steps: int) -> np.ndarray:
        """Forecast `steps` weeks ahead."""
        future = self.model.make_future_dataframe(periods=steps, freq="W")
        forecast = self.model.predict(future)
        # Return only the future predictions (not in-sample)
        future_preds = forecast.tail(steps)["yhat"].values
        return np.maximum(future_preds, 0)  # clip negatives

    def predict_in_sample(self, n: int) -> np.ndarray:
        """Get last n in-sample fitted values for validation."""
        forecast = self.model.predict(self._train_df)
        return np.maximum(forecast["yhat"].values[-n:], 0)

    @property
    def name(self) -> str:
        return "Prophet"

    def get_params(self) -> Dict[str, Any]:
        return {
            "yearly_seasonality": self.yearly_seasonality,
            "weekly_seasonality": self.weekly_seasonality,
            "holidays": "US Federal",
        }

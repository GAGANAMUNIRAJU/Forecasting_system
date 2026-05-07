"""
ARIMA / SARIMA Forecasting Model
Automatically selects best (p,d,q)(P,D,Q,s) parameters using AIC.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from itertools import product
from typing import Dict, Any, List
import warnings
warnings.filterwarnings("ignore")


class ARIMAModel:
    """
    ARIMA/SARIMA forecaster with auto parameter selection.
    Fits seasonal model with weekly seasonality (s=52).
    """

    def __init__(self, seasonal: bool = True, m: int = 52):
        self.seasonal = seasonal
        self.m = m          # seasonal period (52 = weekly annual seasonality)
        self.model = None
        self.fitted = None
        self.best_params = None

    def _select_params(self, series: pd.Series) -> tuple:
        """
        Grid search over small ARIMA/SARIMA parameter space.
        Returns best (p,d,q) or (p,d,q)(P,D,Q,s) by AIC.
        """
        best_aic = np.inf
        best_params = (1, 1, 1)

        p_range = [0, 1, 2]
        d_range = [0, 1]
        q_range = [0, 1, 2]

        for p, d, q in product(p_range, d_range, q_range):
            try:
                if self.seasonal:
                    model = SARIMAX(
                        series,
                        order=(p, d, q),
                        seasonal_order=(1, 0, 1, self.m),
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                else:
                    model = ARIMA(series, order=(p, d, q))
                result = model.fit(disp=False)
                if result.aic < best_aic:
                    best_aic = result.aic
                    best_params = (p, d, q)
            except Exception:
                continue

        return best_params

    def fit(self, series: pd.Series) -> "ARIMAModel":
        """Fit SARIMA model on the provided series."""
        self.best_params = self._select_params(series)
        p, d, q = self.best_params

        if self.seasonal:
            self.model = SARIMAX(
                series,
                order=(p, d, q),
                seasonal_order=(1, 0, 1, self.m),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
        else:
            self.model = ARIMA(series, order=(p, d, q))

        self.fitted = self.model.fit(disp=False)
        return self

    def predict(self, steps: int) -> np.ndarray:
        """Forecast `steps` periods ahead."""
        forecast = self.fitted.forecast(steps=steps)
        return np.array(forecast)

    def predict_in_sample(self, n: int) -> np.ndarray:
        """Get last n in-sample predictions for validation."""
        pred = self.fitted.fittedvalues
        return np.array(pred[-n:])

    @property
    def name(self) -> str:
        return "SARIMA" if self.seasonal else "ARIMA"

    def get_params(self) -> Dict[str, Any]:
        return {"order": self.best_params, "seasonal": self.seasonal, "m": self.m}

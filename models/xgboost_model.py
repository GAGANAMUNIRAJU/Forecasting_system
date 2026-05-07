"""
XGBoost Forecasting Model
Uses engineered lag, rolling, and calendar features for recursive forecasting.
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List
import warnings
warnings.filterwarnings("ignore")


FEATURE_COLS = [
    "lag_1", "lag_4", "lag_8", "lag_12",
    "rolling_mean_4", "rolling_std_4",
    "rolling_mean_8", "rolling_std_8",
    "week_of_year", "month", "quarter",
    "day_of_week", "holiday_flag", "trend",
]


class XGBoostModel:
    """
    XGBoost-based forecaster using recursive multi-step prediction.
    Features include lag values, rolling stats, and calendar variables.
    """

    def __init__(self, n_estimators: int = 300, max_depth: int = 4,
                 learning_rate: float = 0.05):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
        self.scaler = StandardScaler()
        self._history = None
        self._last_trend = None

    def fit(self, train_df: pd.DataFrame) -> "XGBoostModel":
        """
        Fit XGBoost on pre-engineered feature DataFrame.
        `train_df` must contain FEATURE_COLS and 'Total'.
        """
        df = train_df.dropna(subset=FEATURE_COLS).copy()
        X = df[FEATURE_COLS].values
        y = df["Total"].values

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

        # Store history for recursive forecasting
        self._history = train_df.copy()
        return self

    def predict(self, steps: int) -> np.ndarray:
        """
        Recursively forecast `steps` weeks ahead.
        Each step uses the predicted value as the next lag.
        """
        history = self._history.copy().reset_index(drop=True)
        predictions = []
        last_date = history["Date"].max()

        for i in range(steps):
            next_date = last_date + pd.Timedelta(weeks=1)
            last_row = history.iloc[-1].copy()

            # Build next feature row
            feat = _build_next_features(history, next_date, last_row["trend"] + 1)
            X = np.array([[feat[c] for c in FEATURE_COLS]])
            X_scaled = self.scaler.transform(X)
            pred = float(self.model.predict(X_scaled)[0])
            predictions.append(max(pred, 0))

            # Append predicted row to history for next iteration
            new_row = pd.Series({
                "Date": next_date,
                "Total": pred,
                "lag_1": pred,
                "lag_4": history["Total"].iloc[-3] if len(history) >= 4 else pred,
                "lag_8": history["Total"].iloc[-7] if len(history) >= 8 else pred,
                "lag_12": history["Total"].iloc[-11] if len(history) >= 12 else pred,
                "rolling_mean_4": history["Total"].iloc[-3:].mean(),
                "rolling_std_4": history["Total"].iloc[-3:].std() if len(history) >= 4 else 0,
                "rolling_mean_8": history["Total"].iloc[-7:].mean(),
                "rolling_std_8": history["Total"].iloc[-7:].std() if len(history) >= 8 else 0,
                "week_of_year": next_date.isocalendar()[1],
                "month": next_date.month,
                "quarter": next_date.quarter,
                "day_of_week": next_date.dayofweek,
                "holiday_flag": int(_is_near_holiday(next_date)),
                "trend": last_row["trend"] + 1,
            })
            history = pd.concat([history, new_row.to_frame().T], ignore_index=True)
            last_date = next_date

        return np.array(predictions)

    def predict_in_sample(self, n: int) -> np.ndarray:
        """Get last n in-sample predictions."""
        df = self._history.dropna(subset=FEATURE_COLS).copy()
        X = self.scaler.transform(df[FEATURE_COLS].values)
        preds = self.model.predict(X)
        return np.maximum(preds[-n:], 0)

    def feature_importances(self) -> Dict[str, float]:
        return dict(zip(FEATURE_COLS, self.model.feature_importances_))

    @property
    def name(self) -> str:
        return "XGBoost"

    def get_params(self) -> Dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "features": FEATURE_COLS,
        }


def _build_next_features(history: pd.DataFrame, next_date: pd.Timestamp, trend: int) -> Dict:
    totals = history["Total"].values
    return {
        "lag_1": totals[-1],
        "lag_4": totals[-4] if len(totals) >= 4 else totals[-1],
        "lag_8": totals[-8] if len(totals) >= 8 else totals[-1],
        "lag_12": totals[-12] if len(totals) >= 12 else totals[-1],
        "rolling_mean_4": np.mean(totals[-4:]),
        "rolling_std_4": np.std(totals[-4:]) if len(totals) >= 4 else 0,
        "rolling_mean_8": np.mean(totals[-8:]),
        "rolling_std_8": np.std(totals[-8:]) if len(totals) >= 8 else 0,
        "week_of_year": next_date.isocalendar()[1],
        "month": next_date.month,
        "quarter": next_date.quarter,
        "day_of_week": next_date.dayofweek,
        "holiday_flag": int(_is_near_holiday(next_date)),
        "trend": trend,
    }


def _is_near_holiday(date: pd.Timestamp) -> bool:
    year = date.year
    holidays = [
        pd.Timestamp(f"{year}-01-01"),
        pd.Timestamp(f"{year}-07-04"),
        pd.Timestamp(f"{year}-11-11"),
        pd.Timestamp(f"{year}-12-25"),
    ]
    return any(abs((date - h).days) <= 7 for h in holidays)

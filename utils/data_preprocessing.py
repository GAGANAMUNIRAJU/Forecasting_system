"""
Data Preprocessing Module
Handles loading, cleaning, and feature engineering for the forecasting system.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings("ignore")


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load raw CSV data and perform cleaning:
    - Parse mixed date formats
    - Clean numeric columns
    - Handle missing dates/values
    - Sort by state + date
    """
    df = pd.read_csv(filepath)

    # Clean Total column: remove commas and whitespace
    df["Total"] = df["Total"].astype(str).str.replace(",", "").str.strip()
    df["Total"] = pd.to_numeric(df["Total"], errors="coerce")

    # Parse mixed date formats (some M/D/YYYY, some DD-MM-YYYY)
    df["Date"] = pd.to_datetime(df["Date"], format="mixed", dayfirst=True)

    # Drop rows with null Total or Date
    df = df.dropna(subset=["Total", "Date"])

    # Sort by State and Date
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)

    return df


def fill_missing_dates(df: pd.DataFrame, freq: str = "W-SUN") -> pd.DataFrame:
    """
    For each state, ensure a complete date index with no gaps.
    Missing sales values are forward-filled then backward-filled.
    """
    states = df["State"].unique()
    all_dates = pd.date_range(df["Date"].min(), df["Date"].max(), freq=freq)
    filled_dfs = []

    for state in states:
        state_df = df[df["State"] == state].set_index("Date")
        state_df = state_df.reindex(all_dates)
        state_df["State"] = state
        state_df["Category"] = state_df["Category"].ffill().bfill()
        state_df["Total"] = state_df["Total"].interpolate(method="linear").ffill().bfill()
        state_df.index.name = "Date"
        filled_dfs.append(state_df.reset_index())

    return pd.concat(filled_dfs).sort_values(["State", "Date"]).reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create time-series features required by the assignment:
    - Lag features: t-1, t-7, t-30 (in weeks: lag1, lag7, lag30 weeks back)
      Note: data is weekly, so lag-1 = 1 week ago, lag-4 ≈ 1 month ago
    - Rolling mean and std (4-week, 8-week windows)
    - Calendar: week_of_year, month, quarter, day_of_week
    - Holiday flag (US federal holidays proximity)
    - Trend index
    """
    dfs = []
    for state, grp in df.groupby("State"):
        grp = grp.sort_values("Date").copy()

        # Lag features (weekly data: 1 week, 4 weeks ≈ monthly, 8 weeks)
        grp["lag_1"] = grp["Total"].shift(1)
        grp["lag_4"] = grp["Total"].shift(4)   # ~1 month
        grp["lag_8"] = grp["Total"].shift(8)   # ~2 months
        grp["lag_12"] = grp["Total"].shift(12) # ~3 months (approx lag-30 days in business context)

        # Rolling statistics
        grp["rolling_mean_4"] = grp["Total"].shift(1).rolling(window=4).mean()
        grp["rolling_std_4"] = grp["Total"].shift(1).rolling(window=4).std()
        grp["rolling_mean_8"] = grp["Total"].shift(1).rolling(window=8).mean()
        grp["rolling_std_8"] = grp["Total"].shift(1).rolling(window=8).std()

        # Calendar features
        grp["week_of_year"] = grp["Date"].dt.isocalendar().week.astype(int)
        grp["month"] = grp["Date"].dt.month
        grp["quarter"] = grp["Date"].dt.quarter
        grp["day_of_week"] = grp["Date"].dt.dayofweek
        grp["year"] = grp["Date"].dt.year

        # Holiday flag: weeks containing US federal holidays
        grp["holiday_flag"] = grp["Date"].apply(_is_near_holiday).astype(int)

        # Trend index
        grp["trend"] = np.arange(len(grp))

        dfs.append(grp)

    result = pd.concat(dfs).sort_values(["State", "Date"]).reset_index(drop=True)
    return result


def _is_near_holiday(date: pd.Timestamp) -> bool:
    """Check if date falls within a week of a US federal holiday."""
    year = date.year
    holidays = [
        pd.Timestamp(f"{year}-01-01"),  # New Year
        pd.Timestamp(f"{year}-07-04"),  # Independence Day
        pd.Timestamp(f"{year}-11-11"),  # Veterans Day
        pd.Timestamp(f"{year}-12-25"),  # Christmas
        # Thanksgiving: 4th Thursday of November
        _nth_weekday(year, 11, 3, 4),
        # Memorial Day: last Monday of May
        _last_weekday(year, 5, 0),
        # Labor Day: first Monday of September
        _nth_weekday(year, 9, 0, 1),
    ]
    return any(abs((date - h).days) <= 7 for h in holidays)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """Get the nth occurrence of a weekday in a given month."""
    first = pd.Timestamp(year, month, 1)
    day_diff = (weekday - first.dayofweek) % 7
    return first + pd.Timedelta(days=day_diff + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    """Get the last occurrence of a weekday in a given month."""
    last = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(1)
    day_diff = (last.dayofweek - weekday) % 7
    return last - pd.Timedelta(days=day_diff)


def train_val_split(
    df: pd.DataFrame, val_weeks: int = 16
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Time-series aware train/validation split.
    Last `val_weeks` weeks per state go to validation.
    No leakage: validation set is strictly after train set.
    """
    train_dfs, val_dfs = [], []
    for state, grp in df.groupby("State"):
        grp = grp.sort_values("Date")
        train_dfs.append(grp.iloc[:-val_weeks])
        val_dfs.append(grp.iloc[-val_weeks:])
    return pd.concat(train_dfs).reset_index(drop=True), pd.concat(val_dfs).reset_index(drop=True)


def get_state_series(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Extract and return a single state's time series, indexed by Date."""
    return df[df["State"] == state].set_index("Date").sort_index()


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and MAPE."""
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-8))) * 100
    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 4)}

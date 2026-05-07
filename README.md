# End-to-End Time Series Forecasting System

## Overview

A production-ready forecasting service that trains **4 forecasting algorithms**, automatically selects the best model per state, and serves predictions via a **REST API**. Built for weekly beverage sales data across 43 US states (2019–2023).

---

## Project Structure

```
forecasting_system/
├── data/
│   └── sales_data.csv               # Input dataset
├── models/
│   ├── arima_model.py               # ARIMA / SARIMA model
│   ├── prophet_model.py             # Facebook Prophet model
│   ├── xgboost_model.py             # XGBoost with lag features
│   ├── lstm_model.py                # LSTM deep learning model
│   └── model_selector.py            # Training + auto-selection pipeline
├── utils/
│   └── data_preprocessing.py        # Data cleaning & feature engineering
├── api/
│   └── app.py                       # FastAPI REST API
├── outputs/                         # Generated after training
│   ├── forecasts_8weeks.csv         # Final 8-week forecasts per state
│   ├── model_comparison.csv         # Validation metrics (MAE, RMSE, MAPE)
│   └── best_model_per_state.csv     # Winning model per state
├── saved_models/                    # Serialized pipelines
│   ├── pipelines.pkl                # Fitted model objects
│   └── metadata.json               # Training metadata
├── train.py                         # Main training script
├── run_api.py                       # API server launcher
└── requirements.txt
```

---

## Setup & Installation

```bash
# Clone / navigate to project root
cd forecasting_system

# Install dependencies
pip install -r requirements.txt

# Train models (all 43 states)
python train.py

# Optional: train specific states only
python train.py --states California Texas Florida

# Start the API
python run_api.py
```

API will be available at: **http://localhost:8000**  
Interactive docs (Swagger UI): **http://localhost:8000/docs**

---

## Dataset

| Field    | Description                               |
|----------|-------------------------------------------|
| State    | US state name (43 states)                 |
| Date     | Week ending date (weekly frequency)       |
| Total    | Beverage sales in USD                     |
| Category | Always "Beverages"                        |

- **188 time points per state** (~3.6 years of weekly data)
- Date range: October 2019 → May 2023
- No missing values in source; date gaps filled via linear interpolation

---

## Data Preprocessing

### 1. Cleaning (`utils/data_preprocessing.py`)
- Parse mixed date formats (`M/D/YYYY` and `DD-MM-YYYY`)
- Strip commas from numeric Total column
- Drop null rows

### 2. Date Gap Filling
- Reindex each state to a complete weekly (`W`) date index
- Fill any missing sales via **linear interpolation**, then forward/backward fill

### 3. Feature Engineering (critical)

| Feature | Description |
|--------|-------------|
| `lag_1` | Sales 1 week ago |
| `lag_4` | Sales 4 weeks ago (~1 month) |
| `lag_8` | Sales 8 weeks ago (~2 months) |
| `lag_12` | Sales 12 weeks ago (~3 months) |
| `rolling_mean_4` | 4-week rolling mean (shifted to avoid leakage) |
| `rolling_std_4`  | 4-week rolling std |
| `rolling_mean_8` | 8-week rolling mean |
| `rolling_std_8`  | 8-week rolling std |
| `week_of_year`   | ISO week (1–53) |
| `month`          | Month of year (1–12) |
| `quarter`        | Quarter (1–4) |
| `day_of_week`    | Day of week (0=Mon) |
| `holiday_flag`   | 1 if within 7 days of a US federal holiday |
| `trend`          | Linear trend index |

### 4. Train / Validation Split
- **Time-series aware** — last 8 weeks per state reserved for validation
- No shuffle, no leakage — validation is strictly after training data

---

## Models

### 1. SARIMA (`models/arima_model.py`)
- Seasonal ARIMA with yearly seasonality (`s=52` for weekly data)
- Auto grid-search over `p,d,q ∈ {0,1,2}` using AIC
- Seasonal component: `(1,0,1,52)`

### 2. Facebook Prophet (`models/prophet_model.py`)
- Handles trend changepoints automatically
- Yearly + weekly seasonality enabled
- US federal holidays integrated via `add_country_holidays("US")`
- Robust to outliers and missing data

### 3. XGBoost (`models/xgboost_model.py`)
- Gradient boosted trees with 300 estimators
- Uses all 14 engineered features
- **Recursive multi-step forecasting**: each prediction becomes the next lag
- Feature importance extracted post-training

### 4. LSTM (`models/lstm_model.py`)
- 2-layer stacked LSTM (64 → 32 units)
- Input: sliding window of 12 weeks → predict week 13
- MinMax scaled inputs; Huber loss
- Early stopping + ReduceLROnPlateau callbacks
- Recursive multi-step prediction for 8-week horizon

---

## Model Selection

For each state:
1. All models trained on train set (weeks 1 → 180)
2. Evaluated on validation set (last 8 weeks) using **MAPE**
3. Best MAPE model selected as winner
4. Winner refit on **full dataset** (train + val) for final forecast

**Results across 43 states:**
| Model   | States Won |
|---------|-----------|
| Prophet | 27        |
| SARIMA  | 11        |
| XGBoost | 5         |

Average MAPE across all states: **~3.1%**

---

## REST API Reference

Base URL: `http://localhost:8000`

### Endpoints

#### `GET /` — API root + endpoint listing
#### `GET /health` — Health check + training status

#### `GET /states`
List all 43 states with trained models.

#### `GET /forecast/{state}?weeks=8`
Get N-week forecast for a state.

**Parameters:**
- `state`: State name (e.g., `California`, `New York`)
- `weeks`: Forecast horizon (1–26, default 8)

**Example:**
```bash
curl http://localhost:8000/forecast/California
curl http://localhost:8000/forecast/Texas?weeks=12
```

**Response:**
```json
{
  "state": "California",
  "best_model": "Prophet",
  "forecast_generated_at": "2023-05-15T10:30:00",
  "forecast_horizon_weeks": 8,
  "unit": "USD",
  "forecasts": [
    {"date": "2023-05-14", "forecasted_sales": 512345678.90, "week_number": 1},
    ...
  ]
}
```

#### `POST /forecast/batch`
Batch forecasts for multiple states.

```bash
curl -X POST http://localhost:8000/forecast/batch \
  -H "Content-Type: application/json" \
  -d '{"states": ["California", "Texas", "Florida"], "weeks": 8}'
```

#### `GET /models/comparison?state=California`
Validation metrics for all 4 models for a state (or all states).

#### `GET /models/best`
Best model per state + distribution summary.

---

## Evaluation Metrics

| Metric | Formula |
|--------|---------|
| MAE    | Mean Absolute Error |
| RMSE   | Root Mean Squared Error |
| MAPE   | Mean Absolute Percentage Error (primary selection metric) |

---

## Design Decisions

1. **MAPE as selection metric** — scale-invariant, interpretable across states with different sales volumes
2. **Refit on full data** — after model selection, winner is retrained on all available data to maximize forecast accuracy
3. **Recursive forecasting** — XGBoost and LSTM use each prediction as input for the next step (true multi-step)
4. **Time-series split** — strict temporal ordering prevents leakage
5. **Prophet with US holidays** — captures holiday effects automatically
6. **Cached forecasts in API** — pre-computed forecasts served from CSV for fast response; dynamic recalculation available for custom horizons

---

## Extending the System

- **Add new models**: Create a class with `.fit(series)`, `.predict(steps)`, `.name` and register in `model_selector.py`
- **Retrain**: Run `python train.py` to refresh all models with new data
- **Deploy**: The FastAPI app is production-ready with CORS, error handling, and Swagger docs
- **Scale**: Use `uvicorn` with multiple workers or deploy behind gunicorn for production load

---

## Requirements

See `requirements.txt`. Key dependencies:
- `prophet>=1.1.5`
- `xgboost>=2.0.0`
- `tensorflow>=2.13.0`
- `statsmodels>=0.14.0`
- `fastapi>=0.104.0`
- `pandas>=2.0.0`

"""
FastAPI REST API — Sales Forecasting Service
Serves 8-week forecasts per state from pre-trained models.

Endpoints:
  GET  /health                          → health check
  GET  /states                          → list available states
  GET  /forecast/{state}               → 8-week forecast for a state
  GET  /forecast/{state}?weeks=N       → N-week forecast (max 26)
  GET  /models/comparison              → validation metrics for all models
  GET  /models/best                    → best model per state
  POST /forecast/batch                 → forecasts for multiple states
"""

import os
import sys
import json
import pickle
import warnings
from typing import List, Optional
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── App Setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sales Forecasting API",
    description="Production-ready API for state-level beverage sales forecasting.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ───────────────────────────────────────────────────────────────

PIPELINES = {}
METADATA = {}
FORECASTS_CSV = None
COMPARISON_CSV = None


def load_artifacts():
    """Load pre-trained pipelines and cached forecasts."""
    global PIPELINES, METADATA, FORECASTS_CSV, COMPARISON_CSV

    model_path = "saved_models/pipelines.pkl"
    meta_path = "saved_models/metadata.json"
    forecast_path = "outputs/forecasts_8weeks.csv"
    comparison_path = "outputs/model_comparison.csv"

    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            PIPELINES = pickle.load(f)
        print(f"Loaded {len(PIPELINES)} state pipelines.")

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            METADATA = json.load(f)

    if os.path.exists(forecast_path):
        FORECASTS_CSV = pd.read_csv(forecast_path)
        FORECASTS_CSV["Date"] = pd.to_datetime(FORECASTS_CSV["Date"])

    if os.path.exists(comparison_path):
        COMPARISON_CSV = pd.read_csv(comparison_path)


@app.on_event("startup")
async def startup_event():
    load_artifacts()


# ── Pydantic Schemas ───────────────────────────────────────────────────────────

class ForecastPoint(BaseModel):
    date: str
    forecasted_sales: float
    week_number: int


class ForecastResponse(BaseModel):
    state: str
    best_model: str
    forecast_generated_at: str
    forecast_horizon_weeks: int
    unit: str = "USD"
    forecasts: List[ForecastPoint]


class BatchRequest(BaseModel):
    states: List[str]
    weeks: Optional[int] = 8


class ModelMetrics(BaseModel):
    model: str
    mae: Optional[float]
    rmse: Optional[float]
    mape: Optional[float]


class StateComparisonResponse(BaseModel):
    state: str
    models: List[ModelMetrics]
    best_model: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": len(PIPELINES),
        "last_trained": METADATA.get("last_trained", "unknown"),
    }


@app.get("/states", tags=["System"])
def list_states():
    """List all available states with trained models."""
    states = sorted(PIPELINES.keys()) if PIPELINES else (
        METADATA.get("states", []) if METADATA else []
    )
    return {"count": len(states), "states": states}


@app.get("/forecast/{state}", response_model=ForecastResponse, tags=["Forecast"])
def get_forecast(
    state: str,
    weeks: int = Query(default=8, ge=1, le=26, description="Forecast horizon (1-26 weeks)"),
):
    """
    Get N-week sales forecast for a specific state.
    Returns forecasted sales values with future dates.
    """
    # Normalize state name
    state = state.strip().title()

    # Try cached CSV first (fast path)
    if FORECASTS_CSV is not None and weeks == 8:
        state_df = FORECASTS_CSV[FORECASTS_CSV["State"] == state]
        if len(state_df) > 0:
            best_model = state_df["Best_Model"].iloc[0]
            forecasts = [
                ForecastPoint(
                    date=row["Date"].strftime("%Y-%m-%d"),
                    forecasted_sales=round(row["Forecasted_Sales"], 2),
                    week_number=i + 1,
                )
                for i, (_, row) in enumerate(state_df.iterrows())
            ]
            return ForecastResponse(
                state=state,
                best_model=best_model,
                forecast_generated_at=METADATA.get("last_trained", datetime.now().isoformat()),
                forecast_horizon_weeks=weeks,
                forecasts=forecasts,
            )

    # Dynamic forecasting path
    if state not in PIPELINES:
        available = sorted(PIPELINES.keys())
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. Available states: {available[:5]}...",
        )

    pipeline = PIPELINES[state]

    try:
        preds = pipeline.forecast(steps=weeks)
        last_date = pd.Timestamp(METADATA.get("last_date_per_state", {}).get(state, "2023-05-07"))
        future_dates = pd.date_range(last_date + pd.Timedelta(weeks=1), periods=weeks, freq="W")

        forecasts = [
            ForecastPoint(
                date=d.strftime("%Y-%m-%d"),
                forecasted_sales=round(float(p), 2),
                week_number=i + 1,
            )
            for i, (d, p) in enumerate(zip(future_dates, preds))
        ]

        return ForecastResponse(
            state=state,
            best_model=pipeline.best_model_name,
            forecast_generated_at=datetime.now().isoformat(),
            forecast_horizon_weeks=weeks,
            forecasts=forecasts,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


@app.post("/forecast/batch", tags=["Forecast"])
def batch_forecast(request: BatchRequest):
    """
    Get forecasts for multiple states in a single request.
    """
    results = {}
    errors = {}

    for state in request.states:
        state = state.strip().title()
        try:
            resp = get_forecast(state, weeks=request.weeks)
            results[state] = {
                "best_model": resp.best_model,
                "forecasts": [f.dict() for f in resp.forecasts],
            }
        except HTTPException as e:
            errors[state] = e.detail
        except Exception as e:
            errors[state] = str(e)

    return {
        "requested": len(request.states),
        "successful": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors,
    }


@app.get("/models/comparison", tags=["Models"])
def model_comparison(state: Optional[str] = Query(default=None)):
    """
    Return validation metrics comparison for all models.
    Optionally filter by state.
    """
    if COMPARISON_CSV is None:
        raise HTTPException(status_code=503, detail="Model comparison data not available. Run training first.")

    df = COMPARISON_CSV.copy()
    if state:
        state = state.strip().title()
        df = df[df["State"] == state]
        if len(df) == 0:
            raise HTTPException(status_code=404, detail=f"State '{state}' not found.")

    return {
        "count": len(df),
        "data": df.fillna("N/A").to_dict(orient="records"),
    }


@app.get("/models/best", tags=["Models"])
def best_models():
    """Return the best model selected per state."""
    if METADATA and "best_models" in METADATA:
        best = METADATA["best_models"]
        # Aggregate
        from collections import Counter
        counts = Counter(best.values())
        return {
            "per_state": best,
            "summary": dict(counts),
            "total_states": len(best),
        }

    if FORECASTS_CSV is not None:
        best = FORECASTS_CSV.groupby("State")["Best_Model"].first().to_dict()
        from collections import Counter
        counts = Counter(best.values())
        return {
            "per_state": best,
            "summary": dict(counts),
            "total_states": len(best),
        }

    raise HTTPException(status_code=503, detail="No model data available.")


@app.get("/", tags=["System"])
def root():
    return {
        "service": "Sales Forecasting API",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": [
            "GET /health",
            "GET /states",
            "GET /forecast/{state}?weeks=8",
            "POST /forecast/batch",
            "GET /models/comparison?state=California",
            "GET /models/best",
        ],
    }

"""
Main Training Script
Trains all models for all states, selects best models, saves forecasts.
Run: python train.py
"""

import os
import sys
import json
import pickle
import warnings
import argparse
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_preprocessing import (
    load_and_clean_data,
    fill_missing_dates,
    engineer_features,
    train_val_split,
)
from models.model_selector import ForecastingPipeline


def main(states_to_run: list = None, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)

    print("=" * 60)
    print("FORECASTING SYSTEM — Training Pipeline")
    print("=" * 60)

    # ── 1. Load & preprocess ──────────────────────────────────────
    print("\n[1/4] Loading and cleaning data...")
    df_raw = load_and_clean_data("data/sales_data.csv")
    df_filled = fill_missing_dates(df_raw, freq="W")
    df_features = engineer_features(df_filled)
    print(f"  Dataset shape: {df_features.shape}")
    print(f"  States: {df_features['State'].nunique()}")
    print(f"  Date range: {df_features['Date'].min().date()} → {df_features['Date'].max().date()}")

    # ── 2. Train/Val split ────────────────────────────────────────
    print("\n[2/4] Splitting train / validation (last 8 weeks = validation)...")
    train_df, val_df = train_val_split(df_features, val_weeks=8)
    print(f"  Train rows: {len(train_df)}  |  Val rows: {len(val_df)}")

    # ── 3. Train models per state ─────────────────────────────────
    all_states = df_features["State"].unique()
    if states_to_run:
        all_states = [s for s in all_states if s in states_to_run]

    print(f"\n[3/4] Training models for {len(all_states)} states...\n")

    all_forecasts = []
    all_comparisons = []
    best_model_map = {}
    pipelines = {}

    for state in sorted(all_states):
        try:
            pipeline = ForecastingPipeline(state=state)
            pipeline.run(train_df, val_df)

            last_date = df_features[df_features["State"] == state]["Date"].max()
            forecast_df = pipeline.forecast_with_dates(last_date, steps=8)
            all_forecasts.append(forecast_df)

            comp = pipeline.get_comparison_table()
            comp.insert(0, "State", state)
            all_comparisons.append(comp)

            best_model_map[state] = pipeline.best_model_name
            pipelines[state] = pipeline

        except Exception as e:
            print(f"  ERROR for {state}: {e}")
            continue

    # ── 4. Save outputs ───────────────────────────────────────────
    print("\n[4/4] Saving outputs...")

    # Final forecasts
    forecast_all = pd.concat(all_forecasts).reset_index(drop=True)
    forecast_path = os.path.join(output_dir, "forecasts_8weeks.csv")
    forecast_all.to_csv(forecast_path, index=False)
    print(f"  Forecasts saved → {forecast_path}")

    # Model comparison
    comp_all = pd.concat(all_comparisons).reset_index(drop=True)
    comp_path = os.path.join(output_dir, "model_comparison.csv")
    comp_all.to_csv(comp_path, index=False)
    print(f"  Model comparison saved → {comp_path}")

    # Best model summary
    best_summary = pd.DataFrame(
        list(best_model_map.items()), columns=["State", "Best_Model"]
    )
    best_summary_path = os.path.join(output_dir, "best_model_per_state.csv")
    best_summary.to_csv(best_summary_path, index=False)

    # Best model distribution
    print("\n  Best Model Distribution:")
    print(best_summary["Best_Model"].value_counts().to_string())

    # Save pipelines for API serving
    with open("saved_models/pipelines.pkl", "wb") as f:
        pickle.dump(pipelines, f)
    print("  Pipelines saved → saved_models/pipelines.pkl")

    # Save metadata
    metadata = {
        "last_trained": pd.Timestamp.now().isoformat(),
        "states": sorted(best_model_map.keys()),
        "forecast_horizon_weeks": 8,
        "best_models": best_model_map,
    }
    with open("saved_models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Forecasts for {len(all_forecasts)} states written to {output_dir}/")
    print("=" * 60)

    return forecast_all, comp_all, best_model_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train forecasting models")
    parser.add_argument("--states", nargs="+", help="Specific states to train (default: all)")
    parser.add_argument("--output", default="outputs", help="Output directory")
    args = parser.parse_args()

    main(states_to_run=args.states, output_dir=args.output)

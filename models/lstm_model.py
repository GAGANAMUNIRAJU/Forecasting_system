"""
LSTM Deep Learning Forecasting Model
Uses a stacked LSTM with sequence-to-one architecture for weekly sales forecasting.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from typing import Dict, Any
import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


class LSTMModel:
    """
    Stacked LSTM for time series forecasting.
    Uses a sliding window approach: window of `seq_len` weeks → predict next week.
    Recursive multi-step forecasting for future predictions.
    """

    def __init__(self, seq_len: int = 16, hidden_units: int = 64,
                 epochs: int = 80, batch_size: int = 16):
        self.seq_len = seq_len
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._last_sequence = None

    def _build_model(self) -> Sequential:
        model = Sequential([
            Input(shape=(self.seq_len, 1)),
            LSTM(self.hidden_units, return_sequences=True),
            Dropout(0.2),
            LSTM(self.hidden_units // 2, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss="huber",
            metrics=["mae"],
        )
        return model

    def _create_sequences(self, data: np.ndarray):
        X, y = [], []
        for i in range(self.seq_len, len(data)):
            X.append(data[i - self.seq_len : i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def fit(self, series: pd.Series) -> "LSTMModel":
        """Fit LSTM on a time series (pandas Series with DatetimeIndex)."""
        values = series.values.reshape(-1, 1).astype(np.float32)
        scaled = self.scaler.fit_transform(values)

        X, y = self._create_sequences(scaled)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        self.model = self._build_model()

        callbacks = [
            EarlyStopping(patience=12, restore_best_weights=True, monitor="val_loss"),
            ReduceLROnPlateau(factor=0.5, patience=6, min_lr=1e-5, monitor="val_loss"),
        ]

        self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,
        )

        # Store last sequence for future prediction
        self._last_sequence = scaled[-self.seq_len:].copy()
        self._scaled_series = scaled
        return self

    def predict(self, steps: int) -> np.ndarray:
        """Recursively forecast `steps` weeks ahead."""
        current_seq = self._last_sequence.copy()
        predictions_scaled = []

        for _ in range(steps):
            X = current_seq.reshape(1, self.seq_len, 1)
            pred_scaled = self.model.predict(X, verbose=0)[0, 0]
            predictions_scaled.append(pred_scaled)
            current_seq = np.append(current_seq[1:], [[pred_scaled]], axis=0)

        preds_array = np.array(predictions_scaled).reshape(-1, 1)
        preds_original = self.scaler.inverse_transform(preds_array).flatten()
        return np.maximum(preds_original, 0)

    def predict_in_sample(self, n: int) -> np.ndarray:
        """Get last n in-sample predictions."""
        X, _ = self._create_sequences(self._scaled_series)
        X = X.reshape(X.shape[0], X.shape[1], 1)
        preds_scaled = self.model.predict(X, verbose=0)
        preds = self.scaler.inverse_transform(preds_scaled).flatten()
        return np.maximum(preds[-n:], 0)

    @property
    def name(self) -> str:
        return "LSTM"

    def get_params(self) -> Dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "hidden_units": self.hidden_units,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
        }

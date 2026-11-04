"""Forecast accuracy metrics and naive baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_metrics(actual, predicted) -> dict[str, float]:
    """MAE, RMSE, MAPE, WAPE and bias.

    MAPE ignores zero-demand weeks (it is undefined there), so WAPE - total
    absolute error divided by total demand - is the headline metric.
    """
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    err = p - y
    nonzero = y > 0
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err[nonzero]) / y[nonzero]) * 100) if nonzero.any() else float("nan"),
        "WAPE": float(np.sum(np.abs(err)) / max(np.sum(y), 1e-9) * 100),
        "Bias%": float(np.sum(err) / max(np.sum(y), 1e-9) * 100),
    }


def baseline_predictions(features: pd.DataFrame) -> pd.DataFrame:
    """Naive forecasts every model must beat (built from the same lag features).

    - naive: last week's demand
    - moving_avg_4: mean of the last 4 weeks
    - seasonal_naive: the same week last year, or last week when no history
    """
    return pd.DataFrame({
        "naive": features["lag_1"].fillna(0),
        "moving_avg_4": features["roll_mean_4"].fillna(0),
        "seasonal_naive": features["lag_52"].fillna(features["lag_1"]).fillna(0),
    }, index=features.index)


def metrics_table(actual: pd.Series, predictions: dict[str, pd.Series]) -> pd.DataFrame:
    """One row of metrics per model, sorted best first by WAPE."""
    rows = [{"model": name, **forecast_metrics(actual, pred)} for name, pred in predictions.items()]
    return pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True).round(3)

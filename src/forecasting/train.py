"""Train, tune and evaluate the demand forecasting model.

Protocol (Section 3.3):
  1. Build features on the weekly panel.
  2. Split weeks chronologically: 70% train / 15% validation / 15% test.
  3. Tune hyperparameters with Optuna on validation WAPE (early stopping).
  4. Score once on the untouched test weeks, next to naive baselines.
  5. Refit on all weeks with the tuned settings -> the production model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.forecasting import tracking
from src.forecasting.features import assign_split, make_features, split_weeks
from src.forecasting.metrics import baseline_predictions, forecast_metrics, metrics_table
from src.forecasting.model import ForecastModel, available_backend
from src.utils import get_logger, timer

log = get_logger("forecasting.train")


@dataclass
class TrainResult:
    model: ForecastModel               # production model (refit on all weeks)
    metrics: pd.DataFrame              # test metrics: model vs baselines
    test_predictions: pd.DataFrame     # sku, week, actual, prediction, baselines
    windows: dict[str, Any]            # split boundaries
    best_params: dict[str, Any]
    seconds: float


def build_dataset(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Feature rows with a split label; drops each product's first week (no lag)."""
    skus = sorted(panel["sku"].unique())
    feats = make_features(panel, skus)
    windows = split_weeks(feats["week"])
    feats["split"] = assign_split(feats, windows)
    return feats[feats["lag_1"].notna()].reset_index(drop=True), windows


def tune(feature_set: str, backend: str, train: pd.DataFrame, valid: pd.DataFrame,
         n_trials: int, skus: list[str]) -> dict[str, Any]:
    """Optuna search on validation WAPE. Returns the base params if Optuna is missing."""
    base = dict(config.settings()["forecasting"]["params"])
    if n_trials <= 0 or backend != "xgboost":
        return base
    try:
        import optuna
    except ImportError:
        log.warning("optuna not installed - using default parameters.")
        return base

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: "optuna.Trial") -> float:
        params = {
            **base,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
            "tweedie_variance_power": trial.suggest_float("tweedie_variance_power", 1.1, 1.8),
        }
        model = ForecastModel(feature_set, backend, params, skus).fit(train, valid)
        return forecast_metrics(valid["units"], model.predict(valid))["WAPE"]

    seed = config.settings()["project"]["seed"]
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log.info("Optuna best validation WAPE %.2f after %d trials", study.best_value, n_trials)
    return {**base, **study.best_params}


def interval_and_volatility_metrics(model: ForecastModel, test: pd.DataFrame, pred) -> dict[str, Any]:
    """Test-week checks for the uncertainty bands and the volatility flags.

    Coverage = share of actual weekly sales inside the band (target 90%); width = mean band size.
    Both bands use the same one-week-ahead errors, so they are directly comparable.
    """
    sku = test["sku"].astype(str)
    std = sku.map(model.residual_std).fillna(model.global_std).values
    actual, pred = test["units"].values, np.asarray(pred)
    z = config.settings()["forecasting"]["interval_z"]
    q = model.error_quantiles
    bands = {"normal": (np.clip(pred - z * std, 0, None), pred + z * std),
             "conformal": (np.clip(pred + q["lower"] * std, 0, None), np.clip(pred + q["upper"] * std, 0, None))}
    out: dict[str, Any] = {}
    for name, (lo, hi) in bands.items():
        out[f"coverage_{name}_%"] = round(float(np.mean((actual >= lo) & (actual <= hi)) * 100), 1)
        out[f"width_{name}"] = round(float(np.mean(hi - lo)), 1)
    vol = {k for k, v in model.volatility.items() if v["volatile"]}
    mask = sku.isin(vol).values
    out["volatile_skus"] = len(vol)
    for name, m in (("volatile", mask), ("stable", ~mask)):
        out[f"WAPE_{name}"] = (round(forecast_metrics(actual[m], pred[m])["WAPE"], 1) if m.any() else None)
    return out


def train_model(panel: pd.DataFrame, feature_set: str = "v2_enhanced",
                n_trials: int | None = None, backend: str | None = None) -> TrainResult:
    """Full training protocol; logs the run to MLflow."""
    n_trials = config.settings()["forecasting"]["optuna_trials"] if n_trials is None else n_trials
    backend = available_backend(backend)
    skus = sorted(panel["sku"].unique())
    with timer() as t:
        data, windows = build_dataset(panel)
        train, valid, test = (data[data["split"] == s] for s in ("train", "validation", "test"))
        params = tune(feature_set, backend, train, valid, n_trials, skus)

        model = ForecastModel(feature_set, backend, params, skus).fit(train, valid)
        model.set_residuals(valid, history=train)
        test_pred = model.predict(test)

        base = baseline_predictions(test)
        preds = {f"{backend}_{feature_set}": pd.Series(test_pred, index=test.index), **base}
        table = metrics_table(test["units"], preds)
        model.metrics = {
            **forecast_metrics(test["units"], test_pred),
            "seasonal_naive_WAPE": forecast_metrics(test["units"], base["seasonal_naive"])["WAPE"],
            "test_weeks": f"{pd.Timestamp(windows['test'][0]).date()} to {pd.Timestamp(windows['test'][1]).date()}",
        }
        model.metrics["improvement_vs_seasonal_naive_%"] = round(
            (1 - model.metrics["WAPE"] / model.metrics["seasonal_naive_WAPE"]) * 100, 1)
        model.metrics.update(interval_and_volatility_metrics(model, test, test_pred))

        test_frame = test[["sku", "week", "units"]].assign(
            sku=test["sku"].astype(str), prediction=test_pred, **{c: base[c] for c in base.columns})
        model.refit_all(data)  # production model: every week, tuned size
    log.info("Trained %s/%s: test WAPE %.2f (seasonal naive %.2f) in %.1fs", backend, feature_set,
             model.metrics["WAPE"], model.metrics["seasonal_naive_WAPE"], t["seconds"])

    tracking.log_run(
        run_name=f"{feature_set}-{backend}",
        params={"feature_set": feature_set, "backend": backend, "n_trials": n_trials,
                "n_features": len(model.features), **params},
        metrics={k: v for k, v in model.metrics.items() if isinstance(v, (int, float))},
        tables={"test_metrics.json": table},
    )
    return TrainResult(model, table, test_frame.reset_index(drop=True), windows, params, t["seconds"])

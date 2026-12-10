"""ForecastModel: the trained demand model plus everything needed to use it.

The bundle stores the estimator, its feature list, the product categories and
validation residuals (for prediction intervals), so a saved version can be
reloaded and used without the training code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config
from src.forecasting.features import feature_list, make_features
from src.utils import get_logger

log = get_logger("forecasting.model")


def available_backend(requested: str | None = None) -> str:
    """XGBoost if installed, else scikit-learn's histogram gradient boosting."""
    requested = requested or config.settings()["forecasting"]["backend"]
    if requested == "xgboost":
        try:
            import xgboost  # noqa: F401

            return "xgboost"
        except ImportError:
            log.warning("xgboost not installed - using scikit-learn HistGradientBoosting instead.")
    return "sklearn"


def make_estimator(backend: str, params: dict[str, Any], early_stopping: bool) -> Any:
    cfg = config.settings()["forecasting"]
    seed = config.settings()["project"]["seed"]
    if backend == "xgboost":
        from xgboost import XGBRegressor

        p = dict(params)
        objective = "reg:tweedie" if cfg["objective"] == "tweedie" else "reg:squarederror"
        if objective == "reg:tweedie":
            p.setdefault("tweedie_variance_power", 1.3)
        else:
            p.pop("tweedie_variance_power", None)
        return XGBRegressor(
            objective=objective, tree_method="hist", enable_categorical=True,
            max_cat_to_onehot=1, random_state=seed, n_jobs=-1,
            early_stopping_rounds=cfg["early_stopping_rounds"] if early_stopping else None, **p)

    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="poisson" if cfg["objective"] == "tweedie" else "squared_error",
        learning_rate=params.get("learning_rate", 0.05),
        max_iter=min(int(params.get("n_estimators", 400)), 400),
        max_depth=params.get("max_depth", 6),
        l2_regularization=params.get("reg_lambda", 1.0),
        categorical_features="from_dtype", random_state=seed)


@dataclass
class ForecastModel:
    feature_set: str
    backend: str
    params: dict[str, Any]
    skus: list[str]
    estimator: Any = None
    best_iteration: int | None = None
    residual_std: dict[str, float] = field(default_factory=dict)
    global_std: float = 0.0
    error_quantiles: dict[str, float] = field(default_factory=dict)  # scaled-error quantiles (conformal)
    volatility: dict[str, dict] = field(default_factory=dict)        # sku -> WAPE, CV, volatile flag
    metrics: dict[str, Any] = field(default_factory=dict)
    version: int | None = None
    trained_at: str = ""
    data_end: str = ""

    @property
    def features(self) -> list[str]:
        return feature_list(self.feature_set)

    # ------------------------------------------------------------------ train
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None) -> "ForecastModel":
        """Fit on feature rows; with `valid`, stop early on validation error."""
        est = make_estimator(self.backend, self.params, early_stopping=valid is not None)
        X, y = train[self.features], train["units"]
        if self.backend == "xgboost" and valid is not None:
            est.fit(X, y, eval_set=[(valid[self.features], valid["units"])], verbose=False)
            self.best_iteration = int(est.best_iteration)
        else:
            est.fit(X, y)
        self.estimator = est
        self.trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.data_end = str(pd.Timestamp(train["week"].max()).date())
        return self

    def refit_all(self, data: pd.DataFrame) -> "ForecastModel":
        """Refit on all history with the tuned size (the 'production' model)."""
        params = dict(self.params)
        if self.best_iteration is not None:
            params["n_estimators"] = self.best_iteration + 1
        est = make_estimator(self.backend, params, early_stopping=False)
        est.fit(data[self.features], data["units"])
        self.estimator = est
        self.data_end = str(pd.Timestamp(data["week"].max()).date())
        return self

    def set_residuals(self, valid: pd.DataFrame, history: pd.DataFrame | None = None) -> None:
        """Learn the forecast error from validation weeks (never seen in training).

        - residual_std: per-product error spread (the original symmetric intervals).
        - error_quantiles: quantiles of the error divided by its product's spread, pooled over
          products (split-conformal calibration). Bands can be asymmetric: wider above the
          forecast than below for products that sometimes spike.
        - volatility: per-product validation WAPE and demand CV; products far above the average
          error, or with very erratic demand, are flagged (thresholds as in Reyes & Rosati, 2025).
        """
        cfg = config.settings()["improvements"]
        pred = self.predict(valid)
        resid = valid["units"] - pred
        sku = valid["sku"].astype(str)
        std = resid.groupby(sku, observed=True).std().fillna(resid.std())
        self.residual_std = {k: float(v) for k, v in std.items()}
        self.global_std = float(resid.std())

        scaled = resid / sku.map(self.residual_std).clip(lower=1e-6).values
        lo, hi = cfg["conformal"]["band"]
        qs = {"lower": lo, "upper": hi, "service": cfg["conformal"]["service_quantile"],
              "volatile_service": cfg["conformal"]["volatile_service_quantile"]}
        self.error_quantiles = {k: float(np.quantile(scaled, q)) for k, q in qs.items()}

        units = (pd.concat([history, valid]) if history is not None else valid)
        cv = units.groupby(units["sku"].astype(str), observed=True)["units"].agg(lambda u: u.std() / max(u.mean(), 1e-9))
        frame = pd.DataFrame({"abs_err": resid.abs().values, "units": valid["units"].values, "sku": sku.values})
        per = frame.groupby("sku")[["abs_err", "units"]].sum()
        wape = per["abs_err"] / per["units"].clip(lower=1e-9) * 100
        limit = cfg["volatility"]["error_multiple"] * float(wape.mean())
        self.volatility = {
            k: {"wape": round(float(wape[k]), 1), "cv": round(float(cv.get(k, 0.0)), 2),
                "volatile": bool(wape[k] > limit or cv.get(k, 0.0) > cfg["volatility"]["cv_threshold"])}
            for k in wape.index}

    def uses_conformal(self) -> bool:
        return bool(getattr(self, "error_quantiles", None)) and config.settings()["improvements"]["conformal_intervals"]

    def is_volatile(self, sku: str) -> bool:
        flags = config.settings()["improvements"]["volatility_flags"]
        return bool(flags and (getattr(self, "volatility", None) or {}).get(sku, {}).get("volatile", False))

    def safety_factor(self, sku: str) -> float:
        """Multiplier on the forecast error spread used for safety stock.

        Original: the fixed z of the Inventory agent. Improved: the learned error quantile
        (higher for volatile products), so safety stock reflects how this model actually errs.
        """
        if not self.uses_conformal():
            return float(config.settings()["agents"]["inventory"]["service_z"])
        q = self.error_quantiles
        return float(q["volatile_service"] if self.is_volatile(sku) else q["service"])

    def band(self, value: float, std: float) -> tuple[float, float]:
        """Lower/upper bound of the forecast band for one forecast."""
        if self.uses_conformal():
            q = self.error_quantiles
            return max(value + q["lower"] * std, 0.0), max(value + q["upper"] * std, 0.0)
        z = config.settings()["forecasting"]["interval_z"]
        return max(value - z * std, 0.0), value + z * std

    # ---------------------------------------------------------------- predict
    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        return np.clip(self.estimator.predict(feats[self.features]), 0, None)

    def forecast(self, history: pd.DataFrame, horizon: int) -> pd.DataFrame:
        """Forecast `horizon` weeks after the history ends, one week at a time.

        Each predicted week is fed back as history for the next (recursive
        forecasting), because lag features need last week's demand.
        Intervals widen with sqrt(step), as errors compound over the horizon. Each row also
        carries the product's safety factor and volatility flag for the Inventory agent.
        """
        cols = ["sku", "week", "units", "price"]
        start = history["week"].max() - pd.Timedelta(weeks=60)  # enough for lag_52 + rolling
        panel = history.loc[history["sku"].isin(self.skus) & (history["week"] > start), cols].copy()
        panel["sku"] = panel["sku"].astype(str)
        last_price = panel.sort_values("week").groupby("sku")["price"].last()
        skus = sorted(panel["sku"].unique())
        rows = []
        for step in range(1, horizon + 1):
            week = panel["week"].max() + pd.Timedelta(days=7)
            new = pd.DataFrame({"sku": skus, "week": week, "units": np.nan,
                                "price": [last_price[s] for s in skus]})
            panel = pd.concat([panel, new], ignore_index=True)
            feats = make_features(panel, self.skus)
            current = feats[feats["week"] == week]
            pred = pd.Series(self.predict(current), index=current["sku"].astype(str).values)
            panel.loc[panel["week"] == week, "units"] = panel.loc[panel["week"] == week, "sku"].map(pred).values
            for sku, value in pred.items():
                std = self.residual_std.get(sku, self.global_std) * np.sqrt(step)
                lower, upper = self.band(float(value), float(std))
                rows.append({"sku": sku, "week": week, "step": step, "forecast": float(value),
                             "std": float(std), "lower": float(lower), "upper": float(upper),
                             "safety_factor": self.safety_factor(sku), "volatile": self.is_volatile(sku)})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------- io
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "ForecastModel":
        return joblib.load(path)

    def importance(self) -> pd.DataFrame:
        """Feature importance (XGBoost gain); empty for the sklearn fallback."""
        if self.backend != "xgboost":
            return pd.DataFrame(columns=["feature", "importance"])
        imp = self.estimator.get_booster().get_score(importance_type="gain")
        return (pd.DataFrame({"feature": list(imp), "importance": list(imp.values())})
                .sort_values("importance", ascending=False).reset_index(drop=True))

"""A small, transparent model registry: numbered versions + a production pointer.

models/registry.json lists every version with its metrics; models/forecaster_vN.joblib
holds the model. This is the "Version model / deploy improved model" step of the
Model Enhancement loop.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src import config
from src.forecasting.model import ForecastModel
from src.utils import read_json, write_json

REGISTRY_FILE = "registry.json"


def _registry_path():
    return config.path("models_dir") / REGISTRY_FILE


def _read() -> dict:
    return read_json(_registry_path(), {"production": None, "versions": []})


def register(model: ForecastModel, note: str = "", promote: bool = False) -> int:
    """Save a model as the next version; optionally make it production."""
    reg = _read()
    version = max((v["version"] for v in reg["versions"]), default=0) + 1
    model.version = version
    path = model.save(config.path("models_dir") / f"forecaster_v{version}.joblib")
    reg["versions"].append({
        "version": version,
        "file": path.name,
        "feature_set": model.feature_set,
        "backend": model.backend,
        "metrics": {k: v for k, v in model.metrics.items()},
        "data_end": model.data_end,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
    })
    if promote or reg["production"] is None:
        reg["production"] = version
    write_json(reg, _registry_path())
    return version


def promote(version: int) -> None:
    reg = _read()
    if version not in {v["version"] for v in reg["versions"]}:
        raise ValueError(f"Version {version} is not registered.")
    reg["production"] = version
    write_json(reg, _registry_path())


def production_version() -> int | None:
    return _read()["production"]


def load(version: int | None = None) -> ForecastModel:
    """Load a version (default: production)."""
    reg = _read()
    version = version or reg["production"]
    if version is None:
        raise FileNotFoundError("No model registered yet - run 02_forecasting.ipynb (or `python -m src.pipeline train`).")
    entry = next(v for v in reg["versions"] if v["version"] == version)
    return ForecastModel.load(config.path("models_dir") / entry["file"])


def table() -> pd.DataFrame:
    """All versions with their test metrics, production marked."""
    reg = _read()
    rows = []
    for v in reg["versions"]:
        m = v["metrics"]
        rows.append({
            "version": v["version"], "production": v["version"] == reg["production"],
            "feature_set": v["feature_set"], "backend": v["backend"],
            "test_WAPE": m.get("WAPE"), "test_MAE": m.get("MAE"), "test_RMSE": m.get("RMSE"),
            "test_MAPE": m.get("MAPE"), "vs_seasonal_naive_%": m.get("improvement_vs_seasonal_naive_%"),
            "coverage_normal_%": m.get("coverage_normal_%"), "coverage_conformal_%": m.get("coverage_conformal_%"),
            "volatile_skus": m.get("volatile_skus"),
            "data_end": v["data_end"], "registered_at": v["registered_at"], "note": v["note"],
        })
    return pd.DataFrame(rows)

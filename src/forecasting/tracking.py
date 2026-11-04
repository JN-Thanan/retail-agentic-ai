"""MLflow experiment tracking (optional: training never fails because of it)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger("forecasting.tracking")
EXPERIMENT = "retail-demand-forecasting"


def _setup() -> Any:
    import mlflow

    mlruns = config.path("mlruns_dir")
    mlflow.set_tracking_uri(f"sqlite:///{mlruns / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(mlruns / "artifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return mlflow


def log_run(run_name: str, params: dict[str, Any], metrics: dict[str, float],
            tables: dict[str, pd.DataFrame] | None = None, tags: dict[str, str] | None = None) -> str | None:
    """Log one training or evaluation run. Returns the run id, or None if MLflow is unavailable."""
    try:
        mlflow = _setup()
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            mlflow.log_metrics({k.replace("%", "pct"): float(v) for k, v in metrics.items()})
            mlflow.set_tags(tags or {})
            for name, df in (tables or {}).items():
                mlflow.log_text(df.to_json(orient="records", indent=2), name)
            return run.info.run_id
    except Exception as exc:  # missing package, locked database, ...
        log.warning("MLflow logging skipped: %s", exc)
        return None


def runs_table(max_runs: int = 50) -> pd.DataFrame:
    """All logged runs as a table (shown in 02_forecasting.ipynb instead of the MLflow UI)."""
    try:
        mlflow = _setup()
        runs = mlflow.search_runs(experiment_names=[EXPERIMENT], max_results=max_runs)
    except Exception as exc:
        log.warning("Could not read MLflow runs: %s", exc)
        return pd.DataFrame()
    keep = ["start_time", "tags.mlflow.runName"] + [c for c in runs.columns if c.startswith("metrics.")]
    keep += [c for c in ("params.feature_set", "params.backend", "params.n_trials") if c in runs.columns]
    return runs[[c for c in keep if c in runs.columns]]

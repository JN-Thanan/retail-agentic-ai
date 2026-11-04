"""Model Enhancement loop: evaluate -> improve -> retrain -> validate -> version.

A challenger model is trained with the same protocol and test weeks as the
production (champion) model. It is promoted only if it lowers test WAPE by at
least `promote_min_improvement` (percentage points) - so a deployed model is
never replaced by a worse one.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from src import config
from src.forecasting import registry, tracking
from src.forecasting.train import train_model
from src.utils import get_logger

log = get_logger("forecasting.enhancement")


def run_enhancement_cycle(panel: pd.DataFrame, challenger_feature_set: str = "v2_enhanced",
                          n_trials: int | None = None) -> dict[str, Any]:
    min_gain = config.settings()["forecasting"]["promote_min_improvement"] * 100
    champion_version = registry.production_version()
    champion = registry.load(champion_version) if champion_version else None
    data_end = str((panel["week"].max()).date())

    # Re-train the champion's recipe if the data has changed since it was trained,
    # so both models are scored on the same test weeks.
    if champion is not None and champion.data_end != data_end:
        log.info("New data since v%s - re-evaluating the champion recipe.", champion_version)
        refreshed = train_model(panel, champion.feature_set, n_trials=0, backend=champion.backend)
        champion_version = registry.register(refreshed.model, note="champion refreshed on new data", promote=True)
        champion = refreshed.model

    result = train_model(panel, challenger_feature_set, n_trials=n_trials)
    challenger = result.model
    champ_wape = champion.metrics["WAPE"] if champion else float("inf")
    gain = champ_wape - challenger.metrics["WAPE"]
    promote = champion is None or gain >= min_gain
    version = registry.register(
        challenger, promote=promote,
        note=("promoted: " if promote else "not promoted: ") + f"WAPE change {-gain:+.2f} pts vs v{champion_version}")

    report = {
        "champion_version": champion_version,
        "champion_feature_set": champion.feature_set if champion else None,
        "champion_WAPE": None if champion is None else round(champ_wape, 3),
        "challenger_version": version,
        "challenger_feature_set": challenger_feature_set,
        "challenger_WAPE": round(challenger.metrics["WAPE"], 3),
        "improvement_pts": None if champion is None else round(gain, 3),
        "promoted": promote,
        "production_version": registry.production_version(),
    }
    tracking.log_run("enhancement-cycle", params={k: v for k, v in report.items() if not isinstance(v, bool)},
                     metrics={"challenger_WAPE": report["challenger_WAPE"],
                              "promoted": float(promote)})
    log.info("Enhancement cycle: %s", report)
    return {"report": report, "train_result": result}

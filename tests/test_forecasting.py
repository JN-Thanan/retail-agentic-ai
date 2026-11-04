"""Features, metrics, training, versioning and the enhancement loop."""
import numpy as np
import pytest

from src.forecasting import registry
from src.forecasting.features import make_features, split_weeks
from src.forecasting.metrics import forecast_metrics


def test_lag_features_use_only_the_past(prepared):
    f = make_features(prepared["panel"])
    one = f[f["sku"] == f["sku"].iat[0]].reset_index(drop=True)
    assert np.isnan(one["lag_1"].iat[0])
    assert (one["lag_1"].iloc[1:].values == one["units"].iloc[:-1].values).all()
    # The rolling mean at week t must not include week t's own demand.
    assert one["roll_mean_4"].iat[5] == pytest.approx(one["units"].iloc[1:5].mean())


def test_split_is_chronological(prepared):
    w = split_weeks(prepared["panel"]["week"])
    assert w["train"][1] < w["validation"][0] <= w["validation"][1] < w["test"][0]


def test_metrics():
    assert forecast_metrics([10, 20], [10, 20])["WAPE"] == 0
    m = forecast_metrics([10, 0, 30], [12, 1, 27])
    assert m["WAPE"] == pytest.approx(6 / 40 * 100)
    assert m["MAE"] == pytest.approx(2)


def test_model_beats_seasonal_naive(trained):
    m = trained.model.metrics
    assert m["WAPE"] < m["seasonal_naive_WAPE"]
    assert set(trained.metrics["model"]) >= {"naive", "moving_avg_4", "seasonal_naive"}


def test_forecast_shape_and_intervals(prepared, trained):
    fc = trained.model.forecast(prepared["panel"], horizon=3)
    assert len(fc) == 3 * prepared["panel"]["sku"].nunique()
    assert (fc["lower"] <= fc["forecast"]).all() and (fc["forecast"] <= fc["upper"]).all()
    assert fc["forecast"].ge(0).all()
    assert fc["week"].min() > prepared["panel"]["week"].max()


def test_registry_versions_and_promotion(trained):
    v = registry.register(trained.model, note="second copy")
    assert registry.production_version() != v or v == 1
    registry.promote(v)
    assert registry.production_version() == v
    assert registry.load().version == v
    assert len(registry.table()) >= 2


def test_enhancement_only_promotes_improvements(prepared):
    from src.forecasting.enhancement import run_enhancement_cycle

    before = registry.production_version()
    out = run_enhancement_cycle(prepared["panel"], "v2_enhanced", n_trials=0)["report"]
    # Same recipe as the champion: no meaningful gain, so no promotion.
    assert out["promoted"] is False
    assert registry.production_version() == before

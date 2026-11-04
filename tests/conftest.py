"""Shared fixtures: a temporary project folder with fake data and a trained model.

Tests never touch data/ or models/ in the real project, and run offline
(no API keys, no downloads) in about a minute.
"""
from __future__ import annotations

import importlib.util
import pickle

import pandas as pd
import pytest

from src import config
from tests.fake_data import make_fake_transactions

# Parquet needs pyarrow (always present in Colab). If it is missing, store tables
# with pickle so the logic can still be tested.
if not (importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet")):
    pd.DataFrame.to_parquet = lambda self, path, index=False, **kw: pickle.dump(self, open(path, "wb"))
    pd.read_parquet = lambda path, **kw: pickle.load(open(path, "rb"))


@pytest.fixture(scope="session", autouse=True)
def project_root(tmp_path_factory):
    """Point every path at a temp folder and force the offline LLM."""
    root = tmp_path_factory.mktemp("project")
    original = config.root()
    config.set_root(root)
    config.override({"agents.llm.provider": "offline", "agents.llm.use_cache": False})
    yield root
    config.set_root(original)
    config.reset()


@pytest.fixture(scope="session")
def raw():
    return make_fake_transactions(n_products=25, seed=1)


@pytest.fixture(scope="session")
def prepared(raw):
    from src.data.cleaning import clean_transactions, weekly_demand
    from src.data.simulators import simulate_all
    from src.data.store import DataStore

    clean, report = clean_transactions(raw)
    panel, products = weekly_demand(clean, top_n=20)
    store = DataStore({"weekly_demand": panel, "product_list": products, "cleaning_report": report,
                       **simulate_all(panel, products)})
    store.save()
    return {"clean": clean, "report": report, "panel": panel, "store": store}


@pytest.fixture(scope="session")
def trained(prepared):
    from src.forecasting import registry
    from src.forecasting.train import train_model

    result = train_model(prepared["panel"], "v2_enhanced", n_trials=0)
    registry.register(result.model, note="test", promote=True)
    return result


@pytest.fixture(scope="session")
def ctx(prepared, trained):
    from src.context import AppContext
    from src.llm import LLMClient

    return AppContext(prepared["store"], trained.model, LLMClient("offline", use_cache=False))


@pytest.fixture(scope="session")
def budget(ctx):
    return ctx.tools.suggest_budget(ctx.tools.demand_forecast(1), 1)

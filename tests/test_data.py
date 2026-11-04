"""Cleaning, weekly aggregation and simulation."""
import pandas as pd

from src.data.cleaning import clean_transactions
from src.data.simulators import simulate_all


def test_cleaning_removes_bad_rows(prepared):
    clean = prepared["clean"]
    assert not clean["Invoice"].str.startswith("C").any()
    assert (clean["Quantity"] > 0).all() and (clean["Price"] > 0).all()
    assert clean["StockCode"].str.match(r"^\d{5}[A-Z]{0,2}$").all()
    assert not clean.duplicated().any()
    assert (clean["Quantity"] < 5000).all(), "bulk outliers should be removed"


def test_cleaning_report_adds_up(raw, prepared):
    rep = prepared["report"]
    assert rep["rows_before"].iat[0] == len(raw)
    assert rep["rows_after"].iat[-1] == len(prepared["clean"])
    assert (rep["rows_before"] - rep["rows_after"] == rep["removed"]).all()


def test_weekly_panel_is_complete_grid(prepared):
    panel = prepared["panel"]
    n_weeks, n_skus = panel["week"].nunique(), panel["sku"].nunique()
    assert len(panel) == n_weeks * n_skus
    assert (panel["week"].dt.dayofweek == 0).all(), "weeks start on Monday"
    assert panel["units"].ge(0).all() and panel["price"].notna().all()
    last_day = prepared["clean"]["InvoiceDate"].max().normalize()
    assert panel["week"].max() + pd.Timedelta(days=6) <= last_day, "partial last week dropped"


def test_simulation_is_reproducible_and_consistent(prepared):
    panel, products = prepared["panel"], prepared["store"]["product_list"]
    a, b = simulate_all(panel, products, seed=7), simulate_all(panel, products, seed=7)
    pd.testing.assert_frame_equal(a["stock"], b["stock"])
    prods = a["products"]
    assert (prods["unit_cost"] < prods["sell_price"]).all()
    staff = a["staff"]
    assert (staff["contracted_hours"] <= staff["max_hours"]).all()
    assert set(a["stock"]["sku"]) == set(panel["sku"])


def test_cleaning_keeps_missing_customers(raw):
    clean, _ = clean_transactions(raw)
    assert clean["Customer ID"].isna().any(), "guest sales are real demand"

"""Seeded simulators for the data the UCI dataset does not contain.

Products, stock, suppliers, staff and expenses are generated FROM the real
weekly demand and prices, so the simulated world is consistent with the real
sales. Every assumption is returned in an `assumptions` table for the report.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import config

# Keyword -> category, applied to product descriptions (first match wins).
CATEGORY_RULES = [
    ("CHRISTMAS|XMAS|ADVENT|SANTA|REINDEER", "Seasonal"),
    ("BAG|TOTE|LUNCH BOX", "Bags and storage"),
    ("MUG|CUP|TEA|CAKE|BAKING|PLATE|BOWL|JAR|BOTTLE|KITCHEN|SPOON", "Kitchen and dining"),
    ("LIGHT|LANTERN|CANDLE|T-LIGHT|HOLDER", "Lighting and candles"),
    ("CARD|WRAP|PAPER|NOTEBOOK|PENCIL|STICKER|RIBBON", "Stationery and wrap"),
    ("HEART|SIGN|FRAME|CLOCK|DECORATION|HANGING|BUNTING|DOORMAT|CUSHION", "Home decor"),
]
STAFF_FIRST_NAMES = ["Amira", "Ben", "Chloe", "Dev", "Ella", "Femi", "Grace", "Harry",
                     "Isla", "Jamal", "Kasia", "Leo", "Maya", "Noah", "Olivia", "Priya"]
WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _category(description: str) -> str:
    text = str(description).upper()
    for pattern, name in CATEGORY_RULES:
        if re.search(pattern, text):
            return name
    return "General merchandise"


def planning_week(panel: pd.DataFrame) -> pd.Timestamp:
    """The week being planned: the first week after the data ends."""
    return panel["week"].max() + pd.Timedelta(days=7)


def simulate_suppliers(rng: np.random.Generator) -> pd.DataFrame:
    cfg = config.settings()["simulation"]
    n = cfg["n_suppliers"]
    lo, hi = cfg["lead_time_days"]
    return pd.DataFrame({
        "supplier_id": [f"S{i + 1:02d}" for i in range(n)],
        "supplier_name": [f"Wholesaler {chr(65 + i)}" for i in range(n)],
        "lead_time_days": rng.integers(lo, hi + 1, n),
        "reliability": rng.uniform(*cfg["supplier_reliability"], n).round(3),
        "delivery_fee_gbp": rng.uniform(*cfg["delivery_fee_gbp"], n).round(2),
    })


def simulate_products(panel: pd.DataFrame, products: pd.DataFrame, suppliers: pd.DataFrame,
                      rng: np.random.Generator) -> pd.DataFrame:
    cfg = config.settings()["simulation"]
    recent = panel[panel["week"] > panel["week"].max() - pd.Timedelta(weeks=12)]
    price = recent.groupby("sku")["price"].median()
    df = products[["sku", "description"]].copy()
    df["category"] = df["description"].map(_category)
    df["sell_price"] = df["sku"].map(price).round(2)
    df["unit_cost"] = (df["sell_price"] * rng.uniform(*cfg["unit_cost_ratio"], len(df))).round(2)
    df["case_pack"] = rng.choice(cfg["case_pack_sizes"], len(df))
    # Products in the same category usually come from the same wholesaler.
    cats = sorted(df["category"].unique())
    cat_supplier = {c: suppliers["supplier_id"].iat[i % len(suppliers)] for i, c in enumerate(cats)}
    df["supplier_id"] = df["category"].map(cat_supplier)
    return df


def simulate_stock(panel: pd.DataFrame, products: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Stock position for every product at the start of the planning week."""
    cfg = config.settings()["simulation"]
    recent = panel[panel["week"] > panel["week"].max() - pd.Timedelta(weeks=8)]
    avg_weekly = recent.groupby("sku")["units"].mean()
    df = products[["sku", "case_pack"]].copy()
    df["avg_weekly_units"] = df["sku"].map(avg_weekly).round(1)
    cover = rng.uniform(*cfg["stock_cover_weeks"], len(df))
    df["on_hand"] = np.round(df["avg_weekly_units"] * cover).astype(int)
    has_order = rng.random(len(df)) < cfg["on_order_probability"]
    df["on_order"] = np.where(has_order, df["case_pack"] * rng.integers(1, 6, len(df)), 0)
    df["as_of"] = planning_week(panel)
    return df.drop(columns="case_pack")


def simulate_staff(rng: np.random.Generator) -> pd.DataFrame:
    cfg = config.settings()["simulation"]
    n = cfg["n_staff"]
    roles: list[str] = []
    for role, (share, _) in cfg["roles"].items():
        roles += [role] * max(1, round(share * n))
    roles = (roles + ["warehouse_operative"] * n)[:n]
    multiplier = {role: m for role, (_, m) in cfg["roles"].items()}

    full_time = rng.random(n) < cfg["full_time_share"]
    max_hours = np.where(full_time, cfg["full_time_hours"],
                         rng.integers(*cfg["part_time_hours"], n, endpoint=True)).astype(float)
    contracted = np.where(full_time, cfg["contracted_hours_full_time"], np.round(max_hours * 0.5))
    on_leave = rng.random(n) > 0.9  # about 1 in 10 people unavailable in the planning week
    names = rng.choice(STAFF_FIRST_NAMES, n, replace=False)
    df = pd.DataFrame({
        "staff_id": [f"E{i + 1:02d}" for i in range(n)],
        "name": names,
        "role": roles,
        "contract": np.where(full_time, "full_time", "part_time"),
        "hourly_wage_gbp": [round(cfg["base_hourly_wage_gbp"] * multiplier[r], 2) for r in roles],
        "contracted_hours": contracted,
        "max_hours": max_hours,
        "available": ~on_leave,
    })
    # Available days, for the rota display (5 days for full time, 3-4 for part time).
    df["days_available"] = [
        ",".join(sorted(rng.choice(WEEKDAYS, 5 if ft else int(rng.integers(3, 5)), replace=False),
                        key=WEEKDAYS.index))
        for ft in full_time
    ]
    return df


def simulate_expenses(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly operating expenses over the data period, with simple seasonality."""
    cfg = config.settings()["simulation"]
    monthly_rev = panel.groupby(panel["week"].dt.to_period("M"))["revenue"].sum()
    rows = []
    for month, revenue in monthly_rev.items():
        winter = month.month in (11, 12, 1, 2)
        peak = month.month in (10, 11, 12)
        row = {"month": month.to_timestamp(), **cfg["expenses_monthly"]}
        row["utilities"] = round(row["utilities"] * (1.3 if winter else 1.0), 2)
        row["marketing"] = round(row["marketing"] * (1.5 if peak else 1.0), 2)
        row["variable_costs"] = round(revenue * cfg["variable_cost_rate"], 2)
        row["revenue_top_products"] = round(revenue, 2)
        rows.append(row)
    df = pd.DataFrame(rows)
    cost_cols = list(cfg["expenses_monthly"]) + ["variable_costs"]
    df["total_expenses"] = df[cost_cols].sum(axis=1).round(2)
    return df


def calibrate_workload(panel: pd.DataFrame, staff: pd.DataFrame) -> float:
    """Units one staff hour can process, so a typical week uses ~75% of capacity.

    Without real productivity data, calibrating to the shop's own volume keeps
    the staffing problem realistic: normal weeks fit, peak weeks do not.
    """
    wf = config.settings()["agents"]["workforce"]
    if wf["units_per_staff_hour"] != "auto":
        return float(wf["units_per_staff_hour"])
    weekly_units = panel.groupby("week")["units"].sum()
    typical = weekly_units.tail(26).median()
    capacity = staff["max_hours"].sum() * 0.75 - wf["base_hours_per_week"]
    return round(float(typical / max(capacity, 1.0)), 1)


def simulate_all(panel: pd.DataFrame, products: pd.DataFrame, seed: int | None = None) -> dict[str, pd.DataFrame]:
    """Generate every simulated table plus an assumptions table."""
    seed = config.set_seed(seed)
    rng = np.random.default_rng(seed)
    suppliers = simulate_suppliers(rng)
    prods = simulate_products(panel, products, suppliers, rng)
    stock = simulate_stock(panel, prods, rng)
    staff = simulate_staff(rng)
    expenses = simulate_expenses(panel)
    units_per_hour = calibrate_workload(panel, staff)

    sim = config.settings()["simulation"]
    assumptions = pd.DataFrame([
        ("Random seed", seed, "All simulated tables repeat exactly"),
        ("Planning week", planning_week(panel).date(), "First week after the real data ends"),
        ("Unit cost", f"{sim['unit_cost_ratio'][0]:.0%}-{sim['unit_cost_ratio'][1]:.0%} of price", "Typical giftware wholesale margin"),
        ("Supplier lead time", f"{sim['lead_time_days'][0]}-{sim['lead_time_days'][1]} days", "UK wholesale range"),
        ("Stock cover at planning date", f"{sim['stock_cover_weeks'][0]}-{sim['stock_cover_weeks'][1]} weeks", "Mix of low and overstocked items"),
        ("Base hourly wage", f"£{sim['base_hourly_wage_gbp']}", "UK National Living Wage, April 2026"),
        ("Agency hourly rate", f"£{sim['agency_hourly_rate_gbp']}", "Temporary staff incl. agency fee"),
        ("Overtime multiplier", sim["overtime_multiplier"], "Common UK practice"),
        ("Units per staff hour", units_per_hour, "Calibrated: typical week uses ~75% of team capacity"),
        ("Monthly fixed costs", f"£{sum(sim['expenses_monthly'].values()):,}", "Small UK online retailer"),
        ("Variable cost rate", f"{sim['variable_cost_rate']:.0%} of revenue", "Packaging and payment fees"),
    ], columns=["assumption", "value", "basis"])
    assumptions["value"] = assumptions["value"].astype(str)
    params = pd.DataFrame([{"key": "units_per_staff_hour", "value": units_per_hour}])
    return {"products": prods, "suppliers": suppliers, "stock": stock, "staff": staff,
            "expenses": expenses, "assumptions": assumptions, "params": params}

"""Clean raw transactions and aggregate them into weekly product demand.

Every cleaning step records rows before/after, so the report's cleaning table
comes straight from the code (Section 3.3).
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.utils import get_logger

log = get_logger("data.cleaning")


class CleaningReport:
    """Collects (step, rows before, rows after, rule) for the report table."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def step(self, name: str, before: pd.DataFrame, after: pd.DataFrame, rule: str) -> pd.DataFrame:
        self.rows.append({"step": name, "rows_before": len(before), "rows_after": len(after),
                          "removed": len(before) - len(after), "rule": rule})
        return after

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean transactions, cleaning report)."""
    cfg = config.settings()["data"]
    rep = CleaningReport()
    df = raw.copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Invoice"] = df["Invoice"].astype(str).str.strip()

    df = rep.step("Remove cancellations", df, df[~df["Invoice"].str.startswith("C")],
                  "Invoice code starts with 'C'")
    df = rep.step("Remove non-positive quantity", df, df[df["Quantity"] > 0], "Quantity <= 0 (returns, write-offs)")
    df = rep.step("Remove non-positive price", df, df[df["Price"] > 0], "Price <= 0 (adjustments, free items)")
    df = rep.step("Remove non-product codes", df,
                  df[df["StockCode"].str.match(cfg["product_code_pattern"])],
                  "Postage, fees, manual and test codes")
    df = rep.step("Remove exact duplicates", df, df.drop_duplicates(), "Identical rows recorded twice")

    # Bulk outliers: one-off wholesale lines far above what the product normally sells.
    grp = df.groupby("StockCode")["Quantity"]
    q_hi = df["StockCode"].map(grp.quantile(cfg["outlier_quantile"]))
    median = df["StockCode"].map(grp.median())
    is_outlier = (df["Quantity"] > q_hi) & (df["Quantity"] > cfg["outlier_median_multiple"] * median)
    df = rep.step("Remove bulk outliers", df, df[~is_outlier],
                  f"Line above the product's {cfg['outlier_quantile']:.1%} quantile "
                  f"and {cfg['outlier_median_multiple']}x its median")

    # Missing descriptions: use the product's most common description.
    common = (df.dropna(subset=["Description"]).groupby("StockCode")["Description"]
              .agg(lambda s: s.mode().iat[0]))
    df["Description"] = df["StockCode"].map(common).fillna(df["Description"]).fillna("UNKNOWN")
    # Missing Customer IDs stay: they are real sales, only excluded from customer analysis.
    df["Revenue"] = df["Quantity"] * df["Price"]
    log.info("Cleaning kept %s of %s rows", f"{len(df):,}", f"{len(raw):,}")
    return df.reset_index(drop=True), rep.to_frame()


def weekly_demand(clean: pd.DataFrame, top_n: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate to a complete product x week panel for the top products.

    Returns (panel with sku, week, units, revenue, orders, price; product list).
    Weeks start on Monday. Partial first/last weeks are dropped so every week
    is comparable.
    """
    cfg = config.settings()["data"]
    top_n = top_n or cfg["top_n_products"]
    df = clean.assign(week=clean["InvoiceDate"].dt.to_period("W-SUN").dt.start_time)

    first_day, last_day = clean["InvoiceDate"].min().normalize(), clean["InvoiceDate"].max().normalize()
    weeks = pd.date_range(df["week"].min(), df["week"].max(), freq="7D")
    weeks = weeks[(weeks >= first_day) & (weeks + pd.Timedelta(days=6) <= last_day)]
    df = df[df["week"].isin(weeks)]

    # Product selection: sold in most weeks (stable demand), then ranked by revenue.
    stats = df.groupby("StockCode").agg(
        weeks_active=("week", "nunique"), revenue=("Revenue", "sum"), units=("Quantity", "sum"),
        description=("Description", "first"))
    eligible = stats[stats["weeks_active"] >= cfg["min_weeks_active"] * len(weeks)]
    top = eligible.sort_values("revenue", ascending=False).head(top_n)

    sub = df[df["StockCode"].isin(top.index)]
    agg = (sub.groupby(["StockCode", "week"])
           .agg(units=("Quantity", "sum"), revenue=("Revenue", "sum"), orders=("Invoice", "nunique"))
           .reset_index().rename(columns={"StockCode": "sku"}))

    # Complete grid: weeks without sales become 0 units (real zero demand).
    grid = pd.MultiIndex.from_product([top.index, weeks], names=["sku", "week"]).to_frame(index=False)
    panel = grid.merge(agg, on=["sku", "week"], how="left")
    panel[["units", "revenue", "orders"]] = panel[["units", "revenue", "orders"]].fillna(0)
    panel["price"] = (panel["revenue"] / panel["units"].where(panel["units"] > 0))
    panel["price"] = panel.groupby("sku")["price"].transform(lambda s: s.ffill().bfill())
    panel = panel.sort_values(["sku", "week"]).reset_index(drop=True)
    panel["units"] = panel["units"].astype(float)

    products = (top.reset_index().rename(columns={"StockCode": "sku"})
                [["sku", "description", "weeks_active", "units", "revenue"]])
    log.info("Weekly panel: %d products x %d weeks (%s to %s)", panel["sku"].nunique(),
             len(weeks), weeks.min().date(), weeks.max().date())
    return panel, products

"""Feature engineering for weekly demand forecasting.

All lag and rolling features use only past weeks (shifted by at least one),
so a row never sees its own target: no leakage, and the same function builds
features for training and for recursive future forecasts.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd

from src import config

# England and Wales bank holidays for the data period; used only if the
# `holidays` package is unavailable.
_FALLBACK_HOLIDAYS = [
    "2009-12-25", "2009-12-28", "2010-01-01", "2010-04-02", "2010-04-05", "2010-05-03",
    "2010-05-31", "2010-08-30", "2010-12-27", "2010-12-28", "2011-01-03", "2011-04-22",
    "2011-04-25", "2011-04-29", "2011-05-02", "2011-05-30", "2011-08-29", "2011-12-26",
    "2011-12-27", "2012-01-02", "2012-04-06", "2012-04-09", "2012-05-07", "2012-06-04",
    "2012-06-05", "2012-08-27", "2012-12-25", "2012-12-26",
]


@lru_cache(maxsize=8)
def uk_holidays(start_year: int, end_year: int) -> frozenset[date]:
    try:
        import holidays

        days = holidays.country_holidays("GB", subdiv="ENG", years=range(start_year, end_year + 1))
        return frozenset(days.keys())
    except ImportError:
        return frozenset(pd.to_datetime(_FALLBACK_HOLIDAYS).date)


def feature_list(feature_set: str) -> list[str]:
    return list(config.settings()["forecasting"]["feature_sets"][feature_set])


def _calendar(weeks: pd.Series) -> pd.DataFrame:
    """Calendar features for each week start (Monday)."""
    unique = pd.Series(weeks.unique())
    hol = uk_holidays(int(unique.dt.year.min()), int(unique.dt.year.max()) + 1)
    christmas = pd.to_datetime(unique.dt.year.astype(str) + "-12-25")
    # After Christmas, count down to next year's Christmas instead.
    christmas = christmas.where(christmas >= unique, christmas + pd.DateOffset(years=1))
    cal = pd.DataFrame({
        "week": unique,
        "week_of_year": unique.dt.isocalendar().week.astype(int).values,
        "month": unique.dt.month.values,
        "holiday_count": [sum((w + pd.Timedelta(days=d)).date() in hol for d in range(7)) for w in unique],
        "weeks_to_christmas": ((christmas - unique).dt.days // 7).clip(0, 52).values,
    })
    return weeks.to_frame().merge(cal, on="week", how="left").drop(columns="week")


def make_features(panel: pd.DataFrame, skus: list[str] | None = None) -> pd.DataFrame:
    """Add every candidate feature to a sku x week panel (columns sku, week, units, price).

    `skus` fixes the category list so training and prediction encode products
    identically. Rows keep NaN where history is too short; tree models handle it.
    """
    df = panel.sort_values(["sku", "week"]).reset_index(drop=True).copy()
    g = df.groupby("sku", sort=False)["units"]
    for k in (1, 2, 3, 4, 52):
        df[f"lag_{k}"] = g.shift(k)
    past = g.shift(1)  # rolling windows end at last week
    by = df["sku"]
    df["roll_mean_4"] = past.groupby(by).transform(lambda s: s.rolling(4, min_periods=1).mean())
    df["roll_mean_12"] = past.groupby(by).transform(lambda s: s.rolling(12, min_periods=1).mean())
    df["roll_std_4"] = past.groupby(by).transform(lambda s: s.rolling(4, min_periods=2).std())
    # >1 means the last month is above the last quarter: a simple momentum signal.
    df["trend_ratio"] = (df["roll_mean_4"] / df["roll_mean_12"].replace(0, np.nan)).fillna(1.0)
    df["price_lag_1"] = df.groupby("sku", sort=False)["price"].shift(1)
    df = pd.concat([df, _calendar(df["week"])], axis=1)
    categories = sorted(skus) if skus is not None else sorted(df["sku"].unique())
    df["sku"] = pd.Categorical(df["sku"], categories=categories)
    return df


def split_weeks(weeks: pd.Series) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Chronological train/validation/test windows (first and last week of each)."""
    split = config.settings()["forecasting"]["split"]
    w = np.sort(weeks.unique())
    n = len(w)
    a, b = int(n * split["train"]), int(n * (split["train"] + split["validation"]))
    return {"train": (w[0], w[a - 1]), "validation": (w[a], w[b - 1]), "test": (w[b], w[-1])}


def assign_split(df: pd.DataFrame, windows: dict) -> pd.Series:
    out = pd.Series("train", index=df.index)
    for name in ("validation", "test"):
        lo, hi = windows[name]
        out[(df["week"] >= lo) & (df["week"] <= hi)] = name
    return out

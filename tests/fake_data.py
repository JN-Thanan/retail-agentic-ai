"""Synthetic transactions shaped like UCI Online Retail II, for fast offline tests.

Includes the problems the cleaning step must fix: cancellations, returns,
zero prices, postage codes, duplicates and bulk outliers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WORDS = ["CHRISTMAS LIGHTS", "LUNCH BAG", "TEA CUP", "T-LIGHT HOLDER", "WRAP PAPER",
         "HEART SIGN", "CAKE STAND", "NOTEBOOK", "LANTERN", "DOORMAT"]


def make_fake_transactions(n_products: int = 30, seed: int = 0,
                           start: str = "2009-12-01", end: str = "2011-12-09") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    codes = [f"{20000 + i * 37:05d}" + ("A" if i % 7 == 0 else "") for i in range(n_products)]
    base = rng.uniform(1.5, 12, n_products)          # mean lines per day
    price = rng.uniform(0.8, 9.0, n_products).round(2)
    xmas_boost = rng.uniform(0.5, 3.0, n_products)

    rows = []
    invoice = 500000
    for day in days:
        season = 1 + np.exp(-((day.dayofyear - 330) / 25) ** 2)   # peak in late November
        for i, code in enumerate(codes):
            lam = base[i] * (1 + (season - 1) * xmas_boost[i]) * (0.3 if day.dayofweek == 5 else 1)
            for _ in range(rng.poisson(lam / 4)):
                invoice += 1
                rows.append((str(invoice), code, WORDS[i % len(WORDS)] + f" {i}",
                             int(rng.geometric(0.25) * rng.choice([1, 2, 6, 12])),
                             day + pd.Timedelta(hours=int(rng.integers(8, 18))), price[i],
                             float(rng.integers(12000, 18000)) if rng.random() > 0.2 else np.nan,
                             "United Kingdom"))
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "Price", "Customer ID", "Country"])
    # Problems the cleaning must remove.
    noise = df.sample(400, random_state=seed).copy()
    cancel = noise.iloc[:100].assign(Invoice=lambda d: "C" + d["Invoice"], Quantity=lambda d: -d["Quantity"])
    zero_price = noise.iloc[100:150].assign(Price=0.0)
    postage = noise.iloc[150:200].assign(StockCode="POST", Description="POSTAGE")
    bulk = noise.iloc[200:205].assign(Quantity=5000)
    dupes = noise.iloc[205:300]
    out = pd.concat([df, cancel, zero_price, postage, bulk, dupes], ignore_index=True)
    out["Description"] = out["Description"].astype("string")
    return out.sort_values("InvoiceDate").reset_index(drop=True)

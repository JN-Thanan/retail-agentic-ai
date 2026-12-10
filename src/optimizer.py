"""Optimality gap: how close is the agents' stock plan to the best possible one?

Adapted from the evaluation in Yoshizato et al. (2026, arXiv:2602.05524), which reports the
relative gap between each policy's reward and the optimum of a solved optimisation problem.

Benchmark (mixed-integer linear program, solved with scipy's HiGHS):
    maximise    sum_i margin_i * served_i                      expected margin covered
    subject to  served_i <= demand_i                            demand until the next delivery
                served_i <= on_hand_i + on_order_i + pack_i * cases_i
                sum_i pack_i * unit_cost_i * cases_i + sum_j fee_j * used_j <= spend
                pack_i * cases_i <= big_M_i * used_supplier(i)  delivery fee once per supplier
                cases_i integer >= 0, used_j binary
demand_i is the (promotion-adjusted) forecast over the planning horizon plus the product's lead
time - the same window the Inventory agent orders for - and `spend` is what the agents actually
spent on stock, so both plans use the same money. Safety stock is deliberately not rewarded: the
benchmark asks only how well the money covers expected demand.

    gap % = (optimal margin - agents' margin) / optimal margin x 100      (0 = as good as optimal)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _cover_demand(state: dict, stock: pd.DataFrame) -> pd.Series:
    f = pd.DataFrame(state["forecast"])
    h = state["request"]["horizon_weeks"]
    adj = state.get("demand_adjustments") or {}
    f["demand"] = f["forecast"] * f["sku"].map(adj).fillna(1.0).where(f["step"] <= h, 1.0)
    lead = stock.set_index("sku")["lead_time_days"].apply(lambda d: math.ceil(d / 7))
    window = f["sku"].map(lead).fillna(0) + h
    return f[f["step"] <= window].groupby("sku")["demand"].sum()


def optimality_gap(state: dict, stock: pd.DataFrame) -> dict:
    """Compare the agreed stock plan in `state` with the best plan for the same spend."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    s = stock.set_index("sku")
    demand = _cover_demand(state, stock).reindex(s.index).fillna(0.0)
    position = (s["on_hand"] + s["on_order"]).astype(float)
    margin = (s["sell_price"] - s["unit_cost"]).astype(float)
    pack, unit_cost = s["case_pack"].astype(float), s["unit_cost"].astype(float)

    inv = state["proposals"]["inventory"]
    ordered = pd.Series({a["target"]: a["quantity"] for a in inv["actions"]
                         if a["type"] == "reorder" and not a["target"].startswith("delivery")}, dtype=float)
    ordered = ordered.reindex(s.index).fillna(0.0)
    spend = float(inv["cost_gbp"])
    agent_margin = float((margin * np.minimum(demand, position + ordered)).sum())

    n = len(s)
    suppliers = sorted(s["supplier_id"].unique())
    m = len(suppliers)
    # variables: [cases (n) | served (n) | used (m)]
    c = np.concatenate([np.zeros(n), -margin.values, np.zeros(m)])
    max_cases = np.ceil(np.maximum(demand.values - position.values, 0) / pack.values) + 1
    rows, lo, hi = [], [], []

    def row() -> np.ndarray:
        return np.zeros(2 * n + m)

    for i in range(n):
        r = row(); r[n + i] = 1; r[i] = -pack.values[i]                 # served - pack*cases <= position
        rows.append(r); lo.append(-np.inf); hi.append(position.values[i])
        r = row(); r[i] = pack.values[i]; r[2 * n + suppliers.index(s["supplier_id"].iat[i])] = -pack.values[i] * max_cases[i]
        rows.append(r); lo.append(-np.inf); hi.append(0.0)              # order only if supplier is used
    r = row(); r[:n] = pack.values * unit_cost.values
    fees = s.groupby("supplier_id")["delivery_fee_gbp"].first().reindex(suppliers).values
    r[2 * n:] = fees
    rows.append(r); lo.append(-np.inf); hi.append(spend)                # same spend as the agents

    bounds = Bounds(np.concatenate([np.zeros(n), np.zeros(n), np.zeros(m)]),
                    np.concatenate([max_cases, demand.values, np.ones(m)]))
    integrality = np.concatenate([np.ones(n), np.zeros(n), np.ones(m)])
    res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), bounds=bounds,
               integrality=integrality, options={"time_limit": 10})
    if res.x is None:
        return {"optimal_margin_gbp": None, "agent_margin_gbp": round(agent_margin, 2), "gap_pct": None}
    best = max(-float(res.fun), agent_margin)  # time-limited solves can only make the benchmark weaker
    gap = (best - agent_margin) / best * 100 if best > 0 else 0.0
    return {"optimal_margin_gbp": round(best, 2), "agent_margin_gbp": round(agent_margin, 2),
            "gap_pct": round(max(gap, 0.0), 2), "spend_gbp": round(spend, 2)}

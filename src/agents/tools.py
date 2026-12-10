"""Tools: the only way agents read data or call the ML model.

Agents never invent numbers - every figure in a proposal comes from one of these
functions. Each call is logged (tool, arguments, result summary, time) so the
evidence cards show exactly what an agent looked at.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.agents.schemas import ToolCall
from src.data.store import DataStore
from src.forecasting.model import ForecastModel


def safety_factor(rows: pd.DataFrame, default: float) -> float:
    """The product's safety factor from its forecast rows (falls back to the fixed z)."""
    if "safety_factor" in rows and len(rows) and pd.notna(rows["safety_factor"].iat[0]):
        return float(rows["safety_factor"].iat[0])
    return float(default)


class RetailTools:
    def __init__(self, store: DataStore, model: ForecastModel | None):
        self.store = store
        self.model = model

    # ------------------------------------------------------------ forecasting
    def demand_forecast(self, horizon_weeks: int) -> pd.DataFrame:
        """ML forecast per product for the next `horizon_weeks` weeks."""
        if self.model is None:
            raise RuntimeError("No forecasting model loaded - train one in 02_forecasting.ipynb.")
        return self.model.forecast(self.store.panel, horizon_weeks)

    # -------------------------------------------------------------- inventory
    def stock_levels(self) -> pd.DataFrame:
        """Stock, cost, case size and supplier terms per product."""
        s = self.store
        return (s["stock"].merge(s["products"], on="sku")
                .merge(s["suppliers"], on="supplier_id"))

    def product_economics(self) -> pd.DataFrame:
        p = self.store["products"][["sku", "description", "sell_price", "unit_cost"]].copy()
        p["unit_margin"] = p["sell_price"] - p["unit_cost"]
        p["margin_pct"] = (p["unit_margin"] / p["sell_price"] * 100).round(1)
        return p

    # ------------------------------------------------------------------ sales
    def sales_trends(self, window_weeks: int = 4) -> pd.DataFrame:
        """Recent demand vs the previous window and vs the same weeks last year."""
        panel = self.store.panel
        end = panel["week"].max()

        def avg(start_offset: int, length: int) -> pd.Series:
            hi = end - pd.Timedelta(weeks=start_offset)
            lo = hi - pd.Timedelta(weeks=length - 1)
            sub = panel[(panel["week"] >= lo) & (panel["week"] <= hi)]
            return sub.groupby("sku")["units"].mean()

        df = pd.DataFrame({"recent_avg": avg(0, window_weeks),
                           "previous_avg": avg(window_weeks, window_weeks),
                           "last_year_avg": avg(52, window_weeks)})
        df["growth_pct"] = ((df["recent_avg"] / df["previous_avg"].replace(0, np.nan) - 1) * 100).round(1)
        df["yoy_pct"] = ((df["recent_avg"] / df["last_year_avg"].replace(0, np.nan) - 1) * 100).round(1)
        return df.reset_index().merge(self.store["products"][["sku", "description"]], on="sku")

    # -------------------------------------------------------------- workforce
    def staff_roster(self) -> pd.DataFrame:
        return self.store["staff"].copy()

    def workload_parameters(self) -> dict[str, float]:
        wf = config.settings()["agents"]["workforce"]
        sim = config.settings()["simulation"]
        return {
            "units_per_staff_hour": self.store.param("units_per_staff_hour"),
            "base_hours_per_week": wf["base_hours_per_week"],
            "supervisor_hours_min": wf["supervisor_hours_min"],
            "service_buffer": wf["service_buffer"],
            "overtime_multiplier": sim["overtime_multiplier"],
            "max_overtime_hours": sim["max_overtime_hours"],
            "agency_hourly_rate_gbp": sim["agency_hourly_rate_gbp"],
            "max_agency_hours": sim["max_agency_hours"],
        }

    # ---------------------------------------------------------------- finance
    def weekly_fixed_costs(self) -> dict[str, float]:
        """Average weekly operating expenses over the last three months."""
        exp = self.store["expenses"].sort_values("month").tail(3)
        fixed_cols = list(config.settings()["simulation"]["expenses_monthly"])
        weekly = exp[fixed_cols].mean() * 12 / 52
        return {**{k: round(float(v), 2) for k, v in weekly.items()},
                "total": round(float(weekly.sum()), 2),
                "variable_cost_rate": config.settings()["simulation"]["variable_cost_rate"]}

    def suggest_budget(self, forecast: pd.DataFrame, horizon_weeks: int) -> float:
        """A realistic budget for the horizon, priced with the same rules the agents use.

        Stock: restock each product to the Inventory agent's order-up-to level (demand over
        horizon + supplier lead time, plus safety stock, in whole cases, plus delivery fees).
        Staff: the hours the forecast requires (never below contracted hours).
        Both are then multiplied by the finance headroom (10% by default).
        """
        cfg = config.settings()["agents"]
        need_weeks = horizon_weeks + cfg["orchestrator"]["forecast_buffer_weeks"]
        if forecast["step"].max() < need_weeks:  # lead times need weeks beyond the horizon
            forecast = self.demand_forecast(need_weeks)
        purchases, fees = 0.0, {}
        for item in self.stock_levels().itertuples():
            lead_weeks = math.ceil(item.lead_time_days / 7)
            f = forecast[(forecast["sku"] == item.sku) & (forecast["step"] <= horizon_weeks + lead_weeks)]
            z = safety_factor(f, cfg["inventory"]["service_z"])
            need = f["forecast"].sum() + z * math.sqrt((f["std"] ** 2).sum()) - (item.on_hand + item.on_order)
            if need > 0:
                purchases += math.ceil(need / item.case_pack) * item.case_pack * item.unit_cost
                fees[item.supplier_id] = item.delivery_fee_gbp
        purchases += sum(fees.values())

        wp = self.workload_parameters()
        units = float(forecast.loc[forecast["step"] <= horizon_weeks, "forecast"].sum())
        hours = wp["base_hours_per_week"] * horizon_weeks + units / wp["units_per_staff_hour"]
        staff = self.store["staff"]
        contracted = float(staff.loc[staff["available"], "contracted_hours"].sum()) * horizon_weeks
        labour = max(hours, contracted) * float(staff["hourly_wage_gbp"].mean())
        return round((purchases + labour) * cfg["finance"]["budget_headroom"], -2)


class ToolSession:
    """Wraps RetailTools for one agent turn and records every call."""

    def __init__(self, tools: RetailTools):
        self._tools = tools
        self.log: list[ToolCall] = []

    def call(self, name: str, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = getattr(self._tools, name)(**kwargs)
        self.log.append(ToolCall(tool=name, args={k: _summary(v) for k, v in kwargs.items()},
                                 result=_summary(result),
                                 ms=round((time.perf_counter() - start) * 1000, 1)))
        return result


def _summary(value: Any) -> Any:
    """Short, JSON-friendly description of a tool argument or result."""
    if isinstance(value, pd.DataFrame):
        return f"table {len(value)} rows x {len(value.columns)} cols"
    if isinstance(value, dict):
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in list(value.items())[:8]}
    if isinstance(value, float):
        return round(value, 2)
    return value

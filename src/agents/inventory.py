"""Inventory Intelligence Agent: stock gaps and reorder proposals.

Policy: periodic review, order-up-to level. For each product
    order-up-to = demand over (review period + lead time) + safety stock
    safety stock = k x forecast std x sqrt(weeks covered)
k is the fixed z (original), or the model's learned error quantile, higher for products
flagged as volatile (improvements.conformal_intervals / volatility_flags in settings).
    order       = order-up-to - (on hand + on order), rounded up to whole cases
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src import config
from src.agents.base import BaseAgent, TurnContext
from src.agents.schemas import Action, AgentProposal
from src.agents.tools import ToolSession, safety_factor

PRIORITY_RANK = {"essential": 0, "standard": 1, "discretionary": 2}


class InventoryAgent(BaseAgent):
    name = "inventory"
    role = "Inventory Intelligence Agent"

    def propose(self, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        z = config.settings()["agents"]["inventory"]["service_z"]
        stock = tools.call("stock_levels")
        lines = self._order_lines(ctx, stock, z)
        promoted = set(ctx.proposals.get("sales", {}).get("metrics", {}).get("demand_adjustments", {}))
        promo_risk = sorted(set(lines.loc[lines["critical"], "sku"]) & promoted)

        orders = lines[lines["qty"] > 0]
        actions = self._actions(orders)
        critical = lines[lines["critical"]]
        risks = [f"{r.sku} may sell out before delivery: {r.on_hand:.0f} on hand vs "
                 f"{r.lead_demand:.0f} demand during its {r.lead_time_days}-day lead time."
                 for r in critical.itertuples()]
        volatile = lines[lines["volatile"]]
        if len(volatile):
            risks.append(f"{len(volatile)} product(s) are hard to forecast (large past errors or erratic demand): "
                         f"{', '.join(volatile['sku'].head(6))}" + (" ..." if len(volatile) > 6 else "")
                         + f" - extra safety stock (k = {volatile['safety_factor'].iat[0]:.2f}).")
        weak = orders[orders["reliability"] < 0.9]["supplier_id"].unique()
        risks += [f"Supplier {s} delivers on time only {stock.loc[stock['supplier_id'] == s, 'reliability'].iat[0]:.0%} of the time."
                  for s in weak]
        top = orders.sort_values("cost", ascending=False).head(3)
        return AgentProposal(
            agent="inventory", round=ctx.round, actions=actions,
            evidence=[f"{len(orders)} of {len(lines)} products are below their order-up-to level; "
                      f"{len(critical)} risk a stockout before replenishment."]
                     + [f"{r.sku}: need {r.target:.0f} units (forecast {r.demand_cover:.0f} + safety {r.safety:.0f}), "
                        f"have {r.position:.0f} -> order {r.qty:.0f} (£{r.cost:,.0f})" for r in top.itertuples()],
            risks=risks,
            assumptions=[self._safety_note(lines, z),
                         "Open purchase orders arrive within their supplier lead time."],
            essential_cost_gbp=self._cost(orders[orders["priority"] == "essential"]),
            metrics={"order_lines": len(orders), "order_units": int(orders["qty"].sum()),
                     "critical_skus": critical["sku"].tolist(), "promo_stock_risk": promo_risk,
                     "suppliers_used": int(orders["supplier_id"].nunique()),
                     "volatile_skus": volatile["sku"].tolist()},
        )

    def _order_lines(self, ctx: TurnContext, stock: pd.DataFrame, z: float) -> pd.DataFrame:
        f = ctx.forecast
        rows = []
        for item in stock.itertuples():
            lead_weeks = math.ceil(item.lead_time_days / 7)
            fs = f[f["sku"] == item.sku].sort_values("step")
            cover = fs[fs["step"] <= ctx.horizon + lead_weeks]
            demand_cover = cover["demand"].sum()
            factor = safety_factor(fs, z)
            volatile = bool(fs["volatile"].iat[0]) if "volatile" in fs and len(fs) else False
            safety = factor * math.sqrt((cover["std"] ** 2).sum())
            lead_demand = fs[fs["step"] <= lead_weeks]["demand"].sum()
            horizon_demand = fs[fs["step"] <= ctx.horizon]["demand"].sum()
            position = item.on_hand + item.on_order
            target = demand_cover + safety
            need = max(target - position, 0)
            qty = math.ceil(need / item.case_pack) * item.case_pack if need > 0 else 0
            critical = item.on_hand < lead_demand
            priority = ("essential" if critical else
                        "standard" if position < horizon_demand + lead_demand else "discretionary")
            rows.append({"sku": item.sku, "supplier_id": item.supplier_id, "on_hand": item.on_hand,
                         "on_order": item.on_order, "position": position, "lead_time_days": item.lead_time_days,
                         "lead_demand": lead_demand, "demand_cover": demand_cover, "safety": safety,
                         "target": target, "qty": qty, "case_pack": item.case_pack, "unit_cost": item.unit_cost,
                         "margin": item.sell_price - item.unit_cost, "delivery_fee": item.delivery_fee_gbp,
                         "reliability": item.reliability, "critical": bool(critical), "priority": priority,
                         "safety_factor": factor, "volatile": volatile})
        df = pd.DataFrame(rows)
        df["cost"] = df["qty"] * df["unit_cost"]
        return df

    @staticmethod
    def _safety_note(lines: pd.DataFrame, z: float) -> str:
        factors = sorted(set(lines["safety_factor"].round(2)))
        if factors == [round(z, 2)]:
            return f"Safety stock at z = {z} (about 95% cycle service level)."
        return ("Safety stock from the model's own past errors: k = "
                + " / ".join(f"{f:.2f}" for f in factors) + " (95% of errors covered; 98% for volatile products).")

    @staticmethod
    def _cost(lines: pd.DataFrame) -> float:
        """Item cost plus one delivery fee per supplier used."""
        if lines.empty:
            return 0.0
        fees = lines.groupby("supplier_id")["delivery_fee"].first().sum()
        return round(float(lines["cost"].sum() + fees), 2)

    @staticmethod
    def _actions(orders: pd.DataFrame) -> list[Action]:
        actions = [Action(type="reorder", target=r.sku, quantity=int(r.qty), cost_gbp=round(r.cost, 2),
                          priority=r.priority,
                          detail=f"{r.supplier_id}, lead {r.lead_time_days}d, stock {r.on_hand:.0f}, "
                                 f"target {r.target:.0f}" + (" - stockout risk" if r.critical else ""))
                   for r in orders.sort_values("priority", key=lambda s: s.map(PRIORITY_RANK)).itertuples()]
        for sup, grp in orders.groupby("supplier_id"):
            best = min(grp["priority"], key=PRIORITY_RANK.get)
            actions.append(Action(type="reorder", target=f"delivery {sup}", quantity=0,
                                  cost_gbp=round(float(grp["delivery_fee"].iat[0]), 2), priority=best,
                                  detail=f"Delivery fee for {len(grp)} line(s)"))
        return actions

    def fit_to_cap(self, proposal, ctx, tools):
        """Keep essential lines, then the best-value lines (and part-cases) that fit the cap."""
        z = config.settings()["agents"]["inventory"]["service_z"]
        lines = self._order_lines(ctx, self.tools.stock_levels(), z)  # same inputs as propose()
        lines = lines[lines["qty"] > 0].copy()
        lines["value"] = lines["margin"] / lines["unit_cost"]  # margin earned per £ spent
        lines["rank"] = lines["priority"].map(PRIORITY_RANK)
        chosen = lines[lines["priority"] == "essential"].copy()
        for _, line in lines[lines["priority"] != "essential"].sort_values(["rank", "value"], ascending=[True, False]).iterrows():
            trial = pd.concat([chosen, line.to_frame().T])
            if self._cost(trial) <= ctx.cap:
                chosen = trial
                continue
            # Part of the line: as many whole cases as the remaining money allows.
            head_room = ctx.cap - self._cost(pd.concat([chosen, line.to_frame().T.assign(qty=0, cost=0.0)]))
            cases = int(np.floor(head_room / (line["case_pack"] * line["unit_cost"]))) if head_room > 0 else 0
            if cases > 0:
                part = line.copy()
                part["qty"], part["cost"] = cases * line["case_pack"], cases * line["case_pack"] * line["unit_cost"]
                chosen = pd.concat([chosen, part.to_frame().T])
        dropped = len(lines) - len(chosen)
        proposal.actions = self._actions(chosen.infer_objects())
        proposal.metrics.update(order_lines=len(chosen), order_units=int(chosen["qty"].sum()),
                                lines_dropped=dropped)
        if dropped:
            proposal.risks.append(f"{dropped} non-critical reorder line(s) dropped to fit the budget.")
        return proposal

    def facts(self, proposal, ctx):
        m = proposal.metrics
        return {"order_lines": m["order_lines"], "order_units": m["order_units"],
                "cost_gbp": proposal.cost_gbp, "essential_cost_gbp": proposal.essential_cost_gbp,
                "critical_skus": m["critical_skus"][:8], "promoted_skus_short_of_stock": m["promo_stock_risk"],
                "top_orders": proposal.evidence[1:]}

    def fallback_message(self, proposal, ctx):
        m = proposal.metrics
        text = (f"I propose {m['order_lines']} reorder lines ({m['order_units']:,} units, £{proposal.cost_gbp:,.0f}); "
                f"£{proposal.essential_cost_gbp:,.0f} of it is essential to avoid stockouts on "
                f"{len(m['critical_skus'])} product(s).")
        if m["promo_stock_risk"]:
            text += (f" Sales: {', '.join(m['promo_stock_risk'])} cannot be restocked before the promotion "
                     f"starts - can we drop them?")
        return text

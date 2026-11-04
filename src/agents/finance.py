"""Financial Performance Agent: costs every proposal and checks the budget.

It estimates what the plan earns (revenue limited by stock and staff capacity),
what it costs, and - when spending exceeds the budget - sets a cap for each
agent. Budget is protected in tiers: essentials first (critical stock and the
staff hours the forecast requires), then promotions are cut, then the
remaining stock and staff extras are scaled down proportionally.
"""
from __future__ import annotations

import math

import pandas as pd

from src.agents.base import BaseAgent, TurnContext
from src.agents.schemas import Action, AgentProposal
from src.agents.tools import ToolSession

SPENDERS = ("sales", "inventory", "workforce")


class FinanceAgent(BaseAgent):
    name = "finance"
    role = "Financial Performance Agent"

    def propose(self, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        props = {k: AgentProposal.model_validate(ctx.proposals[k]) for k in SPENDERS}
        fixed = tools.call("weekly_fixed_costs")
        stock = tools.call("stock_levels")
        wp = tools.call("workload_parameters")
        budget = ctx.request.budget_gbp
        h = ctx.horizon

        spend = {k: p.cost_gbp for k, p in props.items()}
        essential = {k: p.essential_cost_gbp for k, p in props.items()}
        total, total_essential = sum(spend.values()), sum(essential.values())
        fin = self._financials(ctx, props, stock, fixed, wp)

        over = total - budget
        infeasible = total_essential > budget
        caps = self._caps(spend, essential, budget) if over > 0.5 else {}
        actions = [Action(type="budget_allocation", target=k, quantity=round(caps.get(k, spend[k]), 2),
                          cost_gbp=0.0, priority="essential" if essential[k] else "standard",
                          detail=f"proposed £{spend[k]:,.0f}" + (f", cap £{caps[k]:,.0f}" if k in caps else ", approved"))
                   for k in SPENDERS]
        risks = []
        if infeasible:
            risks.append(f"Essential spending (£{total_essential:,.0f}) exceeds the budget (£{budget:,.0f}) "
                         f"by £{total_essential - budget:,.0f}: the owner must raise the budget or accept stockouts.")
        if fin["net_contribution_gbp"] < 0:
            risks.append(f"The plan loses £{-fin['net_contribution_gbp']:,.0f} after fixed costs over the horizon.")
        if fin["lost_sales_units"] > 0:
            risks.append(f"About {fin['lost_sales_units']:,.0f} units of demand cannot be served "
                         f"(service level {fin['service_level_pct']:.1f}%).")
        return AgentProposal(
            agent="finance", round=ctx.round, actions=actions,
            evidence=[f"Proposed spend £{total:,.0f} vs budget £{budget:,.0f} "
                      f"(stock £{spend['inventory']:,.0f}, staff £{spend['workforce']:,.0f}, "
                      f"promotions £{spend['sales']:,.0f}).",
                      f"Expected revenue £{fin['expected_revenue_gbp']:,.0f}, gross profit "
                      f"£{fin['gross_profit_gbp']:,.0f} ({fin['gross_margin_pct']:.1f}%), "
                      f"net contribution after £{fin['fixed_costs_gbp']:,.0f} fixed costs "
                      f"£{fin['net_contribution_gbp']:,.0f}."],
            risks=risks,
            assumptions=["Stock bought now is cash spent now; only units sold count as cost of goods.",
                         f"Fixed costs are £{fixed['total']:,.0f} per week (average of the last 3 months).",
                         "Orders with lead times longer than the horizon do not add sellable stock."],
            cost_gbp=0.0,
            metrics={"budget_gbp": budget, "total_spend_gbp": round(total, 2),
                     "essential_spend_gbp": round(total_essential, 2), "over_budget_gbp": round(max(over, 0), 2),
                     "within_budget": over <= 0.5, "infeasible": infeasible, "caps": caps,
                     "spend": spend, **fin, "horizon_weeks": h},
        )

    @staticmethod
    def _caps(spend: dict, essential: dict, budget: float) -> dict[str, float]:
        """Tiered allocation: essentials, then stock and staff extras; promotions get what is left."""
        if sum(essential.values()) >= budget:
            return {k: round(essential[k], 2) for k in SPENDERS}
        left = budget - sum(essential.values())
        core_extra = {k: max(spend[k] - essential[k], 0) for k in ("inventory", "workforce")}
        core_total = sum(core_extra.values())
        caps = {}
        if core_total <= left:
            caps.update({k: spend[k] for k in core_extra})
            caps["sales"] = min(spend["sales"], left - core_total)
        else:
            factor = left / core_total
            caps.update({k: essential[k] + core_extra[k] * factor for k in core_extra})
            caps["sales"] = 0.0
        return {k: round(v, 2) for k, v in caps.items()}

    @staticmethod
    def _financials(ctx: TurnContext, props: dict, stock: pd.DataFrame, fixed: dict, wp: dict) -> dict:
        """Revenue and profit over the horizon, limited by stock and dispatch capacity."""
        h = ctx.horizon
        demand = (ctx.forecast[ctx.forecast["step"] <= h].groupby("sku")["demand"].sum())
        ordered = {a.target: a.quantity for a in props["inventory"].actions if not a.target.startswith("delivery")}
        promos = {a.target for a in props["sales"].actions}
        discount = props["sales"].metrics.get("discount_cost_gbp", 0.0)

        s = stock.set_index("sku")
        arrives = s["lead_time_days"] <= h * 7  # only orders that land within the horizon can be sold
        supply = s["on_hand"] + s["on_order"] + pd.Series(ordered).reindex(s.index).fillna(0) * arrives
        sold = pd.concat([demand, supply], axis=1).min(axis=1)

        wf = props["workforce"].metrics
        capacity_units = max(wf["planned_hours"] - wp["base_hours_per_week"] * h, 0) * wp["units_per_staff_hour"]
        if sold.sum() > capacity_units > 0:  # not enough people to pick and pack every order
            sold = sold * capacity_units / sold.sum()

        revenue = float((sold * s["sell_price"]).sum()) - (discount if promos else 0.0)
        cogs = float((sold * s["unit_cost"]).sum())
        gross = revenue - cogs
        variable = revenue * fixed["variable_cost_rate"]
        fixed_total = fixed["total"] * h
        net = gross - variable - props["workforce"].cost_gbp - props["sales"].cost_gbp - fixed_total
        lost = float(demand.sum() - sold.sum())
        return {"expected_revenue_gbp": round(revenue, 2), "cogs_gbp": round(cogs, 2),
                "gross_profit_gbp": round(gross, 2),
                "gross_margin_pct": round(gross / revenue * 100, 1) if revenue else 0.0,
                "variable_costs_gbp": round(variable, 2), "fixed_costs_gbp": round(fixed_total, 2),
                "staffing_cost_gbp": props["workforce"].cost_gbp, "promotion_cost_gbp": props["sales"].cost_gbp,
                "purchase_cost_gbp": props["inventory"].cost_gbp,
                "net_contribution_gbp": round(net, 2),
                "lost_sales_units": round(max(lost, 0)),
                "service_level_pct": round(float(sold.sum() / demand.sum() * 100), 1) if demand.sum() else 100.0,
                "dispatch_capacity_units": None if math.isinf(capacity_units) else round(capacity_units)}

    def facts(self, proposal, ctx):
        m = proposal.metrics
        keys = ["budget_gbp", "total_spend_gbp", "essential_spend_gbp", "over_budget_gbp", "within_budget",
                "infeasible", "caps", "expected_revenue_gbp", "gross_profit_gbp", "net_contribution_gbp",
                "service_level_pct"]
        return {k: m[k] for k in keys}

    def fallback_message(self, proposal, ctx):
        m = proposal.metrics
        if m["within_budget"]:
            return (f"Approved: total spend £{m['total_spend_gbp']:,.0f} is within the £{m['budget_gbp']:,.0f} budget. "
                    f"Expected revenue £{m['expected_revenue_gbp']:,.0f}, gross profit £{m['gross_profit_gbp']:,.0f}.")
        caps = ", ".join(f"{k} £{v:,.0f}" for k, v in m["caps"].items())
        if m["infeasible"]:
            return (f"Even the essentials (£{m['essential_spend_gbp']:,.0f}) exceed the £{m['budget_gbp']:,.0f} budget. "
                    f"I am capping everyone at essentials ({caps}) and escalating to the owner.")
        return (f"Challenge: proposals total £{m['total_spend_gbp']:,.0f}, £{m['over_budget_gbp']:,.0f} over the "
                f"£{m['budget_gbp']:,.0f} budget. Please revise to these caps: {caps}.")

"""Sales & Customer Insights Agent: trends, promotions and demand adjustments.

It runs first in each round because its promotions change expected demand,
which Inventory and Workforce then plan around (shared via demand_adjustments).
"""
from __future__ import annotations

from typing import Any

from src import config
from src.agents.base import BaseAgent, TurnContext, top_n
from src.agents.schemas import Action, AgentProposal
from src.agents.tools import ToolSession


class SalesAgent(BaseAgent):
    name = "sales"
    role = "Sales & Customer Insights Agent"

    def propose(self, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        cfg = config.settings()["agents"]["sales"]
        trends = tools.call("sales_trends", window_weeks=cfg["trend_window_weeks"])
        stock = tools.call("stock_levels")
        econ = tools.call("product_economics")
        weekly = ctx.weekly_demand()

        df = (trends.merge(stock[["sku", "on_hand"]], on="sku")
              .merge(econ[["sku", "sell_price", "margin_pct"]], on="sku"))
        df["forecast_weekly"] = df["sku"].map(weekly).fillna(0)
        df["cover_weeks"] = (df["on_hand"] / df["forecast_weekly"].clip(lower=0.1)).round(1)

        candidates = self._candidates(df, ctx, cfg)
        actions, adjustments = [], {}
        h = ctx.horizon
        for row in candidates:
            extra = row["forecast_weekly"] * cfg["promotion_uplift"] * h
            adjustments[row["sku"]] = 1 + cfg["promotion_uplift"]
            actions.append(Action(
                type="promotion", target=row["sku"], quantity=round(extra),
                cost_gbp=cfg["promotion_fee_gbp"] * h, priority="discretionary",
                detail=(f"{cfg['promotion_discount']:.0%} off for {h} wk - {row['reason']}; "
                        f"cover {row['cover_weeks']} wk, trend {row['growth_pct']:+.0f}%")))

        f = ctx.forecast[ctx.forecast["step"] <= h].merge(econ[["sku", "sell_price"]], on="sku")
        units = float(f["forecast"].sum())
        revenue = float((f["forecast"] * f["sell_price"]).sum())
        recent_units = float(df["recent_avg"].sum() * h)
        growth, decline = top_n(df, "growth_pct"), top_n(df, "growth_pct", ascending=True)
        discount_cost = sum(a.quantity / cfg["promotion_uplift"] * (1 + cfg["promotion_uplift"])
                            * cfg["promotion_discount"] * float(df.loc[df["sku"] == a.target, "sell_price"].iat[0])
                            for a in actions)
        return AgentProposal(
            agent="sales", round=ctx.round, actions=actions,
            evidence=[
                f"ML forecast: {units:,.0f} units (£{revenue:,.0f}) over {h} week(s) vs "
                f"{recent_units:,.0f} units at the recent run rate.",
                "Fastest growing: " + ", ".join(f"{r['sku']} ({r['growth_pct']:+.0f}%)" for r in growth),
                "Declining: " + ", ".join(f"{r['sku']} ({r['growth_pct']:+.0f}%)" for r in decline),
            ],
            risks=([f"Promotions give up about £{discount_cost:,.0f} of revenue in discounts."] if actions else [])
                  + [f"{r['sku']} demand is falling ({r['growth_pct']:+.0f}% vs previous {cfg['trend_window_weeks']} weeks)."
                     for r in decline if r["growth_pct"] < -20],
            assumptions=[f"A {cfg['promotion_discount']:.0%} discount lifts demand by "
                         f"{cfg['promotion_uplift']:.0%} (no historical promotion data)."] if actions else [],
            metrics={"forecast_units": round(units), "forecast_revenue_gbp": round(revenue, 2),
                     "promotions": len(actions), "promotion_extra_units": sum(a.quantity for a in actions),
                     "discount_cost_gbp": round(discount_cost, 2), "demand_adjustments": adjustments},
        )

    def _candidates(self, df, ctx: TurnContext, cfg: dict[str, Any]) -> list[dict]:
        """Overstocked products first; best sellers too when the owner asks for promotions."""
        directive = ctx.directives.get("sales", {})
        limit = cfg["max_promotions_push"] if (ctx.has("promotion_push") or ctx.has("clear_overstock")) \
            else cfg["max_promotions"]
        if ctx.has("cut_costs"):
            limit = 0
        limit = min(limit, directive.get("max_promotions", limit))
        dropped = set(directive.get("drop", []))

        over = df[(df["cover_weeks"] >= cfg["overstock_cover_weeks"]) & ~df["sku"].isin(dropped)]
        over = over.sort_values(["cover_weeks", "growth_pct"], ascending=[False, True])
        picks = [dict(r, reason="overstock") for r in over.to_dict("records")]
        if ctx.has("promotion_push"):
            hot = df[(df["growth_pct"] > 10) & (df["margin_pct"] >= 40) & ~df["sku"].isin(dropped)
                     & ~df["sku"].isin(over["sku"])].sort_values("growth_pct", ascending=False)
            picks = [dict(r, reason="growing best seller") for r in hot.head(2).to_dict("records")] + picks
        return picks[:limit]

    def fit_to_cap(self, proposal: AgentProposal, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        kept, total = [], 0.0
        for action in proposal.actions:  # already ordered by priority
            if total + action.cost_gbp <= ctx.cap:
                kept.append(action)
                total += action.cost_gbp
        keep = {a.target for a in kept}
        proposal.actions = kept
        adj = proposal.metrics["demand_adjustments"]
        proposal.metrics["demand_adjustments"] = {k: v for k, v in adj.items() if k in keep}
        proposal.metrics["promotions"] = len(kept)
        return proposal

    def facts(self, proposal, ctx):
        return {"forecast_units": proposal.metrics["forecast_units"],
                "forecast_revenue_gbp": proposal.metrics["forecast_revenue_gbp"],
                "promotions": [{"sku": a.target, "extra_units": a.quantity, "why": a.detail} for a in proposal.actions],
                "promotion_cost_gbp": proposal.cost_gbp,
                "trend_evidence": proposal.evidence[1:]}

    def fallback_message(self, proposal, ctx):
        m = proposal.metrics
        promo = (f" I propose {m['promotions']} promotion(s) on {', '.join(a.target for a in proposal.actions)}, "
                 f"adding about {m['promotion_extra_units']:,.0f} units of demand - Inventory and Workforce, "
                 f"please plan for it." if proposal.actions else " No promotions this round.")
        return (f"The ML forecast is {m['forecast_units']:,.0f} units worth £{m['forecast_revenue_gbp']:,.0f} "
                f"over {ctx.horizon} week(s).{promo}")

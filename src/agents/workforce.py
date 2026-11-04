"""Workforce Planning Agent: staff hours needed for the forecast workload.

Required hours = base hours + forecast units / units per staff hour.
Hours are filled from the cheapest source first: contracted hours (always
paid), extra hours of available staff, agency temps, then overtime - subject
to supervisor cover and the owner's cap on weekly hours.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.agents.base import BaseAgent, TurnContext
from src.agents.schemas import Action, AgentProposal
from src.agents.tools import ToolSession


@dataclass
class Pool:
    """A block of hours available at one hourly cost."""
    source: str        # contracted | extra | overtime | agency
    staff: str
    role: str
    rate: float
    capacity: float
    hours: float = 0.0


def _pools(roster: pd.DataFrame, wp: dict) -> list[Pool]:
    pools = []
    for s in roster[roster["available"]].itertuples():
        who = f"{s.staff_id} {s.name}"
        pools.append(Pool("contracted", who, s.role, s.hourly_wage_gbp, s.contracted_hours))
        pools.append(Pool("extra", who, s.role, s.hourly_wage_gbp, s.max_hours - s.contracted_hours))
        if s.contract == "full_time":
            pools.append(Pool("overtime", who, s.role, s.hourly_wage_gbp * wp["overtime_multiplier"],
                              wp["max_overtime_hours"]))
    pools.append(Pool("agency", "Agency temps", "agency", wp["agency_hourly_rate_gbp"], wp["max_agency_hours"]))
    return pools


def allocate(roster: pd.DataFrame, wp: dict, target_hours: float,
             max_hours: float | None = None) -> list[Pool]:
    """Fill `target_hours` for one week at the lowest cost.

    Contracted hours are always paid (mandatory). Supervisor cover is met next.
    `max_hours` caps total hours (the owner's constraint).
    """
    pools = _pools(roster, wp)
    for p in pools:
        if p.source == "contracted":
            p.hours = p.capacity

    def total() -> float:
        return sum(p.hours for p in pools)

    def take(pool: Pool, wanted: float) -> None:
        room = pool.capacity - pool.hours
        if max_hours is not None:
            room = min(room, max_hours - total())
        pool.hours += max(min(room, wanted), 0)

    sup_hours = sum(p.hours for p in pools if p.role == "supervisor")
    for p in sorted([p for p in pools if p.role == "supervisor" and p.source != "contracted"], key=lambda p: p.rate):
        if sup_hours >= wp["supervisor_hours_min"]:
            break
        before = p.hours
        take(p, wp["supervisor_hours_min"] - sup_hours)
        sup_hours += p.hours - before
    for p in sorted([p for p in pools if p.source != "contracted"], key=lambda p: p.rate):
        if total() >= target_hours:
            break
        take(p, target_hours - total())
    return [p for p in pools if p.hours > 0]


class WorkforceAgent(BaseAgent):
    name = "workforce"
    role = "Workforce Planning Agent"

    def propose(self, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        return self._plan(ctx, tools)

    def fit_to_cap(self, proposal, ctx, tools):
        """Shrink the service buffer (never the required hours) until the plan fits the cap."""
        full, essential = proposal.cost_gbp, proposal.essential_cost_gbp
        scale = min(max((ctx.cap - essential) / (full - essential), 0.0), 1.0) if full > essential else 0.0
        while True:
            revised = self._plan(ctx, tools, buffer=proposal.metrics["buffer"] * scale, logged=False)
            if sum(a.cost_gbp for a in revised.actions) <= ctx.cap or scale <= 0:
                break
            scale = max(scale - 0.1, 0.0)
        revised.evidence = proposal.evidence
        revised.tool_log = proposal.tool_log
        return revised

    def _plan(self, ctx: TurnContext, tools: ToolSession, buffer: float | None = None,
              logged: bool = True) -> AgentProposal:
        call = tools.call if logged else (lambda name, **kw: getattr(self.tools, name)(**kw))
        roster = call("staff_roster")
        wp = call("workload_parameters")
        if buffer is None:
            buffer = 0.0 if ctx.has("cut_costs") else wp["service_buffer"] * (2 if ctx.has("protect_service") else 1)
        weekly_units = (ctx.forecast[ctx.forecast["step"] <= ctx.horizon]
                        .groupby("step")["demand"].sum())
        max_hours = ctx.request.max_staff_hours

        rows, weeks, essential_cost = [], [], 0.0
        for step, units in weekly_units.items():
            required = wp["base_hours_per_week"] + units / wp["units_per_staff_hour"]
            # Essential: the cheapest way to cover the required hours.
            essential = allocate(roster, wp, required, max_hours)
            essential_cost += sum(p.hours * p.rate for p in essential)
            plan = allocate(roster, wp, required * (1 + buffer), max_hours)
            planned = sum(p.hours for p in plan)
            weeks.append({"week": int(step), "units": round(units), "required_hours": round(required, 1),
                          "planned_hours": round(planned, 1),
                          "shortfall_hours": round(max(required - planned, 0), 1)})
            rows += [{"week": int(step), **vars(p)} for p in plan]

        plan_df = pd.DataFrame(rows)
        plan_df["cost"] = plan_df["hours"] * plan_df["rate"]
        agg = (plan_df.groupby(["source", "staff", "role", "rate"], as_index=False)
               .agg(hours=("hours", "sum"), cost=("cost", "sum")))
        type_of = {"contracted": "shift", "extra": "shift", "overtime": "overtime", "agency": "agency"}
        actions = []
        for r in agg.sort_values(["source", "staff"]).itertuples():
            priority = "essential" if r.source == "contracted" else "standard"
            actions.append(Action(type=type_of[r.source], target=r.staff, quantity=round(r.hours, 1),
                                  cost_gbp=round(r.cost, 2), priority=priority,
                                  detail=f"{r.role}, {r.source} hours at £{r.rate:.2f}/h"))
        wk = pd.DataFrame(weeks)
        shortfall = float(wk["shortfall_hours"].sum())
        on_leave = roster.loc[~roster["available"], "name"].tolist()
        risks = []
        if shortfall > 0:
            worst = wk.loc[wk["shortfall_hours"].idxmax()]
            risks.append(f"Short of {shortfall:.0f} staff hours (worst: week {worst['week']}, "
                         f"{worst['shortfall_hours']:.0f} h) - orders may ship late.")
        if (agg["source"] == "agency").any():
            risks.append("Relies on agency temps, who need induction and are less productive.")
        contracted = float(roster.loc[roster["available"], "contracted_hours"].sum())
        if max_hours is not None and contracted > max_hours:
            risks.append(f"Contracted hours ({contracted:.0f} h/week) already exceed the owner's cap of "
                         f"{max_hours:.0f} h; they are paid regardless.")
        if on_leave:
            risks.append(f"Unavailable this period: {', '.join(on_leave)}.")
        return AgentProposal(
            agent="workforce", round=ctx.round, actions=actions,
            evidence=[f"Week {w['week']}: {w['units']:,} units -> {w['required_hours']} h required, "
                      f"{w['planned_hours']} h planned" for w in weeks]
                     + [f"Productivity {wp['units_per_staff_hour']} units per staff hour; "
                        f"{wp['base_hours_per_week']} base hours per week."],
            risks=risks,
            assumptions=[f"Service buffer of {buffer:.0%} extra hours above the minimum.",
                         f"Contracted hours are paid even when not needed; agency at £{wp['agency_hourly_rate_gbp']}/h."],
            essential_cost_gbp=round(essential_cost, 2),
            metrics={"required_hours": round(float(wk["required_hours"].sum()), 1),
                     "planned_hours": round(float(wk["planned_hours"].sum()), 1),
                     "shortfall_hours": round(shortfall, 1),
                     "capacity_hours_per_week": float(roster.loc[roster["available"], "max_hours"].sum()),
                     "agency_hours": round(float(agg.loc[agg["source"] == "agency", "hours"].sum()), 1),
                     "overtime_hours": round(float(agg.loc[agg["source"] == "overtime", "hours"].sum()), 1),
                     "buffer": round(buffer, 3), "weeks": weeks},
        )

    def facts(self, proposal, ctx):
        m = proposal.metrics
        return {"required_hours": m["required_hours"], "planned_hours": m["planned_hours"],
                "shortfall_hours": m["shortfall_hours"], "agency_hours": m["agency_hours"],
                "overtime_hours": m["overtime_hours"], "cost_gbp": proposal.cost_gbp,
                "owner_max_hours_per_week": ctx.request.max_staff_hours, "risks": proposal.risks}

    def fallback_message(self, proposal, ctx):
        m = proposal.metrics
        text = (f"The forecast needs {m['required_hours']:,.0f} staff hours; I have planned "
                f"{m['planned_hours']:,.0f} h costing £{proposal.cost_gbp:,.0f}")
        text += f", including {m['agency_hours']:.0f} agency hours." if m["agency_hours"] else "."
        if m["shortfall_hours"] > 0:
            text += f" We are {m['shortfall_hours']:.0f} h short"
            text += (" - Sales, please avoid promotions that add workload."
                     if ctx.proposals.get("sales", {}).get("actions") else "; the owner may need to approve extra hours.")
        return text

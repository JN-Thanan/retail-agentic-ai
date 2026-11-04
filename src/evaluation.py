"""Scenario evaluation of the whole agent system (Section 3.3 system metrics).

Agents are not trained like the ML model; they are TESTED on a fixed set of
owner requests. Budgets are set relative to the data-driven suggested budget,
so the scenarios stay meaningful whatever the data scale.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from src.agents.schemas import UserRequest
from src.forecasting import tracking
from src.utils import get_logger

log = get_logger("evaluation")

# (id, goal, horizon weeks, budget as a multiple of the suggested budget, staff-hours cap as share of capacity)
SCENARIOS = [
    ("S01", "Plan next week as usual", 1, 1.10, None),
    ("S02", "Plan next week for the Christmas rush", 1, 1.00, None),
    ("S03", "Plan next week on a tight budget", 1, 0.80, None),
    ("S04", "Plan next week - cash is very short", 1, 0.40, None),
    ("S05", "Plan next week; we are short-staffed", 1, 1.00, 0.50),
    ("S06", "Clear overstock with promotions next week", 1, 1.00, None),
    ("S07", "Run a promotion push to boost sales next week", 1, 1.20, None),
    ("S08", "Cut costs next week", 1, 0.90, None),
    ("S09", "Plan the next 2 weeks for the Christmas rush", 2, 1.00, None),
    ("S10", "Plan the next 4 weeks", 4, 1.00, None),
]


def scenario_requests(ctx: Any) -> list[UserRequest]:
    capacity = float(ctx.store["staff"].query("available")["max_hours"].sum())
    requests = []
    for sid, goal, h, budget_x, hours_share in SCENARIOS:
        fc = ctx.tools.demand_forecast(h)
        budget = ctx.tools.suggest_budget(fc, h) * budget_x
        requests.append(UserRequest(request_id=sid, goal=goal, horizon_weeks=h, budget_gbp=round(budget, -1),
                                    max_staff_hours=round(capacity * hours_share) if hours_share else None))
    return requests


def _plan_hash(rec: dict) -> str:
    actions = [(a["agent"], a["type"], a["target"], round(a["quantity"], 1)) for a in rec.get("actions", [])]
    return hashlib.sha256(json.dumps(actions).encode()).hexdigest()[:10]


def run_scenarios(ctx: Any, decision: str = "approve", consistency_check: bool = True) -> dict[str, Any]:
    """Run every scenario end to end (with automatic owner approval) and score it."""
    rows = []
    for req in scenario_requests(ctx):
        session = ctx.session()
        session.start(req)
        m = session.metrics()
        rec = session.recommendation
        session.resume(decision)
        rows.append({"scenario": req.request_id, "goal": req.goal, "horizon": req.horizon_weeks,
                     "plan_hash": _plan_hash(rec), "final_status": session.state.get("status"), **m})
        log.info("%s done in %.1fs (rounds %s, cost £%s / £%s)", req.request_id, m["seconds"],
                 m["rounds_to_agree"], m["total_cost_gbp"], m["budget_gbp"])
    df = pd.DataFrame(rows)

    if consistency_check:  # same input twice -> same plan?
        req = scenario_requests(ctx)[1]
        again = ctx.session()
        again.start(req)
        same = _plan_hash(again.recommendation) == df.loc[df["scenario"] == req.request_id, "plan_hash"].iat[0]
        again.resume("reject", feedback="consistency check")
    else:
        same = None

    over = df["total_cost_gbp"] > df["budget_gbp"] + 0.5
    summary = {
        "scenarios": len(df),
        "budget_violations": int((over & (df["escalations"] == 0)).sum()),  # overspend never escalated
        "over_budget_escalated": int((over & (df["escalations"] > 0)).sum()),
        "plans_within_budget": int((~over).sum()),
        "mean_seconds": round(float(df["seconds"].mean()), 2),
        "max_seconds": round(float(df["seconds"].max()), 2),
        "mean_rounds": round(float(df["rounds_to_agree"].mean()), 2),
        "mean_service_level_pct": round(float(df["service_level_pct"].mean()), 1),
        "llm_api_calls": int(df["api_calls"].sum()),
        "llm_fallbacks": int(df["fallbacks"].sum()),
        "tokens": int(df["input_tokens"].sum() + df["output_tokens"].sum()),
        "consistent_rerun": same,
        "human_approval_rate_pct": 100.0,  # every plan passed through the approval step
    }
    tracking.log_run("agent-scenario-evaluation", params={"provider": ctx.llm.provider, "model": ctx.llm.model,
                                                          "scenarios": len(df)},
                     metrics={k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and v is not None},
                     tables={"scenarios.json": df})
    return {"table": df, "summary": summary}

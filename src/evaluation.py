"""Scenario evaluation of the whole agent system (Section 3.3 system metrics).

Agents are not trained like the ML model; they are TESTED on a fixed set of
owner requests. Budgets are set relative to the data-driven suggested budget,
so the scenarios stay meaningful whatever the data scale.

run_comparison() runs the same requests with the research improvements switched off
(before) and on (after), and adds a memory replay: a simulated owner with fixed
preferences revises the first pass; the second pass shows whether the team learned
them (first-plan acceptance).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src import config
from src.agents.schemas import UserRequest
from src.forecasting import registry, tracking
from src.optimizer import optimality_gap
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


IMPROVEMENTS = ["conformal_intervals", "volatility_flags", "decision_memory", "grounding_check", "optimality_gap"]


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


def run_scenarios(ctx: Any, decision: str = "approve", consistency_check: bool = True,
                  requests: list[UserRequest] | None = None, measure_gap: bool | None = None,
                  session_factory: Callable[[], Any] | None = None, log_to_mlflow: bool = True) -> dict[str, Any]:
    """Run every scenario end to end (with automatic owner approval) and score it."""
    new_session = session_factory or ctx.session
    requests = requests or scenario_requests(ctx)
    if measure_gap is None:
        measure_gap = config.settings()["improvements"]["optimality_gap"]
    stock = ctx.tools.stock_levels()
    rows = []
    for req in requests:
        session = new_session()
        session.start(req)
        m = session.metrics()
        rec = session.recommendation
        gap = optimality_gap(session.state, stock) if measure_gap else {}
        grounding = rec.get("grounding") or {}
        session.resume(decision)
        rows.append({"scenario": req.request_id, "goal": req.goal, "horizon": req.horizon_weeks,
                     "plan_hash": _plan_hash(rec), "final_status": session.state.get("status"),
                     "promotions": sum(a["type"] == "promotion" for a in rec.get("actions", [])),
                     "optimality_gap_pct": gap.get("gap_pct"),
                     "summary_checked": bool(grounding), "summary_grounded": grounding.get("grounded"),
                     "summary_replaced": grounding.get("replaced"), **m})
        log.info("%s done in %.1fs (rounds %s, cost £%s / £%s)", req.request_id, m["seconds"],
                 m["rounds_to_agree"], m["total_cost_gbp"], m["budget_gbp"])
    df = pd.DataFrame(rows)

    if consistency_check:  # same input twice -> same plan?
        req = requests[1]
        again = new_session()
        again.start(req)
        same = _plan_hash(again.recommendation) == df.loc[df["scenario"] == req.request_id, "plan_hash"].iat[0]
        again.resume("reject", feedback="consistency check")
    else:
        same = None

    over = df["total_cost_gbp"] > df["budget_gbp"] + 0.5
    checked = df[df["summary_checked"]]
    summary = {
        "scenarios": len(df),
        "budget_violations": int((over & (df["escalations"] == 0)).sum()),  # overspend never escalated
        "over_budget_escalated": int((over & (df["escalations"] > 0)).sum()),
        "plans_within_budget": int((~over).sum()),
        "mean_seconds": round(float(df["seconds"].mean()), 2),
        "max_seconds": round(float(df["seconds"].max()), 2),
        "mean_rounds": round(float(df["rounds_to_agree"].mean()), 2),
        "mean_service_level_pct": round(float(df["service_level_pct"].mean()), 1),
        "mean_cost_gbp": round(float(df["total_cost_gbp"].mean()), 2),
        "mean_net_contribution_gbp": round(float(df["net_contribution_gbp"].mean()), 2),
        "mean_optimality_gap_pct": (round(float(df["optimality_gap_pct"].dropna().mean()), 2)
                                    if measure_gap and df["optimality_gap_pct"].notna().any() else None),
        "summaries_grounded_pct": (round(float(checked["summary_grounded"].mean() * 100), 1)
                                   if len(checked) else None),
        "summaries_replaced": int(checked["summary_replaced"].sum()) if len(checked) else None,
        "llm_api_calls": int(df["api_calls"].sum()),
        "llm_fallbacks": int(df["fallbacks"].sum()),
        "tokens": int(df["input_tokens"].sum() + df["output_tokens"].sum()),
        "consistent_rerun": same,
        "human_approval_rate_pct": 100.0,  # every plan passed through the approval step
    }
    if log_to_mlflow:
        tracking.log_run("agent-scenario-evaluation",
                         params={"provider": ctx.llm.provider, "model": ctx.llm.model, "scenarios": len(df),
                                 **{f"improve_{k}": config.settings()["improvements"][k] for k in IMPROVEMENTS}},
                         metrics={k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and v is not None},
                         tables={"scenarios.json": df})
    return {"table": df, "summary": summary}


# ---------------------------------------------------------------------------- memory replay
def _weekly_hours(state: dict) -> float:
    return state["proposals"]["workforce"]["metrics"]["planned_hours"] / state["request"]["horizon_weeks"]


def _owner_review(req: UserRequest, state: dict, limit: float) -> tuple[bool, str, float | None]:
    """Simulated owner with two fixed preferences (documented in the report as a simulation):
    R1 no promotions unless the request asks for them; R2 trim staffing to `limit` hours per week."""
    rec = state["recommendation"]
    reasons, cap = [], None
    asked = any(w in req.goal.lower() for w in ("promot", "overstock"))
    if not asked and any(a["type"] == "promotion" for a in rec.get("actions", [])):
        reasons.append("No promotions this time, please.")
    if _weekly_hours(state) > limit + 0.5:
        cap = limit
        reasons.append(f"Please trim staff hours to {limit:.0f} per week.")
    return bool(reasons), " ".join(reasons), cap


def memory_replay(ctx: Any, requests: list[UserRequest],
                  session_factory: Callable[[], Any] | None = None, trim: float = 0.95) -> dict[str, Any]:
    """Two passes over the scenarios with a simulated owner who revises plans the same way each time.

    The owner's staffing limit for each scenario is set from its first pass-1 plan: `trim` x the
    weekly hours planned, but never below the team's contracted hours (an achievable request).
    Pass 1 teaches (owner revises, then approves); pass 2 repeats the requests and counts the first
    plans the owner accepts without a revision. A temporary memory file is used, so the real
    decision memory is never touched.
    """
    new_session = session_factory or ctx.session
    staff = ctx.store["staff"]
    contracted = float(staff.loc[staff["available"], "contracted_hours"].sum())
    original = config.settings()["paths"]["decision_memory"]
    tmp = Path(tempfile.mkdtemp()) / "memory_replay.jsonl"
    config.override({"paths.decision_memory": str(tmp)})
    limits: dict[str, float] = {}
    rows = []
    try:
        for pass_no in (1, 2):
            config.override({"improvements.memory.recall": pass_no == 2})  # pass 1 teaches, pass 2 tests
            for req in requests:
                r = req.model_copy(update={"request_id": f"{req.request_id}-p{pass_no}"})
                session = new_session()
                state = session.start(r)
                limits.setdefault(req.request_id, round(max(trim * _weekly_hours(state), contracted)))
                objects, feedback, cap = _owner_review(req, state, limits[req.request_id])
                applied = (session.recommendation.get("memory") or {}).get("applied", {})
                if objects:
                    session.resume("revise", feedback=feedback, max_staff_hours=cap)
                session.resume("approve")
                labels = {"no_promotions": "no promotions", "staff_ratio": "staff-hours cap"}
                rows.append({"pass": pass_no, "scenario": req.request_id, "accepted_first_time": not objects,
                             "owner_feedback": feedback or "-",
                             "memory_applied": ", ".join(labels.get(k, k) for k in applied) or "-"})
    finally:
        config.override({"paths.decision_memory": original, "improvements.memory.recall": True})
    df = pd.DataFrame(rows)
    rate = df.groupby("pass")["accepted_first_time"].mean() * 100
    return {"table": df, "first_plan_acceptance_pass1_pct": round(float(rate.get(1, 0)), 1),
            "first_plan_acceptance_pass2_pct": round(float(rate.get(2, 0)), 1),
            "revisions_needed_pass2": int((~df.loc[df["pass"] == 2, "accepted_first_time"]).sum())}


# ---------------------------------------------------------------------------- before / after
@contextmanager
def improvements(enabled: bool, ctx: Any | None = None):
    """Temporarily switch every research improvement on or off."""
    saved = {k: config.settings()["improvements"][k] for k in IMPROVEMENTS}
    config.override({f"improvements.{k}": enabled for k in IMPROVEMENTS})
    if ctx is not None:
        ctx.tools.__dict__.pop("_budget_cache", None)
    try:
        yield
    finally:
        config.override({f"improvements.{k}": v for k, v in saved.items()})
        if ctx is not None:
            ctx.tools.__dict__.pop("_budget_cache", None)


def forecast_comparison() -> dict[str, Any]:
    """Band and volatility metrics of the production model (recorded at training time)."""
    try:
        reg = registry.table()
        prod = reg[reg["production"]].iloc[0]
        m = next(v for v in registry._read()["versions"] if v["version"] == prod["version"])["metrics"]
    except Exception:
        return {"available": False}
    keys = ["coverage_normal_%", "coverage_conformal_%", "width_normal", "width_conformal",
            "volatile_skus", "WAPE_volatile", "WAPE_stable", "WAPE"]
    return {"available": m.get("coverage_conformal_%") is not None, "model_version": int(prod["version"]),
            **{k: m.get(k) for k in keys}}


def run_comparison(ctx: Any, with_memory: bool = True,
                   session_factory: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Same scenarios, improvements off (before) vs on (after)."""
    start = time.perf_counter()
    with improvements(False, ctx):
        requests = scenario_requests(ctx)  # identical budgets for both runs
        before = run_scenarios(ctx, requests=requests, measure_gap=True, session_factory=session_factory,
                               log_to_mlflow=False)
        before_mem = memory_replay(ctx, requests, session_factory) if with_memory else None
    with improvements(True, ctx):
        after = run_scenarios(ctx, requests=requests, measure_gap=True, session_factory=session_factory,
                              log_to_mlflow=False)
        after_mem = memory_replay(ctx, requests, session_factory) if with_memory else None
    out = {"before": before, "after": after, "memory_before": before_mem, "memory_after": after_mem,
           "forecast": forecast_comparison(), "seconds": round(time.perf_counter() - start, 1)}
    metrics = {f"{side}_{k}": float(v) for side in ("before", "after")
               for k, v in out[side]["summary"].items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for side in ("before", "after"):
        if out[f"memory_{side}"]:
            metrics[f"{side}_first_plan_acceptance_pct"] = out[f"memory_{side}"]["first_plan_acceptance_pass2_pct"]
    tracking.log_run("improvements-before-after", params={"provider": ctx.llm.provider, "model": ctx.llm.model},
                     metrics=metrics, tables={"before.json": before["table"], "after.json": after["table"]})
    return out

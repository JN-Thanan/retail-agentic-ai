"""Agent logic and the negotiation workflow (offline, without LangGraph)."""
import math

import pandas as pd

from src.agents.finance import FinanceAgent
from src.agents.schemas import AgentProposal, FinalRecommendation
from src.agents.workforce import allocate
from src.orchestrator.nodes import keyword_parse
from tests.graph_emulator import run_until_approval


def test_keyword_parser():
    p = keyword_parse("Plan the next 2 weeks for the Christmas rush with £5,000 and promotions")
    assert {"peak_season", "promotion_push"} <= set(p.intents)
    assert p.horizon_weeks == 2 and p.budget_gbp == 5000


def test_workforce_respects_hours_cap(ctx):
    roster = ctx.store["staff"]
    wp = ctx.tools.workload_parameters()
    contracted = roster.loc[roster["available"], "contracted_hours"].sum()
    plan = allocate(roster, wp, target_hours=10_000, max_hours=contracted + 20)
    assert sum(p.hours for p in plan) <= contracted + 20 + 1e-6
    sup = sum(p.hours for p in plan if p.role == "supervisor")
    assert sup >= min(wp["supervisor_hours_min"], roster.query("available and role == 'supervisor'")["max_hours"].sum())


def test_finance_caps_fit_budget():
    spend = {"sales": 300.0, "inventory": 9000.0, "workforce": 4000.0}
    essential = {"sales": 0.0, "inventory": 5000.0, "workforce": 3000.0}
    caps = FinanceAgent._caps(spend, essential, budget=10_000)
    assert sum(caps.values()) <= 10_000 + 0.01
    assert caps["sales"] == 0  # promotions are cut first
    assert caps["inventory"] >= essential["inventory"] and caps["workforce"] >= essential["workforce"]


def test_plan_fits_a_feasible_budget(ctx, budget):
    state = run_until_approval(ctx, {"goal": "Plan next week as usual", "budget_gbp": budget, "horizon_weeks": 1})
    rec = FinalRecommendation.model_validate(state["recommendation"])
    assert rec.budget_ok and rec.total_cost_gbp <= budget
    reorders = [a for a in rec.actions if a["type"] == "reorder" and not a["target"].startswith("delivery")]
    packs = ctx.store["products"].set_index("sku")["case_pack"]
    assert all(a["quantity"] % packs[a["target"]] == 0 for a in reorders), "whole cases only"
    for k in ("sales", "inventory", "workforce", "finance"):
        AgentProposal.model_validate(state["proposals"][k])


def test_tight_budget_triggers_revision(ctx, budget):
    proposals = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": budget, "horizon_weeks": 1})["proposals"]
    spend = sum(proposals[k]["cost_gbp"] for k in ("sales", "inventory", "workforce"))
    essentials = sum(proposals[k]["essential_cost_gbp"] for k in ("sales", "inventory", "workforce"))
    tight = (spend + essentials) / 2  # between the essentials and the full plan
    state = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": tight, "horizon_weeks": 1})
    rec = state["recommendation"]
    assert rec["rounds_to_agree"] >= 2
    assert rec["total_cost_gbp"] <= tight + 0.5 or rec["escalations"]
    assert any(m["type"] == "challenge" and m["sender"] == "finance" for m in state["messages"])


def test_impossible_budget_is_escalated(ctx, budget):
    state = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": budget * 0.05, "horizon_weeks": 1})
    rec = state["recommendation"]
    assert not rec["budget_ok"] and any("essential" in e for e in rec["escalations"])
    assert rec["rounds_to_agree"] <= 3


def test_capacity_conflict_removes_promotions(ctx, budget):
    state = run_until_approval(ctx, {"goal": "Run a promotion push to clear overstock", "budget_gbp": budget * 2,
                                     "horizon_weeks": 1, "max_staff_hours": 60})
    if state["history"][0]["actions"]:  # sales proposed promotions in round 1
        assert not state["proposals"]["sales"]["actions"], "promotions dropped when staff are short"
        assert state["directives"]["sales"]["max_promotions"] == 0


def test_messages_trace_every_agent(ctx, budget):
    state = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": budget, "horizon_weeks": 2})
    senders = {m["sender"] for m in state["messages"]}
    assert {"orchestrator", "sales", "inventory", "workforce", "finance", "decision"} <= senders
    assert pd.DataFrame(state["forecast"])["step"].max() >= 2
    assert not math.isnan(state["recommendation"]["financials"]["expected_revenue_gbp"])


def test_state_is_plain_json(ctx, budget):
    """The checkpointer saves state between pause and resume, so it must be JSON-safe."""
    import json

    state = run_until_approval(ctx, {"goal": "Christmas rush with promotions", "budget_gbp": budget,
                                     "horizon_weeks": 2})
    json.dumps(state)  # raises TypeError on numpy/pandas objects


def test_suggested_budget_covers_the_essential_plan(ctx, budget):
    """The default budget must be feasible: at least the essentials the agents cannot drop."""
    state = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": budget, "horizon_weeks": 1})
    essentials = sum(state["proposals"][k]["essential_cost_gbp"] for k in ("sales", "inventory", "workforce"))
    assert budget >= essentials
    assert state["recommendation"]["budget_ok"]

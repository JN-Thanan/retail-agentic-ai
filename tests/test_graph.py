"""The real LangGraph workflow, including the human-approval pause (needs langgraph)."""
import json

import pytest

pytest.importorskip("langgraph")

from src import config  # noqa: E402


def test_graph_pauses_then_records_approval(ctx, budget):
    session = ctx.session()
    session.start({"goal": "Plan next week for the Christmas rush", "budget_gbp": budget, "horizon_weeks": 1})
    assert session.awaiting_approval
    assert session.state["status"] == "awaiting_approval"
    session.resume("approve")
    assert session.state["status"] == "approved"
    log = config.path("decision_log").read_text().strip().splitlines()
    assert json.loads(log[-1])["decision"] == "approve"


def test_owner_revision_reruns_the_team(ctx, budget):
    session = ctx.session()
    session.start({"goal": "Plan next week", "budget_gbp": budget, "horizon_weeks": 1})
    first = session.recommendation["total_cost_gbp"]
    session.resume("revise", feedback="cut costs please", budget_gbp=budget * 0.7)
    assert session.awaiting_approval
    assert session.state["request"]["budget_gbp"] == pytest.approx(budget * 0.7)
    assert session.recommendation["total_cost_gbp"] <= first
    session.resume("reject")
    assert session.state["status"] == "rejected"


def test_graph_drawing(ctx):
    assert "collaborative_decision" in ctx.graph_mermaid()


def test_scenario_evaluation_has_no_violations(ctx):
    from src.evaluation import run_scenarios

    out = run_scenarios(ctx)
    assert len(out["table"]) == 10
    assert out["summary"]["budget_violations"] == 0
    assert out["summary"]["consistent_rerun"] is True

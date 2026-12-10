"""The five research-driven improvements and the before/after comparison (offline)."""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.agents import grounding
from src.evaluation import improvements, run_comparison
from src.memory import DecisionMemory, preferences_from_feedback, state_vector
from src.optimizer import optimality_gap
from tests.graph_emulator import EmulatedSession, run_until_approval


@pytest.fixture()
def temp_memory(tmp_path):
    original = config.settings()["paths"]["decision_memory"]
    config.override({"paths.decision_memory": str(tmp_path / "memory.jsonl")})
    yield DecisionMemory()
    config.override({"paths.decision_memory": original})


# ---------------------------------------------------------------- 1. conformal intervals + 2. volatility
def test_model_learns_error_quantiles_and_volatility(trained):
    m = trained.model
    q = m.error_quantiles
    assert q["lower"] < 0 < q["upper"] and q["volatile_service"] >= q["service"]
    assert set(m.volatility) == set(m.residual_std)
    for key in ("coverage_normal_%", "coverage_conformal_%", "width_conformal", "volatile_skus"):
        assert key in m.metrics


def test_forecast_rows_carry_safety_factor(ctx):
    with improvements(True, ctx):
        fc = ctx.tools.demand_forecast(1)
        assert {"safety_factor", "volatile"} <= set(fc.columns)
        assert (fc["upper"] >= fc["forecast"]).all() and (fc["lower"] <= fc["forecast"]).all()
    with improvements(False, ctx):  # original behaviour: fixed z, symmetric band
        fc = ctx.tools.demand_forecast(1)
        assert (fc["safety_factor"] == config.settings()["agents"]["inventory"]["service_z"]).all()
        assert not fc["volatile"].any()


def test_volatile_products_get_more_safety_stock(ctx, trained):
    m = trained.model
    sku = next(iter(m.volatility))
    m.volatility[sku]["volatile"] = True
    try:
        with improvements(True, ctx):
            assert m.safety_factor(sku) == pytest.approx(m.error_quantiles["volatile_service"])
    finally:
        m.volatility[sku]["volatile"] = False


def test_old_models_without_new_fields_still_work(ctx, trained):
    m = trained.model
    saved_q, saved_v = m.error_quantiles, m.volatility
    del m.error_quantiles, m.volatility   # like a model pickled before the update
    try:
        fc = ctx.tools.demand_forecast(1)
        assert (fc["safety_factor"] == config.settings()["agents"]["inventory"]["service_z"]).all()
    finally:
        m.error_quantiles, m.volatility = saved_q, saved_v


# ---------------------------------------------------------------- 3. decision memory
def test_memory_retrieves_similar_decisions_only(temp_memory):
    base = state_vector({"horizon_weeks": 1, "budget_gbp": 1000, "max_staff_hours": None}, [], 1000, 300)
    far = state_vector({"horizon_weeks": 4, "budget_gbp": 3000, "max_staff_hours": None},
                       ["peak_season", "promotion_push"], 1000, 300)
    temp_memory.add({"request_id": "A", "vector": base, "decision": "revise", "feedback": "No promotions, please",
                     "preferences": preferences_from_feedback("No promotions, please", 250, 300)})
    temp_memory.add({"request_id": "B", "vector": far, "decision": "approve", "feedback": "", "preferences": {}})
    found = temp_memory.similar(base)
    assert [c["request_id"] for c in found] == ["A"]
    prefs = temp_memory.learned_preferences(base, [], has_staff_cap=False)
    assert prefs["applied"]["no_promotions"] and prefs["applied"]["staff_ratio"] == pytest.approx(250 / 300, 0.01)
    # explicit requests win: promotions asked for, or a staff cap already given
    assert "no_promotions" not in temp_memory.learned_preferences(base, ["promotion_push"], False)["applied"]
    assert "staff_ratio" not in temp_memory.learned_preferences(base, [], True)["applied"]


def test_memory_changes_the_next_plan(ctx, budget, temp_memory):
    request = {"goal": "Plan next week as usual", "budget_gbp": budget, "horizon_weeks": 1}
    s = EmulatedSession(ctx)
    first = s.start({**request, "request_id": "M1"})
    hours = first["proposals"]["workforce"]["metrics"]["planned_hours"]
    s.resume("revise", feedback="Please trim staff hours.", max_staff_hours=round(hours * 0.9))
    s.resume("approve")
    again = run_until_approval(ctx, {**request, "request_id": "M2"})
    assert again["memory"]["applied"].get("staff_ratio")
    assert again["request"]["max_staff_hours"] == pytest.approx(round(hours * 0.9), abs=1)
    assert any("Learned from similar past decisions" in e for e in again["recommendation"]["evidence"])


# ---------------------------------------------------------------- 4. grounding check
def test_grounding_flags_invented_numbers():
    facts = {"total_spend_gbp": 66605.07, "budget_gbp": 79530, "service_level_pct": 93.1, "rounds": 1}
    ok = grounding.check("Spend £66,605 of the £79.5k budget for a 93.1% service level in 1 round.", facts)
    bad = grounding.check("Spend £71,200 and expect 97% service.", facts)
    assert ok["grounded"] and ok["checked"] == 3
    assert not bad["grounded"] and set(bad["unsupported"]) == {"£71,200", "97%"}


def test_ungrounded_llm_summary_is_replaced(ctx, budget, monkeypatch):
    real = ctx.llm.generate
    monkeypatch.setattr(ctx.llm, "generate", lambda task, system, prompt, fallback:
                        "This plan costs £1,234,567 and earns 250% profit." if task == "final-summary"
                        else real(task, system, prompt, fallback))
    state = run_until_approval(ctx, {"goal": "Plan next week as usual", "budget_gbp": budget, "horizon_weeks": 1})
    rec = state["recommendation"]
    assert rec["grounding"]["replaced"] and "1,234,567" not in rec["summary"]


# ---------------------------------------------------------------- 5. optimality gap
def test_optimality_gap_is_small_and_valid(ctx, budget):
    state = run_until_approval(ctx, {"goal": "Plan next week on a tight budget", "budget_gbp": budget * 0.8,
                                     "horizon_weeks": 1})
    gap = optimality_gap(state, ctx.tools.stock_levels())
    assert gap["optimal_margin_gbp"] >= gap["agent_margin_gbp"] - 0.01
    assert 0 <= gap["gap_pct"] <= 100


# ---------------------------------------------------------------- before / after
def test_before_after_comparison(ctx):
    out = run_comparison(ctx, session_factory=lambda: EmulatedSession(ctx))
    b, a = out["before"]["summary"], out["after"]["summary"]
    assert b["scenarios"] == a["scenarios"] == 10
    assert b["summaries_grounded_pct"] is None and a["summaries_grounded_pct"] is not None
    assert a["budget_violations"] == 0
    assert (out["memory_after"]["first_plan_acceptance_pass2_pct"]
            >= out["memory_before"]["first_plan_acceptance_pass2_pct"])
    assert config.settings()["improvements"]["decision_memory"] is True  # switches restored
    assert isinstance(out["after"]["table"], pd.DataFrame)

"""Run the planning nodes in graph order without LangGraph (offline tests).

Mirrors src/orchestrator/graph.py edges and the state reducers, stopping at
the human-approval step. The real LangGraph wiring is tested separately when
LangGraph is installed (tests/test_graph.py).
"""
from __future__ import annotations

from src.orchestrator.nodes import PlanningNodes, route_decision

APPEND = {"history", "messages"}
MERGE = {"proposals", "timings"}


def apply(state: dict, update: dict) -> None:
    for key, value in update.items():
        if key in APPEND:
            state[key] = state.get(key, []) + value
        elif key in MERGE:
            state[key] = {**state.get(key, {}), **value}
        else:
            state[key] = value


def run_until_approval(ctx, request: dict, max_steps: int = 40) -> dict:
    n = PlanningNodes(ctx)
    state: dict = {"request": request}
    apply(state, n.orchestrator(state))
    apply(state, n.demand_forecast(state))
    for _ in range(max_steps):
        apply(state, n.sales_agent(state))
        snapshot = dict(state)  # parallel branches see the same input state
        apply(state, n.inventory_agent(snapshot))
        apply(state, n.workforce_agent(snapshot))
        apply(state, n.finance_agent(state))
        apply(state, n.collaborative_decision(state))
        if route_decision(state) == "agree":
            break
    apply(state, n.final_recommendation(state))
    return state

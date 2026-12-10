"""The shared state that flows through the LangGraph workflow.

Values are plain JSON-friendly dicts/lists so the checkpointer can save them.
Keys written by two agents in the same step (they run in parallel) use
reducers: proposals merge by agent name, messages/history append.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


class PlanState(TypedDict, total=False):
    request: dict[str, Any]                 # UserRequest (Template 1)
    parsed: dict[str, Any]                  # ParsedGoal from the orchestrator LLM
    memory: dict[str, Any]                  # decision memory: state vector, similar cases, applied preferences
    forecast: list[dict[str, Any]]          # ML forecast rows (sku, week, step, forecast, std, lower, upper)
    forecast_meta: dict[str, Any]           # model version, planning week, horizon
    demand_adjustments: dict[str, float]    # sku -> multiplier from Sales promotions
    iteration: int                          # 1 + number of owner revision requests
    round: int                              # negotiation round (1..max_rounds)
    caps: dict[str, float]                  # finance budget caps for the next round
    directives: dict[str, Any]              # e.g. {"sales": {"drop": [...], "max_promotions": 0}}
    proposals: Annotated[dict[str, Any], merge_dicts]   # latest AgentProposal per agent
    history: Annotated[list[dict[str, Any]], operator.add]  # every proposal, every round
    messages: Annotated[list[dict[str, Any]], operator.add]  # the agent communication channel
    timings: Annotated[dict[str, float], merge_dicts]   # seconds per node and round
    decision: dict[str, Any]                # collaborative decision outcome
    recommendation: dict[str, Any]          # FinalRecommendation (Template 3)
    approval: dict[str, Any]                # owner's decision
    status: str                             # planning | awaiting_approval | approved | rejected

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


def run_until_approval(ctx, request: dict, max_steps: int = 40, state: dict | None = None) -> dict:
    n = PlanningNodes(ctx)
    state = state if state is not None else {"request": request}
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


class EmulatedSession:
    """PlanningSession stand-in for offline tests: same nodes, same approval handling."""

    def __init__(self, ctx):
        import uuid

        self.ctx, self.nodes = ctx, PlanningNodes(ctx)
        self.thread_id, self.seconds, self.state = uuid.uuid4().hex[:12], 0.0, {}

    def start(self, request) -> dict:
        import time

        req = request.model_dump() if hasattr(request, "model_dump") else dict(request)
        self.ctx.llm.reset_stats()
        t = time.perf_counter()
        self.state = run_until_approval(self.ctx, req)
        self.seconds = time.perf_counter() - t
        return self.state

    def resume(self, decision: str, feedback: str = "", budget_gbp=None, max_staff_hours=None) -> dict:
        from src.orchestrator.nodes import route_approval

        answer = {"decision": decision, "feedback": feedback, "budget_gbp": budget_gbp,
                  "max_staff_hours": max_staff_hours}
        apply(self.state, self.nodes.apply_approval(self.state, answer))
        if route_approval(self.state) == "revise":
            self.state = run_until_approval(self.ctx, self.state["request"], state=self.state)
        else:
            apply(self.state, self.nodes.record_decision(self.state))
        return self.state

    @property
    def recommendation(self) -> dict:
        return self.state.get("recommendation", {})

    def metrics(self) -> dict:
        rec, s = self.recommendation, self.state
        return {"thread_id": self.thread_id, "status": s.get("status"), "seconds": round(self.seconds, 2),
                "rounds_to_agree": rec.get("rounds_to_agree"), "total_cost_gbp": rec.get("total_cost_gbp"),
                "budget_gbp": rec.get("budget_gbp"), "budget_ok": rec.get("budget_ok"),
                "escalations": len(rec.get("escalations", [])), "actions": len(rec.get("actions", [])),
                "messages": len(s.get("messages", [])),
                **{k: rec.get("financials", {}).get(k) for k in ("expected_revenue_gbp", "service_level_pct",
                                                                    "net_contribution_gbp")},
                **self.ctx.llm.stats()}

"""PlanningSession: one owner conversation with the agent team.

Used by the notebook, the Gradio app, the CLI and the scenario evaluation, so
they all run exactly the same workflow.
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Iterator

import pandas as pd

from src.agents.schemas import Approval, UserRequest
from src.utils import get_logger, print_agent_card

log = get_logger("orchestrator.session")


def langfuse_callback() -> Any | None:
    """Langfuse tracing handler if keys are configured (optional)."""
    from src import config

    if not (config.get_secret("LANGFUSE_PUBLIC_KEY") and config.get_secret("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse.langchain import CallbackHandler  # Langfuse v3+
    except ImportError:
        try:
            from langfuse.callback import CallbackHandler  # Langfuse v2
        except ImportError:
            return None
    try:
        return CallbackHandler()
    except Exception as exc:
        log.warning("Langfuse disabled: %s", exc)
        return None


class PlanningSession:
    def __init__(self, ctx: Any, thread_id: str | None = None):
        self.ctx = ctx
        self.graph = ctx.graph
        self.thread_id = thread_id or uuid.uuid4().hex[:12]
        self.config: dict[str, Any] = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": 60}
        handler = langfuse_callback()
        if handler:
            self.config["callbacks"] = [handler]
        self.seconds = 0.0

    # ---------------------------------------------------------------- running
    def stream(self, payload: Any) -> Iterator[tuple[str, Any]]:
        """Yield (node name, state update) as each step finishes."""
        start = time.perf_counter()
        try:
            for chunk in self.graph.stream(payload, self.config, stream_mode="updates"):
                for node, update in chunk.items():
                    yield node, update
        finally:
            self.seconds += time.perf_counter() - start

    def start(self, request: UserRequest | dict, verbose: bool = False) -> dict:
        """Run the team until the plan waits for approval; returns the state."""
        req = request if isinstance(request, UserRequest) else UserRequest.model_validate(request)
        self.seconds = 0.0
        self.ctx.llm.reset_stats()
        self._consume(self.stream({"request": req.model_dump()}), verbose)
        return self.state

    def resume(self, decision: str, feedback: str = "", budget_gbp: float | None = None,
               max_staff_hours: float | None = None, verbose: bool = False) -> dict:
        """Send the owner's decision; 'revise' runs the team again with the feedback."""
        from langgraph.types import Command

        approval = Approval(decision=decision, feedback=feedback, budget_gbp=budget_gbp,
                            max_staff_hours=max_staff_hours).model_dump()
        self._consume(self.stream(Command(resume=approval)), verbose)
        return self.state

    @staticmethod
    def _consume(events: Iterator[tuple[str, Any]], verbose: bool) -> None:
        for node, update in events:
            if verbose and isinstance(update, dict):
                print_agent_card(node, update)
            elif verbose and node == "__interrupt__":
                print("\n>>> PAUSED for human approval (call session.resume('approve' | 'reject' | 'revise'))")

    # ---------------------------------------------------------------- reading
    @property
    def state(self) -> dict:
        return self.graph.get_state(self.config).values

    @property
    def awaiting_approval(self) -> bool:
        return "human_approval" in (self.graph.get_state(self.config).next or ())

    @property
    def recommendation(self) -> dict:
        return self.state.get("recommendation", {})

    def messages(self) -> pd.DataFrame:
        """The agent communication log as a table."""
        df = pd.DataFrame(self.state.get("messages", []))
        return df[["round", "sender", "receiver", "type", "content"]] if not df.empty else df

    def rounds(self) -> pd.DataFrame:
        """Cost of every agent's proposal in every round (shows the negotiation converging)."""
        state = self.state
        latest = state.get("iteration", 1)
        rows = [{"round": p["round"], "agent": p["agent"], "cost_gbp": p["cost_gbp"],
                 "essential_gbp": p["essential_cost_gbp"], "actions": len(p["actions"])}
                for p in state.get("history", []) if p.get("iteration", 1) == latest]
        return pd.DataFrame(rows)

    def actions(self) -> pd.DataFrame:
        df = pd.DataFrame(self.recommendation.get("actions", []))
        cols = ["agent", "type", "target", "quantity", "cost_gbp", "priority", "detail"]
        return df[cols] if not df.empty else df

    def metrics(self) -> dict[str, Any]:
        """Run-level metrics for the evaluation table (time, cost, LLM usage)."""
        rec, s = self.recommendation, self.state
        return {"thread_id": self.thread_id, "status": s.get("status"),
                "seconds": round(self.seconds, 2), "rounds_to_agree": rec.get("rounds_to_agree"),
                "total_cost_gbp": rec.get("total_cost_gbp"), "budget_gbp": rec.get("budget_gbp"),
                "budget_ok": rec.get("budget_ok"), "escalations": len(rec.get("escalations", [])),
                "actions": len(rec.get("actions", [])), "messages": len(s.get("messages", [])),
                **{k: rec.get("financials", {}).get(k) for k in ("expected_revenue_gbp", "service_level_pct",
                                                                    "net_contribution_gbp")},
                **self.ctx.llm.stats()}

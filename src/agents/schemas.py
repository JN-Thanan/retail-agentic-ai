"""Pydantic schemas: the JSON contracts between the owner, orchestrator and agents.

These are the templates for the report (Section 3.1). Every agent returns an
AgentProposal, so the orchestrator and finance agent can treat them alike.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

Intent = Literal["peak_season", "clear_overstock", "cut_costs", "promotion_push",
                 "staff_shortage", "protect_service"]
AgentName = Literal["orchestrator", "sales", "inventory", "workforce", "finance", "decision"]


class UserRequest(BaseModel):
    """Template 1 - what the shop owner sends (UI form or JSON)."""
    request_id: str = Field(default_factory=lambda: "REQ-" + datetime.now(timezone.utc).strftime("%H%M%S"))
    goal: str = Field(description="The owner's goal in plain English")
    horizon_weeks: int = Field(1, ge=1, le=4)
    budget_gbp: float = Field(gt=0, description="Cash budget for the whole horizon")
    max_staff_hours: float | None = Field(None, gt=0, description="Cap on paid staff hours per week")


class ParsedGoal(BaseModel):
    """What the orchestrator LLM extracts from the goal text (structured output)."""
    intents: list[Intent] = Field(default_factory=list,
                                  description="Planning intents implied by the goal")
    horizon_weeks: int | None = Field(None, ge=1, le=4, description="Only if the text states a horizon")
    budget_gbp: float | None = Field(None, description="Only if the text states a budget")
    max_staff_hours: float | None = Field(None, description="Only if the text caps staff hours")
    focus: str = Field("", description="One sentence: what the owner cares about most")


class Action(BaseModel):
    """One concrete thing an agent proposes to do."""
    type: Literal["reorder", "promotion", "shift", "overtime", "agency", "budget_allocation", "note"]
    target: str = Field(description="SKU, staff id or agent name")
    quantity: float = 0          # units, hours or GBP depending on type
    cost_gbp: float = 0.0        # cash cost within the plan
    priority: Literal["essential", "standard", "discretionary"] = "standard"
    detail: str = ""


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = {}
    result: Any = None
    ms: float = 0.0


class AgentProposal(BaseModel):
    """Template 2 - every agent returns this, in every negotiation round."""
    agent: AgentName
    round: int
    actions: list[Action] = []
    evidence: list[str] = []
    risks: list[str] = []
    assumptions: list[str] = []
    cost_gbp: float = 0.0
    essential_cost_gbp: float = 0.0   # part of the cost the agent cannot drop
    metrics: dict[str, Any] = {}
    message: str = ""                 # what the agent tells the others (LLM-written)
    inputs: dict[str, Any] = {}       # what the agent received (evidence cards)
    tool_log: list[ToolCall] = []


class AgentMessage(BaseModel):
    """One entry in the shared agent channel (Agent Communication box)."""
    round: int
    sender: AgentName
    receiver: str = "all"
    type: Literal["finding", "question", "challenge", "revision", "agreement", "decision", "escalation"]
    content: str


class FinalRecommendation(BaseModel):
    """Template 3 - the agreed plan sent to the owner for approval."""
    request_id: str
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    planning_week: str
    horizon_weeks: int
    model_version: int | None
    summary: str
    actions: list[dict[str, Any]]
    evidence: list[str]
    risks: list[str]
    assumptions: list[str]
    escalations: list[str] = []
    total_cost_gbp: float
    budget_gbp: float
    budget_ok: bool
    rounds_to_agree: int
    financials: dict[str, float]
    memory: dict[str, Any] = {}       # similar past owner decisions and the preferences applied
    grounding: dict[str, Any] = {}    # number check of the LLM summary


class Approval(BaseModel):
    """The owner's response at the human-approval step."""
    decision: Literal["approve", "reject", "revise"]
    feedback: str = ""
    budget_gbp: float | None = None
    max_staff_hours: float | None = None

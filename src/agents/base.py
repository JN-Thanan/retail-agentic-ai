"""Shared agent machinery: the turn context, the run loop and LLM narration."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src import config
from src.agents.schemas import AgentProposal, ParsedGoal, UserRequest
from src.agents.tools import RetailTools, ToolSession
from src.llm import LLMClient

TEAM_PROMPT = (
    "You are the {role} in a multi-agent decision-support team for a small UK online "
    "gift retailer. The team (Sales & Customer Insights, Inventory Intelligence, "
    "Workforce Planning, Financial Performance) agrees a weekly plan that the shop "
    "owner approves. Write in plain British English, at most 3 sentences, addressed to "
    "the other agents. Use ONLY the numbers given in the facts; never invent figures. "
    "State your proposal, the main reason, and anything you need from another agent."
)


@dataclass
class TurnContext:
    """Everything an agent sees in one negotiation round."""
    request: UserRequest
    parsed: ParsedGoal
    forecast: pd.DataFrame                 # sku, week, step, forecast, std, lower, upper, demand
    round: int = 1
    cap: float | None = None               # budget cap set by finance (revision rounds)
    directives: dict[str, Any] = field(default_factory=dict)
    proposals: dict[str, dict] = field(default_factory=dict)  # other agents' latest proposals

    @property
    def horizon(self) -> int:
        return self.request.horizon_weeks

    def has(self, intent: str) -> bool:
        return intent in self.parsed.intents

    def weekly_demand(self) -> pd.Series:
        """Mean adjusted weekly demand per product over the planning horizon."""
        f = self.forecast[self.forecast["step"] <= self.horizon]
        return f.groupby("sku")["demand"].mean()


class BaseAgent:
    name: str = "agent"
    role: str = "agent"

    def __init__(self, tools: RetailTools, llm: LLMClient):
        self.tools = tools
        self.llm = llm

    # Subclasses implement these two -------------------------------------
    def propose(self, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        raise NotImplementedError

    def fit_to_cap(self, proposal: AgentProposal, ctx: TurnContext, tools: ToolSession) -> AgentProposal:
        return proposal

    def facts(self, proposal: AgentProposal, ctx: TurnContext) -> dict[str, Any]:
        """The numbers the LLM may use in this agent's message."""
        return {"cost_gbp": proposal.cost_gbp, "actions": len(proposal.actions)}

    def fallback_message(self, proposal: AgentProposal, ctx: TurnContext) -> str:
        return f"{self.role}: {len(proposal.actions)} actions costing £{proposal.cost_gbp:,.0f}."

    # Shared run loop -----------------------------------------------------
    def run(self, ctx: TurnContext) -> AgentProposal:
        session = ToolSession(self.tools)
        proposal = self.propose(ctx, session)
        proposal.cost_gbp = round(sum(a.cost_gbp for a in proposal.actions), 2)
        if ctx.cap is not None and proposal.cost_gbp > ctx.cap + 0.01:
            proposal = self.fit_to_cap(proposal, ctx, session)
            proposal.evidence.append(f"Revised to fit the finance cap of £{ctx.cap:,.0f}.")
        proposal.cost_gbp = round(sum(a.cost_gbp for a in proposal.actions), 2)
        proposal.tool_log = session.log
        proposal.inputs = {"goal": ctx.request.goal, "intents": ctx.parsed.intents,
                           "horizon_weeks": ctx.horizon, "round": ctx.round, "cap_gbp": ctx.cap,
                           "directives": ctx.directives.get(self.name, {})}
        proposal.message = self.narrate(proposal, ctx)
        return proposal

    def narrate(self, proposal: AgentProposal, ctx: TurnContext) -> str:
        fallback = self.fallback_message(proposal, ctx)
        if ctx.round > 1 and ctx.cap is not None:
            fallback = f"Revised within the £{ctx.cap:,.0f} cap: {fallback}"
        narrate_revisions = config.settings()["agents"]["llm"]["narrate_revisions"]
        if ctx.round > 1 and not narrate_revisions:
            return fallback
        facts = json.dumps(self.facts(proposal, ctx), default=str)
        prompt = (f"Owner goal: {ctx.request.goal}\nRound: {ctx.round}\n"
                  f"Facts (JSON): {facts}\nWrite your message to the team.")
        return self.llm.generate(f"{self.name}-message", TEAM_PROMPT.format(role=self.role), prompt, fallback)


def top_n(df: pd.DataFrame, col: str, n: int = 3, ascending: bool = False) -> list[dict]:
    return df.sort_values(col, ascending=ascending).head(n).to_dict("records")

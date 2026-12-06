"""Ask-the-assistant: a tool-calling (ReAct-style) agent for the owner's questions.

Unlike the planning agents, which call tools in fixed code, here the LLM itself
decides which tools to call and in what order, then answers from the results.
It needs an online LLM provider.
"""
from __future__ import annotations

import json
from typing import Any

from src.agents.tools import RetailTools
from src.llm import LLMClient

SYSTEM = (
    "You are the retail decision-support assistant for a small UK online gift shop. "
    "Answer the owner's question using the tools; never guess numbers. Be brief (max 6 sentences). "
    "Money is in GBP. The latest plan, if any, is included below as JSON.\n\nLatest plan:\n{plan}"
)


def _as_json(df_or_obj: Any, limit: int = 30) -> str:
    if hasattr(df_or_obj, "to_json"):
        return df_or_obj.head(limit).to_json(orient="records", date_format="iso")
    return json.dumps(df_or_obj, default=str)


def build_tools(tools: RetailTools) -> list:
    """LangChain tool definitions wrapping RetailTools (docstrings are the tool descriptions)."""
    from langchain_core.tools import tool

    @tool
    def stock_status(sku: str = "") -> str:
        """Stock on hand, on order, cost, case size and supplier lead time. Pass a SKU or leave empty for all."""
        df = tools.stock_levels()
        return _as_json(df[df["sku"] == sku] if sku else df)

    @tool
    def sales_trend(sku: str = "") -> str:
        """Recent weekly sales vs the previous 4 weeks and vs last year, per product."""
        df = tools.sales_trends(4)
        return _as_json(df[df["sku"] == sku] if sku else df.sort_values("growth_pct", ascending=False))

    @tool
    def demand_forecast(sku: str = "", weeks: int = 2) -> str:
        """ML demand forecast (units per week with a 90% interval) for the next weeks."""
        df = tools.demand_forecast(max(1, min(int(weeks), 4)))
        return _as_json(df[df["sku"] == sku] if sku else df)

    @tool
    def staff_roster() -> str:
        """Staff, roles, wages, contracted and maximum weekly hours, availability."""
        return _as_json(tools.staff_roster())

    @tool
    def weekly_costs() -> str:
        """Average weekly fixed operating costs (rent, utilities, marketing...)."""
        return _as_json(tools.weekly_fixed_costs())

    @tool
    def run_sql(query: str) -> str:
        """Read-only SQL (DuckDB) over tables: weekly_demand, products, stock, suppliers, staff, expenses, transactions."""
        try:
            return _as_json(tools.store.sql(query, limit=50), 50)
        except Exception as exc:
            return f"SQL error: {exc}"

    return [stock_status, sales_trend, demand_forecast, staff_roster, weekly_costs, run_sql]


def ask(question: str, tools: RetailTools, llm: LLMClient, plan: dict | None = None,
        max_steps: int = 5) -> dict[str, Any]:
    """Answer a question; returns the answer and the tool calls made (for evidence)."""
    if not llm.online:
        return {"answer": "The assistant needs an online LLM provider (add GOOGLE_API_KEY or "
                          "ANTHROPIC_API_KEY to Colab Secrets).", "tool_calls": []}
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

    lc_tools = build_tools(tools)
    by_name = {t.name: t for t in lc_tools}
    model = llm.chat_model.bind_tools(lc_tools)
    plan_text = json.dumps(plan, default=str)[:6000] if plan else "none yet"
    messages = [SystemMessage(SYSTEM.format(plan=plan_text)), HumanMessage(question)]
    calls = []
    for _ in range(max_steps):
        try:
            reply = model.invoke(messages)
        except Exception as exc:  # retired model, quota, network...
            return {"answer": f"The assistant could not reach the LLM ({type(exc).__name__}: "
                              f"{str(exc)[:200]}). Check the model name and API key.",
                    "tool_calls": calls}
        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            from src.llm import _text_of

            return {"answer": _text_of(reply), "tool_calls": calls}
        for tc in reply.tool_calls:
            result = by_name[tc["name"]].invoke(tc["args"]) if tc["name"] in by_name else "Unknown tool"
            calls.append({"tool": tc["name"], "args": tc["args"], "result_preview": str(result)[:200]})
            messages.append(ToolMessage(content=str(result)[:8000], tool_call_id=tc["id"]))
    return {"answer": "I could not finish within the tool-call limit; please narrow the question.",
            "tool_calls": calls}

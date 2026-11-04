"""The LangGraph workflow: nodes, edges, the negotiation loop and human approval.

    START -> orchestrator -> demand_forecast -> sales_agent
          -> (inventory_agent || workforce_agent)      run in parallel
          -> finance_agent -> collaborative_decision
                 revise -> sales_agent                  (next negotiation round)
                 agree  -> final_recommendation -> human_approval   (graph pauses here)
                              approve / reject -> record_decision -> END
                              revise           -> orchestrator      (owner feedback)
"""
from __future__ import annotations

from typing import Any

from src.orchestrator.nodes import PlanningNodes, route_approval, route_decision
from src.orchestrator.state import PlanState


def build_graph(ctx: Any, checkpointer: Any = None):
    from langgraph.graph import END, START, StateGraph

    try:
        from langgraph.checkpoint.memory import InMemorySaver
    except ImportError:  # older LangGraph versions
        from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

    n = PlanningNodes(ctx)
    g = StateGraph(PlanState)
    for name in ("orchestrator", "demand_forecast", "sales_agent", "inventory_agent", "workforce_agent",
                 "finance_agent", "collaborative_decision", "final_recommendation", "human_approval",
                 "record_decision"):
        g.add_node(name, getattr(n, name))

    g.add_edge(START, "orchestrator")
    g.add_edge("orchestrator", "demand_forecast")
    g.add_edge("demand_forecast", "sales_agent")
    # Inventory and Workforce both need the Sales demand adjustments, then run in parallel.
    g.add_edge("sales_agent", "inventory_agent")
    g.add_edge("sales_agent", "workforce_agent")
    # Finance waits for BOTH parallel branches before costing the plan.
    g.add_edge(["inventory_agent", "workforce_agent"], "finance_agent")
    g.add_edge("finance_agent", "collaborative_decision")
    g.add_conditional_edges("collaborative_decision", route_decision,
                            {"revise": "sales_agent", "agree": "final_recommendation"})
    g.add_edge("final_recommendation", "human_approval")
    g.add_conditional_edges("human_approval", route_approval,
                            {"approve": "record_decision", "reject": "record_decision", "revise": "orchestrator"})
    g.add_edge("record_decision", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())

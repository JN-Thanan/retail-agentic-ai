"""Pure functions that turn session state into what the UI shows.

Kept separate from Gradio so they can be tested without a browser.
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from src import config


def summary_markdown(session: Any) -> str:
    rec, state = session.recommendation, session.state
    if not rec:
        return "_No plan yet._"
    status = state.get("status", "")
    badge = {"awaiting_approval": "🟡 Awaiting your approval", "approved": "🟢 Approved",
             "rejected": "🔴 Rejected"}.get(status, status)
    f = rec["financials"]
    lines = [
        f"### {badge}",
        rec["summary"],
        "",
        "| Spend | Budget | Within budget | Expected revenue | Gross profit | Service level | Rounds |",
        "|---|---|---|---|---|---|---|",
        f"| £{rec['total_cost_gbp']:,.0f} | £{rec['budget_gbp']:,.0f} | {'yes' if rec['budget_ok'] else 'NO'} "
        f"| £{f['expected_revenue_gbp']:,.0f} | £{f['gross_profit_gbp']:,.0f} | {f['service_level_pct']:.1f}% "
        f"| {rec['rounds_to_agree']} |",
    ]
    if rec["escalations"]:
        lines += ["", "**Needs your decision:**"] + [f"- ⚠️ {e}" for e in rec["escalations"]]
    return "\n".join(lines)


def details_markdown(session: Any) -> str:
    rec = session.recommendation
    if not rec:
        return ""
    def block(title: str, items: list[str]) -> list[str]:
        return [f"**{title}**"] + [f"- {i}" for i in items] + [""]
    return "\n".join(block("Risks", rec["risks"] or ["None identified"]) + block("Evidence", rec["evidence"])
                     + block("Assumptions", rec["assumptions"]))


def latest_proposals(session: Any) -> dict[str, Any]:
    """Latest proposal per agent without the long tool logs (for the JSON viewer)."""
    out = {}
    for agent, p in (session.state.get("proposals") or {}).items():
        out[agent] = {k: v for k, v in p.items() if k not in ("tool_log",)}
        out[agent]["tool_calls"] = [f"{c['tool']} ({c['ms']} ms)" for c in p.get("tool_log", [])]
    return out


def run_info(session: Any) -> dict[str, Any]:
    state = session.state
    return {"metrics": session.metrics(), "forecast": {k: v for k, v in (state.get("forecast_meta") or {}).items()
                                                       if k != "tool_log"},
            "timings_s": state.get("timings", {}), "decision": state.get("decision", {})}


def decision_log() -> pd.DataFrame:
    path = config.path("decision_log")
    if not path.exists():
        return pd.DataFrame(columns=["logged_at", "request_id", "decision", "total_cost_gbp", "budget_gbp"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)


def registry_table() -> pd.DataFrame:
    from src.forecasting import registry

    return registry.table()


def empty_frame(*cols: str) -> pd.DataFrame:
    return pd.DataFrame(columns=list(cols))


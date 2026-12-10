"""The workflow steps (graph nodes). Each takes the state and returns an update.

Numbers in brackets match the system diagram:
 (1) owner request  (2) orchestrator  ML forecast  (3) agent workspace
 (4) collaborative decision  (5) final recommendation  -> human approval
"""
from __future__ import annotations

import copy
import json
import re
import time
from typing import Any

import pandas as pd

from src import config
from src.agents.base import TurnContext
from src.agents import grounding
from src.agents.schemas import AgentMessage, Approval, FinalRecommendation, ParsedGoal, UserRequest
from src.agents.tools import ToolSession
from src.memory import DecisionMemory, preferences_from_feedback, state_vector
from src.utils import append_jsonl

INTENT_KEYWORDS = {
    "peak_season": r"christmas|xmas|peak|rush|black friday|festive|holiday season",
    "clear_overstock": r"overstock|clear (?:old |excess )?stock|excess stock|slow[- ]moving",
    "cut_costs": r"cut costs?|reduce costs?|save money|tight budget|lower costs?|cheaper",
    "promotion_push": r"promot|discount|campaign|boost sales|increase sales|marketing push",
    "staff_shortage": r"short[- ]staffed|staff shortage|fewer staff|staff off|sickness",
    "protect_service": r"service|fast delivery|on[- ]time|customer satisfaction",
}
ORCHESTRATOR_PROMPT = (
    "You are the orchestrator of a retail planning team. Extract the planning intents from the "
    "shop owner's text. Only set horizon_weeks, budget_gbp or max_staff_hours if the text states them."
)


def keyword_parse(text: str) -> ParsedGoal:
    """Deterministic fallback for the orchestrator's goal parsing."""
    t = text.lower()
    intents = [name for name, pattern in INTENT_KEYWORDS.items() if re.search(pattern, t)]
    horizon = None
    if m := re.search(r"(\d)\s*weeks?", t):
        horizon = min(max(int(m.group(1)), 1), 4)
    elif "fortnight" in t:
        horizon = 2
    elif "month" in t:
        horizon = 4
    budget = None
    if m := re.search(r"£\s?([\d,]+(?:\.\d+)?)\s*(k)?", t):
        budget = float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)
    hours = None
    if m := re.search(r"(\d{2,4})\s*(?:staff\s*)?hours", t):
        hours = float(m.group(1))
    return ParsedGoal(intents=intents, horizon_weeks=horizon, budget_gbp=budget, max_staff_hours=hours,
                      focus=text.strip()[:200])


def _msg(round_: int, sender: str, type_: str, content: str, receiver: str = "all") -> dict:
    return AgentMessage(round=round_, sender=sender, receiver=receiver, type=type_, content=content).model_dump()


class PlanningNodes:
    def __init__(self, ctx: Any):  # ctx: src.context.AppContext
        self.ctx = ctx

    # ------------------------------------------------------------- helpers
    def _turn(self, state: dict, agent: str) -> TurnContext:
        req = UserRequest.model_validate(state["request"])
        f = pd.DataFrame(state["forecast"])
        f["week"] = pd.to_datetime(f["week"])
        adj = state.get("demand_adjustments") or {}
        # Promotions lift demand only inside the planning horizon.
        lift = f["sku"].map(adj).fillna(1.0).where(f["step"] <= req.horizon_weeks, 1.0)
        f["demand"] = f["forecast"] * lift
        return TurnContext(request=req, parsed=ParsedGoal.model_validate(state["parsed"]), forecast=f,
                           round=state.get("round", 1), cap=(state.get("caps") or {}).get(agent),
                           directives=state.get("directives") or {},
                           proposals={k: v for k, v in (state.get("proposals") or {}).items() if k != agent})

    def _improved(self, name: str) -> bool:
        return bool(config.settings()["improvements"][name])

    def _capacity_hours(self) -> float:
        staff = self.ctx.store["staff"]
        return float(staff.loc[staff["available"], "max_hours"].sum())

    def _suggested_budget(self, horizon: int) -> float:
        """Reference budget for the memory's state vector (cached per horizon)."""
        cache = self.ctx.tools.__dict__.setdefault("_budget_cache", {})
        if horizon not in cache:
            fc = self.ctx.tools.demand_forecast(horizon)
            cache[horizon] = self.ctx.tools.suggest_budget(fc, horizon)
        return cache[horizon]

    def _recall(self, request: dict, parsed: ParsedGoal) -> tuple[dict, dict, dict]:
        """Decision memory: similar past owner decisions -> preferences for the first plan."""
        vector = state_vector(request, parsed.intents, self._suggested_budget(request["horizon_weeks"]),
                              self._capacity_hours())
        found = DecisionMemory().learned_preferences(vector, parsed.intents, bool(request["max_staff_hours"]))
        directives: dict[str, Any] = {}
        if found["applied"].get("no_promotions"):
            directives["sales"] = {"max_promotions": 0}
        if found["applied"].get("staff_ratio"):
            request["max_staff_hours"] = round(found["applied"]["staff_ratio"] * self._capacity_hours())
        return {"vector": vector, **found}, directives, request

    def _run_agent(self, state: dict, name: str) -> tuple[dict, float]:
        start = time.perf_counter()
        proposal = self.ctx.agents[name].run(self._turn(state, name)).model_dump(mode="json")
        proposal["iteration"] = state.get("iteration", 1)  # separates plans after owner revisions
        return proposal, round(time.perf_counter() - start, 3)

    # ------------------------------------------------------------ (2) orchestrator
    def orchestrator(self, state: dict) -> dict:
        """Validate the request and turn the goal text into structured intents."""
        start = time.perf_counter()
        request = UserRequest.model_validate(state["request"]).model_dump()
        approval = state.get("approval") or {}
        text = request["goal"]
        if approval.get("decision") == "revise":  # owner asked for changes: fold them in
            fb = Approval.model_validate(approval)
            text = f"{request['goal']}. Owner feedback: {fb.feedback}"
            parsed_fb = keyword_parse(fb.feedback)
            request["budget_gbp"] = fb.budget_gbp or parsed_fb.budget_gbp or request["budget_gbp"]
            request["max_staff_hours"] = fb.max_staff_hours or parsed_fb.max_staff_hours or request["max_staff_hours"]
            request["horizon_weeks"] = parsed_fb.horizon_weeks or request["horizon_weeks"]
            request["goal"] = text
        fallback = keyword_parse(text)
        parsed = self.ctx.llm.structured("orchestrator-parse", ParsedGoal, ORCHESTRATOR_PROMPT,
                                         f"Owner text: {text}", fallback)
        memory, directives, messages = {}, {}, []
        if self._improved("decision_memory"):
            recall = config.settings()["improvements"]["memory"].get("recall", True)
            if approval.get("decision") == "revise" or not recall:  # explicit feedback wins over memory
                memory = {"vector": state_vector(request, parsed.intents,
                                                 self._suggested_budget(request["horizon_weeks"]),
                                                 self._capacity_hours()), "cases": [], "applied": {}, "notes": []}
            else:
                memory, directives, request = self._recall(request, parsed)
            if memory["notes"]:
                messages.append(_msg(0, "orchestrator", "decision",
                                     f"Memory: {len(memory['cases'])} similar past decision(s). Applying the owner's "
                                     f"earlier preferences: {'; '.join(memory['notes'])}."))
        content = (f"Goal received: '{text}'. Intents: {', '.join(parsed.intents) or 'routine planning'}. "
                   f"Horizon {request['horizon_weeks']} week(s), budget £{request['budget_gbp']:,.0f}"
                   + (f", max {request['max_staff_hours']:.0f} staff hours/week" if request["max_staff_hours"] else "")
                   + ". Asking the ML model for a demand forecast, then the agents for proposals.")
        return {"request": request, "parsed": parsed.model_dump(), "iteration": state.get("iteration", 0) + 1,
                "round": 1, "caps": {}, "directives": directives, "memory": memory,
                "demand_adjustments": {}, "approval": {}, "status": "planning",
                "messages": [_msg(0, "orchestrator", "decision", content)] + messages,
                "timings": {"orchestrator": round(time.perf_counter() - start, 3)}}

    # ------------------------------------------------------------ ML forecast
    def demand_forecast(self, state: dict) -> dict:
        start = time.perf_counter()
        h = state["request"]["horizon_weeks"]
        buffer = config.settings()["agents"]["orchestrator"]["forecast_buffer_weeks"]
        session = ToolSession(self.ctx.tools)
        fc = session.call("demand_forecast", horizon_weeks=h + buffer)
        fc["week"] = fc["week"].dt.strftime("%Y-%m-%d")
        first = fc[fc["step"] <= h]
        model = self.ctx.model
        meta = {"model_version": model.version, "feature_set": model.feature_set, "backend": model.backend,
                "planning_week": str(self.ctx.store.planning_week.date()), "horizon_weeks": h,
                "forecast_weeks": h + buffer, "total_units_horizon": round(float(first["forecast"].sum())),
                "tool_log": [c.model_dump() for c in session.log]}
        content = (f"ML forecast (model v{model.version}, {model.feature_set}): {meta['total_units_horizon']:,} units "
                   f"across {first['sku'].nunique()} products for the {h} week(s) from {meta['planning_week']}.")
        return {"forecast": fc.to_dict("records"), "forecast_meta": meta,
                "messages": [_msg(0, "orchestrator", "finding", content)],
                "timings": {"demand_forecast": round(time.perf_counter() - start, 3)}}

    # ------------------------------------------------------------ (3) agents
    def sales_agent(self, state: dict) -> dict:
        p, secs = self._run_agent(state, "sales")
        r = p["round"]
        return {"proposals": {"sales": p}, "history": [p],
                "demand_adjustments": p["metrics"]["demand_adjustments"],
                "messages": [_msg(r, "sales", "finding" if r == 1 else "revision", p["message"])],
                "timings": {f"sales_r{r}": secs}}

    def inventory_agent(self, state: dict) -> dict:
        p, secs = self._run_agent(state, "inventory")
        r = p["round"]
        msgs = [_msg(r, "inventory", "finding" if r == 1 else "revision", p["message"])]
        if p["metrics"]["promo_stock_risk"]:
            msgs.append(_msg(r, "inventory", "question",
                             f"Can we drop the promotion on {', '.join(p['metrics']['promo_stock_risk'])}? "
                             "Stock will run out before a new delivery arrives.", receiver="sales"))
        return {"proposals": {"inventory": p}, "history": [p], "messages": msgs,
                "timings": {f"inventory_r{r}": secs}}

    def workforce_agent(self, state: dict) -> dict:
        p, secs = self._run_agent(state, "workforce")
        r = p["round"]
        msgs = [_msg(r, "workforce", "finding" if r == 1 else "revision", p["message"])]
        promos = state.get("proposals", {}).get("sales", {}).get("actions", [])
        if p["metrics"]["shortfall_hours"] > 0 and promos:
            msgs.append(_msg(r, "workforce", "challenge",
                             f"We are {p['metrics']['shortfall_hours']:.0f} staff hours short. The promotions add "
                             "workload we cannot cover - please remove them.", receiver="sales"))
        return {"proposals": {"workforce": p}, "history": [p], "messages": msgs,
                "timings": {f"workforce_r{r}": secs}}

    def finance_agent(self, state: dict) -> dict:
        p, secs = self._run_agent(state, "finance")
        r, m = p["round"], p["metrics"]
        kind = "agreement" if m["within_budget"] else ("escalation" if m["infeasible"] else "challenge")
        return {"proposals": {"finance": p}, "history": [p], "messages": [_msg(r, "finance", kind, p["message"])],
                "timings": {f"finance_r{r}": secs}}

    # ------------------------------------------------------------ (4) decision
    def collaborative_decision(self, state: dict) -> dict:
        """Find conflicts between proposals; ask for revisions or agree the plan."""
        props, r = state["proposals"], state.get("round", 1)
        max_rounds = config.settings()["agents"]["orchestrator"]["max_rounds"]
        fin, inv, wf = props["finance"]["metrics"], props["inventory"]["metrics"], props["workforce"]["metrics"]
        promos = [a["target"] for a in props["sales"]["actions"]]
        directives = copy.deepcopy(state.get("directives") or {})
        sales_dir = directives.setdefault("sales", {})
        conflicts = []

        if inv["promo_stock_risk"]:
            conflicts.append(f"Stock: promoted products {', '.join(inv['promo_stock_risk'])} would sell out "
                             "before restocking -> Sales drops them.")
            sales_dir["drop"] = sorted(set(sales_dir.get("drop", [])) | set(inv["promo_stock_risk"]))
        if wf["shortfall_hours"] > 0 and promos:
            conflicts.append(f"Capacity: {wf['shortfall_hours']:.0f} staff hours short while {len(promos)} "
                             "promotion(s) add workload -> Sales removes promotions.")
            sales_dir["max_promotions"] = 0
        caps = {}
        unresolvable = fin["infeasible"] and bool(state.get("caps"))  # already capped at essentials
        if not fin["within_budget"] and not unresolvable:
            caps = fin["caps"]
            conflicts.append(f"Budget: £{fin['over_budget_gbp']:,.0f} over -> caps "
                             + ", ".join(f"{k} £{v:,.0f}" for k, v in caps.items()) + ".")

        escalations = []
        if conflicts and r < max_rounds:
            status = "revise"
            content = f"Round {r}: {len(conflicts)} conflict(s) to resolve. " + " ".join(conflicts)
        else:
            status = "agreed"
            if fin["infeasible"]:
                escalations.append(f"Budget cannot cover essential needs: essentials £{fin['essential_spend_gbp']:,.0f} "
                                   f"vs budget £{fin['budget_gbp']:,.0f}. Owner decision required.")
            elif not fin["within_budget"]:
                escalations.append(f"Plan is still £{fin['over_budget_gbp']:,.0f} over budget after {r} rounds.")
            other = [c for c in conflicts if not c.startswith("Budget")]
            if other:
                escalations.append(f"Unresolved after {r} rounds: " + " ".join(other))
            if wf["shortfall_hours"] > 0:
                escalations.append(f"Staff shortfall of {wf['shortfall_hours']:.0f} hours remains - "
                                   "consider raising the staff-hours cap.")
            content = (f"Agreement reached in round {r}." if not escalations
                       else f"Plan agreed in round {r} with {len(escalations)} item(s) escalated to the owner.")
        update = {"decision": {"status": status, "round": r, "conflicts": conflicts, "escalations": escalations},
                  "messages": [_msg(r, "decision", "decision" if status == "agreed" else "challenge", content)]}
        if status == "revise":
            update.update(round=r + 1, caps=caps, directives=directives, demand_adjustments={})
        return update

    # ------------------------------------------------------------ (5) recommendation
    def final_recommendation(self, state: dict) -> dict:
        start = time.perf_counter()
        props, req, dec = state["proposals"], state["request"], state["decision"]
        fin = props["finance"]["metrics"]
        actions = [{"agent": k, **a} for k in ("inventory", "workforce", "sales") for a in props[k]["actions"]]

        def collect(field: str) -> list[str]:
            seen, out = set(), []
            for k in ("sales", "inventory", "workforce", "finance"):
                for item in props[k][field]:
                    if item not in seen:
                        seen.add(item)
                        out.append(item)
            return out

        financials = {k: fin[k] for k in ("expected_revenue_gbp", "gross_profit_gbp", "gross_margin_pct",
                                         "purchase_cost_gbp", "staffing_cost_gbp", "promotion_cost_gbp",
                                         "fixed_costs_gbp", "net_contribution_gbp", "service_level_pct",
                                         "lost_sales_units")}
        facts = {"goal": req["goal"], "total_spend_gbp": fin["total_spend_gbp"], "budget_gbp": req["budget_gbp"],
                 "reorder_lines": props["inventory"]["metrics"]["order_lines"],
                 "staff_hours": props["workforce"]["metrics"]["planned_hours"],
                 "promotions": [a["target"] for a in props["sales"]["actions"]],
                 "rounds": dec["round"], "escalations": dec["escalations"], **financials}
        fallback = (f"Recommended plan for '{req['goal']}': reorder {facts['reorder_lines']} product lines, "
                    f"schedule {facts['staff_hours']:,.0f} staff hours and run {len(facts['promotions'])} promotion(s), "
                    f"for £{fin['total_spend_gbp']:,.0f} against a £{req['budget_gbp']:,.0f} budget. "
                    f"Expected revenue is £{fin['expected_revenue_gbp']:,.0f} with a "
                    f"{fin['service_level_pct']:.1f}% service level. The agents agreed in round {dec['round']}"
                    + (f"; {len(dec['escalations'])} issue(s) need your decision." if dec["escalations"] else "."))
        summary = self.ctx.llm.generate(
            "final-summary",
            "You are the orchestrator. Summarise the agreed plan for the shop owner in at most 4 plain "
            "sentences: what to do, what it costs, what it earns, and any issue they must decide. Use only "
            "the numbers in the facts.",
            f"Facts (JSON): {json.dumps(facts, default=str)}", fallback)
        checked = {}
        if self._improved("grounding_check"):
            checked = grounding.check(summary, {**facts, "planning_week": state["forecast_meta"]["planning_week"],
                                                "horizon_weeks": req["horizon_weeks"]})
            checked["replaced"] = not checked["grounded"]
            if checked["replaced"]:  # never show the owner a number that is not in the plan
                summary = fallback
        memory = state.get("memory") or {}
        evidence = collect("evidence")
        if memory.get("notes"):
            evidence.insert(0, "Learned from similar past decisions: " + "; ".join(memory["notes"]) + ".")
        rec = FinalRecommendation(
            request_id=req["request_id"], planning_week=state["forecast_meta"]["planning_week"],
            horizon_weeks=req["horizon_weeks"], model_version=state["forecast_meta"]["model_version"],
            summary=summary, actions=actions, evidence=evidence, risks=collect("risks"),
            assumptions=collect("assumptions"), escalations=dec["escalations"],
            total_cost_gbp=fin["total_spend_gbp"], budget_gbp=req["budget_gbp"],
            budget_ok=fin["within_budget"], rounds_to_agree=dec["round"], financials=financials,
            memory={k: memory.get(k) for k in ("cases", "applied", "notes")} if memory else {},
            grounding=checked)
        return {"recommendation": rec.model_dump(), "status": "awaiting_approval",
                "messages": [_msg(dec["round"], "orchestrator", "decision",
                                  "Final recommendation sent to the shop owner for approval.", receiver="owner")],
                "timings": {"final_recommendation": round(time.perf_counter() - start, 3)}}

    # ------------------------------------------------------------ human in the loop
    def human_approval(self, state: dict) -> dict:
        """Pause the graph until the owner approves, rejects or asks for a revision."""
        from langgraph.types import interrupt

        answer = interrupt({"recommendation": state["recommendation"],
                            "question": "Approve, reject or revise this plan?"})
        return self.apply_approval(state, answer)

    def apply_approval(self, state: dict, answer: dict) -> dict:
        """Validate the owner's answer and remember it (decision memory)."""
        approval = Approval.model_validate(answer).model_dump()
        memory = state.get("memory") or {}
        if self._improved("decision_memory") and memory.get("vector"):
            DecisionMemory().add({
                "logged_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "request_id": state["recommendation"]["request_id"], "goal": state["request"]["goal"],
                "vector": memory["vector"], "decision": approval["decision"], "feedback": approval["feedback"],
                "preferences": preferences_from_feedback(approval["feedback"], approval["max_staff_hours"],
                                                         self._capacity_hours()),
                "promotions": sum(a["type"] == "promotion" for a in state["recommendation"]["actions"]),
                "total_cost_gbp": state["recommendation"]["total_cost_gbp"]})
        return {"approval": approval,
                "messages": [_msg(state.get("round", 1), "orchestrator", "decision",
                                  f"Owner decision: {approval['decision']}"
                                  + (f" - {approval['feedback']}" if approval["feedback"] else ""))]}

    def record_decision(self, state: dict) -> dict:
        """Write the owner's decision to the audit log (accountability)."""
        approval, rec = state["approval"], state["recommendation"]
        status = "approved" if approval["decision"] == "approve" else "rejected"
        append_jsonl({"logged_at": pd.Timestamp.now(tz="UTC").isoformat(), "request_id": rec["request_id"],
                      "decision": approval["decision"], "feedback": approval.get("feedback", ""),
                      "total_cost_gbp": rec["total_cost_gbp"], "budget_gbp": rec["budget_gbp"],
                      "budget_ok": rec["budget_ok"], "actions": len(rec["actions"]),
                      "model_version": rec["model_version"], "summary": rec["summary"]},
                     config.path("decision_log"))
        return {"status": status}


def route_decision(state: dict) -> str:
    return "revise" if state["decision"]["status"] == "revise" else "agree"


def route_approval(state: dict) -> str:
    return state["approval"]["decision"]

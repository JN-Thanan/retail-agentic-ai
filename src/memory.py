"""Decision memory: agents learn the owner's preferences from past decisions.

Adapted from the memory-retrieval idea of Yoshizato et al. (2026, arXiv:2602.05524): each record
stores a small state vector with the outcome, and a new request retrieves the K nearest past
records whose distance is below a threshold tau. The difference: Yoshizato et al. store
reinforcement-learning results, while this memory stores the shop owner's own decisions
(approve / reject / revise + feedback), so the team learns from human feedback.

State vector (all roughly on a 0-1 scale, so no feature dominates the distance):
    one-hot planning intents (6) | horizon / 4 | budget / suggested budget | staff cap / capacity
Learned preferences are applied only on the first plan of a request, only when the owner did not
ask for the opposite, and every applied preference is shown in the plan's evidence.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from src import config
from src.utils import append_jsonl

INTENTS = ["peak_season", "clear_overstock", "cut_costs", "promotion_push", "staff_shortage", "protect_service"]
NO_PROMOTIONS = re.compile(r"no promot|without promot|don'?t (?:run |do |add )?(?:any )?promot|"
                           r"stop (?:the )?promot|drop (?:the |all )?promot|skip (?:the )?promot")


def state_vector(request: dict, intents: list[str], suggested_budget: float, capacity_hours: float) -> dict:
    """The features that describe a planning situation."""
    weeks = max(int(request["horizon_weeks"]), 1)
    vec = {f"intent_{i}": float(i in intents) for i in INTENTS}
    vec["horizon"] = weeks / 4
    vec["budget_ratio"] = round(request["budget_gbp"] / max(suggested_budget, 1.0), 3)
    cap = request.get("max_staff_hours")
    vec["staff_ratio"] = round(cap / max(capacity_hours, 1.0), 3) if cap else 1.0
    return vec


def preferences_from_feedback(feedback: str, max_staff_hours: float | None, capacity_hours: float) -> dict:
    """Turn the owner's revision into reusable preferences."""
    prefs: dict[str, Any] = {}
    if NO_PROMOTIONS.search((feedback or "").lower()):
        prefs["no_promotions"] = True
    if max_staff_hours:
        prefs["staff_ratio"] = round(max_staff_hours / max(capacity_hours, 1.0), 3)
    return prefs


class DecisionMemory:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else config.path("decision_memory")

    # ---------------------------------------------------------------- storage
    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def add(self, record: dict) -> None:
        append_jsonl(record, self.path)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    # -------------------------------------------------------------- retrieval
    def similar(self, vector: dict, k: int | None = None, max_distance: float | None = None) -> list[dict]:
        """K nearest past decisions within the distance threshold (Euclidean, as in the paper)."""
        cfg = config.settings()["improvements"]["memory"]
        k, tau = k or cfg["k"], cfg["max_distance"] if max_distance is None else max_distance
        recs = self.records()
        if not recs:
            return []
        keys = list(vector)
        current = np.array([vector[key] for key in keys])
        out = []
        for rec in recs:
            past = np.array([float(rec["vector"].get(key, 0.0)) for key in keys])
            dist = float(np.linalg.norm(current - past))
            if dist < tau:
                out.append({**rec, "distance": round(dist, 3)})
        return sorted(out, key=lambda r: r["distance"])[:k]

    def learned_preferences(self, vector: dict, intents: list[str], has_staff_cap: bool) -> dict:
        """Preferences supported by similar past revisions, minus anything the owner asked for now."""
        cfg = config.settings()["improvements"]["memory"]
        cases = self.similar(vector)
        revisions = [c for c in cases if c["decision"] == "revise" and c.get("preferences")]
        applied: dict[str, Any] = {}
        notes: list[str] = []
        votes = sum(bool(c["preferences"].get("no_promotions")) for c in revisions)
        asked_for_promotions = bool({"promotion_push", "clear_overstock"} & set(intents))
        if votes >= cfg["min_votes"] and not asked_for_promotions:
            applied["no_promotions"] = True
            notes.append(f"no promotions ({votes} similar past revision(s) asked to drop them)")
        ratios = [c["preferences"]["staff_ratio"] for c in revisions if c["preferences"].get("staff_ratio")]
        if len(ratios) >= cfg["min_votes"] and not has_staff_cap:
            applied["staff_ratio"] = float(np.median(ratios))
            notes.append(f"staff hours capped at {applied['staff_ratio']:.0%} of capacity "
                         f"({len(ratios)} similar past revision(s))")
        return {"cases": [{k: c[k] for k in ("request_id", "decision", "feedback", "distance")} for c in cases],
                "applied": applied, "notes": notes}

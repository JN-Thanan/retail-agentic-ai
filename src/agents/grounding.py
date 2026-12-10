"""Grounding check: every number in an LLM-written summary must come from the plan.

Adapted from the hallucination check in Reyes & Rosati (2025, IEEE ICICIS), which compares
generated reports with their sources before delivery. Here each money amount, percentage and
quantity in the text is compared with the numbers in the facts the LLM was given (within a small
tolerance for rounding such as "£66.6k"). If any number is unsupported, the caller replaces the
summary with the deterministic template, so the owner never sees an invented figure.
"""
from __future__ import annotations

import re
from typing import Any

from src import config

NUMBER = re.compile(r"(£)?\s?(\d[\d,]*(?:\.\d+)?)\s?(k|m|%)?", re.IGNORECASE)


def _numbers_in(value: Any) -> list[float]:
    """All numbers inside nested facts (dicts, lists, strings)."""
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers_in(v)]
    if isinstance(value, (list, tuple)):
        return [n for v in value for n in _numbers_in(v)]
    if isinstance(value, str):
        return [_parse(m) for m in NUMBER.finditer(value)]
    return []


def _parse(match: re.Match) -> float:
    value = float(match.group(2).replace(",", ""))
    unit = (match.group(3) or "").lower()
    return value * {"k": 1_000, "m": 1_000_000}.get(unit, 1)


def check(text: str, facts: dict) -> dict:
    """Return {grounded, checked, unsupported} for the numbers in `text`."""
    cfg = config.settings()["improvements"]["grounding"]
    allowed = _numbers_in(facts)
    allowed += [abs(a - b) for a in allowed[:40] for b in allowed[:40] if a > b]  # differences, e.g. "£500 under budget"
    unsupported, checked = [], 0
    for m in NUMBER.finditer(text):
        raw = m.group(0).strip()
        value = _parse(m)
        is_money_or_pct = bool(m.group(1) or m.group(3))
        if not is_money_or_pct and value.is_integer() and value <= cfg["small_integer"]:
            continue  # small counts ("3 promotions", "round 2") are not checked
        if not is_money_or_pct and 1900 <= value <= 2100:
            continue  # years in dates
        checked += 1
        ok = any(abs(value - a) <= max(cfg["tolerance"] * abs(a), 0.51) for a in allowed)
        if not ok:
            unsupported.append(raw)
    return {"grounded": not unsupported, "checked": checked, "unsupported": unsupported}

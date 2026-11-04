"""Small shared helpers: logging, timing, file IO and notebook display."""
from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """A module logger; configures a simple console format once."""
    root = logging.getLogger("retail")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, "%H:%M:%S"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root.getChild(name)


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    """`with timer() as t: ...` then read t["seconds"]."""
    out = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = round(time.perf_counter() - start, 3)


def money(value: float) -> str:
    return f"£{value:,.0f}"


# --------------------------------------------------------------------------- IO
def write_table(df: pd.DataFrame, path: str | Path) -> Path:
    """Save a table as Parquet (fast, typed, small)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def write_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(record: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------- display
def _short(value: Any, limit: int = 400) -> str:
    text = json.dumps(value, default=str) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 3] + "..."


def print_agent_card(node: str, update: dict[str, Any] | None) -> None:
    """Print one graph step as an evidence card: input -> tools -> output.

    Designed for Section 4 screenshots: each card shows the agent, the tools it
    called with their results, its messages and its JSON output.
    """
    update = update or {}
    bar = "=" * 78
    print(f"\n{bar}\n STEP: {node.upper()}\n{bar}")
    proposals = update.get("proposals", {})
    for agent, prop in proposals.items():
        print(f" Agent        : {agent} (round {prop.get('round')})")
        if prop.get("inputs"):
            print(f" Input        : {_short(prop['inputs'], 300)}")
        for call in prop.get("tool_log", []):
            print(f" Tool call    : {call['tool']}({_short(call['args'], 120)}) "
                  f"-> {_short(call['result'], 160)}  [{call['ms']} ms]")
        print(f" Output cost  : {money(prop.get('cost_gbp', 0))}  |  actions: {len(prop.get('actions', []))}")
        for a in prop.get("actions", [])[:6]:
            print(f"   - {a.get('type')}: {a.get('target')} x{a.get('quantity')} "
                  f"({money(a.get('cost_gbp', 0))}) {a.get('detail', '')}")
        if len(prop.get("actions", [])) > 6:
            print(f"   ... {len(prop['actions']) - 6} more actions")
    for msg in update.get("messages", []):
        print(f" Message      : [{msg['type']}] {msg['sender']} -> {msg['receiver']}: {_short(msg['content'], 500)}")
    other = {k: v for k, v in update.items() if k not in {"proposals", "messages", "history", "timings"}}
    if other:
        print(f" State update : {_short(other, 700)}")

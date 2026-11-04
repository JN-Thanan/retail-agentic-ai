"""End-to-end pipeline steps, usable from notebooks or the command line.

    python -m src.pipeline prepare             # clean data, simulate, save, build DuckDB
    python -m src.pipeline train --trials 20   # train v1 baseline model, then enhancement cycle (v2)
    python -m src.pipeline plan "Plan next week for the Christmas rush" --budget 30000
    python -m src.pipeline evaluate            # 10 scenario evaluation
    python -m src.pipeline app                 # Gradio UI
    python -m src.pipeline all                 # prepare + train + evaluate
"""
from __future__ import annotations

import argparse
import json
from typing import Any

from src import config
from src.utils import get_logger, timer, write_table

log = get_logger("pipeline")


def prepare_data(top_n: int | None = None) -> dict[str, Any]:
    """Raw UCI data -> clean transactions -> weekly panel -> simulated tables -> store."""
    from src.data.cleaning import clean_transactions, weekly_demand
    from src.data.loaders import load_raw
    from src.data.simulators import simulate_all
    from src.data.store import DataStore

    with timer() as t:
        raw = load_raw()
        clean, report = clean_transactions(raw)
        write_table(clean, config.path("processed_dir") / "transactions_clean.parquet")
        panel, products = weekly_demand(clean, top_n)
        sim = simulate_all(panel, products)
        store = DataStore({"weekly_demand": panel, "product_list": products, "cleaning_report": report, **sim})
        store.save()
        try:
            store.build_duckdb()
        except ImportError:
            log.warning("duckdb not installed - SQL queries disabled.")
    log.info("Data prepared in %.1fs", t["seconds"])
    return {"raw": raw, "clean": clean, "store": store}


def train(n_trials: int | None = None) -> dict[str, Any]:
    """v1 baseline model, then one enhancement cycle with the v2 feature set."""
    from src.data.store import DataStore
    from src.forecasting import registry
    from src.forecasting.enhancement import run_enhancement_cycle
    from src.forecasting.train import train_model

    panel = DataStore.load().panel
    first = None
    if registry.production_version() is None:
        first = train_model(panel, "v1_basic", n_trials=0)
        registry.register(first.model, note="v1 baseline feature set", promote=True)
    cycle = run_enhancement_cycle(panel, "v2_enhanced", n_trials=n_trials)
    return {"v1": first, "cycle": cycle}


def plan(goal: str, budget: float | None = None, horizon: int = 1, max_staff_hours: float | None = None,
         auto_approve: bool = False) -> dict:
    from src.context import AppContext

    ctx = AppContext.load()
    if budget is None:
        budget = ctx.tools.suggest_budget(ctx.tools.demand_forecast(horizon), horizon)
    session = ctx.session()
    session.start({"goal": goal, "budget_gbp": budget, "horizon_weeks": horizon,
                   "max_staff_hours": max_staff_hours}, verbose=True)
    print("\nRECOMMENDATION\n" + json.dumps(session.recommendation, indent=2, default=str)[:4000])
    decision = "approve" if auto_approve else input("\nApprove, reject or revise? ").strip().lower() or "approve"
    feedback = "" if decision != "revise" else input("Feedback: ")
    session.resume(decision, feedback=feedback, verbose=True)
    return session.state


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic AI Support Assistant for Retail")
    parser.add_argument("step", choices=["prepare", "train", "plan", "evaluate", "app", "all"])
    parser.add_argument("goal", nargs="?", default="Plan next week for the Christmas rush")
    parser.add_argument("--budget", type=float)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--provider", help="offline | gemini | anthropic | openai")
    parser.add_argument("--yes", action="store_true", help="auto-approve the plan")
    args = parser.parse_args()
    config.load_secrets()
    if args.provider:  # beats the LLM_PROVIDER secret and settings.yaml
        import os

        os.environ["LLM_PROVIDER"] = args.provider

    if args.step in ("prepare", "all"):
        prepare_data()
    if args.step in ("train", "all"):
        train(args.trials)
    if args.step == "plan":
        plan(args.goal, args.budget, args.horizon, args.max_hours, args.yes)
    if args.step in ("evaluate", "all"):
        from src.context import AppContext
        from src.evaluation import run_scenarios

        result = run_scenarios(AppContext.load())
        print(result["table"].to_string())
        print(json.dumps(result["summary"], indent=2))
    if args.step == "app":
        from src.ui.app import launch

        launch()


if __name__ == "__main__":
    main()

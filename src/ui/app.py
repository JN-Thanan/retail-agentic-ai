"""Gradio interface with three views:

1. Shop owner     - send a goal, read the recommendation, approve / reject / revise, ask questions
2. Agent workspace - supervisor view: agent messages, negotiation rounds, proposals, timings
3. Admin          - data, model registry, forecasts, model enhancement, scenario evaluation, audit log
"""
from __future__ import annotations

from typing import Any

import gradio as gr
import matplotlib.pyplot as plt

from src import config
from src.agents.assistant import ask
from src.agents.schemas import UserRequest
from src.context import AppContext
from src import visuals
from src.ui import views
from src.utils import get_logger

log = get_logger("ui")

EXAMPLES = [
    "Plan next week for the Christmas rush",
    "Plan next week on a tight budget and clear overstock",
    "Run a promotion push to boost sales next week",
    "Plan the next 2 weeks; we are short-staffed",
]


def create_app(ctx: AppContext | None = None) -> gr.Blocks:
    ctx = ctx or AppContext.load()
    sessions: dict[str, Any] = {}  # thread id -> PlanningSession (one per plan)
    default_budget = ctx.tools.suggest_budget(ctx.tools.demand_forecast(1), 1)
    skus = sorted(ctx.store.panel["sku"].unique())
    graph_png = ctx.graph_png()

    # ---------------------------------------------------------------- helpers
    def render(session) -> tuple:
        waiting = session.awaiting_approval
        rounds = session.rounds()
        chart = visuals.negotiation_chart(rounds, session.recommendation.get("budget_gbp", 0)) if not rounds.empty else None
        if chart is not None:
            plt.close(chart)  # Gradio renders the figure object; free pyplot's reference
        return (views.summary_markdown(session), session.actions(), views.details_markdown(session),
                session.messages(), rounds, chart, views.latest_proposals(session), views.run_info(session),
                gr.Button(interactive=waiting), gr.Button(interactive=waiting), gr.Button(interactive=waiting),
                session.thread_id)

    def make_plan(goal, budget, horizon, max_hours):
        if not goal.strip():
            raise gr.Error("Please describe your goal.")
        session = ctx.session()
        sessions[session.thread_id] = session
        request = UserRequest(goal=goal, budget_gbp=float(budget), horizon_weeks=int(horizon),
                              max_staff_hours=float(max_hours) if max_hours else None)
        session.start(request)
        return render(session)

    def decide(decision: str):
        def handler(thread_id, feedback, new_budget):
            session = sessions.get(thread_id)
            if session is None or not session.awaiting_approval:
                raise gr.Error("Generate a plan first.")
            session.resume(decision, feedback=feedback or "",
                           budget_gbp=float(new_budget) if new_budget else None)
            return render(session)
        return handler

    def answer(question, thread_id):
        plan = sessions[thread_id].recommendation if thread_id in sessions else None
        result = ask(question, ctx.tools, ctx.llm, plan)
        return result["answer"], result["tool_calls"]

    def show_forecast(sku, horizon):
        fc = ctx.tools.demand_forecast(int(horizon))
        fig = visuals.forecast_chart(ctx.store.panel, fc, sku)
        plt.close(fig)
        return fig, fc[fc["sku"] == sku].round(1)

    def enhance(trials):
        from src.forecasting import registry
        from src.forecasting.enhancement import run_enhancement_cycle

        out = run_enhancement_cycle(ctx.store.panel, "v2_enhanced", n_trials=int(trials))
        if out["report"]["promoted"]:
            ctx.set_model(registry.load())
        return out["report"], views.registry_table()

    def evaluate():
        from src.evaluation import run_scenarios

        result = run_scenarios(ctx)
        cols = ["scenario", "goal", "seconds", "rounds_to_agree", "total_cost_gbp", "budget_gbp", "budget_ok",
                "escalations", "service_level_pct", "api_calls", "fallbacks"]
        return result["table"][cols], result["summary"]

    # ----------------------------------------------------------------- layout
    with gr.Blocks() as demo:
        thread = gr.State("")
        gr.Markdown("# Agentic AI Support Assistant for Retail\n"
                    f"Planning week **{ctx.store.planning_week.date()}** · forecast model "
                    f"**v{ctx.model.version}** ({ctx.model.feature_set}) · LLM **{ctx.llm.provider}**"
                    + (f" ({ctx.llm.model})" if ctx.llm.model else ""))

        with gr.Tab("1 · Shop owner"):
            with gr.Row():
                with gr.Column(scale=2):
                    goal = gr.Textbox(label="Your goal", value=EXAMPLES[0], lines=2)
                    gr.Examples(EXAMPLES, inputs=goal)
                with gr.Column(scale=1):
                    budget = gr.Number(label="Budget for the period (£)", value=default_budget, precision=0)
                    horizon = gr.Slider(1, 4, value=1, step=1, label="Horizon (weeks)")
                    max_hours = gr.Number(label="Max staff hours per week (optional)", value=None, precision=0)
            plan_btn = gr.Button("Generate plan", variant="primary")
            summary = gr.Markdown()
            actions = gr.Dataframe(label="Recommended actions", interactive=False)
            with gr.Accordion("Risks, evidence and assumptions", open=False):
                details = gr.Markdown()
            gr.Markdown("### Your decision")
            with gr.Row():
                feedback = gr.Textbox(label="Feedback (for 'Request changes')", scale=3,
                                      placeholder="e.g. keep promotions, reduce agency hours")
                new_budget = gr.Number(label="New budget (optional)", value=None, precision=0, scale=1)
            with gr.Row():
                approve_btn = gr.Button("Approve", variant="primary", interactive=False)
                revise_btn = gr.Button("Request changes", interactive=False)
                reject_btn = gr.Button("Reject", variant="stop", interactive=False)
            gr.Markdown("### Ask the assistant (uses tools on live data)")
            with gr.Row():
                question = gr.Textbox(label="Question", scale=4,
                                      placeholder="Why do we need to reorder so much this week?")
                ask_btn = gr.Button("Ask", scale=1)
            answer_md = gr.Markdown()
            answer_tools = gr.JSON(label="Tools the assistant called")

        with gr.Tab("2 · Agent workspace"):
            gr.Markdown("Supervisor view: what the agents said to each other and how the plan converged.")
            messages = gr.Dataframe(label="Agent communication", interactive=False)
            with gr.Row():
                rounds = gr.Dataframe(label="Proposals per round", interactive=False)
                rounds_chart = gr.Plot(label="Spend by round")
            proposals = gr.JSON(label="Latest proposal per agent (Template 2)")
            info = gr.JSON(label="Run metrics, forecast and timings")
            with gr.Accordion("Workflow graph (LangGraph)", open=False):
                if graph_png:
                    import io

                    from PIL import Image

                    gr.Image(Image.open(io.BytesIO(graph_png)), show_label=False)
                gr.Code(ctx.graph_mermaid(), label="Mermaid source")

        with gr.Tab("3 · Admin"):
            with gr.Row():
                gr.Dataframe(ctx.store.summary(), label="Data tables", interactive=False)
                gr.Dataframe(ctx.store["assumptions"], label="Simulation assumptions", interactive=False)
            gr.Markdown("### Demand forecast")
            with gr.Row():
                sku = gr.Dropdown(skus, value=skus[0], label="Product")
                fc_h = gr.Slider(1, 4, value=4, step=1, label="Weeks")
                fc_btn = gr.Button("Show forecast")
            fc_plot = gr.Plot()
            fc_table = gr.Dataframe(interactive=False)
            gr.Markdown("### Model enhancement (evaluate → retrain → validate → version)")
            with gr.Row():
                trials = gr.Slider(0, 40, value=10, step=5, label="Optuna trials")
                enhance_btn = gr.Button("Run enhancement cycle")
            enhance_out = gr.JSON(label="Champion vs challenger")
            registry_df = gr.Dataframe(views.registry_table(), label="Model registry", interactive=False)
            gr.Markdown("### Scenario evaluation (10 test requests, auto-approved)")
            eval_btn = gr.Button("Run evaluation")
            eval_table = gr.Dataframe(interactive=False)
            eval_summary = gr.JSON()
            gr.Markdown("### Decision audit log")
            log_btn = gr.Button("Refresh log")
            log_df = gr.Dataframe(views.decision_log(), interactive=False)

        outputs = [summary, actions, details, messages, rounds, rounds_chart, proposals, info,
                   approve_btn, revise_btn, reject_btn, thread]
        plan_btn.click(make_plan, [goal, budget, horizon, max_hours], outputs)
        approve_btn.click(decide("approve"), [thread, feedback, new_budget], outputs)
        revise_btn.click(decide("revise"), [thread, feedback, new_budget], outputs)
        reject_btn.click(decide("reject"), [thread, feedback, new_budget], outputs)
        ask_btn.click(answer, [question, thread], [answer_md, answer_tools])
        fc_btn.click(show_forecast, [sku, fc_h], [fc_plot, fc_table])
        enhance_btn.click(enhance, [trials], [enhance_out, registry_df])
        eval_btn.click(evaluate, None, [eval_table, eval_summary])
        log_btn.click(views.decision_log, None, log_df)
    return demo


def launch(ctx: AppContext | None = None, **kwargs: Any) -> gr.Blocks:
    """Start the app; in Colab `share=True` prints a public link for the demo."""
    ui = config.settings()["ui"]
    demo = create_app(ctx)
    kwargs.setdefault("share", ui["share"])
    if ui.get("server_port"):  # None lets Gradio pick a free port (safe when relaunching in Colab)
        kwargs.setdefault("server_port", ui["server_port"])
    demo.queue().launch(server_name="0.0.0.0", **kwargs)
    return demo

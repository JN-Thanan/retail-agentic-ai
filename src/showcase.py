"""Showcase views for notebooks and the report: tools, datasets, code tree, architecture, evaluation metrics.

Usage in a notebook:
    from src import showcase
    showcase.project_summary()
    showcase.dataset_details()
    showcase.code_tree()
    showcase.architecture_diagram(save_to="agent_architecture.png")
    showcase.check_architecture()
    showcase.evaluation_metrics()            # or evaluation_metrics(evaluation) with the result of run_scenarios()

Every number is read from the runtime or the saved project data, so the views always match the code that ran.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import sys
from pathlib import Path

import pandas as pd

from IPython.display import HTML

from src import config
from src.data.store import DataStore
from src.forecasting import registry

_PROJECT = Path(__file__).resolve().parents[1]          # folder that contains src/

# Diagram colours
BLUE, GREEN, GREY, INK, MUTED = "#1f6fbf", "#2e9e5b", "#eef1f4", "#1f2933", "#5f6b7a"
LIGHT_BLUE, LIGHT_GREEN, AMBER = "#e8f1fb", "#e9f6ee", "#b26a00"


def project_summary() -> HTML:
    """Key tools and technologies with the versions installed in this runtime."""
    S = config.settings()

    def ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return "not installed"
    llm = os.environ.get("LLM_MODEL") or S["agents"]["llm"]["models"]["gemini"]
    colab = "Colab runtime" if "google.colab" in sys.modules else "local runtime"
    # (purpose, icon, tool, version, accent colour)
    rows = [
        ("Programming language for the whole project", "🐍", "Python", platform.python_version(), "#3776AB"),
        ("Cloud notebooks that run the code and show live outputs", "☁️", "Google Colab", colab, "#F9AB00"),
        ("LLM that parses goals, writes agent messages and summaries", "✨", "Google Gemini", llm, "#8E75FF"),
        ("Web interface for the shop owner (chat, planning, approval)", "🖥️", "Gradio", ver("gradio"), "#FF7C00"),
        ("Multi-agent workflow: parallel agents, negotiation loop, human approval", "🕸️", "LangGraph", ver("langgraph"), "#1C3C3C"),
        ("Provider-independent LLM calls and tool calling", "🔗", "LangChain", ver("langchain-core"), "#2E9E5B"),
        ("Gradient-boosted trees that forecast weekly demand", "📈", "XGBoost", ver("xgboost"), "#E0523A"),
        ("Automatic hyperparameter tuning of the forecast model", "🎯", "Optuna", ver("optuna"), "#2D6FB7"),
        ("Experiment tracking: parameters, metrics and model versions", "🧪", "MLflow", ver("mlflow"), "#0194E2"),
    ]
    body = "".join(f"""
      <tr>
        <td class="p"><span class="bar" style="background:{c}"></span>{purpose}</td>
        <td><span class="tool" style="--c:{c}"><span class="ic">{icon}</span>{tool}</span></td>
        <td><span class="ver">{version}</span></td>
      </tr>""" for purpose, icon, tool, version, c in rows)
    return HTML(f"""
<style>
  .ps-card {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:1000px;border-radius:18px;overflow:hidden;
            box-shadow:0 10px 30px rgba(20,30,60,.18);background:#fff;margin:8px 0}}
  .ps-head {{background:linear-gradient(120deg,#0f2b5b,#1f6fbf 55%,#2e9e5b);color:#fff;padding:20px 26px}}
  .ps-head h2 {{margin:0;font-size:22px;letter-spacing:.3px;color:#fff}}
  .ps-head p {{margin:6px 0 0;opacity:.85;font-size:13px;color:#fff}}
  .ps-card table {{border-collapse:collapse;width:100%;font-size:14px;color:#1f2933}}
  .ps-card th {{text-align:left;padding:12px 18px;background:#f3f6fb;color:#5f6b7a;font-size:11.5px;
               text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid #e3e8ef}}
  .ps-card td {{padding:12px 18px;border-bottom:1px solid #eef1f5;vertical-align:middle;background:#fff;color:#1f2933}}
  .ps-card tr:nth-child(even) td {{background:#fafbfd}}
  .ps-card tr:hover td {{background:#eef5ff}}
  .ps-card .p {{position:relative;padding-left:26px;line-height:1.4}}
  .ps-card .bar {{position:absolute;left:10px;top:10px;bottom:10px;width:4px;border-radius:4px}}
  .ps-card .tool {{display:inline-flex;align-items:center;gap:8px;font-weight:700;padding:5px 12px 5px 6px;border-radius:999px;
                  background:color-mix(in srgb,var(--c) 12%,white);color:var(--c);border:1px solid color-mix(in srgb,var(--c) 35%,white);white-space:nowrap}}
  .ps-card .ic {{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:50%;background:#fff;font-size:15px}}
  .ps-card .ver {{font-family:JetBrains Mono,Consolas,monospace;font-size:12.5px;background:#f1f4f8;color:#334155;
                 padding:4px 9px;border-radius:7px;white-space:nowrap}}
</style>
<div class="ps-card">
  <div class="ps-head"><h2>🛒 Agentic AI Support Assistant for Retail</h2>
    <p>Key tools and technologies · versions read from this runtime</p></div>
  <table><thead><tr><th>Purpose</th><th>Tool / technology</th><th>Version / model</th></tr></thead>
  <tbody>{body}</tbody></table>
</div>""")


def dataset_details() -> HTML:
    """Real and simulated datasets, with counts read from the saved project tables."""
    S = config.settings()
    store = DataStore.load()
    panel, rep = store.panel, store["cleaning_report"]
    weeks = panel["week"]
    before, after = int(rep["rows_before"].iat[0]), int(rep["rows_after"].iat[-1])
    split = " / ".join(f"{k} {v:.0%}" for k, v in S["forecasting"]["split"].items())
    stats = [("🧾", f"{before:,}", "raw transactions"), ("🧹", f"{after:,}", "after cleaning"),
             ("📦", f"{panel['sku'].nunique()}", "top products"), ("📅", f"{weeks.nunique()}", "weeks of demand")]
    simulated = [("🏷️", "Products", f"{len(store['products'])} products", "unit cost, price, case size"),
                 ("🚚", "Suppliers", f"{len(store['suppliers'])} suppliers", "lead times, delivery fees"),
                 ("📦", "Stock", f"{len(store['stock'])} products", "on hand and on order"),
                 ("👥", "Staff", f"{len(store['staff'])} people", f"rota, availability, £{S['simulation']['base_hourly_wage_gbp']}/h base wage"),
                 ("💷", "Expenses", f"{len(store['expenses'])} months", "fixed and variable costs")]
    tiles = "".join(f'<div class="ds-stat"><div class="i">{i}</div><b>{v}</b><span>{l}</span></div>' for i, v, l in stats)
    sims = "".join(f'<div class="ds-sim"><div class="i">{i}</div><div><b>{n}</b> · {c}<br><span>{d}</span></div></div>'
                   for i, n, c, d in simulated)
    return HTML(f"""
<style>
  .ds {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:1000px;color:#1f2933;margin:8px 0}}
  .ds-real {{border-radius:18px;padding:20px 24px;color:#fff;background:linear-gradient(120deg,#0f2b5b,#1f6fbf);
            box-shadow:0 10px 30px rgba(20,30,60,.18)}}
  .ds-real h3 {{margin:0 0 4px;font-size:19px;color:#fff}} .ds-real p {{margin:0 0 14px;opacity:.85;font-size:13px;color:#fff}}
  .ds-stats {{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
  .ds-stat {{background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.25);border-radius:14px;padding:12px 14px}}
  .ds-stat .i {{font-size:20px}} .ds-stat b {{display:block;font-size:22px;margin-top:4px;color:#fff}}
  .ds-stat span {{font-size:12px;opacity:.85;color:#fff}}
  .ds-chips {{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}}
  .ds-chips span {{background:#fff;color:#0f2b5b;border-radius:999px;padding:4px 12px;font-size:12.5px;font-weight:600}}
  .ds-simbox {{margin-top:14px;border-radius:18px;padding:18px 24px;background:#f2fbf5;border:1px solid #cde9d6}}
  .ds-simbox h3 {{margin:0 0 12px;font-size:17px;color:#1d6b3e}}
  .ds-grid {{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px}}
  .ds-sim {{display:flex;gap:12px;align-items:center;background:#fff;border-radius:12px;padding:10px 14px;
           box-shadow:0 2px 8px rgba(46,158,91,.12);font-size:13.5px;color:#1f2933}}
  .ds-sim .i {{font-size:22px;width:40px;height:40px;display:grid;place-items:center;border-radius:12px;background:#e9f6ee}}
  .ds-sim span {{color:#5f6b7a;font-size:12.5px}}
</style>
<div class="ds">
  <div class="ds-real">
    <h3>🛍️ Real data · UCI Online Retail II</h3>
    <p>Sales transactions from a UK online gift retailer, cleaned with {len(rep)} counted rules and aggregated to weekly demand</p>
    <div class="ds-stats">{tiles}</div>
    <div class="ds-chips"><span>📆 {weeks.min():%d %b %Y} – {weeks.max():%d %b %Y}</span>
      <span>✂️ chronological split: {split}</span><span>🎯 target: weekly units per product</span></div>
  </div>
  <div class="ds-simbox"><h3>🧪 Simulated operations data · seed {S['project']['seed']} (repeatable)</h3>
    <div class="ds-grid">{sims}</div></div>
</div>""")


def code_tree(columns: int = 3) -> HTML:
    """Project folders and files; files in each folder are laid out in `columns` columns."""
    project = _PROJECT
    show = ["config", "data", "notebooks", "src", "tests"]
    root_files = ["README.md", "requirements.txt", "pyproject.toml"]
    code = {".py", ".ipynb", ".yaml", ".yml"}
    skip = {"__pycache__", ".ipynb_checkpoints", "patch_backup"}
    colours = {".py": "#3776AB", ".ipynb": "#F37626", ".yaml": "#CB171E", ".yml": "#CB171E",
               ".md": "#2E9E5B", ".txt": "#64748B", ".toml": "#9C4221"}
    icons = {".py": "🐍", ".ipynb": "📓", ".yaml": "⚙️", ".yml": "⚙️", ".md": "📘", ".txt": "📄", ".toml": "🔧"}
    count = {"folders": 0, "files": 0}

    def has_code(d):
        return any(f.suffix in code and f.name != "__init__.py" for f in d.rglob("*")
                   if not set(f.parts) & skip)

    def folder_row(name, depth):
        count["folders"] += 1
        return (f'<div class="t-row" style="--d:{depth}"><span class="t-i">📂</span>'
                f'<span class="t-dir">{name}/</span></div>')

    def file_cell(name, suffix):
        count["files"] += 1
        c = colours.get(suffix, "#64748B")
        return (f'<div class="t-cell"><span class="t-i">{icons.get(suffix, "📄")}</span>'
                f'<span class="t-file">{name}</span><span class="t-tag" style="--c:{c}">{suffix.lstrip(".")}</span></div>')

    def file_grid(files, depth):
        """Files of one folder side by side, filled row by row."""
        cells = "".join(file_cell(f.name, f.suffix or ".txt") for f in files)
        return f'<div class="t-grid" style="--d:{depth};--cols:{columns}">{cells}</div>' if cells else ""

    def walk(folder, depth):
        data_root = folder == project / "data"   # data/: show its sub-folders only, not the data files
        out = []
        items = sorted(p for p in folder.iterdir() if p.name not in skip and not p.name.startswith("."))
        for d in [p for p in items if p.is_dir()]:
            if data_root:
                out.append(folder_row(d.name, depth))
            elif has_code(d):
                out.append(folder_row(d.name, depth))
                out += walk(d, depth + 1)
        if not data_root:
            out.append(file_grid([p for p in items if p.is_file() and p.suffix in code and p.name != "__init__.py"], depth))
        return out

    lines = [f'<div class="t-root">🗂️ {project.name}/</div>']
    for name in show:
        if (project / name).is_dir():
            lines.append(folder_row(name, 1))
            lines += walk(project / name, 2)
    lines.append(file_grid([project / n for n in root_files if (project / n).is_file()], 1))
    return HTML(f"""
<style>
  .tree {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:900px;border-radius:18px;overflow:hidden;
         box-shadow:0 10px 30px rgba(20,30,60,.18);background:#0f172a;margin:8px 0}}
  .tree-head {{background:linear-gradient(120deg,#1f6fbf,#7c3aed);color:#fff;padding:14px 22px;font-weight:700;font-size:16px}}
  .tree-body {{padding:14px 18px 16px;font-family:JetBrains Mono,Consolas,monospace;font-size:13px}}
  .t-root {{color:#f8fafc;font-weight:700;margin-bottom:4px}}
  .t-row {{display:flex;align-items:center;gap:8px;padding:2px 0 2px calc(var(--d) * 22px);
          border-left:1px dashed transparent;position:relative}}
  .t-row::before {{content:"";position:absolute;left:calc(var(--d) * 22px - 14px);top:50%;width:10px;border-top:1px solid #334155}}
  .t-grid {{display:grid;grid-template-columns:repeat(var(--cols),minmax(0,1fr));gap:3px 14px;
            margin:3px 0 6px calc(var(--d) * 22px);padding:6px 10px;border-left:2px solid #1e3a5f;
            background:rgba(255,255,255,.03);border-radius:0 8px 8px 0}}
  .t-cell {{display:flex;align-items:center;gap:6px;min-width:0;white-space:nowrap}}
  .t-cell .t-file {{overflow:hidden;text-overflow:ellipsis}}
  .t-i {{width:20px;text-align:center}}
  .t-dir {{color:#7dd3fc;font-weight:700}}
  .t-file {{color:#e2e8f0}}
  .t-tag {{font-size:10.5px;padding:1px 7px;border-radius:999px;color:#fff;background:var(--c);opacity:.9}}
  .tree-foot {{padding:10px 22px;background:#111c33;color:#94a3b8;font-size:12.5px}}
</style>
<div class="tree"><div class="tree-head">🌳 Project code structure</div>
  <div class="tree-body">{''.join(lines)}</div>
  <div class="tree-foot">{count['folders']} folders · {count['files']} files</div></div>""")


def architecture_diagram(save_to: str | Path | None = None, dpi: int = 200):
    """Draw the agent workflow architecture; optionally save it as an image for the report."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle

    fig, ax = plt.subplots(figsize=(20, 14))

    ax.set_xlim(-1.5, 100)
    ax.set_ylim(-3, 68.5)
    ax.axis("off")

    def badge(x, y, icon, colour, r=1.25, size=13):
        """Round icon badge with a white symbol."""
        ax.add_patch(Circle((x + 0.12, y - 0.12), r, fc="#00000022", ec="none", zorder=4))   # soft shadow
        ax.add_patch(Circle((x, y), r, fc=colour, ec="white", lw=1.8, zorder=5))
        ax.text(x, y - 0.05, icon, ha="center", va="center", fontsize=size, color="white", zorder=6)

    def box(x, y, w, h, title, node=None, lines=(), fc=GREY, ec=MUTED, lw=1.2, ls="-", tsize=11.5, icon=None, ic=None):
        ax.add_patch(FancyBboxPatch((x + 0.25, y - 0.3), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc="#0000000d", ec="none"))                                  # soft shadow
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=lw, ls=ls))
        if icon:
            badge(x + 0.3, y + h + 0.1, icon, ic or ec)
        ty = y + h - 1.5
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=tsize, fontweight="bold", color=INK)
        if node:
            ty -= 1.5
            ax.text(x + w / 2, ty, node, ha="center", va="center", fontsize=8.5, family="monospace", color=BLUE)
        for line in lines:
            ty -= 1.3
            ax.text(x + w / 2, ty, line, ha="center", va="center", fontsize=8.5, color=MUTED)

    def arrow(points, label=None, at=None, color=INK, ls="-", both=False, lw=1.4, ha="center"):
        """Polyline arrow through `points`; the head is on the last segment."""
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=lw, ls=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=14))
        if both and len(points) > 2:  # second head at the start
            ax.annotate("", xy=points[0], xytext=points[1],
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=14))
        if label:
            ax.text(*at, label, fontsize=8.5, color=color, ha=ha, va="center",
                    bbox=dict(fc="white", ec="none", pad=0.6))

    ax.text(50, 67, "Agentic AI Support Assistant for Retail — agent workflow architecture", ha="center",
            fontsize=17, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.6", fc=BLUE, ec=BLUE))

    # Top row: owner, orchestrator, final recommendation, collaborative decision
    box(2, 52, 13, 10, "① Shop owner", "Gradio UI",
        ["user request + goal", "human approval:", "approve · revise · reject"], icon="☺", ic="#7c3aed")
    box(22, 52, 16, 10, "② Orchestrator", "orchestrator",
        ["LLM parses goal → intents", "(Pydantic structured output)", "validates the request"], icon="⚙", ic=BLUE)
    box(49, 52, 22, 10, "⑤ Final recommendation", "final_recommendation",
        ["suggested actions · evidence", "risks · assumptions · escalations", "costs vs budget · LLM summary"], icon="★", ic="#d97706")
    box(79, 52, 19, 10, "④ Collaborative decision", "collaborative_decision",
        ["check stock · demand · staffing", "budget caps (Finance)", "resolve conflicts → agree / revise"], icon="⚖", ic="#0f766e")
    box(2, 42.5, 13, 6.5, "Audit log", "record_decision", ["data/processed/decisions.jsonl"], fc="white", icon="✎", ic=MUTED)

    arrow([(15.25, 59.5), (21.75, 59.5)])
    ax.text(18.5, 56.6, "request + goal\n(or revise\nfeedback)", fontsize=8.2, color=INK, ha="center", va="center")
    arrow([(60, 62.25), (60, 64.6), (8.5, 64.6), (8.5, 62.25)],
          "✍  plan for approval — graph pauses at  human_approval", at=(35, 64.6))
    arrow([(8.5, 52), (8.5, 49)], "approve / reject", at=(9.7, 50.5), ha="left")
    arrow([(79, 57), (71, 57)], "agreed plan", at=(75, 58.4))

    # ML forecast and data (left)
    box(2, 30, 15.5, 10, "ML demand forecasting", "demand_forecast",
        ["XGBoost (tweedie) · recursive", "1–4 weeks + 90% interval", "shared by every agent"], fc=LIGHT_BLUE, ec=BLUE, icon="∿", ic=BLUE)
    arrow([(24, 52), (24, 41.5), (10, 41.5), (10, 40.25)], "forecast request", at=(17, 41.5))

    ax.add_patch(FancyBboxPatch((2, 11), 15.5, 17, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc="white", ec=MUTED, lw=1.0))
    ax.text(9.75, 26.6, "Data sources", ha="center", fontsize=11, fontweight="bold", color=INK)
    badge(2.3, 28.1, "⛁", "#475569")
    for i, (glyph, name, kind) in enumerate([("☰", "UCI Online Retail II", "real sales transactions"),
                                             ("▣", "Products & stock", "simulated"),
                                             ("⇄", "Suppliers: costs, lead times", "simulated"),
                                             ("☻", "Staff: availability, wages", "simulated"),
                                             ("£", "Operating expenses", "simulated")]):
        yy = 24.4 - i * 2.8
        ax.text(3.2, yy, glyph, fontsize=9.5, color=BLUE if i == 0 else GREEN, va="center", fontweight="bold")
        ax.text(4.3, yy, name, fontsize=8.6, color=INK, va="center")
        ax.text(4.3, yy - 1.1, kind, fontsize=7.8, color=GREEN if kind == "simulated" else BLUE, va="center")
    arrow([(9.75, 28.25), (9.75, 29.75)])
    ax.text(10.5, 29.0, "history", fontsize=7.8, color=MUTED, va="center")

    box(20, 11, 12, 17, "Tools layer", None,
        ["DataStore (Parquet)", "DuckDB (SQL)", "RetailTools", "", "every number an", "agent uses comes", "from a logged", "tool call"],
        fc="white", icon="⚒", ic=MUTED)
    arrow([(17.75, 19.5), (19.75, 19.5)])

    # Multi-agent workspace
    ax.add_patch(FancyBboxPatch((35, 11), 63, 29, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#fbfcfd", ec=INK, lw=1.3))
    ax.text(41.5, 38.4, "③ Multi-agent workspace  —  LangGraph StateGraph (shared state)", fontsize=12,
            fontweight="bold", color=INK, va="center")
    badge(35.3, 40.3, "⚡", INK)
    agent_style = dict(fc=LIGHT_GREEN, ec=GREEN, lw=2)
    box(38, 24, 13, 10, "Sales & Customer Insights", "sales_agent",
        ["trends · promotions", "demand adjustments"], tsize=10.5, **agent_style, icon="↗", ic=GREEN)
    box(56, 27.5, 14, 8.5, "Inventory Intelligence", "inventory_agent",
        ["stock levels · lead times", "reorder proposal"], tsize=10.5, **agent_style, icon="▣", ic=GREEN)
    box(56, 15.8, 14, 8.5, "Workforce Planning", "workforce_agent",
        ["workload · shift capacity", "staffing proposal"], tsize=10.5, **agent_style, icon="☻", ic=GREEN)
    box(76, 21, 13.5, 10, "Financial Performance", "finance_agent",
        ["revenue · costs · margins", "budget feasibility"], tsize=10.5, **agent_style, icon="£", ic=GREEN)
    ax.text(52.2, 20.2, "run in\nparallel", fontsize=8, color=MUTED, ha="center", va="center", style="italic")
    ax.add_patch(FancyBboxPatch((38, 11.8), 57, 2.6, boxstyle="round,pad=0.2,rounding_size=0.6",
                                fc="#fff7e6", ec=AMBER, lw=1))
    ax.text(39.6, 13.1, "✉", fontsize=12, color=AMBER, ha="center", va="center")
    ax.text(66.5, 13.1, "Agent communication (shared messages):  share findings · ask questions · challenge proposals · revise",
            fontsize=9, color=AMBER, ha="center", va="center")

    arrow([(17.75, 33), (38, 33)], "demand forecast (predictions)", at=(27.5, 34.3))
    arrow([(32.25, 19.5), (34.75, 19.5)])
    ax.text(33.5, 21.2, "tool\ncalls", fontsize=7.8, color=MUTED, ha="center", va="center")
    arrow([(51.25, 31), (55.75, 31.5)])
    arrow([(51.25, 26.5), (55.75, 21.5)])
    arrow([(70.25, 31.5), (75.75, 28.5)])
    arrow([(70.25, 20), (75.75, 23.5)])
    arrow([(85, 31.25), (85, 51.75)], "agent proposals\n+ finance review", at=(86, 46), ha="left")
    arrow([(82, 51.75), (82, 42.5), (40.6, 42.5), (40.6, 34.25)],
          "↺  request revision: budget caps + directives  (max 3 rounds)", at=(63, 42.5), color=AMBER)

    # Model enhancement loop
    ax.add_patch(FancyBboxPatch((2, -2.2), 96, 10.8, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=LIGHT_BLUE, ec=BLUE, lw=1.2, ls="--"))
    ax.text(50, 7.6, "Model enhancement  —  run_enhancement_cycle()  (periodic, champion vs challenger)",
            ha="center", fontsize=11.5, fontweight="bold", color=BLUE)
    badge(2.3, 8.6, "⟳", BLUE)
    steps = [("◎", "Evaluate accuracy", "MAE · RMSE · MAPE · WAPE"),
             ("✚", "Improve features", "v1_basic → v2_enhanced"),
             ("↻", "Retrain / tune", "XGBoost + Optuna"),
             ("✔", "Test & validate", "same test weeks as champion"),
             ("⚑", "Version model", "registry.json · promote if better")]
    for i, (glyph, title, sub) in enumerate(steps):
        x0 = 3.5 + i * 19.25
        box(x0, 0.4, 17, 5.6, title, None, [sub], fc="white", ec=BLUE, tsize=10, icon=glyph, ic=BLUE)
        if i:
            arrow([(x0 - 2, 3.2), (x0 - 0.25, 3.2)], color=BLUE)
    arrow([(89, 0.15), (89, -1.6), (12, -1.6), (12, 0.15)], color=BLUE, lw=1.1)
    arrow([(2, 3.2), (-0.6, 3.2), (-0.6, 35), (1.75, 35)], color=BLUE)
    ax.text(-1.1, 20, "⟳ deploy improved model", rotation=90, fontsize=8.5, color=BLUE, ha="center", va="center")

    plt.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=dpi, bbox_inches="tight")
        print(f"Saved {save_to}")
    plt.show()


# The nodes and edges drawn in architecture_diagram(); check_architecture() compares them with the real graph.
DRAWN_NODES = {"orchestrator", "demand_forecast", "sales_agent", "inventory_agent", "workforce_agent",
               "finance_agent", "collaborative_decision", "final_recommendation", "human_approval", "record_decision"}
DRAWN_EDGES = {("__start__", "orchestrator"), ("orchestrator", "demand_forecast"), ("demand_forecast", "sales_agent"),
               ("sales_agent", "inventory_agent"), ("sales_agent", "workforce_agent"),
               ("inventory_agent", "finance_agent"), ("workforce_agent", "finance_agent"),
               ("finance_agent", "collaborative_decision"), ("collaborative_decision", "sales_agent"),
               ("collaborative_decision", "final_recommendation"), ("final_recommendation", "human_approval"),
               ("human_approval", "record_decision"), ("human_approval", "orchestrator"), ("record_decision", "__end__")}


def check_architecture() -> bool:
    """Compare the drawing with the nodes and edges of the running LangGraph graph."""
    try:
        from src.context import AppContext
        from src.data.store import DataStore
        from src.forecasting import registry
        from src.llm import LLMClient

        g = AppContext(DataStore.load(), registry.load(), LLMClient("offline", use_cache=False)).graph.get_graph()
        nodes = set(g.nodes) - {"__start__", "__end__"}
        edges = {(e.source, e.target) for e in g.edges}
        print("Nodes match the code:", nodes == DRAWN_NODES, "| edges match the code:", edges == DRAWN_EDGES)
        if nodes != DRAWN_NODES or edges != DRAWN_EDGES:
            print("  only in code:", sorted((nodes - DRAWN_NODES) | {f"{a} -> {b}" for a, b in edges - DRAWN_EDGES}))
            print("  only in drawing:", sorted((DRAWN_NODES - nodes) | {f"{a} -> {b}" for a, b in DRAWN_EDGES - edges}))
        return nodes == DRAWN_NODES and edges == DRAWN_EDGES
    except Exception as exc:
        print("Could not compare with the LangGraph graph:", type(exc).__name__, exc)
        return False


# ── Evaluation metrics ──────────────────────────────────────────────────────

def _pill(ok: bool | None, yes: str = "✔", no: str = "✖", bad: str = "red") -> str:
    if ok is None:
        return '<span class="em-pill grey">–</span>'
    return f'<span class="em-pill {"green" if ok else bad}">{yes if ok else no}</span>'


def _kpis(cards: list[tuple[str, str, str, str]]) -> str:
    """(icon, value, label, colour) cards."""
    return "".join(f'<div class="em-kpi" style="--c:{c}"><div class="i">{i}</div><b>{v}</b><span>{label}</span></div>'
                   for i, v, label, c in cards)


def forecast_evaluation() -> dict:
    """Test-set accuracy of the production model, its baselines and every registered version.

    The model's metrics come from the registry (saved at training). The naive baselines are
    recomputed on the same chronological test weeks, so no retraining is needed.
    """
    from src.forecasting.metrics import baseline_predictions, forecast_metrics
    from src.forecasting.train import build_dataset

    reg = registry._read()
    prod = next((v for v in reg["versions"] if v["version"] == reg["production"]), None)
    if prod is None:
        raise FileNotFoundError("No production model yet - run 02_forecasting.ipynb first.")
    data, _ = build_dataset(DataStore.load().panel)
    test = data[data["split"] == "test"]
    rows = [{"model": f"{prod['backend']} · {prod['feature_set']} (v{prod['version']})", "kind": "ML model",
             **{k: prod["metrics"].get(k) for k in ("MAE", "RMSE", "MAPE", "WAPE", "Bias%")}}]
    names = {"naive": "Naive (last week)", "moving_avg_4": "4-week moving average",
             "seasonal_naive": "Seasonal naive (same week last year)"}
    for col, pred in baseline_predictions(test).items():
        rows.append({"model": names[col], "kind": "baseline", **forecast_metrics(test["units"], pred)})
    return {"production": prod, "table": pd.DataFrame(rows).sort_values("WAPE").reset_index(drop=True),
            "versions": registry.table(), "test_rows": len(test)}


def evaluation_metrics(evaluation: dict | None = None, include_system: bool = True) -> HTML:
    """Evaluation dashboard: forecast accuracy (Section 3) and agent-system scenario metrics.

    evaluation: the result of src.evaluation.run_scenarios(). If omitted, the 10 scenarios are run
    with the offline LLM (same Python calculations, no API calls, a few seconds).
    """
    fe = forecast_evaluation()
    prod, ft = fe["production"], fe["table"]
    m = prod["metrics"]
    best_base = ft[ft["kind"] == "baseline"]["WAPE"].min()
    fmt = lambda v, d=2: "–" if v is None or pd.isna(v) else f"{v:,.{d}f}"

    # --- forecast section
    forecast_cards = _kpis([
        ("🎯", f"{fmt(m.get('WAPE'), 1)}%", "WAPE (headline)", "#1f6fbf"),
        ("📏", fmt(m.get("MAE")), "MAE (units / week)", "#2d6fb7"),
        ("📐", fmt(m.get("RMSE")), "RMSE", "#7c3aed"),
        ("％", f"{fmt(m.get('MAPE'), 1)}%", "MAPE (non-zero weeks)", "#d97706"),
        ("⚖️", f"{fmt(m.get('Bias%'), 1)}%", "Bias (+ over, − under)", "#0f766e"),
        ("🚀", f"{fmt((1 - m['WAPE'] / best_base) * 100, 1)}%", "better than best baseline", "#2e9e5b"),
    ])
    wmax = float(ft["WAPE"].max()) or 1
    frows = "".join(f"""<tr class="{'hl' if r.kind == 'ML model' else ''}">
        <td>{'🤖' if r.kind == 'ML model' else '📉'} {r.model}</td>
        <td><div class="em-bar"><i style="width:{r.WAPE / wmax * 100:.0f}%;background:{'#2e9e5b' if r.kind == 'ML model' else '#94a3b8'}"></i>
            <span>{fmt(r.WAPE, 1)}%</span></div></td>
        <td>{fmt(r.MAE)}</td><td>{fmt(r.RMSE)}</td><td>{fmt(r.MAPE, 1)}%</td><td>{fmt(r.bias, 1)}%</td></tr>"""
                    for r in ft.rename(columns={"Bias%": "bias"}).itertuples())
    vt = fe["versions"]
    vrows = "".join(f"""<tr><td><b>v{r.version}</b> {'<span class="em-pill green">production</span>' if r.production else ''}</td>
        <td>{r.feature_set}</td><td>{r.backend}</td><td>{fmt(r.test_WAPE, 1)}%</td><td>{fmt(r.test_MAE)}</td>
        <td>{fmt(r.vs_naive, 1)}%</td><td>{str(r.registered_at)[:16].replace('T', ' ')}</td></tr>"""
                    for r in vt.rename(columns={"vs_seasonal_naive_%": "vs_naive"}).itertuples())

    # --- system section
    system = ""
    if include_system:
        if evaluation is None:
            from src.context import AppContext
            from src.evaluation import run_scenarios
            from src.llm import LLMClient
            ctx = AppContext(DataStore.load(), registry.load(), LLMClient("offline", use_cache=False))
            evaluation = run_scenarios(ctx)
        sm, st = evaluation["summary"], evaluation["table"]
        n = sm["scenarios"]
        system_cards = _kpis([
            ("💷", f"{sm['plans_within_budget']}/{n}", "plans within budget", "#2e9e5b"),
            ("🚨", f"{sm['budget_violations']}", "silent budget violations", "#dc2626" if sm["budget_violations"] else "#2e9e5b"),
            ("🔁", fmt(sm["mean_rounds"], 1), "mean negotiation rounds", "#7c3aed"),
            ("⏱️", f"{fmt(sm['mean_seconds'], 1)} s", f"mean time (max {fmt(sm['max_seconds'], 1)} s)", "#1f6fbf"),
            ("📦", f"{fmt(sm['mean_service_level_pct'], 1)}%", "mean service level", "#0f766e"),
            ("🔒", "yes" if sm["consistent_rerun"] else ("–" if sm["consistent_rerun"] is None else "no"),
             "same input → same plan", "#2e9e5b" if sm["consistent_rerun"] else "#d97706"),
            ("🙋", f"{fmt(sm['human_approval_rate_pct'], 0)}%", "plans sent for owner approval", "#d97706"),
            ("✨", f"{sm['llm_api_calls']} / {sm['llm_fallbacks']}", "LLM calls / fallbacks", "#8e75ff"),
        ])
        srows = "".join(f"""<tr><td><b>{r.scenario}</b></td><td>{r.goal}</td><td>{r.horizon} wk</td>
            <td><div class="em-bar"><i style="width:{min(r.total_cost_gbp / max(r.budget_gbp, 1), 1.25) / 1.25 * 100:.0f}%;
                background:{'#2e9e5b' if r.budget_ok else '#dc2626'}"></i>
                <span>£{r.total_cost_gbp:,.0f} / £{r.budget_gbp:,.0f}</span></div></td>
            <td>{_pill(bool(r.budget_ok))}</td><td>{r.rounds_to_agree}</td>
            <td>{_pill(r.escalations == 0, '0', str(r.escalations), bad='amber')}</td>
            <td>{fmt(r.service_level_pct, 1)}%</td><td style="white-space:nowrap">{fmt(r.seconds, 2)} s</td></tr>"""
                        for r in st.itertuples())
        system = f"""
  <div class="em-sec"><h3>🤝 Agent system · {n} test scenarios</h3>
    <p>Every scenario runs the full workflow (orchestrator → agents → negotiation → recommendation → approval).
       Budgets are set relative to the data-driven suggested budget. Escalations (amber) are issues the agents
       could not solve within the limits, such as a staff shortage, and are flagged to the owner rather than hidden.</p>
    <div class="em-kpis">{system_cards}</div>
    <table><thead><tr><th>ID</th><th>Owner request</th><th>Horizon</th><th>Cost vs budget</th><th>Within budget</th>
      <th>Rounds</th><th>Escalations</th><th>Service level</th><th>Time</th></tr></thead><tbody>{srows}</tbody></table>
  </div>"""

    return HTML(f"""
<style>
  .em {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:1100px;color:#1f2933;margin:8px 0;border-radius:18px;
       overflow:hidden;box-shadow:0 10px 30px rgba(20,30,60,.18);background:#fff}}
  .em-head {{background:linear-gradient(120deg,#0f2b5b,#1f6fbf 55%,#7c3aed);color:#fff;padding:20px 26px}}
  .em-head h2 {{margin:0;font-size:22px;color:#fff}} .em-head p {{margin:6px 0 0;opacity:.85;font-size:13px;color:#fff}}
  .em-sec {{padding:18px 24px 8px;background:#fff}}
  .em-sec + .em-sec {{border-top:1px solid #e3e8ef}}
  .em-sec h3 {{margin:0 0 4px;font-size:18px;color:#0f2b5b}} .em-sec p {{margin:0 0 12px;color:#5f6b7a;font-size:13px}}
  .em-sec h4 {{margin:16px 0 6px;font-size:14px;color:#334155}}
  .em-kpis {{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-bottom:14px}}
  .em-kpi {{border-radius:14px;padding:12px 14px;background:color-mix(in srgb,var(--c) 9%,white);
           border:1px solid color-mix(in srgb,var(--c) 30%,white)}}
  .em-kpi .i {{font-size:18px}} .em-kpi b {{display:block;font-size:22px;color:var(--c);margin-top:2px}}
  .em-kpi span {{font-size:12px;color:#5f6b7a}}
  .em table {{border-collapse:collapse;width:100%;font-size:13px;margin-bottom:12px}}
  .em th {{text-align:left;padding:9px 12px;background:#f3f6fb;color:#5f6b7a;font-size:11px;text-transform:uppercase;
          letter-spacing:.8px;border-bottom:1px solid #e3e8ef}}
  .em td {{padding:8px 12px;border-bottom:1px solid #eef1f5;background:#fff;color:#1f2933;vertical-align:middle}}
  .em tr.hl td {{background:#eef9f2;font-weight:600}}
  .em-bar {{position:relative;background:#f1f4f8;border-radius:8px;height:22px;min-width:170px;overflow:hidden}}
  .em-bar i {{position:absolute;left:0;top:0;bottom:0;border-radius:8px;opacity:.85}}
  .em-bar span {{position:relative;padding-left:8px;line-height:22px;font-size:12px;font-weight:600;color:#0f172a}}
  .em-pill {{display:inline-block;min-width:22px;text-align:center;padding:2px 8px;border-radius:999px;font-size:11.5px;
            font-weight:700;color:#fff}}
  .em-pill.green {{background:#2e9e5b}} .em-pill.red {{background:#dc2626}} .em-pill.grey {{background:#94a3b8}} .em-pill.amber {{background:#d97706}}
</style>
<div class="em">
  <div class="em-head"><h2>📊 Evaluation metrics</h2>
    <p>Forecast accuracy on unseen test weeks ({m.get('test_weeks', '')}, {fe['test_rows']:,} product-weeks)
       and end-to-end agent-system scenarios</p></div>
  <div class="em-sec"><h3>📈 Demand forecast · production model v{prod['version']}</h3>
    <p>WAPE = total absolute error ÷ total demand (headline metric; MAPE is undefined for zero-demand weeks).
       Lower is better for every metric except the improvement card.</p>
    <div class="em-kpis">{forecast_cards}</div>
    <h4>Model vs naive baselines (same test weeks)</h4>
    <table><thead><tr><th>Model</th><th>WAPE</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>Bias</th></tr></thead>
      <tbody>{frows}</tbody></table>
    <h4>Model versions (registry · champion vs challenger)</h4>
    <table><thead><tr><th>Version</th><th>Features</th><th>Backend</th><th>Test WAPE</th><th>Test MAE</th>
      <th>vs seasonal naive</th><th>Registered</th></tr></thead><tbody>{vrows}</tbody></table>
  </div>{system}
</div>""")


def evaluation_metrics(scenarios: dict | str | None = "offline", train_result=None) -> HTML:
    """Evaluation dashboard: forecast accuracy (model versions, baselines) and agent-system scenario metrics.

    scenarios:    the dict returned by src.evaluation.run_scenarios(ctx);
                  "offline" runs the 10 scenarios now with the offline LLM (no API calls, logged to MLflow);
                  None skips the agent-system section.
    train_result: optional TrainResult from train_model(); adds the model-vs-all-baselines table.
    """
    import pandas as pd
    from src.forecasting import registry

    def fmt(v, digits=2, suffix=""):
        return "—" if v is None or (isinstance(v, float) and pd.isna(v)) else f"{v:,.{digits}f}{suffix}"

    def tile(icon, value, label, colour):
        return (f'<div class="ev-tile" style="--c:{colour}"><div class="ev-ti">{icon}</div>'
                f'<b>{value}</b><span>{label}</span></div>')

    def bar(value, maximum, colour):
        width = 0 if not maximum or pd.isna(value) else max(2.0, min(100.0, value / maximum * 100))
        return f'<div class="ev-bar"><i style="width:{width:.0f}%;background:{colour}"></i></div>'

    sections = []

    # ── Forecast model ──
    reg = registry.table()
    if reg.empty:
        sections.append('<div class="ev-note">No model registered yet — run 02_forecasting.ipynb first.</div>')
    else:
        prod = reg[reg["production"]].iloc[0]
        m = next(v for v in registry._read()["versions"] if v["version"] == prod["version"])["metrics"]
        gain = m.get("improvement_vs_seasonal_naive_%")
        tiles = "".join([
            tile("🎯", fmt(m.get("WAPE"), 1, "%"), "WAPE (headline)", "#1f6fbf"),
            tile("📏", fmt(m.get("MAE")), "MAE (units)", "#0f766e"),
            tile("📐", fmt(m.get("RMSE")), "RMSE (units)", "#7c3aed"),
            tile("％", fmt(m.get("MAPE"), 1, "%"), "MAPE (non-zero weeks)", "#d97706"),
            tile("⚖️", fmt(m.get("Bias%"), 1, "%"), "Bias (+ over, − under)", "#475569"),
            tile("🚀", fmt(gain, 1, "%"), "better than seasonal naive", "#2e9e5b" if (gain or 0) > 0 else "#dc2626"),
        ])
        # model vs baselines: full table if a TrainResult is given, otherwise model vs seasonal naive
        if train_result is not None:
            base, base_note = train_result.metrics.copy(), "from the training run passed in"
        else:
            base_note = "production model vs seasonal naive; pass train_result for every baseline"
            base = pd.DataFrame([{"model": f"{prod['backend']}_{prod['feature_set']}", "WAPE": m.get("WAPE"),
                                  "MAE": m.get("MAE"), "RMSE": m.get("RMSE"), "MAPE": m.get("MAPE")},
                                 {"model": "seasonal_naive", "WAPE": m.get("seasonal_naive_WAPE")}])
        worst = base["WAPE"].max()
        base_rows = "".join(
            f'<tr><td style="white-space:nowrap">{"🏆 " if i == 0 else ""}<b>{r["model"]}</b></td>'
            f'<td>{bar(r["WAPE"], worst, "#1f6fbf" if i == 0 else "#94a3b8")}</td>'
            f'<td class="n">{fmt(r.get("WAPE"), 1, "%")}</td><td class="n">{fmt(r.get("MAE"))}</td>'
            f'<td class="n">{fmt(r.get("RMSE"))}</td><td class="n">{fmt(r.get("MAPE"), 1, "%")}</td></tr>'
            for i, r in base.sort_values("WAPE").reset_index(drop=True).iterrows())
        version_rows = "".join(
            f'<tr class="{"prod" if r["production"] else ""}"><td><b>v{r["version"]}</b>'
            f'{" <span class=ev-pill>production</span>" if r["production"] else ""}</td>'
            f'<td>{r["feature_set"]}</td><td>{r["backend"]}</td>'
            f'<td>{bar(r["test_WAPE"], reg["test_WAPE"].max(), "#2e9e5b" if r["production"] else "#94a3b8")}</td>'
            f'<td class="n">{fmt(r["test_WAPE"], 1, "%")}</td><td class="n">{fmt(r["vs_seasonal_naive_%"], 1, "%")}</td></tr>'
            for _, r in reg.sort_values("version").iterrows())
        sections.append(f"""
  <h3>📈 Demand forecasting model <small>production v{prod['version']} · test weeks {m.get('test_weeks', '')}</small></h3>
  <div class="ev-tiles">{tiles}</div>
  <div class="ev-two">
    <div><h4>Model vs naive baselines <small>{base_note}</small></h4>
      <table><tr><th>Model</th><th>WAPE (shorter is better)</th><th>WAPE</th><th>MAE</th><th>RMSE</th><th>MAPE</th></tr>{base_rows}</table></div>
    <div><h4>Model versions (champion vs challenger)</h4>
      <table><tr><th>Version</th><th>Features</th><th>Backend</th><th>Test WAPE</th><th>WAPE</th><th>vs naive</th></tr>{version_rows}</table></div>
  </div>""")

    # ── Agent system ──
    if isinstance(scenarios, str) and scenarios == "offline":
        from src.context import AppContext
        from src.evaluation import run_scenarios
        from src.llm import LLMClient
        scenarios = run_scenarios(AppContext(DataStore.load(), registry.load(), LLMClient("offline", use_cache=False)))
        mode = "offline LLM (deterministic fallbacks)"
    else:
        mode = "results passed in"
    if scenarios:
        s, t = scenarios["summary"], scenarios["table"]
        n = s["scenarios"]
        consistent = {True: "✔ same plan", False: "✖ different", None: "not checked"}[s.get("consistent_rerun")]
        tiles = "".join([
            tile("✅", f"{s['plans_within_budget']}/{n}", "plans within budget", "#2e9e5b"),
            tile("🚫", f"{s['budget_violations']}", "silent budget violations", "#2e9e5b" if s["budget_violations"] == 0 else "#dc2626"),
            tile("⚠️", f"{s['over_budget_escalated']}", "over budget, escalated to owner", "#d97706"),
            tile("🔁", fmt(s["mean_rounds"]), "mean negotiation rounds", "#7c3aed"),
            tile("⏱️", f"{fmt(s['mean_seconds'])} s", f"mean time (max {fmt(s['max_seconds'])} s)", "#1f6fbf"),
            tile("📦", fmt(s["mean_service_level_pct"], 1, "%"), "mean service level", "#0f766e"),
            tile("🤖", f"{s['llm_api_calls']} / {s['llm_fallbacks']}", "LLM calls / fallbacks", "#475569"),
            tile("🔒", consistent, "repeat run, same input", "#2e9e5b" if s.get("consistent_rerun") else "#475569"),
            tile("🧑‍💼", fmt(s["human_approval_rate_pct"], 0, "%"), "plans through human approval", "#7c3aed"),
        ] + ([tile("🎯", fmt(s["mean_optimality_gap_pct"], 2, "%"), "gap to best stock plan", "#0f766e")]
             if s.get("mean_optimality_gap_pct") is not None else [])
          + ([tile("🔎", fmt(s["summaries_grounded_pct"], 0, "%"), "summaries pass the number check", "#1f6fbf")]
             if s.get("summaries_grounded_pct") is not None else []))
        top = float(max(t["total_cost_gbp"].max(), t["budget_gbp"].max()))
        rows = "".join(
            f'<tr><td><b>{r["scenario"]}</b></td><td>{r["goal"]}</td><td class="n">{r["horizon"]} wk</td>'
            f'<td><div class="ev-cost">{bar(r["total_cost_gbp"], top, "#2e9e5b" if r["budget_ok"] else "#dc2626")}'
            f'<em style="left:{min(100, r["budget_gbp"] / top * 100):.0f}%"></em></div></td>'
            f'<td class="n">£{r["total_cost_gbp"]:,.0f} / £{r["budget_gbp"]:,.0f}</td>'
            f'<td class="c">{"✔" if r["budget_ok"] else "✖"}</td><td class="n">{r["rounds_to_agree"]}</td>'
            f'<td class="n">{r["escalations"]}</td><td class="n">{fmt(r["service_level_pct"], 1, "%")}</td>'
            f'<td class="n">{fmt(r["seconds"])} s</td></tr>'
            for _, r in t.iterrows())
        sections.append(f"""
  <h3>🤝 Multi-agent system <small>{n} test scenarios · {mode}</small></h3>
  <div class="ev-tiles">{tiles}</div>
  <h4>Scenario results <small>bar = plan cost, line = budget</small></h4>
  <table><tr><th>ID</th><th>Owner request</th><th>Horizon</th><th>Cost vs budget</th><th>Cost / budget</th>
    <th>In budget</th><th>Rounds</th><th>Escalations</th><th>Service level</th><th>Time</th></tr>{rows}</table>""")

    return HTML(f"""
<style>
  .ev {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:1100px;border-radius:18px;overflow:hidden;
       box-shadow:0 10px 30px rgba(20,30,60,.18);background:#fff;color:#1f2933;margin:8px 0}}
  .ev-head {{background:linear-gradient(120deg,#0f2b5b,#1f6fbf 55%,#7c3aed);color:#fff;padding:20px 26px}}
  .ev-head h2 {{margin:0;font-size:22px;color:#fff}} .ev-head p {{margin:6px 0 0;opacity:.85;font-size:13px;color:#fff}}
  .ev-body {{padding:6px 24px 22px}}
  .ev h3 {{margin:20px 0 12px;font-size:18px;color:#0f2b5b}} .ev h3 small, .ev h4 small {{font-weight:400;color:#5f6b7a;font-size:12.5px;margin-left:8px}}
  .ev h4 {{margin:16px 0 8px;font-size:14px;color:#334155}}
  .ev-tiles {{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}}
  .ev-tile {{border-radius:14px;padding:12px 14px;background:color-mix(in srgb,var(--c) 8%,white);
            border:1px solid color-mix(in srgb,var(--c) 25%,white);border-top:4px solid var(--c)}}
  .ev-ti {{font-size:18px}} .ev-tile b {{display:block;font-size:21px;margin-top:4px;color:var(--c)}}
  .ev-tile span {{font-size:12px;color:#5f6b7a}}
  .ev-two {{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
  .ev table {{border-collapse:collapse;width:100%;font-size:13px}}
  .ev th {{text-align:left;padding:8px 10px;background:#f3f6fb;color:#5f6b7a;font-size:11px;text-transform:uppercase;letter-spacing:.8px}}
  .ev td {{padding:7px 10px;border-bottom:1px solid #eef1f5;background:#fff;color:#1f2933}}
  .ev tr.prod td {{background:#f2fbf5}}
  .ev td.n {{text-align:right;font-family:JetBrains Mono,Consolas,monospace;font-size:12.5px;white-space:nowrap}}
  .ev td.c {{text-align:center;font-weight:700}}
  .ev-bar {{height:9px;border-radius:9px;background:#eef1f5;min-width:90px;overflow:hidden}}
  .ev-bar i {{display:block;height:100%;border-radius:9px}}
  .ev-cost {{position:relative}} .ev-cost em {{position:absolute;top:-3px;width:2px;height:15px;background:#0f2b5b}}
  .ev-pill {{background:#2e9e5b;color:#fff;border-radius:999px;padding:1px 8px;font-size:10.5px;margin-left:4px}}
  .ev-note {{margin:14px 0;padding:12px 16px;border-radius:12px;background:#fff7e6;color:#8a5300}}
</style>
<div class="ev"><div class="ev-head"><h2>📊 Evaluation metrics</h2>
  <p>Forecast accuracy on untouched test weeks and end-to-end agent scenarios · read from the model registry and the evaluation run</p></div>
  <div class="ev-body">{''.join(sections)}</div></div>""")


def compare_evaluation(comparison: dict | None = None, with_memory: bool = True) -> HTML:
    """Before/after view of the research improvements (see src.evaluation.run_comparison).

    comparison: the dict returned by run_comparison(ctx); None runs it now with the offline LLM
                (no API calls; about twice the time of one scenario evaluation, more with memory).
    """
    if comparison is None:
        from src.context import AppContext
        from src.evaluation import run_comparison
        from src.forecasting import registry
        from src.llm import LLMClient
        comparison = run_comparison(AppContext(DataStore.load(), registry.load(),
                                               LLMClient("offline", use_cache=False)), with_memory=with_memory)
    b, a = comparison["before"]["summary"], comparison["after"]["summary"]
    mb, ma = comparison.get("memory_before"), comparison.get("memory_after")
    fc = comparison.get("forecast") or {}

    def num(v, digits=1, suffix=""):
        if v is None:
            return "—"
        if isinstance(v, bool):
            return "✔ yes" if v else "✖ no"
        return f"{v:,.{digits}f}{suffix}"

    def change(before, after, better):
        if before is None or after is None or isinstance(before, bool):
            return '<span class="cmp-same">—</span>'
        d = after - before
        if abs(d) < 1e-9:
            return '<span class="cmp-same">no change</span>'
        good = (d > 0) == (better == "up") if better in ("up", "down") else None
        cls = "cmp-good" if good else "cmp-bad" if good is False else "cmp-same"
        arrow = "▲" if d > 0 else "▼"
        return f'<span class="{cls}">{arrow} {abs(d):,.2f}</span>'

    rows = [  # (icon, metric, before, after, digits, suffix, better, improvement)
        ("✅", "Plans within budget", b["plans_within_budget"], a["plans_within_budget"], 0, f"/{b['scenarios']}", "up", "—"),
        ("🚫", "Silent budget violations", b["budget_violations"], a["budget_violations"], 0, "", "down", "—"),
        ("⚠️", "Over budget, escalated", b["over_budget_escalated"], a["over_budget_escalated"], 0, "", "neutral", "—"),
        ("🔁", "Mean negotiation rounds", b["mean_rounds"], a["mean_rounds"], 2, "", "down", "—"),
        ("📦", "Mean service level", b["mean_service_level_pct"], a["mean_service_level_pct"], 1, "%", "up",
         "Conformal safety stock + volatility flags"),
        ("💷", "Mean plan cost", b.get("mean_cost_gbp"), a.get("mean_cost_gbp"), 0, "", "neutral",
         "Safety stock follows the model's real errors"),
        ("📈", "Mean net contribution", b.get("mean_net_contribution_gbp"), a.get("mean_net_contribution_gbp"), 0, "", "up", "—"),
        ("🎯", "Optimality gap (stock plan)", b.get("mean_optimality_gap_pct"), a.get("mean_optimality_gap_pct"), 2, "%", "down",
         "Benchmark: MILP best allocation"),
        ("🔎", "Summaries passing number check", b.get("summaries_grounded_pct"), a.get("summaries_grounded_pct"), 1, "%", "up",
         "Grounding check"),
        ("🧠", "First plan accepted (repeat requests)", mb and mb["first_plan_acceptance_pass2_pct"],
         ma and ma["first_plan_acceptance_pass2_pct"], 1, "%", "up", "Decision memory"),
        ("✍️", "Owner revisions needed (repeat requests)", mb and mb["revisions_needed_pass2"],
         ma and ma["revisions_needed_pass2"], 0, "", "down", "Decision memory"),
        ("⏱️", "Mean time per plan", b["mean_seconds"], a["mean_seconds"], 2, " s", "down", "—"),
        ("🔒", "Same plan on repeat run", b["consistent_rerun"], a["consistent_rerun"], 0, "", "neutral", "—"),
    ]
    body = "".join(
        f'<tr><td>{icon} {label}</td><td class="n">{num(bv, d, suf)}</td><td class="n"><b>{num(av, d, suf)}</b></td>'
        f'<td class="n">{change(bv, av, better)}</td><td class="src">{source}</td></tr>'
        for icon, label, bv, av, d, suf, better, source in rows)

    if fc.get("available"):
        target = 90.0
        fc_html = f"""
  <h3>📈 Forecast uncertainty <small>production model v{fc['model_version']} · test weeks</small></h3>
  <div class="cmp-tiles">
    <div class="cmp-tile"><span>90% band coverage (target 90%)</span>
      <b>{num(fc['coverage_normal_%'], 1, '%')} → {num(fc['coverage_conformal_%'], 1, '%')}</b>
      <em>{'closer to target' if abs(fc['coverage_conformal_%'] - target) < abs(fc['coverage_normal_%'] - target) else 'not closer to target'}</em></div>
    <div class="cmp-tile"><span>Mean band width (units)</span>
      <b>{num(fc['width_normal'])} → {num(fc['width_conformal'])}</b><em>symmetric z → learned error quantiles</em></div>
    <div class="cmp-tile"><span>Volatile products flagged</span><b>{fc['volatile_skus']}</b>
      <em>WAPE {num(fc['WAPE_volatile'], 1, '%')} vs {num(fc['WAPE_stable'], 1, '%')} for the rest</em></div>
  </div>"""
    else:
        fc_html = ('<div class="cmp-note">Forecast band metrics appear after retraining once '
                   '(02_forecasting.ipynb) with the updated code.</div>')

    mem_html = ""
    if mb and ma:
        t_b = mb["table"][mb["table"]["pass"] == 2].set_index("scenario")
        t_a = ma["table"][ma["table"]["pass"] == 2].set_index("scenario")
        cells = "".join(
            f'<tr><td><b>{sid}</b></td><td class="c">{"✔" if t_b.loc[sid, "accepted_first_time"] else "✖"}</td>'
            f'<td class="c">{"✔" if t_a.loc[sid, "accepted_first_time"] else "✖"}</td>'
            f'<td>{t_a.loc[sid, "memory_applied"]}</td><td>{t_a.loc[sid, "owner_feedback"]}</td></tr>'
            for sid in t_a.index)
        mem_html = f"""
  <h3>🧠 Decision memory replay <small>simulated owner · pass 1 teaches, pass 2 repeats the requests</small></h3>
  <table><tr><th>Scenario</th><th>Accepted first time (before)</th><th>Accepted first time (after)</th>
    <th>Preference applied</th><th>Owner feedback still needed (after)</th></tr>{cells}</table>"""

    return HTML(f"""
<style>
  .cmp {{font-family:Inter,Segoe UI,Roboto,Arial,sans-serif;max-width:1100px;border-radius:18px;overflow:hidden;
        box-shadow:0 10px 30px rgba(20,30,60,.18);background:#fff;color:#1f2933;margin:8px 0}}
  .cmp-head {{background:linear-gradient(120deg,#0f2b5b,#2e9e5b);color:#fff;padding:20px 26px}}
  .cmp-head h2 {{margin:0;font-size:22px;color:#fff}} .cmp-head p {{margin:6px 0 0;opacity:.85;font-size:13px;color:#fff}}
  .cmp-body {{padding:6px 24px 22px}}
  .cmp h3 {{margin:20px 0 12px;font-size:18px;color:#0f2b5b}} .cmp h3 small {{font-weight:400;color:#5f6b7a;font-size:12.5px;margin-left:8px}}
  .cmp table {{border-collapse:collapse;width:100%;font-size:13.5px}}
  .cmp th {{text-align:left;padding:9px 12px;background:#f3f6fb;color:#5f6b7a;font-size:11px;text-transform:uppercase;letter-spacing:.8px}}
  .cmp td {{padding:8px 12px;border-bottom:1px solid #eef1f5;background:#fff;color:#1f2933}}
  .cmp td.n {{text-align:right;font-family:JetBrains Mono,Consolas,monospace;font-size:12.5px;white-space:nowrap}}
  .cmp td.c {{text-align:center;font-weight:700}} .cmp td.src {{color:#5f6b7a;font-size:12px}}
  .cmp-good {{color:#1d7a45;font-weight:700}} .cmp-bad {{color:#c0392b;font-weight:700}} .cmp-same {{color:#7b8794}}
  .cmp-tiles {{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
  .cmp-tile {{border-radius:14px;padding:14px 16px;background:#f2f7fd;border:1px solid #d6e4f5}}
  .cmp-tile span {{display:block;font-size:12px;color:#5f6b7a}} .cmp-tile b {{display:block;font-size:20px;margin:4px 0;color:#1f6fbf}}
  .cmp-tile em {{font-style:normal;font-size:12px;color:#5f6b7a}}
  .cmp-note {{margin:14px 0;padding:12px 16px;border-radius:12px;background:#fff7e6;color:#8a5300}}
</style>
<div class="cmp"><div class="cmp-head"><h2>🔬 Before vs after: research-driven improvements</h2>
  <p>Same data, same model, same 10 requests · improvements off (before) vs on (after) · run took {comparison.get('seconds', '?')} s</p></div>
  <div class="cmp-body">{fc_html}
  <h3>🤝 Agent system <small>green = better, red = worse, grey = trade-off</small></h3>
  <table><tr><th>Metric</th><th>Before</th><th>After</th><th>Change</th><th>Driven by</th></tr>{body}</table>
  {mem_html}</div></div>""")

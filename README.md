# Agentic AI Support Assistant for Retail

A multi-agent decision-support system for a small UK online gift retailer (CN7050 coursework).
The shop owner states a goal ("Plan next week for the Christmas rush"). Four specialist agents
then plan stock, staff, promotions and spending around one shared ML demand forecast. They
negotiate until the plan fits the budget and send it to the owner for approval.

**Design rule: the LLM reasons, Python calculates.** Every number comes from a tool (data
queries, the forecasting model, cost functions). The LLM interprets the goal, writes the agents'
messages and summarises the plan. Every LLM call has a deterministic fallback, so the system
also runs offline and a quota error never breaks a demo.

## Architecture

```mermaid
flowchart LR
    owner([Shop owner]) -->|goal + budget| orch[Orchestrator<br/>LLM parses intents]
    orch --> ml[ML demand forecast<br/>XGBoost, versioned]
    ml --> sales[Sales & Customer<br/>Insights agent]
    sales -->|demand adjustments| inv[Inventory<br/>Intelligence agent]
    sales --> wf[Workforce<br/>Planning agent]
    inv --> fin[Financial<br/>Performance agent]
    wf --> fin
    fin --> dec{Collaborative<br/>decision}
    dec -->|conflicts: revise| sales
    dec -->|agreed| rec[Final<br/>recommendation]
    rec --> hitl{{Human approval<br/>graph pauses}}
    hitl -->|approve / reject| log[(Audit log)]
    hitl -->|request changes| orch
```

The collaborative decision step finds three kinds of conflict:

| Conflict | Raised by | Resolution |
|---|---|---|
| **Budget**: spend exceeds the budget | Finance | Tiered caps: essentials are protected, promotions are cut first, then stock and staff extras are scaled down |
| **Capacity**: staff hours short while promotions add work | Workforce | Sales removes promotions |
| **Stock**: a promoted product sells out before restocking | Inventory | Sales drops that promotion |

Agents revise for up to 3 rounds. Anything still unresolved is escalated to the owner.

## Project structure

```
retail-agentic-ai/
├── config/settings.yaml        every parameter in one place (list it in Section 3.1)
├── data/
│   ├── raw/                    UCI download + Parquet copy (git-ignored)
│   ├── simulated/              products, suppliers, stock, staff, expenses, assumptions
│   └── processed/              clean transactions, weekly demand, DuckDB, LLM cache, decision log
├── notebooks/
│   ├── 00_setup.ipynb          environment setup (your existing notebook)
│   ├── 01_data.ipynb           cleaning, EDA, weekly demand, simulation       -> Sections 3.2, 3.3
│   ├── 02_forecasting.ipynb    split, training, enhancement cycle, accuracy   -> Section 3.3
│   ├── 03_agents.ipynb         full use case with evidence cards, evaluation  -> Sections 3.1, 4.1
│   └── 04_app.ipynb            Gradio interface with a public link            -> Section 4.2
├── src/
│   ├── config.py               settings, paths, secrets (Colab Secrets or .env), seeding
│   ├── llm.py                  LLM client: providers, fallbacks, cache, call log, REST example
│   ├── context.py              wires data + model + LLM + agents + graph together
│   ├── pipeline.py             command-line entry points (prepare, train, plan, evaluate, app)
│   ├── evaluation.py           10-scenario system evaluation + before/after comparison
│   ├── memory.py               decision memory: learns the owner's preferences from past decisions
│   ├── optimizer.py            optimality-gap benchmark (best stock plan for the same spend)
│   ├── visuals.py              charts for notebooks and the admin tab
│   ├── utils.py                logging, timing, file IO, evidence cards
│   ├── data/
│   │   ├── loaders.py          download / read UCI Online Retail II
│   │   ├── cleaning.py         cleaning with a step-by-step report; weekly demand panel
│   │   ├── simulators.py       seeded stock, supplier, staff and expense data + assumptions
│   │   └── store.py            DataStore: all tables in memory, Parquet on disk, DuckDB SQL
│   ├── forecasting/
│   │   ├── features.py         lags, rolling stats, trend, UK holidays, weeks to Christmas
│   │   ├── metrics.py          MAE, RMSE, MAPE, WAPE, bias + naive baselines
│   │   ├── model.py            ForecastModel: XGBoost (sklearn fallback), recursive forecasts, intervals
│   │   ├── train.py            70/15/15 chronological split, Optuna tuning, test scoring, refit
│   │   ├── registry.py         numbered model versions + production pointer
│   │   ├── enhancement.py      champion vs challenger; promote only if better
│   │   └── tracking.py         MLflow logging (optional, never blocks training)
│   ├── agents/
│   │   ├── schemas.py          Pydantic JSON templates: request, proposal, message, recommendation
│   │   ├── tools.py            the only way agents read data or call the model (every call logged)
│   │   ├── base.py             shared agent loop: propose -> fit to cap -> narrate
│   │   ├── sales.py            trends, overstock promotions, demand adjustments
│   │   ├── inventory.py        order-up-to reorders with safety stock, whole cases
│   │   ├── workforce.py        required hours, cheapest staffing mix, supervisor cover
│   │   ├── finance.py          costs, revenue limited by stock and staff, budget caps
│   │   └── assistant.py        tool-calling Q&A agent (the LLM picks the tools)
│   ├── orchestrator/
│   │   ├── state.py            graph state and reducers
│   │   ├── nodes.py            workflow steps, conflict detection, recommendation, approval
│   │   ├── graph.py            LangGraph wiring (parallel agents, revise loop, interrupt)
│   │   └── session.py          PlanningSession used by notebook, UI, CLI and evaluation
│   └── ui/
│       ├── app.py              Gradio: Shop owner / Agent workspace / Admin tabs
│       └── views.py            state -> tables and markdown (testable without a browser)
├── tests/                      pytest suite with synthetic UCI-shaped data (runs offline)
├── models/                     forecaster_vN.joblib + registry.json (git-ignored)
├── mlruns/                     MLflow tracking database (git-ignored)
├── requirements.txt
├── pyproject.toml              pytest and ruff settings
└── .env.example                for local runs outside Colab
```

## Getting started in Colab

The setup guide (GitHub repo, Drive, secrets, dataset in `data/raw/`) must be finished first.

1. **Copy the code into your project.** Upload `retail-agentic-ai.zip` to
   `MyDrive/retail-agentic-ai/` in Google Drive. Then run this in any notebook:
   ```python
   %cd /content/drive/MyDrive/retail-agentic-ai
   !unzip -o retail-agentic-ai.zip && rm retail-agentic-ai.zip
   ```
   This adds `src/`, `config/`, `tests/` and notebooks 01–04, and replaces `requirements.txt`
   and `.gitignore`. Your `00_setup.ipynb` and data are untouched.
   **Delete Cell 4 of `00_setup.ipynb`** (the cell that writes `requirements.txt`) so it never
   overwrites the new file.
2. **Choose the LLM.** The default `provider: auto` uses Gemini when `GOOGLE_API_KEY` is in
   Colab Secrets, Claude when `ANTHROPIC_API_KEY` is, and offline mode otherwise. To force one,
   add a secret `LLM_PROVIDER` (`gemini`, `anthropic` or `offline`). Gemini uses Google's `gemini-flash-latest`
   alias, so a retired model never breaks the project; to pin one version, add `LLM_MODEL`.
3. **Run the notebooks in order**, top to bottom, each in a fresh session:

   | Notebook | Takes | Produces |
   |---|---|---|
   | `01_data` | ~5 min | cleaned data, simulated tables, DuckDB |
   | `02_forecasting` | ~5–10 min | model v1, then v2 via the enhancement cycle |
   | `03_agents` | ~3–6 min | evidence cards, messages, templates, approval, evaluation |
   | `04_app` | ~1 min | Gradio app with a public link |

4. **Check everything works:** `!python -m pytest` (about 1 minute, offline).
5. **Save to GitHub:** the last cell of each notebook calls `git_save(...)`.

## Running locally (VS Code)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then add your API key
python -m src.pipeline prepare                        # needs data/raw/online_retail_ii.parquet or downloads it
python -m src.pipeline train --trials 20
python -m src.pipeline plan "Plan next week for the Christmas rush"
python -m src.pipeline evaluate
python -m src.pipeline app
```

Add `--provider offline` to any command to run without an API key.

## Evaluation

| Level | Metric | Where |
|---|---|---|
| Forecast | MAE, RMSE, MAPE, **WAPE**, bias vs naive, moving-average and seasonal-naive baselines | `02_forecasting`, MLflow |
| Forecast | Improvement over seasonal naive (%) | registry table |
| System | Budget violations (overspend not escalated), rounds to agreement | `03_agents` scenario table |
| System | Response time, LLM calls, tokens, cache hits, fallbacks | `03_agents`, `ctx.llm.stats()` |
| System | Service level and lost sales (demand that stock or staff cannot serve) | finance metrics |
| System | Consistency: same request twice gives the same plan | scenario summary |
| System | Optimality gap, summary grounding rate, first-plan acceptance (memory) | `showcase.compare_evaluation()` |
| Forecast | 90% band coverage (normal vs conformal), WAPE of volatile vs stable products | registry table |

## Research-driven improvements

Five upgrades adapted from two recent papers. Each has a switch under `improvements:` in
`config/settings.yaml`; `false` restores the original behaviour.

| Improvement | Source | Code |
|---|---|---|
| Decision memory: similar past owner decisions (K nearest, distance < tau) pre-apply learned preferences | Yoshizato et al. (2026) | `src/memory.py`, `orchestrator/nodes.py` |
| Volatility flags: products with error above 2x the average or demand CV > 1 get more safety stock | Reyes & Rosati (2025) | `forecasting/model.py`, `agents/inventory.py` |
| Conformal bands: forecast bands and safety stock from the model's own validation-error quantiles | split-conformal calibration | `forecasting/model.py`, `forecasting/train.py` |
| Grounding check: every number in the LLM summary must match the plan, else the template is used | Reyes & Rosati (2025) | `agents/grounding.py` |
| Optimality gap: agents' stock plan vs the MILP-optimal plan for the same spend | Yoshizato et al. (2026) | `src/optimizer.py` |

Before/after: `showcase.compare_evaluation()` (or `evaluation.run_comparison(ctx)`) runs the same
10 requests with the improvements off and on, plus a memory replay with a simulated owner. Retrain
once (`02_forecasting`) so the band coverage and volatility metrics are recorded.

References: Yoshizato, K., Shimizu, K., Higa, R. and Otsuka, T. (2026) *AI Agent Systems for Supply
Chains: Structured Decision Prompts and Memory Retrieval*. arXiv:2602.05524. Reyes, D. and Rosati, P.
(2025) *ARIMA Forecasting with LLM-Powered Multi-Agent Coordination for Omnichannel Retail KPIs*.
IEEE ICICIS 2025. doi:10.1109/ICICIS66182.2025.11313215.

## Configuration

Every parameter lives in `config/settings.yaml`: cleaning rules, simulation ranges, the wage
rate, the feature sets, the model parameters, the promotion assumptions, the negotiation round
limit and the UI port. The wage is the April 2026 National Living Wage; check it on GOV.UK.
Change values there, not in the code.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError ... run 01_data.ipynb` | Run notebook 01 (or `python -m src.pipeline prepare`) |
| `No model registered yet` | Run notebook 02 |
| Agent messages look templated | No API key found, or the API failed (see `ctx.llm.stats()["fallbacks"]` and the log warnings) |
| Gemini `404 model not found` | Delete the `LLM_MODEL` secret so the `gemini-flash-latest` alias is used |
| `429` / quota errors | Free-tier limit; wait a minute. Repeat runs are served from the LLM cache |
| Graph image missing | `draw_mermaid_png` needs internet; the Mermaid text is printed instead |
| Gradio port in use | Run `demo.close()` before relaunching, or restart the session |
| MLflow warning | Tracking is optional; training still works |

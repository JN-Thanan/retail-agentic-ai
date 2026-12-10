"""Project updates (December 2026). Safe to run any number of times: done changes are skipped.

Run it from Colab (paste into a cell, or `!python apply_gemini_update.py`) inside the project.
It is safe to run twice. Originals are backed up to data/processed/patch_backup/ (git-ignored).

Changes:
  1. config/settings.yaml  gemini model -> gemini-flash-latest (Google's alias; no more 404s)
  2. src/llm.py            Gemini chat model built without temperature (current models reject it)
  3. src/llm.py            REST example request without generationConfig.temperature
  4. src/agents/assistant.py  an LLM error gives a clear answer instead of a crash
  5. tests/test_llm.py     a test that the Gemini model is built without a temperature
  6. README.md             model instructions updated
  7. src/agents/tools.py   suggested budget priced with the agents' own rules (was too low,
                           so every plan was escalated as over budget)
  8. tests/test_agents.py  a test that the suggested budget covers the essential plan
"""
import os
import re
import shutil
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "src").is_dir() else Path("/content/drive/MyDrive/retail-agentic-ai")
BACKUP = ROOT / "data" / "processed" / "patch_backup"
report = []


def update(rel_path, changes, required=True):
    """Apply (description, old, new) replacements to one file; regex if old is a compiled pattern."""
    path = ROOT / rel_path
    text = original = path.read_text(encoding="utf-8")
    for desc, old, new in changes:
        if isinstance(old, re.Pattern):
            if old.search(text) is None:
                report.append(("MISSING" if required else "skipped", rel_path, desc))
                continue
            text = old.sub(new, text, count=1)
        elif new in text:
            report.append(("already done", rel_path, desc))
            continue
        elif old in text:
            text = text.replace(old, new, 1)
        else:
            report.append(("MISSING" if required else "skipped", rel_path, desc))
            continue
        if text != original:
            report.append(("updated", rel_path, desc))
    if text != original:
        BACKUP.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, BACKUP / path.name)
        path.write_text(text, encoding="utf-8")


# 1. Settings: the alias instead of a fixed model name (any old value is replaced).
settings_line = "      gemini: gemini-flash-latest           # Google's auto-updating alias: no 404 when models retire"
if settings_line.strip() in (ROOT / "config/settings.yaml").read_text(encoding="utf-8"):
    report.append(("already done", "config/settings.yaml", "Gemini model alias"))
else:
    update("config/settings.yaml", [
        ("Gemini model alias", re.compile(r"^[ \t]+gemini:[ \t]*\S+.*$", re.M), settings_line),
    ])
update("config/settings.yaml", [
    ("temperature note",
     "    temperature: 0\n",
     "    temperature: 0                          # not sent to Gemini (current models reject it)\n"),
], required=False)

# 2 + 3. LLM client.
update("src/llm.py", [
    ("Gemini built without temperature",
     """        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, **common)""",
     """        from langchain_google_genai import ChatGoogleGenerativeAI

        # Current Gemini models reject sampling parameters such as temperature, so none is
        # sent; repeatable demos come from the LLM cache instead.
        try:
            return ChatGoogleGenerativeAI(model=model, max_retries=common["max_retries"], temperature=None)
        except Exception:  # older langchain-google-genai versions require a number here
            return ChatGoogleGenerativeAI(model=model, max_retries=common["max_retries"])"""),
    ("REST example without temperature",
     """        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0}}""",
     """        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}"""),
])

# 4. Assistant: report LLM errors instead of crashing the notebook cell.
update("src/agents/assistant.py", [
    ("LLM errors handled",
     """        reply = model.invoke(messages)
        messages.append(reply)""",
     """        try:
            reply = model.invoke(messages)
        except Exception as exc:  # retired model, quota, network...
            return {"answer": f"The assistant could not reach the LLM ({type(exc).__name__}: "
                              f"{str(exc)[:200]}). Check the model name and API key.",
                    "tool_calls": calls}
        messages.append(reply)"""),
])

# 5. Test (offline: a stand-in for langchain_google_genai records the arguments).
TEST = '''

def test_gemini_model_is_built_without_temperature(monkeypatch):
    """Current Gemini models reject temperature: build_chat_model must not send one."""
    import sys
    import types

    from src.llm import build_chat_model

    captured = {}

    class FakeGemini:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "langchain_google_genai",
                        types.SimpleNamespace(ChatGoogleGenerativeAI=FakeGemini))
    build_chat_model("gemini")
    assert captured.get("temperature") is None
    assert captured["model"]
'''
test_path = ROOT / "tests/test_llm.py"
if "test_gemini_model_is_built_without_temperature" in test_path.read_text(encoding="utf-8"):
    report.append(("already done", "tests/test_llm.py", "temperature test"))
else:
    with test_path.open("a", encoding="utf-8") as f:
        f.write(TEST)
    report.append(("updated", "tests/test_llm.py", "temperature test"))

# 6. README.
update("README.md", [
    ("model instructions",
     "To change the model, add\n   `LLM_MODEL` with the current name from Google AI Studio.",
     "Gemini uses Google's `gemini-flash-latest`\n   alias, so a retired model never breaks the project; to pin one version, add `LLM_MODEL`."),
    ("troubleshooting row",
     "| Gemini `404 model not found` | Set the `LLM_MODEL` secret to a current model name from AI Studio |",
     "| Gemini `404 model not found` | Delete the `LLM_MODEL` secret so the `gemini-flash-latest` alias is used |"),
], required=False)

# 7. Suggested budget: the same restocking and staffing rules the agents use.
if "safety_factor(f, cfg" in (ROOT / "src/agents/tools.py").read_text(encoding="utf-8"):
    report.append(("already done", "src/agents/tools.py", "budget priced like the agents (improved version)"))
else:
  update("src/agents/tools.py", [
      ("math import", "import time\n", "import math\nimport time\n"),
      ("budget priced like the agents", '    def suggest_budget(self, forecast: pd.DataFrame, horizon_weeks: int) -> float:\n        """Typical spend for the horizon: restocking forecast demand + required labour."""\n        f = forecast[forecast["step"] <= horizon_weeks].merge(self.store["products"], on="sku")\n        purchases = float((f["forecast"] * f["unit_cost"]).sum())\n        wp = self.workload_parameters()\n        hours = wp["base_hours_per_week"] * horizon_weeks + f["forecast"].sum() / wp["units_per_staff_hour"]\n        labour = hours * float(self.store["staff"]["hourly_wage_gbp"].mean())\n        headroom = config.settings()["agents"]["finance"]["budget_headroom"]\n        return round((purchases + labour) * headroom, -2)\n\n\n', '    def suggest_budget(self, forecast: pd.DataFrame, horizon_weeks: int) -> float:\n        """A realistic budget for the horizon, priced with the same rules the agents use.\n\n        Stock: restock each product to the Inventory agent\'s order-up-to level (demand over\n        horizon + supplier lead time, plus safety stock, in whole cases, plus delivery fees).\n        Staff: the hours the forecast requires (never below contracted hours).\n        Both are then multiplied by the finance headroom (10% by default).\n        """\n        cfg = config.settings()["agents"]\n        need_weeks = horizon_weeks + cfg["orchestrator"]["forecast_buffer_weeks"]\n        if forecast["step"].max() < need_weeks:  # lead times need weeks beyond the horizon\n            forecast = self.demand_forecast(need_weeks)\n        z = cfg["inventory"]["service_z"]\n        purchases, fees = 0.0, {}\n        for item in self.stock_levels().itertuples():\n            lead_weeks = math.ceil(item.lead_time_days / 7)\n            f = forecast[(forecast["sku"] == item.sku) & (forecast["step"] <= horizon_weeks + lead_weeks)]\n            need = f["forecast"].sum() + z * math.sqrt((f["std"] ** 2).sum()) - (item.on_hand + item.on_order)\n            if need > 0:\n                purchases += math.ceil(need / item.case_pack) * item.case_pack * item.unit_cost\n                fees[item.supplier_id] = item.delivery_fee_gbp\n        purchases += sum(fees.values())\n\n        wp = self.workload_parameters()\n        units = float(forecast.loc[forecast["step"] <= horizon_weeks, "forecast"].sum())\n        hours = wp["base_hours_per_week"] * horizon_weeks + units / wp["units_per_staff_hour"]\n        staff = self.store["staff"]\n        contracted = float(staff.loc[staff["available"], "contracted_hours"].sum()) * horizon_weeks\n        labour = max(hours, contracted) * float(staff["hourly_wage_gbp"].mean())\n        return round((purchases + labour) * cfg["finance"]["budget_headroom"], -2)\n\n\n'),
  ])

# 8. Test that the default budget is feasible.
TEST_BUDGET = '\n\ndef test_suggested_budget_covers_the_essential_plan(ctx, budget):\n    """The default budget must be feasible: at least the essentials the agents cannot drop."""\n    state = run_until_approval(ctx, {"goal": "Plan next week", "budget_gbp": budget, "horizon_weeks": 1})\n    essentials = sum(state["proposals"][k]["essential_cost_gbp"] for k in ("sales", "inventory", "workforce"))\n    assert budget >= essentials\n    assert state["recommendation"]["budget_ok"]\n'
test_path = ROOT / "tests/test_agents.py"
if "test_suggested_budget_covers_the_essential_plan" in test_path.read_text(encoding="utf-8"):
    report.append(("already done", "tests/test_agents.py", "budget test"))
else:
    with test_path.open("a", encoding="utf-8") as f:
        f.write(TEST_BUDGET)
    report.append(("updated", "tests/test_agents.py", "budget test"))

# Report.
print(f"Project: {ROOT}\n")
for status, file, desc in report:
    print(f"  {status:<13} {file:<26} {desc}")
missing = [r for r in report if r[0] == "MISSING"]
print("\nDone." if not missing else
      "\nSome changes could not be applied (the file differs from expected) - paste this output to Claude.")
if os.environ.get("LLM_MODEL"):
    print(f"\nNOTE: an LLM_MODEL value ({os.environ['LLM_MODEL']}) is set in this session and overrides the alias. "
          "Delete the LLM_MODEL Colab secret, then restart the session.")

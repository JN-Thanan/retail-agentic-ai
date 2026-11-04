"""AppContext: wires data, model, LLM, tools, agents and the graph together once."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src import config
from src.agents import FinanceAgent, InventoryAgent, SalesAgent, WorkforceAgent
from src.agents.tools import RetailTools
from src.data.store import DataStore
from src.forecasting import registry
from src.forecasting.model import ForecastModel
from src.llm import LLMClient
from src.utils import get_logger

log = get_logger("context")


@dataclass
class AppContext:
    store: DataStore
    model: ForecastModel | None
    llm: LLMClient
    tools: RetailTools = field(init=False)
    agents: dict[str, Any] = field(init=False)
    _graph: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.tools = RetailTools(self.store, self.model)
        self.agents = {a.name: a for a in (SalesAgent(self.tools, self.llm), InventoryAgent(self.tools, self.llm),
                                           WorkforceAgent(self.tools, self.llm), FinanceAgent(self.tools, self.llm))}

    @classmethod
    def load(cls, provider: str | None = None, store: DataStore | None = None,
             model: ForecastModel | None = None) -> "AppContext":
        """Load saved data, the production model and the configured LLM."""
        config.load_secrets()
        store = store or DataStore.load()
        model = model or registry.load()
        llm = LLMClient.from_settings(provider)
        log.info("Context ready: model v%s (%s), LLM %s/%s", model.version, model.feature_set,
                 llm.provider, llm.model)
        return cls(store, model, llm)

    @property
    def graph(self) -> Any:
        if self._graph is None:
            from src.orchestrator.graph import build_graph

            self._graph = build_graph(self)
        return self._graph

    def set_model(self, model: ForecastModel) -> None:
        """Swap in a newly promoted model (agents use it from the next request)."""
        self.model = model
        self.tools.model = model

    def session(self, thread_id: str | None = None):
        from src.orchestrator.session import PlanningSession

        return PlanningSession(self, thread_id)

    def graph_mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def graph_png(self) -> bytes | None:
        """PNG of the workflow (uses the mermaid.ink web service; None if offline)."""
        try:
            return self.graph.get_graph().draw_mermaid_png()
        except Exception as exc:
            log.warning("Could not render graph PNG (%s); use graph_mermaid() instead.", exc)
            return None

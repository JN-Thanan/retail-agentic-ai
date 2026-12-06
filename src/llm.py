"""One LLM client for the whole system.

Design rule: the LLM reasons and writes, Python calculates. Every LLM call has a
deterministic fallback computed by the caller, so:
  * the system runs fully offline (provider "offline") for tests and backups,
  * an API error or quota limit never breaks a live demo (the fallback is used
    and the failure is logged),
  * identical calls are replayed from a cache, so demos repeat exactly.

Providers are swapped through LangChain without changing agent code.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from src import config
from src.utils import get_logger, read_json, write_json

log = get_logger("llm")
T = TypeVar("T", bound=BaseModel)

_KEY_FOR_PROVIDER = {
    "gemini": "GOOGLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


def resolve_provider(requested: str | None = None) -> str:
    """Pick the provider: explicit > LLM_PROVIDER secret > settings > first key found."""
    provider = (requested or config.get_secret("LLM_PROVIDER")
                or config.settings()["agents"]["llm"]["provider"]).lower()
    if provider == "auto":
        for name, key in _KEY_FOR_PROVIDER.items():
            if config.get_secret(key):
                return name
        return "offline"
    if provider != "offline" and not config.get_secret(_KEY_FOR_PROVIDER.get(provider, "")):
        log.warning("No API key for %s; falling back to offline mode.", provider)
        return "offline"
    return provider


def build_chat_model(provider: str, model: str | None = None) -> Any:
    """Create the LangChain chat model for a provider (imported lazily)."""
    llm_cfg = config.settings()["agents"]["llm"]
    model = model or config.get_secret("LLM_MODEL") or llm_cfg["models"][provider]
    common = {"temperature": llm_cfg["temperature"], "max_retries": llm_cfg["max_retries"]}
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Current Gemini models reject sampling parameters such as temperature, so none is
        # sent; repeatable demos come from the LLM cache instead.
        try:
            return ChatGoogleGenerativeAI(model=model, max_retries=common["max_retries"], temperature=None)
        except Exception:  # older langchain-google-genai versions require a number here
            return ChatGoogleGenerativeAI(model=model, max_retries=common["max_retries"])
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, max_tokens=1024, **common)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, **common)
    raise ValueError(f"Unknown LLM provider: {provider}")


@dataclass
class LLMClient:
    """Thin wrapper adding fallbacks, caching and a call log to a chat model."""

    provider: str = "offline"
    model: str | None = None
    use_cache: bool = True
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._chat = None
        if self.provider != "offline":
            self._chat = build_chat_model(self.provider, self.model)
            self.model = getattr(self._chat, "model", None) or getattr(self._chat, "model_name", self.model)
        self._cache_path = config.path("llm_cache")
        self._cache: dict[str, Any] = read_json(self._cache_path, {}) if self.use_cache else {}

    @classmethod
    def from_settings(cls, provider: str | None = None) -> "LLMClient":
        cfg = config.settings()["agents"]["llm"]
        return cls(provider=resolve_provider(provider), use_cache=cfg["use_cache"])

    @property
    def online(self) -> bool:
        return self._chat is not None

    @property
    def chat_model(self) -> Any:
        """The raw LangChain model (used by the tool-calling assistant)."""
        return self._chat

    # ------------------------------------------------------------------ public
    def generate(self, task: str, system: str, prompt: str, fallback: str) -> str:
        """Free-text generation. Returns `fallback` offline or on any error."""
        def call() -> tuple[str, dict[str, int]]:
            from langchain_core.messages import HumanMessage, SystemMessage

            msg = self._chat.invoke([SystemMessage(system), HumanMessage(prompt)])
            return _text_of(msg), _usage_of(msg)

        return self._run(task, system, prompt, fallback, call, dump=str, load=str)

    def structured(self, task: str, schema: type[T], system: str, prompt: str, fallback: T) -> T:
        """Generation validated against a Pydantic schema (structured output)."""
        def call() -> tuple[T, dict[str, int]]:
            from langchain_core.messages import HumanMessage, SystemMessage

            runnable = self._chat.with_structured_output(schema, include_raw=True)
            out = runnable.invoke([SystemMessage(system), HumanMessage(prompt)])
            if out.get("parsed") is None:
                raise ValueError(f"Unparseable structured output: {out.get('parsing_error')}")
            return out["parsed"], _usage_of(out.get("raw"))

        return self._run(
            task, system, prompt, fallback, call,
            dump=lambda m: m.model_dump(mode="json"), load=schema.model_validate,
        )

    def stats(self) -> dict[str, Any]:
        """Totals for the evaluation table: calls, cache hits, fallbacks, tokens, time."""
        calls = self.calls
        return {
            "provider": self.provider,
            "model": self.model,
            "llm_calls": len(calls),
            "api_calls": sum(c["source"] == "api" for c in calls),
            "cache_hits": sum(c["source"] == "cache" for c in calls),
            "fallbacks": sum(c["source"] == "fallback" for c in calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
            "llm_seconds": round(sum(c["seconds"] for c in calls), 2),
        }

    def reset_stats(self) -> None:
        self.calls = []

    # ----------------------------------------------------------------- private
    def _run(self, task, system, prompt, fallback, call, dump, load):
        start = time.perf_counter()
        record: dict[str, Any] = {"task": task, "provider": self.provider}
        if not self.online:
            record.update(source="fallback", reason="offline")
            return self._finish(record, start, fallback)

        key = hashlib.sha256(f"{self.model}|{task}|{system}|{prompt}".encode()).hexdigest()
        if self.use_cache and key in self._cache:
            record.update(source="cache")
            try:
                return self._finish(record, start, load(self._cache[key]))
            except Exception:  # schema changed since the value was cached
                pass
        try:
            result, usage = call()
            record.update(source="api", **usage)
            if self.use_cache:
                with self._lock:
                    self._cache[key] = dump(result)
                    write_json(self._cache, self._cache_path)
            return self._finish(record, start, result)
        except Exception as exc:  # quota, network, safety block, bad output...
            log.warning("LLM call '%s' failed (%s); using deterministic fallback.", task, exc)
            record.update(source="fallback", reason=f"{type(exc).__name__}: {str(exc)[:200]}")
            return self._finish(record, start, fallback)

    def _finish(self, record: dict[str, Any], start: float, result: Any) -> Any:
        record["seconds"] = round(time.perf_counter() - start, 3)
        with self._lock:
            self.calls.append(record)
        return result


def _text_of(message: Any) -> str:
    """Plain text from an AIMessage (content can be a string or a list of parts)."""
    content = getattr(message, "content", message)
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content).strip()


def _usage_of(message: Any) -> dict[str, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    return {"input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0)}


# ------------------------------------------------------------------ REST demo
def rest_call_example(prompt: str, provider: str | None = None) -> dict[str, Any]:
    """Call the LLM provider's REST API directly and return request + response.

    Evidence for Section 4.2 (external interaction): shows the HTTP method,
    endpoint and JSON formats that LangChain uses under the hood. The API key
    is masked in the returned request.
    """
    import requests

    provider = resolve_provider(provider)
    llm_cfg = config.settings()["agents"]["llm"]
    if provider == "gemini":
        model = config.get_secret("LLM_MODEL") or llm_cfg["models"]["gemini"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": os.environ["GOOGLE_API_KEY"]}
        body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    elif provider == "anthropic":
        model = config.get_secret("LLM_MODEL") or llm_cfg["models"]["anthropic"]
        url = "https://api.anthropic.com/v1/messages"
        headers = {"Content-Type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                   "anthropic-version": "2023-06-01"}
        body = {"model": model, "max_tokens": 300, "messages": [{"role": "user", "content": prompt}]}
    else:
        raise RuntimeError("The REST example needs a Gemini or Anthropic API key.")

    start = time.perf_counter()
    response = requests.post(url, headers=headers, json=body, timeout=60)
    masked = {k: ("***" if "key" in k.lower() else v) for k, v in headers.items()}
    return {
        "request": {"method": "POST", "url": url, "headers": masked, "json": body},
        "response": {"status_code": response.status_code,
                     "seconds": round(time.perf_counter() - start, 2),
                     "json": response.json()},
    }


def pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)

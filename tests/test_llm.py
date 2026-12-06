"""The LLM client degrades to deterministic fallbacks and logs every call."""
from src.agents.schemas import ParsedGoal
from src.llm import LLMClient, resolve_provider


class BrokenChat:
    model = "broken"

    def invoke(self, *_):
        raise RuntimeError("quota exceeded")

    def with_structured_output(self, *_ , **__):
        return self


def test_offline_returns_fallback():
    llm = LLMClient("offline", use_cache=False)
    assert llm.generate("t", "sys", "prompt", fallback="FB") == "FB"
    assert llm.stats()["fallbacks"] == 1 and llm.stats()["api_calls"] == 0


def test_api_error_falls_back():
    llm = LLMClient("offline", use_cache=False)
    llm._chat = BrokenChat()  # pretend we are online with a failing provider
    fb = ParsedGoal(intents=["cut_costs"])
    assert llm.structured("parse", ParsedGoal, "sys", "p", fb) == fb
    assert llm.generate("t", "sys", "p", "FB") == "FB"
    assert all(c["source"] == "fallback" for c in llm.calls)


def test_auto_provider_without_keys_is_offline(monkeypatch):
    for key in ("GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    assert resolve_provider("auto") == "offline"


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

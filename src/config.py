"""Project configuration: settings, paths, secrets and seeding.

Everything else imports from here, so each path or parameter is defined once,
in config/settings.yaml.
"""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
# The project root is the folder that contains src/. RETAIL_ROOT can override it.
_root = Path(os.environ.get("RETAIL_ROOT", _PACKAGE_ROOT))
_settings: dict[str, Any] | None = None

SECRET_NAMES = (
    "LLM_PROVIDER", "LLM_MODEL",
    "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
    "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST",
)


def root() -> Path:
    return _root


def set_root(new_root: str | Path) -> None:
    """Point all data/model paths at another folder (used by tests)."""
    global _root
    _root = Path(new_root)


def settings() -> dict[str, Any]:
    """settings.yaml, read once per session."""
    global _settings
    if _settings is None:
        with open(_PACKAGE_ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
            _settings = yaml.safe_load(f)
    return _settings


def override(updates: dict[str, Any]) -> None:
    """Change settings at runtime with dotted keys, e.g. {"agents.llm.provider": "offline"}."""
    cfg = settings()
    for dotted, value in updates.items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value


def reset() -> None:
    """Forget runtime overrides (reload settings.yaml on next access)."""
    global _settings
    _settings = None


def section(name: str) -> dict[str, Any]:
    """A deep copy of one settings section, safe to modify."""
    return copy.deepcopy(settings()[name])


def path(key: str) -> Path:
    """Absolute path for an entry under `paths:`; creates the folder on first use."""
    p = _root / settings()["paths"][key]
    (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def get_secret(name: str, default: str | None = None) -> str | None:
    """Read a secret from the environment, then Colab Secrets.

    Keys never appear in code or files: in Colab they live in the key-icon
    panel, elsewhere in environment variables or a local .env file.
    """
    value = os.environ.get(name)
    if value:
        return value
    try:
        from google.colab import userdata  # only exists inside Colab

        value = userdata.get(name)
    except Exception:  # not in Colab, secret missing, or notebook access off
        value = None
    return value or default


def load_secrets() -> dict[str, bool]:
    """Copy known secrets into environment variables so LangChain clients find them.

    Returns which secrets were found (never their values), for the setup log.
    """
    try:  # local runs: read a .env file if python-dotenv is installed
        from dotenv import load_dotenv

        load_dotenv(_PACKAGE_ROOT / ".env")
    except ImportError:
        pass
    found = {}
    for name in SECRET_NAMES:
        value = get_secret(name)
        if value:
            os.environ[name] = value
        found[name] = bool(value)
    return found


def set_seed(seed: int | None = None) -> int:
    """Seed Python and NumPy so simulations and training repeat exactly."""
    seed = settings()["project"]["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    return seed

# Copyright Sierra
"""Hardcoded LiteLLM / OpenAI-compatible endpoint for the *agent* (policy model) only."""

from typing import Any, Dict, Optional

import os 

# Edit these to point the agent at a dedicated gateway (user simulator uses user.py).
AGENT_API_BASE: Optional[str] = os.environ.get('AGENT_API_BASE', "http://127.0.0.1:35032/v1")  # e.g. "http://127.0.0.1:8000/v1"
AGENT_API_KEY: Optional[str] = "EMPTY"  # e.g. "sk-..."; use "" if the server expects no key


def agent_litellm_connection_kwargs() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if AGENT_API_BASE:
        out["api_base"] = AGENT_API_BASE
    if AGENT_API_KEY is not None:
        out["api_key"] = AGENT_API_KEY
    return out

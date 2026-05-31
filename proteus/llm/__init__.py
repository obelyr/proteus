"""LLM/embeddings adapter (Ollama + OpenAI BYOK) — the only model choke-point.

All Proteus modules call models through `LLMAdapter`; nothing else imports LiteLLM/openhands LLM directly.
"""

from proteus.llm.adapter import (
    OLLAMA_DEFAULT_BASE_URL,
    ROLES,
    LLMAdapter,
    LLMJSONError,
    RoleConfig,
    default_role_configs,
)

__all__ = [
    "LLMAdapter",
    "LLMJSONError",
    "RoleConfig",
    "ROLES",
    "OLLAMA_DEFAULT_BASE_URL",
    "default_role_configs",
]

"""LLM + embeddings adapter — the single choke-point for all model calls.

Every Proteus module that needs a model goes through here (modularity rule). Backends are limited to the
two BYOK paths the project supports: local **Ollama** and an **OpenAI-compatible** endpoint. Per-role
models (driver / router / supervisor / subagent / skill_author / verifier / embedding) are resolved from
config, so Proteus can run fully-local, fully-cloud, or mixed.

Built on OpenHands V1 `openhands.sdk.LLM` (LiteLLM under the hood). Embeddings call `litellm.embedding`
directly since `LLM` exposes no embed method.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, SecretStr, ValidationError

os.environ.setdefault("OPENHANDS_SUPPRESS_BANNER", "1")

from openhands.sdk import LLM, LLMRegistry, Message, TextContent  # noqa: E402

T = TypeVar("T", bound=BaseModel)

# Roles used across Proteus. The driver model handles most reasoning; the verifier is a *different*
# model so the adversarial gate is genuinely multi-model.
ROLES = (
    "driver",
    "router",
    "supervisor",
    "subagent",
    "skill_author",
    "verifier",
    "embedding",
)

OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"


@dataclass
class RoleConfig:
    """How one role resolves to a concrete model + backend."""

    model: str  # e.g. "ollama/qwen3.6:35b-mlx" or "gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = None
    native_tool_calling: bool = False  # local models often need prompt-based emulation
    temperature: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def backend(self) -> str:
        if self.model.startswith("ollama/") or (self.base_url or "").rstrip("/").endswith(":11434"):
            return "ollama"
        return "openai"


def default_role_configs() -> dict[str, RoleConfig]:
    """Project defaults: qwen drives, gemma verifies, all local via Ollama (see the build plan)."""
    driver = RoleConfig(model="ollama/qwen3.6:35b-mlx", base_url=OLLAMA_DEFAULT_BASE_URL)
    cfgs: dict[str, RoleConfig] = {
        "driver": driver,
        "router": driver,
        "supervisor": driver,
        "subagent": driver,
        "skill_author": driver,
        "verifier": RoleConfig(model="ollama/gemma4:31b-mlx", base_url=OLLAMA_DEFAULT_BASE_URL),
        "embedding": RoleConfig(model="ollama/nomic-embed-text", base_url=OLLAMA_DEFAULT_BASE_URL),
    }
    return cfgs


class LLMAdapter:
    """Resolves roles to OpenHands `LLM` instances and exposes a small, typed surface.

    Public API: ``complete`` (text), ``complete_json`` (schema-validated Pydantic), ``embed`` (vectors).
    """

    def __init__(self, role_configs: dict[str, RoleConfig] | None = None) -> None:
        self._configs = role_configs or default_role_configs()
        self._registry = LLMRegistry()
        self._llms: dict[str, LLM] = {}

    # -- resolution -------------------------------------------------------------------------------
    def config_for(self, role: str) -> RoleConfig:
        if role not in self._configs:
            raise KeyError(f"unknown LLM role {role!r}; known roles: {sorted(self._configs)}")
        return self._configs[role]

    def llm_for(self, role: str) -> LLM:
        """Return (caching) the OpenHands LLM for a role."""
        if role not in self._llms:
            cfg = self.config_for(role)
            kwargs: dict[str, Any] = {
                "usage_id": role,
                "model": cfg.model,
                "native_tool_calling": cfg.native_tool_calling,
            }
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            if cfg.api_key:
                kwargs["api_key"] = SecretStr(cfg.api_key)
            if cfg.temperature is not None:
                kwargs["temperature"] = cfg.temperature
            kwargs.update(cfg.extra)
            llm = LLM(**kwargs)
            self._registry.add(llm)
            self._llms[role] = llm
        return self._llms[role]

    # -- completions ------------------------------------------------------------------------------
    @staticmethod
    def _to_messages(prompt: str | list[dict[str, str]], system: str | None) -> list[Message]:
        msgs: list[Message] = []
        if system:
            msgs.append(Message(role="system", content=[TextContent(text=system)]))
        if isinstance(prompt, str):
            msgs.append(Message(role="user", content=[TextContent(text=prompt)]))
        else:
            for m in prompt:
                msgs.append(
                    Message(role=m["role"], content=[TextContent(text=m["content"])])
                )
        return msgs

    @staticmethod
    def _text_of(resp: Any) -> str:
        parts = [c.text for c in resp.message.content if isinstance(c, TextContent)]
        return "\n".join(parts).strip()

    def complete(
        self,
        prompt: str | list[dict[str, str]],
        *,
        role: str = "driver",
        system: str | None = None,
    ) -> str:
        """Return the model's text completion for a role."""
        llm = self.llm_for(role)
        resp = llm.completion(messages=self._to_messages(prompt, system))
        return self._text_of(resp)

    def complete_json(
        self,
        prompt: str | list[dict[str, str]],
        schema: type[T],
        *,
        role: str = "driver",
        system: str | None = None,
    ) -> T:
        """Return a schema-validated Pydantic object.

        Appends a JSON-only instruction (works for non-function-calling local models), then extracts the
        first JSON object from the reply and validates it against ``schema``. Raises ``LLMJSONError`` on
        unparseable / invalid output so callers (and the gate) can react.
        """
        instruction = (
            "Respond with a SINGLE JSON object that matches this schema and nothing else "
            "(no prose, no markdown fences):\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        sys = f"{system}\n\n{instruction}" if system else instruction
        raw = self.complete(prompt, role=role, system=sys)
        blob = _extract_json(raw)
        if blob is None:
            raise LLMJSONError(f"no JSON object found in model output: {raw[:500]!r}")
        try:
            return schema.model_validate_json(blob)
        except ValidationError as e:
            raise LLMJSONError(f"model JSON failed {schema.__name__} validation: {e}") from e

    # -- embeddings -------------------------------------------------------------------------------
    def embed(self, texts: list[str], *, role: str = "embedding") -> list[list[float]]:
        """Embed texts via litellm (LLM has no embed method). Used by the skills library (D2)."""
        import litellm

        cfg = self.config_for(role)
        kwargs: dict[str, Any] = {"model": cfg.model, "input": texts}
        if cfg.base_url:
            kwargs["api_base"] = cfg.base_url
        if cfg.api_key:
            kwargs["api_key"] = cfg.api_key
        resp = litellm.embedding(**kwargs)
        return [d["embedding"] for d in resp["data"]]


class LLMJSONError(ValueError):
    """Raised when a model fails to produce schema-valid JSON."""


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _extract_json(text: str) -> str | None:
    """Best-effort: pull the first JSON object out of a model reply.

    Handles bare objects, ```json fenced blocks, and leading/trailing prose.
    """
    text = text.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None

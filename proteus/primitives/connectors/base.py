"""MCP connector primitive — wraps one MCP server as a discoverable Proteus primitive.

A ``ConnectorPrimitive`` holds an MCP server configuration (the fastmcp ``mcpServers`` form). On
``connect()`` it opens an OpenHands ``MCPClient`` via ``create_mcp_tools``, discovers the server's
tools, and exposes them: ``tool_names()`` / ``describe_tools()`` to list, ``call(tool, arguments)``
to invoke. Invocation flows through the real OpenHands MCP path (``MCPToolDefinition``), so each call
is Action/Observation-shaped and trace-seam compatible once wired into a Conversation (D4).

Lifecycle: use as a context manager (``with ConnectorPrimitive(...) as conn``) or call
``connect()`` / ``close()`` explicitly. ``register(registry)`` registers the connector itself for
discovery by the router/supervisor (callers never import connector classes directly — modularity rule).
"""

from __future__ import annotations

from typing import Any

from proteus.primitives.base import Primitive, PrimitiveKind
from proteus.primitives.registry import PrimitiveRegistry, default_registry


class ConnectorPrimitive(Primitive):
    """One MCP server, exposed as a Proteus connector primitive."""

    kind = PrimitiveKind.CONNECTOR

    def __init__(self, name: str, description: str, config: dict[str, Any]) -> None:
        if not name:
            raise ValueError("connector name must be non-empty")
        if "mcpServers" not in config:
            raise ValueError("config must be an MCP config dict with an 'mcpServers' key")
        self.name = name
        self._description = description
        self._config = config
        self._client: Any | None = None

    def describe(self) -> str:
        return self._description

    @property
    def connected(self) -> bool:
        return self._client is not None

    def connect(self, timeout: float = 30.0) -> ConnectorPrimitive:
        """Open the MCP connection and discover its tools (idempotent)."""
        if self._client is not None:
            return self
        from openhands.sdk.mcp import create_mcp_tools

        client = create_mcp_tools(self._config, timeout=timeout)
        client.__enter__()
        self._client = client
        return self

    def close(self) -> None:
        if self._client is None:
            return
        try:
            self._client.__exit__(None, None, None)
        finally:
            self._client = None

    def _require_client(self) -> Any:
        if self._client is None:
            raise RuntimeError(f"connector {self.name!r} is not connected; call connect() first")
        return self._client

    @property
    def tools(self) -> list[Any]:
        return list(self._require_client().tools)

    def tool_names(self) -> list[str]:
        return [t.name for t in self._require_client().tools]

    def describe_tools(self) -> list[dict[str, str]]:
        return [
            {"name": t.name, "description": getattr(t, "description", "") or ""}
            for t in self._require_client().tools
        ]

    def _find_tool(self, tool_name: str) -> Any:
        for t in self._require_client().tools:
            if t.name == tool_name:
                return t
        available = ", ".join(self.tool_names()) or "<none>"
        raise ValueError(f"tool {tool_name!r} not found on connector {self.name!r} (have: {available})")

    def call(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a discovered MCP tool. Returns ``{ok, tool, text, content}``."""
        tool = self._find_tool(tool_name)
        # MCPToolAction wraps args in a `data` dict; invocation is via ToolDefinition.__call__.
        action = tool.action_type(data=dict(arguments or {}))
        obs = tool(action)
        return _normalize_observation(tool_name, obs)

    def register(self, registry: PrimitiveRegistry | None = None) -> ConnectorPrimitive:
        (registry or default_registry()).register(self)
        return self

    def __enter__(self) -> ConnectorPrimitive:
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.close()


def _normalize_observation(tool_name: str, obs: Any) -> dict[str, Any]:
    content = list(getattr(obs, "content", []) or [])
    text_parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            text = item.get("text", "") if item.get("type") == "text" else str(item)
            text_parts.append(text)
        else:
            text_parts.append(getattr(item, "text", None) or str(item))
    return {
        "ok": not bool(getattr(obs, "is_error", False)),
        "tool": tool_name,
        "text": "\n".join(p for p in text_parts if p),
        "content": content,
    }

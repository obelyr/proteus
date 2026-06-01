"""C3 acceptance: MCP connector primitive — connect to a reference server, discover tools, call one."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from proteus.primitives import PrimitiveKind, PrimitiveRegistry
from proteus.primitives.connectors import ConnectorPrimitive

_SERVER = Path(__file__).parent / "fixtures" / "mcp_echo_server.py"


def _ref_config() -> dict:
    return {"mcpServers": {"ref": {"command": sys.executable, "args": [str(_SERVER)]}}}


@pytest.fixture(scope="module")
def connector():
    conn = ConnectorPrimitive("ref", "reference echo/add MCP server", _ref_config())
    conn.connect(timeout=30.0)
    try:
        yield conn
    finally:
        conn.close()


def test_connector_is_a_connector_primitive():
    conn = ConnectorPrimitive("ref", "reference MCP server", _ref_config())
    assert conn.kind == PrimitiveKind.CONNECTOR
    assert conn.describe() == "reference MCP server"
    assert conn.connected is False


def test_connector_rejects_bad_config():
    with pytest.raises(ValueError):
        ConnectorPrimitive("ref", "x", {"not_mcp": {}})


def test_call_before_connect_raises():
    conn = ConnectorPrimitive("ref", "x", _ref_config())
    with pytest.raises(RuntimeError):
        conn.call("echo", {"text": "hi"})


def test_connect_discovers_tools(connector):
    names = connector.tool_names()
    assert "echo" in names and "add" in names
    described = {d["name"] for d in connector.describe_tools()}
    assert "echo" in described


def test_call_echo_tool(connector):
    result = connector.call("echo", {"text": "hello proteus"})
    assert result["ok"] is True
    assert result["tool"] == "echo"
    assert "hello proteus" in result["text"]


def test_call_add_tool(connector):
    result = connector.call("add", {"a": 2, "b": 3})
    assert result["ok"] is True
    assert "5" in result["text"]


def test_call_unknown_tool_raises(connector):
    with pytest.raises(ValueError):
        connector.call("ref_nope", {})


def test_register_into_registry(connector):
    reg = PrimitiveRegistry()
    connector.register(reg)
    assert reg.exists("ref")
    assert reg.get("ref").kind == PrimitiveKind.CONNECTOR
    assert "ref" in reg.names(PrimitiveKind.CONNECTOR)

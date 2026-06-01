"""C2 acceptance: tool primitive invoke + registry + OpenHands ToolDefinition adapter."""

from __future__ import annotations

from pydantic import BaseModel, Field

from proteus.primitives import PrimitiveKind, PrimitiveRegistry
from proteus.primitives.tools import (
    ToolPrimitive,
    file_read_tool,
    register_builtin_tools,
)


class _AddInput(BaseModel):
    a: int = Field()
    b: int = Field()


def _add(a: int, b: int) -> dict:
    return {"sum": a + b}


def test_tool_primitive_invoke():
    t = ToolPrimitive("add", "adds two ints", _AddInput, _add)
    assert t.kind == PrimitiveKind.TOOL
    assert t.invoke(a=2, b=3) == {"sum": 5}


def test_tool_primitive_validates_input():
    import pytest

    t = ToolPrimitive("add", "adds", _AddInput, _add)
    with pytest.raises(Exception):
        t.invoke(a="not-an-int", b=3)


def test_register_builtins_into_registry():
    reg = PrimitiveRegistry()
    names = register_builtin_tools(reg)
    assert set(names) == {"http_get", "file_read"}
    assert reg.exists("http_get") and reg.exists("file_read")
    assert reg.get("http_get").kind == PrimitiveKind.TOOL


def test_file_read_tool_reads(tmp_path):
    f = tmp_path / "hi.txt"
    f.write_text("hello proteus", encoding="utf-8")
    result = file_read_tool().invoke(path=str(f))
    assert result["ok"] is True and result["text"] == "hello proteus"


def test_file_read_tool_missing():
    result = file_read_tool().invoke(path="/no/such/file/xyz")
    assert result["ok"] is False


def test_to_openhands_builds_tooldefinition():
    """The adapter yields a real OpenHands ToolDefinition whose executor runs our fn."""
    t = ToolPrimitive("add", "adds two ints", _AddInput, _add)
    ToolCls = t.to_openhands()
    defs = ToolCls.create(conv_state=None)
    assert len(defs) == 1
    tool_def = defs[0]
    # action_type carries our fields
    action = tool_def.action_type(a=4, b=5)
    obs = tool_def.executor(action)
    assert obs.result == {"sum": 9}
    # observation renders to llm content
    content = obs.to_llm_content
    assert content and "9" in content[0].text

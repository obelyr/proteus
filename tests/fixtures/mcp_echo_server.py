"""A tiny reference MCP server used by the connector-primitive acceptance test.

Run over stdio (the default FastMCP transport) by spawning this file with the active Python:
``python mcp_echo_server.py``. Exposes two trivial, deterministic tools so the test is hermetic
(no network, no external server) yet exercises the real MCP connect → list → call path.
"""

from __future__ import annotations

from fastmcp import FastMCP

mcp = FastMCP("proteus-ref")


@mcp.tool
def echo(text: str) -> str:
    """Echo back the provided text unchanged."""
    return text


@mcp.tool
def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


if __name__ == "__main__":
    mcp.run()

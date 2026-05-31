# Vendored fork pins

Vendored forks are **not committed** (large; reproducible). Re-create with `scripts/vendor.sh`, then
`uv sync`. Strategy = **compose, don't edit** OpenHands core.

| Fork | Canonical repo | Pinned SHA | Vendored at | License |
|---|---|---|---|---|
| OpenHands V1 SDK (inner loop) | `github.com/OpenHands/software-agent-sdk` | `1a923ac8031c6bdbdf7676eaa6b90b393f21fc52` | `vendor/agent-sdk` | MIT |
| Anthropic Agent Skills (format) | `github.com/anthropics/skills` | `da20c92503b2e8ff1cf28ca81a0df4673debdbf7` | `vendor/skills` | see repo LICENSE |
| Outer-loop optimizer | `github.com/stanford-iris-lab/meta-harness` | `95175f70c758dd1145b395edfe8b67e6f9d80fbd` (main; clone at F2) | `vendor/meta-harness` | MIT |

## Repo rename note
`All-Hands-AI/agent-sdk` and `OpenHands/agent-sdk` both **redirect** to `OpenHands/software-agent-sdk`
(org + repo renamed). The deprecated **V0** product is `All-Hands-AI/OpenHands` — do NOT fork that.
Docs: https://docs.openhands.dev/sdk · Paper: arXiv:2511.03690.

## Verified facts at OpenHands SHA 1a923ac (introspected 2026-05-31)
- `openhands.sdk` core exports import OK: `Agent`, `BaseAgent`, `AgentBase`, `Conversation`/`LocalConversation`/
  `RemoteConversation`, `LLM`/`LLMRegistry`/`RouterLLM`, `Tool`/`ToolDefinition`/`register_tool`/
  `resolve_tool`, `Event`, `LLMConvertibleEvent`/`MessageEvent`, `ConversationCallbackType`,
  `LLMSummarizingCondenser`, `create_mcp_tools`.
- `Event` → `openhands.sdk.event.base`; `Conversation` → `openhands.sdk.conversation.base`.
- Abstract method is `step(conversation, on_event, on_token)`; `init_state` is NOT abstract.
- **`openhands.sdk.subagent` EXISTS** (delegate-as-tool → child Conversation; inherits parent LLM/workspace
  by default — override for isolation at D4).
- **`openhands.sdk.context.skills` + `openhands.sdk.context.microagents` EXIST** (reference base for D1).
  Top-level `openhands.sdk.skills` is not directly importable — use `context.skills`.
- Tool registry global is `_REG`; `list_registered_tools()` enumerates. Default model string `gpt-5.5`
  (override per role).
- Four packages: `openhands-sdk`, `openhands-tools`, `openhands-workspace`, `openhands-agent-server`.
  Examples: `01_standalone_sdk`, `02_remote_agent_server`, `03_github_workflows`, `04_llm_specific_tools`,
  `05_skills_and_plugins`.

## meta-harness (for F2)
Confirmed real & reachable (MIT, ~1k stars). No pip package — fork-and-copy a `reference_examples/*`
(`text_classification` is the cleanest skeleton). Key files: `meta_harness.py` (outer loop), `inner_loop.py`,
`benchmark.py`, `memory_system.py` (the `MemorySystem` ABC / harness interface), `llm.py`, `claude_wrapper.py`
(proposer driver — assumes Claude Code CLI), `config.yaml`, `.claude/skills/.../SKILL.md`. Model-agnostic via
`--model`/`--api-base` (OpenAI-compatible / local vLLM). arXiv:2603.28052.

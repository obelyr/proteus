Product: Self-Assembling Agent Harness
One-line summary
A model-agnostic agent framework with a chat interface where a supervisor LLM decomposes tasks, spawns isolated sub-agents, builds/retrieves reusable solutions, and self-extends its own capabilities — backed by a community marketplace of verified workflows.

Core architecture
Layers (top to bottom)

Chat interface — minimal chat UI. The only user-facing surface. User sends a goal in natural language, receives results conversationally.
Supervisor LLM — the brain. Receives user goals, classifies task type, requests build context from the harness, decides whether an existing solution covers the task or a new one needs to be built. When new work is needed, it emits a build_solution signal specifying sub-tasks. After sub-agents complete, the supervisor receives compressed results, validates appropriateness, and instructs the client/harness on how to use them.
Harness (orchestration layer) — the non-LLM code that runs the loop. Responsibilities:

Assembles build context on supervisor request (primitives, solution repository matches, user prompt, conversation history, custom config)
Spawns and manages sub-agents with isolated context windows
Routes sub-agent results into working memory
Triggers adversarial verification gates
Returns verified, compressed results to supervisor
Writes verified solutions to the solution repository


Sub-agent pool — spawned on demand by the harness per supervisor instruction. Each sub-agent gets only the context it needs (tight, isolated). Types are fluid and include:

Research agents — gather information
Builder agents — write code, create tools, construct workflows
Connector agents — establish connections to external services (MCP servers, APIs)
Primitive developer agents — build new primitives that get added to the primitives layer, making the system self-extensible


Working memory — accumulation buffer. Sub-agents dump results here as they complete. When all sub-tasks for a given build_solution signal are done, the contents pass through the adversarial gate and get returned to the supervisor's context window in compressed form with usage instructions.
Adversarial verification loops — multi-model verification gates. A different model (or same model with verifier prompt) challenges sub-agent outputs before they're accepted. This is the quality control layer. Applies to:

Sub-agent task outputs before they reach the supervisor
Solutions before they enter the solution repository
New primitives before they're added to the primitives layer
Solution documentation quality


Super-supervisor — runs OUTSIDE the main task loop. Operates periodically or on repeated failures. Consumes raw execution traces (not summaries) and optimizes the harness itself: task decomposition strategies, model routing for sub-agent types, adversarial prompt tuning, primitive selection. This is the Meta-Harness optimization loop.
Primitives layer — built-in capabilities available to all agents:

MCP — Model Context Protocol connectors
Tools — callable functions
Memory — working (context window), short-term (session scratchpad), long-term (solution repository + persistent state)
Planning — task decomposition and sequencing
Eval — success criteria and verification
Computer use agent (CUA) — filesystem access and screen-based UI control as a fallback when no API/MCP/tool path exists



Runtime flow
User sends goal via chat
  → Supervisor classifies task
  → Supervisor asks harness for build context
  → Harness assembles: primitives + solution repo matches + user prompt + config + conversation
  → Supervisor reviews context
  → DECISION: existing solution covers this?
    → YES: supervisor instructs client to use existing solution, done
    → NO: supervisor emits build_solution signal with sub-task specs
      → Harness spawns sub-agents (isolated context each)
      → Sub-agents execute, dump results into working memory
      → All sub-tasks complete
      → Results pass through adversarial verification gate
        → FAIL: sub-agent retries with failure diagnosis injected
        → PASS: compressed results + usage instructions return to supervisor
      → Supervisor synthesizes, instructs client/harness
      → Verified solution writes to solution repository with documentation
Priority chain for capability resolution
When the system needs to accomplish something, it tries in this order:

Existing solution (kit) in repository
MCP connector (if available)
API tool (if available)
Build a new tool (builder sub-agent)
Computer use agent (click-through-the-UI fallback)


Solution repository (kits)
The persistent, versioned, searchable store of everything the system has learned to do. Each solution entry contains:

What it does (task description)
How to use it (usage instructions the supervisor can follow)
Dependencies (which primitives, connectors, or other solutions it requires)
Verification status (passed adversarial gate, usage count, failure rate)
Version history

Retrieval is semantic (embeddings-based) so the supervisor can find relevant solutions even when the user's phrasing doesn't match the solution's documentation exactly.
Solutions are not limited to connectors. They include:

Connector configurations (how to hook up to GitHub, Snowflake, etc.)
Workflows (multi-step processes like "build a Power BI report from a CSV")
Primitives (new capabilities the system developed for itself)
Patterns (reusable decomposition strategies for common task types)

Key design principles

Model-agnostic. Supervisor, sub-agents, and adversarial verifiers can use any LLM. No hard dependency on a single provider.
Context isolation. Sub-agents get tight, focused context windows. No massive context dumps. This reduces context rot and token cost.
Self-extensible. The system can build new primitives, connectors, and tools for itself. The primitive developer sub-agent type is how the harness grows its own capabilities.
Adversarial-first quality. Nothing enters the solution repository or primitives layer without passing multi-model verification.
Solutions over sessions. Solved problems stay solved. The solution repository means the system never re-derives a capability it already has.
Fallback chain. There is always a path to task completion, even if it's the slow/expensive one (CUA). The system optimizes toward faster paths over time.


Technical decisions still open

Sub-agent result format: structured JSON, shared filesystem, or message queue?
Solution repository indexing: pure semantic search, keyword, or hybrid?
Working memory implementation: key-value store, structured document, or append-only log?
Super-supervisor trigger: periodic, failure-triggered, or both?
Adversarial loop exit condition: max retries, escalation path, human-in-the-loop fallback?
Context compressor UX: manual (user selects what to compress) vs. automatic vs. hybrid?

Implementation notes for later phases

The UI-facing chat loop now has a fast conversation lane before the full harness lane. A deterministic
non-LLM intent gate routes ordinary chat/questions/feedback to the `conversation` model role and streams
websocket `token` payloads as text arrives. Action/config/build/tool requests still run through the full
router -> supervisor -> response harness flow.

Router and supervisor are still bounded control-plane calls with structured JSON response requests,
Ollama thinking disabled, and small output caps. Those constraints apply to the agent lane only.

The B6 websocket UI now sends progress `status` payloads before a backward-compatible `final` payload.
Conversation-lane turns may also send assistant `token` payloads before `final`; agent-lane final-answer
token streaming is still out of scope unless a later phase adds it.

The runtime app now reads model routing from `proteus/config/editable/models.yaml` by default. This matters
for Milestone F: outer-loop changes to prompt/model routing can be attributed through the existing
`harness_version` mechanism. The editable model map now includes `conversation` and reserved `intent`
roles, so optimizer experiments can tune the chat model separately from router/supervisor.

Trace timing fields and per-router/per-supervisor `latency_s` decision details are populated. Later D6/F
reward and efficiency logic should consume these fields instead of inventing a parallel timing channel.
Conversation-lane traces intentionally contain an `intent_gate` router decision plus
`resolution_tier=conversation`, but no supervisor decision.

D1/D2 planning and skill-library JSON behavior was intentionally left broad: the performance caps are
call-site scoped to router/supervisor so later primitives are not accidentally constrained.


Research foundation

Meta HyperAgents paper (arXiv:2603.19461) — self-modifying meta-agent architecture
Stanford Meta-Harness paper (arXiv:2603.28052) — outer-loop harness optimization using execution traces
MCP specification — connector/tool protocol
DSPy — programmatic prompt optimization (relevant to super-supervisor tuning)
"Building Effective Agents" (Anthropic) — practical agent patterns
Embedding/semantic search fundamentals — solution repository retrieval

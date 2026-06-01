## What is the end-goal?

Proteus is a self-building, modular, open source, BYOK harness.

There is a core set of features that are protected by default that the harness cannot directly edit (service handler, ). Otherwise, the harness is free to extend itself, prune itself, and optimize itself, to fit your needs and requests.

The goal here is to make it so that the harness can begin 

### What’s the workflow?

- User send message through CUI, gets routed to the service handler
    - *What’s the service handler? It’s the main “heart” that all of the modular components connect into. It’s basically an event bus with routing built in.*
- The service handler takes:
    - Conversation context (via request to context manager)
        - Current task
        - Current task state
        - Chat history
    - Available kits (solution kits, bundling of a primitive, scripts, prompts, etc. into a unified kit to solve a problem, ergo, a solution kit)
    - Available primitives
    - Etc.
- And routes all of this to a router model, which determines what kind of request is being sent in and what the supervisor needs to be provided. Specifically:
    - Request type (Question, build, config, conversation, etc.)
    - If it involves a solution, then:
        - Which kit does it involve, and does that kit exist
        - Which primitive does it involve, and does that primitive exist
- The service handler takes this response (JSON) and the conversation context, then routes that to the supervisor model.
- The supervisor model:
    - Reviews the request
    - Reviews the context
    - Then determines the solution:
        - Need to use an existing kit to solve a problem? > Generate a kit usage spec
        - Need to build a kit to solve a problem? > Generate a kit build spec
        - Need computer control? > Respond with a request to initiate computer use
        - Need to launch a sub-agent or sub-supervisor? > Respond with a sub request
        - Need to answer a question? > Respond with an answer
        - Need to respond to the user? > Respond with a response
        - Need more information from the user? > Respond with a STRONG list of questions
        - Compound request with multiple solutions? > Respond with the order of solutions (ex. Question > Build > Use)
    - Each message from the supervisor model is returned in JSON format with a flag showing the solution type. If this a question in a compound request, we need to handle that.
- The service handler takes the supervisor's JSON response and routes by solution type flag:
    
    **Kit usage**
    
    - Service handler parses the kit usage spec
    - Pulls the referenced kit from the kit registry
    - Executes the kit's scripts/prompts against the relevant primitive
    - Returns result to the context manager (updates task state)
    - Streams response to chat
    
    **Kit build**
    
    - Service handler parses the kit build spec
    - Spawns sub-agents per spec (each gets isolated context: build instructions, relevant primitives, relevant existing kits if composing)
    - Sub-agents execute and dump results into working memory
    - On all sub-tasks complete:
        - Service handler routes accumulated results to the adversarial gate
        - Adversarial gate runs multi-model verification against the build spec's success criteria
        - **Pass** → service handler packages results into a new kit, registers it in the kit registry, returns to supervisor for final synthesis
        - **Fail** → failure diagnosis gets injected into sub-agent context, sub-agents re-run (max 3 retries)
        - **Fail after max retries** → escalate to supervisor with failure context, supervisor decides: re-decompose the task, fall back to computer use, or ask user for guidance
    
    **Computer use**
    
    - Service handler hands off to the CUA primitive
    - CUA executes against the user's machine (filesystem, cursor, screen)
    - Returns execution result to context manager
    - Streams response to chat
    
    **Direct response**
    
    - Service handler passes response text directly to chat
    - No kit involvement, no sub-agents
    
    **User clarification**
    
    - Service handler passes the supervisor's question list to chat
    - User response gets routed back through the full flow (service handler → router → supervisor)
    
    **Compound request**
    
    - Service handler parses the ordered solution list from the supervisor's response (e.g. `[{"type": "question", ...}, {"type": "kit_build", ...}, {"type": "kit_usage", ...}]`)
    - Each step is treated as a normal solution-type dispatch, executed sequentially, with results from each completed step accumulated in a compound-scoped working memory slot
    - Before each step executes, the service handler re-prompts the supervisor with: original user goal, completed steps + their outputs, and the next step spec. The supervisor can:
        - Approve as-is → execute
        - Re-spec the step in light of prior results → execute with the revised spec
        - Abort the chain and respond directly to the user (with reason)
    - **User clarification** mid-chain pauses the chain. The user's answer is routed back through router → supervisor with the compound chain attached as context; supervisor resumes, re-specs, or aborts
    - **Failure** at any step (kit build verification failure escalated past max retries, CUA hard failure, etc.) returns control to the supervisor with the partial chain + failure trace. Supervisor decides: retry, replace step, fall back, or abort
    - On chain completion the supervisor receives the full compressed trace and emits a final synthesized response to the user

### To Be Designed:

- [ ]  Kit Design
    - [ ]  Kit Template
    - [ ]  Kit Usage Spec Template
    - [ ]  Kit Build Spec Template
- [ ]  Primitive Design
    - [ ]  Primitive Template
    - [ ]  Primitive Usage Spec Template
    - [ ]  Primitive Build Spec Template
- [ ]  Service handler signal spec
    - [ ]  Exhaustive signal type enum (user_message, router_response, supervisor_response, subagent_complete, subagent_failed, verification_passed, verification_failed, kit_registered, primitive_registered)
    - [ ]  Typed schema per signal (Pydantic/dataclass)
    - [ ]  Validation layer — malformed signals get bounced back to source with schema hint
    - [ ]  Compound chain signal: ordered step list, per-step status, accumulated working-memory pointer, resume token
    - [ ]  Supervisor-review signal: round-trips sub-agent batch results, gate verdicts, compound step completions, and timeouts through the supervisor before any registry mutation or user-visible response
- [ ]  Context manager design
    - [ ]  Conversation history storage + retrieval
    - [ ]  Task state machine (idle, routing, supervising, building, verifying, responding)
    - [ ]  Context compression strategy (what gets summarized, what stays raw)
    - [ ]  Payload assembly logic (router advice in, focused context out)
- [ ]  Error and timeout handling
    - [ ]  Sub-agent timeout thresholds + kill logic
    - [ ]  Invalid supervisor signal → retry with schema correction
    - [ ]  Adversarial gate max retries → escalation path
    - [ ]  Kit execution failure → fallback chain (retry kit → rebuild kit → computer use → ask user)

### Implementation Notes:

- B6 chat UI now emits websocket `status` events for `routing`, `supervising`, and `responding`
  before the final assistant message. The final payload remains backward-compatible and is tagged
  with `"type": "final"`.
- The UI-facing chat path now uses a two-lane runtime:
  - Conversation lane: a deterministic non-LLM intent gate routes normal chat/questions directly to a
    `conversation` model role with websocket `token` events before the `final` payload.
  - Agent lane: action/config/build/tool requests still use the full router → supervisor → response
    harness flow.
- Router and supervisor model calls are treated as bounded control-plane calls: they request
  schema-shaped JSON, disable Ollama thinking with `reasoning_effort: "none"`, and cap output tokens.
- Trace timing fields are now populated at task start/write, and router/supervisor decisions include
  per-stage `latency_s`. Conversation-lane traces record an `intent_gate` router decision and
  `resolution_tier=conversation`; later D6/F reward logic should compare lanes instead of assuming every
  successful chat turn contains a supervisor decision.
- Runtime model routing now honors `proteus/config/editable/models.yaml` by default. This supports the
  Milestone F outer loop's ability to attribute behavior to the versioned editable config set. The file
  now includes `conversation` and reserved `intent` roles in addition to router/supervisor roles.
- This was a human-directed performance patch touching protected orchestration/trace code. It should not
  be treated as an outer-loop self-edit when evaluating future meta-harness behavior.

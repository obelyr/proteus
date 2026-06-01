"""Memory primitive — working-context compression via an OpenHands rolling condenser.

``MemoryPrimitive`` wraps OpenHands' ``LLMSummarizingCondenser`` (a ``CondenserBase``/``RollingCondenser``)
behind the Proteus primitive interface so the router/supervisor can discover it like any other capability.
Its job: when a conversation's event history grows past a policy threshold, summarize the oldest events
into a single ``Condensation`` event — preserving the first ``keep_first`` events (the task framing) so
**task state is never lost** — and emit that ``Condensation`` into the EventLog (the trace seam picks it up).

Compression is driven by *event count* (``max_size``) by default, with an optional ``max_tokens`` ceiling.
Short-term scratch lives in ``proteus/memory`` (see ``ScratchStore``); long-term memory is the skills
library (Milestone D). The summarizing LLM comes from the Proteus ``LLMAdapter`` (driver role by default),
so memory compression honors the same local/cloud BYOK routing as everything else.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from proteus.primitives.base import Primitive, PrimitiveKind
from proteus.primitives.registry import PrimitiveRegistry, default_registry

if TYPE_CHECKING:  # avoid importing the SDK condenser stack at module import time
    from openhands.sdk.context.condenser import LLMSummarizingCondenser
    from openhands.sdk.context.view import View
    from openhands.sdk.event import Event
    from openhands.sdk.event.condenser import Condensation
    from proteus.llm import LLMAdapter


class CompressionPolicy(BaseModel):
    """Tunable knobs for when/how working memory is compressed.

    ``max_size``: condense once the view exceeds this many events. ``keep_first``: never forget the first
    N events (the task framing → why state survives compression). ``max_tokens``: optional token ceiling
    (needs an ``agent_llm`` for counting; left ``None`` for the count-driven default policy).
    """

    model_config = ConfigDict(extra="forbid")
    max_size: int = Field(default=40, gt=0)
    keep_first: int = Field(default=2, ge=0)
    max_tokens: int | None = Field(default=None)


class MemoryPrimitive(Primitive):
    """A discoverable memory/compression primitive backed by a rolling LLM condenser."""

    kind = PrimitiveKind.MEMORY

    def __init__(
        self,
        name: str,
        description: str,
        llm: Any,
        policy: CompressionPolicy | None = None,
    ) -> None:
        if not name:
            raise ValueError("memory primitive name must be non-empty")
        from openhands.sdk.context.condenser import LLMSummarizingCondenser

        self.name = name
        self._description = description
        self._policy = policy or CompressionPolicy()
        self._condenser: LLMSummarizingCondenser = LLMSummarizingCondenser(
            llm=llm,
            max_size=self._policy.max_size,
            keep_first=self._policy.keep_first,
            max_tokens=self._policy.max_tokens,
        )

    # -- construction helpers ---------------------------------------------------------------------
    @classmethod
    def from_adapter(
        cls,
        adapter: LLMAdapter,
        *,
        name: str = "working_memory",
        description: str = "Compresses long conversation history into summaries, preserving task state.",
        role: str = "driver",
        policy: CompressionPolicy | None = None,
    ) -> MemoryPrimitive:
        """Build a MemoryPrimitive from the Proteus LLM adapter (summarizer = the given role's model)."""
        return cls(name=name, description=description, llm=adapter.llm_for(role), policy=policy)

    # -- primitive interface ----------------------------------------------------------------------
    def describe(self) -> str:
        return self._description

    @property
    def policy(self) -> CompressionPolicy:
        return self._policy

    @property
    def condenser(self) -> LLMSummarizingCondenser:
        return self._condenser

    # -- compression ------------------------------------------------------------------------------
    def should_condense(self, events: list[Event]) -> bool:
        """True when the event count exceeds the policy's ``max_size`` (the count-driven trigger)."""
        return len(events) > self._policy.max_size

    def condense(self, events: list[Event]) -> View | Condensation:
        """Run the condenser over ``events``. Returns the unchanged ``View`` if no compression is due,
        or a ``Condensation`` event (to be appended to the EventLog) when the threshold is crossed."""
        from openhands.sdk.context.view import View

        view = View.from_events(events)
        return self._condenser.condense(view)

    def compress(self, events: list[Event]) -> tuple[View, Condensation | None]:
        """Compress if due. Returns ``(resulting_view, condensation_or_None)``.

        When a ``Condensation`` is produced, the returned view is rebuilt from ``events + [condensation]``
        — i.e. exactly what the EventLog would yield after the condensation event is appended — so callers
        see the reduced, task-state-preserving history the LLM would actually receive next.
        """
        from openhands.sdk.context.view import View
        from openhands.sdk.event.condenser import Condensation

        result = self.condense(events)
        if isinstance(result, Condensation):
            new_view = View.from_events([*events, result])
            return new_view, result
        return result, None

    def register(self, registry: PrimitiveRegistry | None = None) -> MemoryPrimitive:
        (registry or default_registry()).register(self)
        return self

"""Tool primitive — a callable function exposed both to Proteus and to OpenHands agents.

A ``ToolPrimitive`` wraps a plain Python function with a typed Pydantic input model. It is:
- **directly invocable** by Proteus (skill usage, tests) via ``invoke()`` → typed result dict, and
- **adaptable to a real OpenHands ``ToolDefinition``** via ``to_openhands()`` so D4 sub-agents can call it
  inside a Conversation (where its use is captured as Action/Observation events → the trace seam).

We build the OpenHands Action/Observation/Executor classes dynamically from the input model so a single
Proteus tool definition drives both paths (no duplication).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, create_model

from proteus.primitives.base import Primitive, PrimitiveKind

# A tool function takes validated kwargs and returns a JSON-serializable dict.
ToolFn = Callable[..., dict[str, Any]]


class ToolPrimitive(Primitive):
    """A named, typed callable. ``input_model`` validates inputs; ``fn`` returns a result dict."""

    kind = PrimitiveKind.TOOL

    def __init__(
        self,
        name: str,
        description: str,
        input_model: type[BaseModel],
        fn: ToolFn,
    ) -> None:
        self.name = name
        self._description = description
        self.input_model = input_model
        self._fn = fn

    def describe(self) -> str:
        return self._description

    def invoke(self, **kwargs: Any) -> dict[str, Any]:
        """Validate kwargs against the input model, run the function, return its result dict."""
        validated = self.input_model.model_validate(kwargs)
        return self._fn(**validated.model_dump())

    def to_openhands(self):
        """Build (and return) a real OpenHands ``ToolDefinition`` subclass for this tool.

        Imported lazily so the rest of Proteus doesn't require the SDK tool stack at import time.
        """
        from openhands.sdk import Action, Observation, TextContent, ToolDefinition
        from openhands.sdk.tool import ToolExecutor

        fn = self._fn
        input_model = self.input_model
        description = self._description
        tool_name = self.name

        # Action subclass mirroring the input model's fields.
        field_defs: dict[str, Any] = {}
        for fname, finfo in input_model.model_fields.items():
            field_defs[fname] = (finfo.annotation, finfo)
        action_cls = create_model(f"{tool_name}_Action", __base__=Action, **field_defs)

        # Only forward the input model's own fields to fn — OpenHands' Action adds a `kind`
        # discriminator (and possibly other base fields) which fn must not receive.
        own_fields = set(input_model.model_fields)

        class _Obs(Observation):
            result: dict[str, Any] = {}

            @property
            def to_llm_content(self) -> Sequence[TextContent]:
                return [TextContent(text=str(self.result))]

        class _Exec(ToolExecutor):
            def __call__(self, action, conversation=None):  # noqa: ARG002
                kwargs = {k: v for k, v in action.model_dump().items() if k in own_fields}
                return _Obs(result=fn(**kwargs))

        executor = _Exec()

        class _Tool(ToolDefinition):
            @classmethod
            def create(cls, conv_state=None, **params) -> Sequence[ToolDefinition]:  # noqa: ARG003
                return [
                    cls(
                        name=tool_name,
                        description=description,
                        action_type=action_cls,
                        observation_type=_Obs,
                        executor=executor,
                    )
                ]

        _Tool.__name__ = f"{tool_name}_Tool"
        return _Tool

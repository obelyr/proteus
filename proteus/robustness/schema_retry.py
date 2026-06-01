"""Schema-correction retry — re-prompt a producer with the validation hint until its signal is valid.

The supervisor (or any signal producer) can emit a malformed signal. B1's ``validate(raw)`` returns a typed
``SchemaError`` carrying an actionable ``hint`` instead of raising. ``retry_until_valid`` feeds that hint back
to the producer and retries, bounded by ``max_attempts``, so a transiently-bad model reply self-corrects
rather than crashing the bus. Returns the validated ``Signal`` or the last ``SchemaError`` (never hangs,
never raises).
"""

from __future__ import annotations

from collections.abc import Callable

from proteus.signals import Signal, SchemaError, validate


def retry_until_valid(
    produce: Callable[[str | None], dict],
    *,
    max_attempts: int = 3,
) -> Signal | SchemaError:
    """Call ``produce(hint)`` (hint=None first) and validate; on a SchemaError, retry with its hint.

    Returns the first valid ``Signal``, or the last ``SchemaError`` after ``max_attempts`` failures.
    """
    hint: str | None = None
    last_error: SchemaError | None = None
    for _ in range(max_attempts):
        raw = produce(hint)
        result = validate(raw)
        if not isinstance(result, SchemaError):
            return result
        last_error = result
        hint = result.hint or result.message
    assert last_error is not None
    return last_error

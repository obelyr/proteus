"""Event bus + signal dispatch — the 'heart' of Proteus.

PROTECTED: the harness may NOT self-edit this package.
"""

from proteus.service_handler.handler import (
    HandlerFn,
    ServiceHandler,
    Session,
    TaskContext,
)

__all__ = ["ServiceHandler", "Session", "TaskContext", "HandlerFn"]

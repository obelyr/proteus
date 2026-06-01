"""Versioned, self-editable prompts + config; harness_version source.

`harness_version()` hashes the editable config set (`editable/`) — the only surface the outer loop may
mutate and the tag every trace carries. Everything else in Proteus is PROTECTED.
"""

from proteus.config.store import (
    EDITABLE_DIR,
    Config,
    ConfigError,
    get_model,
    get_prompt,
    harness_version,
    load,
    reload,
    reward_weights,
    role_configs,
)

__all__ = [
    "Config",
    "ConfigError",
    "EDITABLE_DIR",
    "harness_version",
    "get_prompt",
    "get_model",
    "load",
    "reload",
    "reward_weights",
    "role_configs",
]

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE


def ensure_observation_environment_state(observation: dict[str, Any]) -> dict[str, Any]:
    """Fill ``observation.environment_state`` from ``observation.state`` when needed.

    The adapter keeps existing ``observation.environment_state`` values intact and
    preserves the original value types (tensor, numpy array, list, etc.) by copying
    the source value as-is.
    """
    if OBS_ENV_STATE in observation or OBS_STATE not in observation:
        return observation

    adapted = dict(observation)
    adapted[OBS_ENV_STATE] = copy.deepcopy(observation[OBS_STATE])
    return adapted


def validate_observation_keys(
    observation: dict[str, Any],
    expected_keys: Iterable[str],
) -> list[str]:
    """Return rollout observation keys that are still missing after adaptation."""
    adapted = ensure_observation_environment_state(observation)
    provided = set(adapted)
    return [key for key in expected_keys if key not in provided]


def rollout_adapter_report(
    observation: dict[str, Any],
    expected_keys: Iterable[str],
) -> dict[str, Any]:
    """Summarise rollout adapter behaviour for CLI checks and tests."""
    adapted = ensure_observation_environment_state(observation)
    added_environment_state = OBS_ENV_STATE in adapted and OBS_ENV_STATE not in observation
    missing_keys = validate_observation_keys(observation, expected_keys)
    return {
        "added_environment_state": added_environment_state,
        "has_state": OBS_STATE in adapted,
        "has_environment_state": OBS_ENV_STATE in adapted,
        "missing_keys": missing_keys,
        "observation_keys": sorted(adapted.keys()),
    }

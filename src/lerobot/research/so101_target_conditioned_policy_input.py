from __future__ import annotations

from typing import Any

from lerobot.research.so101_target_conditioned_observation_adapter import (
    attach_target_condition_to_observation,
)


def prepare_target_conditioned_observation_for_policy(
    observation: dict[str, Any],
    target_name: str | None,
) -> dict[str, Any]:
    """Return a policy-ready observation with target_condition attached when possible."""

    return attach_target_condition_to_observation(observation, target_name)

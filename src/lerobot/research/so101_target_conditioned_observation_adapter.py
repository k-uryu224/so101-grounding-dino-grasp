from __future__ import annotations

import copy
from typing import Any

from lerobot.utils.constants import OBS_ENV_STATE

from lerobot.research.so101_target_condition import target_name_to_one_hot


def attach_target_condition_to_observation(
    observation: dict[str, Any],
    target_name: str | None,
) -> dict[str, Any]:
    adapted = copy.deepcopy(observation)
    if target_name is None:
        observation_payload = adapted.get("observation")
        if isinstance(observation_payload, dict):
            adapted["observation"] = dict(observation_payload)
        return adapted

    target_condition = target_name_to_one_hot(target_name)
    observation_payload = adapted.get("observation")
    if isinstance(observation_payload, dict):
        observation_payload = dict(observation_payload)
        observation_payload["target_condition"] = target_condition
        adapted["observation"] = observation_payload
    else:
        adapted["observation"] = {"target_condition": target_condition}

    if OBS_ENV_STATE in adapted and isinstance(adapted[OBS_ENV_STATE], dict):
        adapted[OBS_ENV_STATE] = dict(adapted[OBS_ENV_STATE])
    adapted["target_condition"] = target_condition
    adapted["target_condition_name"] = target_name
    return adapted

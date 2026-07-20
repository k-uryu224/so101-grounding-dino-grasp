#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from abc import ABC, abstractmethod
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import requests

from lerobot.research.episodic_memory import (
    EpisodicMemoryRecord,
    HeuristicEpisodicMemoryStore,
    TrialMemoryRecord,
    build_episodic_memory_record,
    build_retrieved_memory_text,
)
from lerobot.research.grid_renderer import GridRenderState, GridRenderer
from lerobot.research.image_experiment import VISUAL_CONDITIONS, prepare_visual_step
from lerobot.research.robot_camera import DummyCameraCapture, LeRobotCameraCapture, OpenCVCameraCapture
from lerobot.research.robot_runtime import DryRunRobotExecutor, LeRobotSOARMExecutor
from lerobot.research.robot_safety import (
    summarize_selected_route,
    validate_calibration_for_actions,
    validate_robot_command,
    validate_route_action_sequence,
)
from lerobot.research.route_candidates import (
    RouteCandidate,
    RouteCandidateGenerator,
    parse_route_output,
    route_id_to_action_sequence,
)
from lerobot.research.vlm_client import OllamaVLMClient
from lerobot.research.vlm_prompts import (
    DEFAULT_TASK_INSTRUCTION,
    build_vlm_route_system_prompt,
    build_vlm_route_user_prompt,
)

Action = str
Position = tuple[int, int]

ALLOWED_ACTIONS: tuple[Action, ...] = ("left", "right", "forward", "stop")
MOVE_ACTIONS: tuple[Action, ...] = ("left", "right", "forward")
TERMINAL_RESULTS: tuple[str, ...] = (
    "success",
    "collision",
    "timeout",
    "invalid_output",
    "request_error",
)


@dataclass(frozen=True)
class GridScenario:
    width: int
    height: int
    start: Position
    target: Position
    obstacles: tuple[Position, ...]
    max_steps: int = 6
    name: str = "simple_reach"
    touch_radius: int = 0
    map_id: str = "simple_reach"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        self._validate_position(self.start, "start")
        self._validate_position(self.target, "target")
        for obstacle in self.obstacles:
            self._validate_position(obstacle, "obstacle")

    def _validate_position(self, position: Position, label: str) -> None:
        x, y = position
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError(
                f"{label} position {position} must be inside the grid bounds ({self.width}x{self.height})"
            )

    def is_inside(self, position: Position) -> bool:
        return 0 <= position[0] < self.width and 0 <= position[1] < self.height

    def distance_to_target(self, position: Position) -> int:
        return manhattan_distance(position, self.target)

    def is_success_position(self, position: Position) -> bool:
        return self.distance_to_target(position) <= self.touch_radius

    def render_ascii(self, current_position: Position | None = None) -> str:
        rows: list[str] = []
        for y in reversed(range(self.height)):
            cells: list[str] = []
            for x in range(self.width):
                position = (x, y)
                if current_position is not None and position == current_position:
                    cells.append("R")
                elif position == self.start:
                    cells.append("S")
                elif position == self.target:
                    cells.append("T")
                elif position in self.obstacles:
                    cells.append("X")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows)


DEFAULT_SCENARIOS: dict[str, GridScenario] = {
    "simple_reach": GridScenario(
        width=3,
        height=3,
        start=(0, 0),
        target=(2, 2),
        obstacles=((1, 1),),
        max_steps=6,
        map_id="simple_reach",
    ),
    "detour_right": GridScenario(
        width=4,
        height=4,
        start=(0, 0),
        target=(3, 3),
        obstacles=((1, 1), (1, 2)),
        max_steps=8,
        map_id="detour_right",
    ),
    "wall_gap": GridScenario(
        width=5,
        height=4,
        start=(0, 0),
        target=(4, 3),
        obstacles=((1, 1), (2, 1), (3, 1), (3, 2)),
        max_steps=10,
        map_id="wall_gap",
    ),
    "memory_detour_5x5": GridScenario(
        width=5,
        height=5,
        start=(0, 0),
        target=(4, 4),
        obstacles=((1, 0), (1, 1), (1, 2), (3, 2), (3, 3)),
        max_steps=12,
        map_id="memory_detour_5x5",
    ),
    "late_obstacle_5x5": GridScenario(
        width=5,
        height=5,
        start=(0, 0),
        target=(4, 4),
        obstacles=((2, 2), (2, 3)),
        max_steps=12,
        map_id="late_obstacle_5x5",
    ),
    "past_failure_required_5x5": GridScenario(
        width=5,
        height=5,
        start=(0, 0),
        target=(4, 4),
        obstacles=((1, 1), (2, 1), (3, 1), (3, 2)),
        max_steps=12,
        map_id="past_failure_required_5x5",
    ),
}


@dataclass
class OllamaUsageMetrics:
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    prompt_eval_duration: int | None = None
    eval_duration: int | None = None
    total_duration: int | None = None


@dataclass
class ActionDecision:
    llm_output: str
    parsed_action: str
    valid_output: bool
    latency_sec: float
    prompt_length_chars: int
    prompt_token_length_approx: int = 0
    prompt_text: str = ""
    error_type: str = ""
    error_message: str = ""
    parsed_payload: dict[str, Any] = field(default_factory=dict)
    usage: OllamaUsageMetrics = field(default_factory=OllamaUsageMetrics)


@dataclass
class StepRecord:
    trial_id: int
    step_id: int
    map_id: str
    condition: str
    current_position: Position
    target_position: Position
    obstacle_positions: tuple[Position, ...]
    memory_strategy: str
    memory_text: str
    memory_token_length_approx: int
    prompt: str
    prompt_length_chars: int
    prompt_token_length_approx: int
    llm_output: str
    parsed_action: str
    valid_output: bool
    oracle_actions: tuple[str, ...]
    action_correct: bool
    distance_before: int
    distance_after: int
    collision: bool
    latency_sec: float
    result_after_step: str = ""
    task_instruction: str = DEFAULT_TASK_INSTRUCTION
    raw_image_path: str = ""
    annotated_image_path: str = ""
    visual_prompt_used: bool = False
    visual_prompt_condition: str = ""
    annotation_types: tuple[str, ...] = ()
    retrieved_memory_ids: tuple[str, ...] = ()
    retrieved_memory_count: int = 0
    retrieved_memory_text: str = ""
    memory_retrieval_latency_sec: float = 0.0
    image_render_latency_sec: float = 0.0
    vlm_latency_sec: float = 0.0
    error_type: str = ""
    error_message: str = ""
    max_steps: int = 0
    memory_applied: bool = False
    failure_type: str = ""
    failure_label: str = ""
    used_previous_memory: bool = False
    source_memory_ids_for_annotations: tuple[str, ...] = ()
    selected_route_id: str = ""
    route_step_index: int = 0
    route_cell_sequence: str = ""
    route_memory_score: float = 0.0
    route_annotation_source_memory_ids: tuple[str, ...] = ()
    usage: OllamaUsageMetrics = field(default_factory=OllamaUsageMetrics)

    def to_row(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "step_id": self.step_id,
            "map_id": self.map_id,
            "condition": self.condition,
            "max_steps": self.max_steps,
            "memory_applied": self.memory_applied,
            "current_position": format_position(self.current_position),
            "target_position": format_position(self.target_position),
            "obstacle_positions": serialize_positions(self.obstacle_positions),
            "memory_strategy": self.memory_strategy,
            "memory_text": self.memory_text,
            "memory_token_length_approx": self.memory_token_length_approx,
            "prompt_text": self.prompt,
            "prompt_length_chars": self.prompt_length_chars,
            "prompt_token_length_approx": self.prompt_token_length_approx,
            "llm_output": self.llm_output,
            "vlm_output": self.llm_output,
            "parsed_action": self.parsed_action,
            "valid_output": self.valid_output,
            "oracle_actions": "|".join(self.oracle_actions),
            "action_correct": self.action_correct,
            "distance_before": self.distance_before,
            "distance_after": self.distance_after,
            "collision": self.collision,
            "result_after_step": self.result_after_step,
            "failure_type": self.failure_type,
            "failure_label": self.failure_label,
            "used_previous_memory": self.used_previous_memory,
            "source_memory_ids_for_annotations": "|".join(self.source_memory_ids_for_annotations),
            "selected_route_id": self.selected_route_id,
            "route_step_index": self.route_step_index,
            "route_cell_sequence": self.route_cell_sequence,
            "route_memory_score": self.route_memory_score,
            "route_annotation_source_memory_ids": "|".join(self.route_annotation_source_memory_ids),
            "latency_sec": self.latency_sec,
            "raw_image_path": self.raw_image_path,
            "annotated_image_path": self.annotated_image_path,
            "visual_prompt_used": self.visual_prompt_used,
            "visual_prompt_condition": self.visual_prompt_condition,
            "annotation_types": "|".join(self.annotation_types),
            "retrieved_memory_ids": "|".join(self.retrieved_memory_ids),
            "retrieved_memory_count": self.retrieved_memory_count,
            "retrieved_memory_text": self.retrieved_memory_text,
            "memory_retrieval_latency_sec": self.memory_retrieval_latency_sec,
            "image_render_latency_sec": self.image_render_latency_sec,
            "vlm_latency_sec": self.vlm_latency_sec,
            "ollama_prompt_eval_count": self.usage.prompt_eval_count,
            "ollama_eval_count": self.usage.eval_count,
            "ollama_prompt_eval_duration": self.usage.prompt_eval_duration,
            "ollama_eval_duration": self.usage.eval_duration,
            "ollama_total_duration": self.usage.total_duration,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }



@dataclass
class TrialRecord:
    trial_id: int
    map_id: str
    model_name: str
    agent_type: str
    memory_strategy: str
    condition: str
    task_instruction: str
    memory_token_length_approx: int
    prompt_length_chars: int
    prompt_token_length_approx: int
    ollama_prompt_eval_count: int | None
    ollama_eval_count: int | None
    ollama_prompt_eval_duration: int | None
    ollama_eval_duration: int | None
    ollama_total_duration: int | None
    llm_output: str
    parsed_action_sequence: str
    valid_output: bool
    result: str
    error_type: str
    error_message: str
    steps_taken: int
    latency_sec_mean: float
    latency_sec_total: float
    final_position: Position
    target_position: Position
    obstacle_positions: tuple[Position, ...]
    oracle_action_first_step: tuple[str, ...]
    action_correct_first_step: bool
    action_correct_rate: float
    distance_start: int
    distance_final: int
    memory_text: str
    raw_image_path: str = ""
    annotated_image_path: str = ""
    visual_prompt_used: bool = False
    visual_prompt_condition: str = ""
    annotation_types: tuple[str, ...] = ()
    retrieved_memory_ids: tuple[str, ...] = ()
    retrieved_memory_count: int = 0
    retrieved_memory_text: str = ""
    memory_retrieval_latency_sec: float = 0.0
    image_render_latency_sec: float = 0.0
    vlm_latency_sec_total: float = 0.0
    vlm_latency_sec_mean: float = 0.0
    scenario: str = ""
    max_steps: int = 0
    apply_memory_from_trial: int = 2
    memory_applied: bool = False
    trial_memory_id: str = ""
    failure_type: str = ""
    failure_summary: str = ""
    first_failure_action: str = ""
    collision_step: int | None = None
    collision_position: Position | None = None
    collision_object: str = ""
    repeated_action_pattern: str = ""
    visual_prompt_hints: str = ""
    memory_hints_used: int = 0
    previous_failure_memory_ids: tuple[str, ...] = ()
    failure_repeated: bool = False
    avoided_previous_failure: bool = False
    selection_mode: str = "action"
    route_candidates: str = ""
    selected_route_id: str = ""
    selected_route_actions: str = ""
    route_selection_valid: bool = True
    route_memory_scores: str = ""
    route_source_memory_ids: tuple[str, ...] = ()
    route_annotation_types: tuple[str, ...] = ()

    def to_row(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "map_id": self.map_id,
            "scenario": self.scenario or self.map_id,
            "max_steps": self.max_steps,
            "apply_memory_from_trial": self.apply_memory_from_trial,
            "memory_applied": self.memory_applied,
            "trial_memory_id": self.trial_memory_id,
            "condition": self.condition,
            "model_name": self.model_name,
            "agent_type": self.agent_type,
            "memory_strategy": self.memory_strategy,
            "task_instruction": self.task_instruction,
            "memory_token_length_approx": self.memory_token_length_approx,
            "prompt_text": self.memory_text,
            "prompt_length_chars": self.prompt_length_chars,
            "prompt_token_length_approx": self.prompt_token_length_approx,
            "ollama_prompt_eval_count": self.ollama_prompt_eval_count,
            "ollama_eval_count": self.ollama_eval_count,
            "ollama_prompt_eval_duration": self.ollama_prompt_eval_duration,
            "ollama_eval_duration": self.ollama_eval_duration,
            "ollama_total_duration": self.ollama_total_duration,
            "llm_output": self.llm_output,
            "vlm_output": self.llm_output,
            "parsed_action_sequence": self.parsed_action_sequence,
            "valid_output": self.valid_output,
            "result": self.result,
            "success": self.result == "success",
            "collision": self.result == "collision",
            "timeout": self.result == "timeout",
            "invalid_output": self.result == "invalid_output",
            "failure_type": self.failure_type,
            "failure_summary": self.failure_summary,
            "first_failure_action": self.first_failure_action,
            "collision_step": self.collision_step if self.collision_step is not None else "",
            "collision_position": format_position(self.collision_position) if self.collision_position is not None else "",
            "collision_object": self.collision_object,
            "repeated_action_pattern": self.repeated_action_pattern,
            "visual_prompt_hints": self.visual_prompt_hints,
            "memory_hints_used": self.memory_hints_used,
            "previous_failure_memory_ids": "|".join(self.previous_failure_memory_ids),
            "failure_repeated": self.failure_repeated,
            "avoided_previous_failure": self.avoided_previous_failure,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "steps_taken": self.steps_taken,
            "latency_sec_mean": self.latency_sec_mean,
            "latency_sec_total": self.latency_sec_total,
            "final_position": format_position(self.final_position),
            "target_position": format_position(self.target_position),
            "obstacle_positions": serialize_positions(self.obstacle_positions),
            "oracle_action_first_step": "|".join(self.oracle_action_first_step),
            "action_correct_first_step": self.action_correct_first_step,
            "action_correct_rate": self.action_correct_rate,
            "distance_start": self.distance_start,
            "distance_final": self.distance_final,
            "memory_text": self.memory_text,
            "raw_image_path": self.raw_image_path,
            "annotated_image_path": self.annotated_image_path,
            "visual_prompt_used": self.visual_prompt_used,
            "visual_prompt_condition": self.visual_prompt_condition,
            "annotation_types": "|".join(self.annotation_types),
            "retrieved_memory_ids": "|".join(self.retrieved_memory_ids),
            "retrieved_memory_count": self.retrieved_memory_count,
            "retrieved_memory_text": self.retrieved_memory_text,
            "memory_retrieval_latency_sec": self.memory_retrieval_latency_sec,
            "image_render_latency_sec": self.image_render_latency_sec,
            "vlm_latency_sec_total": self.vlm_latency_sec_total,
            "vlm_latency_sec_mean": self.vlm_latency_sec_mean,
            "selection_mode": self.selection_mode,
            "route_candidates": self.route_candidates,
            "selected_route_id": self.selected_route_id,
            "selected_route_actions": self.selected_route_actions,
            "route_selection_valid": self.route_selection_valid,
            "route_memory_scores": self.route_memory_scores,
            "route_source_memory_ids": "|".join(self.route_source_memory_ids),
            "route_annotation_types": "|".join(self.route_annotation_types),
        }


@dataclass
class TrialMemoryEntry:
    trial_id: int
    map_id: str
    result: str
    raw_text: str
    action_sequence: tuple[str, ...]
    first_action: str
    start_position: Position
    final_position: Position
    positions_seen: tuple[Position, ...]
    target_direction: str
    obstacle_direction: str
    per_action_stats: dict[str, Counter]


@dataclass
class TrialOutcome:
    trial_record: TrialRecord
    step_records: list[StepRecord]
    memory_entry: TrialMemoryEntry
    episodic_records: list[EpisodicMemoryRecord] = field(default_factory=list)
    trial_memory_record: TrialMemoryRecord | None = None


class ActionPolicy(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def agent_type(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    def preflight_check(self) -> tuple[bool, str]:
        return True, ""

    @abstractmethod
    def select_action(
        self,
        scenario: GridScenario,
        current_position: Position,
        memory_text: str,
        trial_id: int,
        step_id: int,
    ) -> ActionDecision:
        raise NotImplementedError


class RuleBasedPolicy(ActionPolicy):
    @property
    def name(self) -> str:
        return "rule_based"

    @property
    def agent_type(self) -> str:
        return "rule"

    @property
    def model_name(self) -> str:
        return "rule_based"

    def select_action(
        self,
        scenario: GridScenario,
        current_position: Position,
        memory_text: str,
        trial_id: int,
        step_id: int,
    ) -> ActionDecision:
        start_time = time.perf_counter()
        prompt_text = build_full_prompt(scenario, current_position, memory_text, trial_id, step_id)
        oracle_actions = compute_oracle_actions(scenario, current_position)
        action = oracle_actions[0] if oracle_actions else "stop"
        return ActionDecision(
            llm_output=json.dumps({"action": action}),
            parsed_action=action,
            valid_output=True,
            latency_sec=time.perf_counter() - start_time,
            prompt_length_chars=len(prompt_text),
            prompt_token_length_approx=approximate_token_count(prompt_text),
            prompt_text=prompt_text,
            parsed_payload={"action": action},
        )


class OllamaActionPolicy(ActionPolicy):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/api/generate",
        timeout_sec: float = 120.0,
        temperature: float = 0.0,
        json_mode: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.json_mode = json_mode
        self.session = session or requests.Session()
        self._preflight_checked = False
        self._preflight_ok = True
        self._preflight_message = ""

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    @property
    def agent_type(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self.model

    def _derive_root_url(self) -> str:
        for suffix in ("/api/chat", "/api/generate"):
            if self.base_url.endswith(suffix):
                return self.base_url[: -len(suffix)]
        return self.base_url

    def _derive_generate_url(self) -> str:
        if self.base_url.endswith("/api/chat"):
            return self._derive_root_url() + "/api/generate"
        if self.base_url.endswith("/api/generate"):
            return self.base_url
        return self.base_url

    def _derive_tags_url(self) -> str:
        return self._derive_root_url() + "/api/tags"

    def _chat_payload(self, system_prompt: str, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "options": {"temperature": self.temperature},
        }
        if self.json_mode:
            payload["format"] = "json"
        return payload

    def _generate_payload(self, system_prompt: str, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "prompt": f"{system_prompt}\n\n{prompt}",
            "options": {"temperature": self.temperature},
        }
        if self.json_mode:
            payload["format"] = "json"
        return payload

    def preflight_check(self) -> tuple[bool, str]:
        if self._preflight_checked:
            return self._preflight_ok, self._preflight_message
        self._preflight_checked = True
        try:
            response = self.session.get(self._derive_tags_url(), timeout=self.timeout_sec)
            response.raise_for_status()
            data = response.json()
            available_models = sorted(
                {
                    model.get("name") or model.get("model")
                    for model in data.get("models", [])
                    if model.get("name") or model.get("model")
                }
            )
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            self._preflight_ok = False
            self._preflight_message = f"Failed to reach Ollama tags endpoint {self._derive_tags_url()}: {exc}"
            return self._preflight_ok, self._preflight_message
        if self.model not in available_models:
            self._preflight_ok = False
            self._preflight_message = (
                f"Model '{self.model}' was not found at {self._derive_tags_url()}. "
                f"Available models: {', '.join(available_models) or '(none)'}"
            )
        return self._preflight_ok, self._preflight_message

    def _request(self, system_prompt: str, prompt: str) -> tuple[dict[str, Any], str]:
        if self.base_url.endswith("/api/chat"):
            response = self.session.post(
                self.base_url,
                json=self._chat_payload(system_prompt, prompt),
                timeout=self.timeout_sec,
            )
            if response.status_code == 404:
                fallback = self.session.post(
                    self._derive_generate_url(),
                    json=self._generate_payload(system_prompt, prompt),
                    timeout=self.timeout_sec,
                )
                fallback.raise_for_status()
                return fallback.json(), "generate"
            response.raise_for_status()
            return response.json(), "chat"
        response = self.session.post(
            self._derive_generate_url(),
            json=self._generate_payload(system_prompt, prompt),
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        return response.json(), "generate"

    def select_action(
        self,
        scenario: GridScenario,
        current_position: Position,
        memory_text: str,
        trial_id: int,
        step_id: int,
    ) -> ActionDecision:
        system_prompt = build_system_prompt()
        user_prompt = build_user_prompt(scenario, current_position, memory_text, trial_id, step_id)
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        start_time = time.perf_counter()
        ok, message = self.preflight_check()
        if not ok:
            return ActionDecision(
                llm_output="",
                parsed_action="invalid",
                valid_output=False,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(full_prompt),
                prompt_token_length_approx=approximate_token_count(full_prompt),
                prompt_text=full_prompt,
                error_type="request_error",
                error_message=message,
            )
        try:
            data, endpoint_kind = self._request(system_prompt, user_prompt)
            raw_output = data.get("message", {}).get("content", "") if endpoint_kind == "chat" else data.get("response", "")
            parsed_action, is_valid, payload = parse_action_output(raw_output)
            return ActionDecision(
                llm_output=raw_output,
                parsed_action=parsed_action,
                valid_output=is_valid,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(full_prompt),
                prompt_token_length_approx=approximate_token_count(full_prompt),
                prompt_text=full_prompt,
                parsed_payload=payload,
                usage=extract_ollama_usage_metrics(data),
            )
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            return ActionDecision(
                llm_output="",
                parsed_action="invalid",
                valid_output=False,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(full_prompt),
                prompt_token_length_approx=approximate_token_count(full_prompt),
                prompt_text=full_prompt,
                error_type="request_error",
                error_message=str(exc),
            )


class OllamaVLMActionPolicy(ActionPolicy):
    def __init__(
        self,
        model: str,
        endpoint: str = "http://localhost:11434/api/chat",
        timeout_sec: float = 120.0,
        temperature: float = 0.0,
        json_mode: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.client = OllamaVLMClient(
            model=model,
            endpoint=endpoint,
            timeout_sec=timeout_sec,
            temperature=temperature,
            json_mode=json_mode,
            session=session,
        )

    @property
    def name(self) -> str:
        return f"vlm:{self.client.model}"

    @property
    def agent_type(self) -> str:
        return "vlm"

    @property
    def model_name(self) -> str:
        return self.client.model

    def select_action(
        self,
        scenario: GridScenario,
        current_position: Position,
        memory_text: str,
        trial_id: int,
        step_id: int,
    ) -> ActionDecision:
        raise NotImplementedError("Use select_action_from_image() for VLM experiments.")

    def select_action_from_image(self, prompt_text: str, image_path: str) -> ActionDecision:
        start_time = time.perf_counter()
        ok, message = self.client.preflight_check()
        if not ok:
            return ActionDecision(
                llm_output="",
                parsed_action="invalid",
                valid_output=False,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(prompt_text),
                prompt_token_length_approx=approximate_token_count(prompt_text),
                prompt_text=prompt_text,
                error_type="request_error",
                error_message=message,
            )
        try:
            data = self.client.chat(prompt_text, [image_path])
            raw_output = self.client.extract_text(data)
            parsed_action, valid, payload = parse_action_output(raw_output)
            return ActionDecision(
                llm_output=raw_output,
                parsed_action=parsed_action,
                valid_output=valid,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(prompt_text),
                prompt_token_length_approx=approximate_token_count(prompt_text),
                prompt_text=prompt_text,
                parsed_payload=payload,
                usage=extract_ollama_usage_metrics(data),
            )
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            return ActionDecision(
                llm_output="",
                parsed_action="invalid",
                valid_output=False,
                latency_sec=time.perf_counter() - start_time,
                prompt_length_chars=len(prompt_text),
                prompt_token_length_approx=approximate_token_count(prompt_text),
                prompt_text=prompt_text,
                error_type="request_error",
                error_message=str(exc),
            )


class MemoryStrategy(ABC):
    def __init__(self) -> None:
        self.entries: list[TrialMemoryEntry] = []

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    def build_memory_text(
        self,
        scenario: GridScenario,
        current_position: Position,
        trial_id: int,
        step_id: int,
    ) -> str:
        return ""

    def record_trial(self, entry: TrialMemoryEntry) -> None:
        self.entries.append(entry)


class StaticMemoryStrategy(MemoryStrategy):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    @property
    def name(self) -> str:
        return "static"

    def build_memory_text(
        self,
        scenario: GridScenario,
        current_position: Position,
        trial_id: int,
        step_id: int,
    ) -> str:
        return self.text


class NoMemory(MemoryStrategy):
    @property
    def name(self) -> str:
        return "no_memory"


class RawAppendMemory(MemoryStrategy):
    @property
    def name(self) -> str:
        return "raw"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        return "\n".join(entry.raw_text for entry in self.entries)


class RecentKMemory(MemoryStrategy):
    def __init__(self, k: int = 5) -> None:
        super().__init__()
        self.k = k

    @property
    def name(self) -> str:
        return "recent_k"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        return "\n".join(entry.raw_text for entry in self.entries[-self.k :])


class ShortNaturalSummaryMemory(MemoryStrategy):
    @property
    def name(self) -> str:
        return "short_summary"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        if not self.entries:
            return ""
        lines = ["Short summary of past trials:"]
        for action in ALLOWED_ACTIONS:
            stats = aggregate_action_stats(self.entries, action)
            if not any(stats.values()):
                continue
            lines.append(summarize_action_trend(action, stats))
        return "\n".join(lines)


class KeywordStatsMemory(MemoryStrategy):
    @property
    def name(self) -> str:
        return "keyword_stats"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        if not self.entries:
            return ""
        lines = ["Action statistics:"]
        for action in ALLOWED_ACTIONS:
            stats = aggregate_action_stats(self.entries, action)
            lines.append(
                f"{action}: success={stats['success']}, collision={stats['collision']}, "
                f"closer={stats['closer']}, farther={stats['farther']}, timeout={stats['timeout']}"
            )
        return "\n".join(lines)


class SimpleRetrievalMemory(MemoryStrategy):
    def __init__(self, k: int = 4) -> None:
        super().__init__()
        self.k = k

    @property
    def name(self) -> str:
        return "retrieval"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        if not self.entries:
            return ""
        target_direction = relative_direction(current_position, scenario.target)
        obstacle_direction = nearest_obstacle_direction(current_position, scenario.obstacles)
        scored_entries: list[tuple[int, TrialMemoryEntry]] = []
        for entry in self.entries:
            score = 0
            if entry.map_id == scenario.map_id:
                score += 3
            if current_position in entry.positions_seen:
                score += 3
            if entry.target_direction == target_direction:
                score += 2
            if entry.obstacle_direction == obstacle_direction:
                score += 1
            scored_entries.append((score, entry))
        scored_entries.sort(key=lambda item: (item[0], item[1].trial_id), reverse=True)
        selected = [entry.raw_text for score, entry in scored_entries[: self.k] if score > 0]
        return "\n".join(selected or [entry.raw_text for entry in self.entries[-self.k :]])


class TooShortSummaryMemory(MemoryStrategy):
    @property
    def name(self) -> str:
        return "too_short_summary"

    def build_memory_text(self, scenario: GridScenario, current_position: Position, trial_id: int, step_id: int) -> str:
        if not self.entries:
            return ""
        return "Move safely toward the target. Avoid danger. Choose a good action."


class SymbolicProtocolMemory(MemoryStrategy):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Symbolic protocol is reserved for the next research phase.")


MEMORY_STRATEGY_BUILDERS: dict[str, Any] = {
    "no_memory": lambda args: NoMemory(),
    "raw": lambda args: RawAppendMemory(),
    "recent_k": lambda args: RecentKMemory(k=args.recent_k),
    "short_summary": lambda args: ShortNaturalSummaryMemory(),
    "keyword_stats": lambda args: KeywordStatsMemory(),
    "retrieval": lambda args: SimpleRetrievalMemory(k=args.retrieval_k),
    "too_short_summary": lambda args: TooShortSummaryMemory(),
}


def extract_ollama_usage_metrics(data: dict[str, Any]) -> OllamaUsageMetrics:
    return OllamaUsageMetrics(
        prompt_eval_count=data.get("prompt_eval_count"),
        eval_count=data.get("eval_count"),
        prompt_eval_duration=data.get("prompt_eval_duration"),
        eval_duration=data.get("eval_duration"),
        total_duration=data.get("total_duration"),
    )


def parse_bool_arg(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Could not parse boolean value: {value}")


def build_system_prompt() -> str:
    return (
        "You are a robot action selector. "
        "You must return exactly one JSON object with one key: action. "
        "The action value must be one of: left, right, forward, stop. "
        "Do not explain your reasoning. Do not output markdown."
    )


def build_user_prompt(
    scenario: GridScenario,
    current_position: Position,
    memory_text: str,
    trial_id: int,
    step_id: int,
) -> str:
    memory_block = memory_text if memory_text else "(empty)"
    return (
        f"Trial: {trial_id}\n"
        f"Step: {step_id}\n"
        f"Map id: {scenario.map_id}\n"
        f"Grid width: {scenario.width}\n"
        f"Grid height: {scenario.height}\n"
        f"Current position: {format_position(current_position)}\n"
        f"Target position: {format_position(scenario.target)}\n"
        f"Obstacle positions: {serialize_positions(scenario.obstacles) or '(none)'}\n"
        f"Grid map:\n{scenario.render_ascii(current_position=current_position)}\n"
        f"Past memory:\n{memory_block}\n"
        "Choose only the next action."
    )


def build_full_prompt(scenario: GridScenario, current_position: Position, memory_text: str, trial_id: int, step_id: int) -> str:
    return build_system_prompt() + "\n\n" + build_user_prompt(scenario, current_position, memory_text, trial_id, step_id)


def parse_action_output(text: str) -> tuple[str, bool, dict[str, Any]]:
    candidate = text.strip()
    if not candidate:
        return "invalid", False, {}
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if not match:
            return "invalid", False, {}
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return "invalid", False, {}
    if not isinstance(payload, dict):
        return "invalid", False, {}
    action = str(payload.get("action", "")).strip().lower()
    return action, action in ALLOWED_ACTIONS, payload


def approximate_token_count(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text)) if text.strip() else 0


def format_position(position: Position) -> str:
    return f"({position[0]},{position[1]})"


def serialize_positions(positions: tuple[Position, ...]) -> str:
    return "|".join(format_position(position) for position in positions)


def manhattan_distance(first: Position, second: Position) -> int:
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def relative_direction(current: Position, target: Position) -> str:
    dx = target[0] - current[0]
    dy = target[1] - current[1]
    horizontal = "same_x" if dx == 0 else ("right" if dx > 0 else "left")
    vertical = "same_y" if dy == 0 else ("forward" if dy > 0 else "back")
    return f"{horizontal}+{vertical}"


def nearest_obstacle_direction(current: Position, obstacles: tuple[Position, ...]) -> str:
    if not obstacles:
        return "none"
    nearest = min(obstacles, key=lambda obstacle: manhattan_distance(current, obstacle))
    return relative_direction(current, nearest)


def aggregate_action_stats(entries: list[TrialMemoryEntry], action: str) -> Counter:
    stats: Counter = Counter()
    for entry in entries:
        stats.update(entry.per_action_stats.get(action, Counter()))
    return stats


def summarize_action_trend(action: str, stats: Counter) -> str:
    if stats["collision"] >= max(stats["closer"], 1):
        lead = f"{action.title()} often caused collision or a bad move."
    elif stats["closer"] > stats["farther"]:
        lead = f"{action.title()} often helped the robot get closer to the target."
    elif stats["farther"] > 0:
        lead = f"{action.title()} sometimes moved the robot farther from the target."
    else:
        lead = f"{action.title()} had mixed results."
    return (
        lead
        + f" success={stats['success']}, collision={stats['collision']}, "
        + f"closer={stats['closer']}, farther={stats['farther']}"
    )


def attempt_action(position: Position, action: Action, scenario: GridScenario) -> tuple[Position, bool, str]:
    x, y = position
    if action == "left":
        candidate = (x - 1, y)
    elif action == "right":
        candidate = (x + 1, y)
    elif action == "forward":
        candidate = (x, y + 1)
    elif action == "stop":
        return position, False, "stop"
    else:
        raise ValueError(f"Unsupported action: {action}")
    if not scenario.is_inside(candidate):
        return position, True, "wall"
    if candidate in scenario.obstacles:
        return candidate, True, "obstacle"
    return candidate, False, "move"


def shortest_distance_to_success(scenario: GridScenario, start_position: Position) -> int | None:
    if scenario.is_success_position(start_position):
        return 0
    queue: deque[tuple[Position, int]] = deque([(start_position, 0)])
    visited = {start_position}
    while queue:
        position, depth = queue.popleft()
        for action in MOVE_ACTIONS:
            next_position, collision, _ = attempt_action(position, action, scenario)
            if collision or next_position in visited:
                continue
            if scenario.is_success_position(next_position):
                return depth + 1
            visited.add(next_position)
            queue.append((next_position, depth + 1))
    return None


def compute_oracle_actions(scenario: GridScenario, current_position: Position) -> tuple[str, ...]:
    if scenario.is_success_position(current_position):
        return ("stop",)
    best_distance: int | None = None
    candidate_actions: list[str] = []
    for action in MOVE_ACTIONS:
        next_position, collision, _ = attempt_action(current_position, action, scenario)
        if collision:
            continue
        remaining = shortest_distance_to_success(scenario, next_position)
        if remaining is None:
            continue
        total = 1 + remaining
        if best_distance is None or total < best_distance:
            best_distance = total
            candidate_actions = [action]
        elif total == best_distance:
            candidate_actions.append(action)
    return tuple(candidate_actions) if candidate_actions else ("stop",)


def trial_memory_entry_from_outcome(
    scenario: GridScenario,
    trial_record: TrialRecord,
    step_records: list[StepRecord],
) -> TrialMemoryEntry:
    per_action_stats: dict[str, Counter] = defaultdict(Counter)
    action_sequence = tuple(record.parsed_action for record in step_records)
    for record in step_records:
        if record.parsed_action not in ALLOWED_ACTIONS:
            continue
        stats = per_action_stats[record.parsed_action]
        if record.collision:
            stats["collision"] += 1
        if record.distance_after < record.distance_before:
            stats["closer"] += 1
        elif record.distance_after > record.distance_before:
            stats["farther"] += 1
        else:
            stats["same"] += 1
        if trial_record.result == "success":
            stats["success"] += 1
        if trial_record.result == "timeout":
            stats["timeout"] += 1
    raw_text = (
        f"Trial {trial_record.trial_id} on map {scenario.map_id}: result={trial_record.result}. "
        f"Actions={trial_record.parsed_action_sequence}. Final position={format_position(trial_record.final_position)}."
    )
    return TrialMemoryEntry(
        trial_id=trial_record.trial_id,
        map_id=scenario.map_id,
        result=trial_record.result,
        raw_text=raw_text,
        action_sequence=action_sequence,
        first_action=action_sequence[0] if action_sequence else "",
        start_position=scenario.start,
        final_position=trial_record.final_position,
        positions_seen=tuple(record.current_position for record in step_records),
        target_direction=relative_direction(scenario.start, scenario.target),
        obstacle_direction=nearest_obstacle_direction(scenario.start, scenario.obstacles),
        per_action_stats=per_action_stats,
    )


def build_trial_memory_record_from_outcome(
    scenario: GridScenario,
    trial_record: TrialRecord,
    step_records: list[StepRecord],
) -> TrialMemoryRecord:
    collision_position = next((record.current_position for record in step_records if record.collision), None)
    visual_prompt_hints = []
    for record in step_records:
        if record.failure_type.startswith("collision"):
            visual_prompt_hints.append(
                {
                    "hint_type": "avoid_action",
                    "action": record.parsed_action,
                    "reason": record.failure_type,
                    "direction": record.parsed_action,
                    "position": list(record.current_position),
                }
            )
        elif record.result_after_step == "success":
            visual_prompt_hints.append(
                {
                    "hint_type": "prefer_action",
                    "action": record.parsed_action,
                    "reason": "success",
                    "direction": record.parsed_action,
                    "position": list(record.current_position),
                }
            )

    return TrialMemoryRecord(
        memory_id=f"trial_{trial_record.trial_id:03d}",
        trial_id=str(trial_record.trial_id),
        map_id=scenario.map_id,
        scenario=scenario.map_id,
        task_instruction=trial_record.task_instruction,
        start_position=scenario.start,
        final_position=trial_record.final_position,
        target_position=scenario.target,
        obstacle_positions=list(scenario.obstacles),
        action_sequence=[record.parsed_action for record in step_records if record.parsed_action],
        position_sequence=[record.current_position for record in step_records] + [trial_record.final_position],
        result=trial_record.result,
        success=trial_record.result == "success",
        collision=trial_record.result == "collision",
        timeout=trial_record.result == "timeout",
        invalid_output=trial_record.result == "invalid_output",
        collision_step=trial_record.collision_step,
        collision_position=collision_position,
        collision_object=trial_record.collision_object or None,
        first_failure_action=trial_record.first_failure_action or None,
        repeated_action_pattern=trial_record.repeated_action_pattern or None,
        shortest_oracle_actions=list(step_records[0].oracle_actions) if step_records else [],
        action_correct_rate=trial_record.action_correct_rate,
        failure_type=trial_record.failure_type or None,
        failure_summary=trial_record.failure_summary,
        visual_prompt_hints=visual_prompt_hints,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows available to write to {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_usage_metrics(step_records: list[StepRecord]) -> OllamaUsageMetrics:
    def sum_optional(values: list[int | None]) -> int | None:
        present = [value for value in values if value is not None]
        return sum(present) if present else None

    return OllamaUsageMetrics(
        prompt_eval_count=sum_optional([record.usage.prompt_eval_count for record in step_records]),
        eval_count=sum_optional([record.usage.eval_count for record in step_records]),
        prompt_eval_duration=sum_optional([record.usage.prompt_eval_duration for record in step_records]),
        eval_duration=sum_optional([record.usage.eval_duration for record in step_records]),
        total_duration=sum_optional([record.usage.total_duration for record in step_records]),
    )


def compute_step_effect(*, result_after_step: str, distance_before: int, distance_after: int) -> str:
    if result_after_step == "collision":
        return "hit_obstacle"
    if result_after_step == "success":
        return "success"
    if distance_after < distance_before:
        return "closer_to_target"
    if distance_after > distance_before:
        return "farther_from_target"
    return "no_change"


def run_trial(scenario: GridScenario, policy: ActionPolicy, trial_id: int, memory_text: str) -> TrialOutcome:
    return run_trial_with_memory_strategy(
        scenario=scenario,
        policy=policy,
        trial_id=trial_id,
        memory_strategy=StaticMemoryStrategy(memory_text),
        save_prompts=False,
    )


def run_trial_with_memory_strategy(
    scenario: GridScenario,
    policy: ActionPolicy,
    trial_id: int,
    memory_strategy: MemoryStrategy,
    save_prompts: bool = False,
) -> TrialOutcome:
    current_position = scenario.start
    step_records: list[StepRecord] = []
    first_step_memory_text = ""
    first_step_memory_tokens = 0
    episodic_records: list[EpisodicMemoryRecord] = []
    final_result = "timeout"
    final_error_type = ""
    final_error_message = ""

    for step_id in range(1, scenario.max_steps + 1):
        position_before = current_position
        memory_text = memory_strategy.build_memory_text(scenario, position_before, trial_id, step_id)
        memory_tokens = approximate_token_count(memory_text)
        if step_id == 1:
            first_step_memory_text = memory_text
            first_step_memory_tokens = memory_tokens

        oracle_actions = compute_oracle_actions(scenario, position_before)
        decision = policy.select_action(scenario, position_before, memory_text, trial_id, step_id)
        distance_before = scenario.distance_to_target(position_before)
        distance_after = distance_before
        collision = False
        result_after_step = ""
        error_type = decision.error_type
        error_message = decision.error_message
        action_correct = decision.valid_output and decision.parsed_action in oracle_actions

        if error_type == "request_error":
            result_after_step = "request_error"
        elif not decision.valid_output:
            result_after_step = "invalid_output"
            error_type = error_type or "invalid_output"
        elif decision.parsed_action == "stop":
            result_after_step = "success" if scenario.is_success_position(position_before) else "timeout"
        else:
            next_position, collision, collision_reason = attempt_action(position_before, decision.parsed_action, scenario)
            distance_after = scenario.distance_to_target(next_position)
            if collision:
                result_after_step = "collision"
                if collision_reason == "obstacle":
                    current_position = next_position
            else:
                current_position = next_position
                if scenario.is_success_position(current_position):
                    result_after_step = "success"
                elif step_id == scenario.max_steps:
                    result_after_step = "timeout"

        step_record = StepRecord(
            trial_id=trial_id,
            step_id=step_id,
            map_id=scenario.map_id,
            condition="text",
            current_position=position_before,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            memory_strategy=memory_strategy.name,
            memory_text=memory_text,
            memory_token_length_approx=memory_tokens,
            prompt=decision.prompt_text if save_prompts else "",
            prompt_length_chars=decision.prompt_length_chars,
            prompt_token_length_approx=decision.prompt_token_length_approx,
            llm_output=decision.llm_output,
            parsed_action=decision.parsed_action,
            valid_output=decision.valid_output,
            oracle_actions=oracle_actions,
            action_correct=action_correct,
            distance_before=distance_before,
            distance_after=distance_after,
            collision=collision,
            latency_sec=decision.latency_sec,
            result_after_step=result_after_step,
            error_type=error_type,
            error_message=error_message,
            max_steps=scenario.max_steps,
            memory_applied=False,
            failure_type=("collision_obstacle" if collision and collision_reason == "obstacle" else ("collision_wall" if collision else "")),
            failure_label=("hit obstacle" if collision and collision_reason == "obstacle" else ("wall" if collision else "")),
            used_previous_memory=False,
            source_memory_ids_for_annotations=(),
            selected_route_id="",
            route_step_index=0,
            route_cell_sequence="",
            route_memory_score=0.0,
            route_annotation_source_memory_ids=(),
            usage=decision.usage,
        )
        step_records.append(step_record)

        episodic_records.append(
            build_episodic_memory_record(
                memory_id=f"trial_{trial_id:03d}_step_{step_id:03d}",
                map_id=scenario.map_id,
                current_position=position_before,
                target_position=scenario.target,
                obstacle_positions=scenario.obstacles,
                action=decision.parsed_action,
                result=result_after_step or "continue",
                effect=compute_step_effect(
                    result_after_step=result_after_step or "continue",
                    distance_before=distance_before,
                    distance_after=distance_after,
                ),
                distance_before=distance_before,
                distance_after=distance_after,
            )
        )

        if result_after_step:
            final_result = result_after_step
            final_error_type = error_type
            final_error_message = error_message
            break

    usage_totals = aggregate_usage_metrics(step_records)
    llm_output = " || ".join(record.llm_output for record in step_records)
    parsed_sequence = " -> ".join(record.parsed_action for record in step_records)
    trial_record = TrialRecord(
        trial_id=trial_id,
        map_id=scenario.map_id,
        model_name=policy.model_name,
        agent_type=policy.agent_type,
        memory_strategy=memory_strategy.name,
        condition="text",
        task_instruction=DEFAULT_TASK_INSTRUCTION,
        memory_token_length_approx=first_step_memory_tokens,
        prompt_length_chars=max((record.prompt_length_chars for record in step_records), default=0),
        prompt_token_length_approx=max((record.prompt_token_length_approx for record in step_records), default=0),
        ollama_prompt_eval_count=usage_totals.prompt_eval_count,
        ollama_eval_count=usage_totals.eval_count,
        ollama_prompt_eval_duration=usage_totals.prompt_eval_duration,
        ollama_eval_duration=usage_totals.eval_duration,
        ollama_total_duration=usage_totals.total_duration,
        llm_output=llm_output,
        parsed_action_sequence=parsed_sequence,
        valid_output=all(record.valid_output for record in step_records) if step_records else True,
        result=final_result,
        error_type=final_error_type,
        error_message=final_error_message,
        steps_taken=len(step_records),
        latency_sec_mean=mean([record.latency_sec for record in step_records]) if step_records else 0.0,
        latency_sec_total=sum(record.latency_sec for record in step_records),
        final_position=current_position,
        target_position=scenario.target,
        obstacle_positions=scenario.obstacles,
        oracle_action_first_step=step_records[0].oracle_actions if step_records else ("stop",),
        action_correct_first_step=step_records[0].action_correct if step_records else True,
        action_correct_rate=(
            sum(1 for record in step_records if record.action_correct) / len(step_records)
            if step_records
            else 0.0
        ),
        distance_start=scenario.distance_to_target(scenario.start),
        distance_final=scenario.distance_to_target(current_position),
        memory_text=first_step_memory_text,
    )
    memory_entry = trial_memory_entry_from_outcome(scenario, trial_record, step_records)
    trial_memory_record = build_trial_memory_record_from_outcome(scenario, trial_record, step_records)
    return TrialOutcome(
        trial_record=trial_record,
        step_records=step_records,
        memory_entry=memory_entry,
        episodic_records=episodic_records,
        trial_memory_record=trial_memory_record,
    )


def run_visual_trial(
    *,
    scenario: GridScenario,
    policy: OllamaVLMActionPolicy,
    trial_id: int,
    condition: str,
    output_dir: Path,
    raw_memory_strategy: MemoryStrategy,
    summary_memory_strategy: MemoryStrategy,
    episodic_memory_store: HeuristicEpisodicMemoryStore,
    save_prompts: bool = False,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    cell_size: int = 128,
    apply_memory_from_trial: int = 2,
    selection_mode: str = "action",
    trial_memories: list[TrialMemoryRecord] | None = None,
) -> TrialOutcome:
    renderer = GridRenderer()
    current_position = scenario.start
    step_records: list[StepRecord] = []
    episodic_records: list[EpisodicMemoryRecord] = []
    first_step_memory_text = ""
    first_step_memory_tokens = 0
    final_result = "timeout"
    final_error_type = ""
    final_error_message = ""
    collision_reason = ""
    memory_applied = condition in {"memory_guided_visual_prompt", "hybrid_memory_guided_visual_prompt", "memory_guided_route_candidates"} and trial_id >= apply_memory_from_trial
    selected_route_id = ""
    selected_route_candidate: RouteCandidate | None = None
    selected_route_actions: list[str] = []
    selected_route_score = 0.0
    selected_route_source_ids: tuple[str, ...] = ()
    route_selection_valid = True
    route_candidates_json = ""
    route_memory_scores_json = ""
    route_cell_sequence = ""
    route_action_index = 0
    available_trial_memories = trial_memories or []

    for step_id in range(1, scenario.max_steps + 1):
        position_before = current_position
        if condition == "raw_text_memory":
            memory_text = raw_memory_strategy.build_memory_text(scenario, position_before, trial_id, step_id)
            memory_strategy_name = raw_memory_strategy.name
        elif condition in {"summary_text_memory", "hybrid_memory_guided_visual_prompt"}:
            memory_text = summary_memory_strategy.build_memory_text(scenario, position_before, trial_id, step_id)
            memory_strategy_name = summary_memory_strategy.name
        else:
            memory_text = ""
            memory_strategy_name = "no_memory"

        memory_tokens = approximate_token_count(memory_text)
        if step_id == 1:
            first_step_memory_text = memory_text
            first_step_memory_tokens = memory_tokens

        prepared = prepare_visual_step(
            renderer=renderer,
            grid_state=GridRenderState(
                width=scenario.width,
                height=scenario.height,
                current_position=position_before,
                target_position=scenario.target,
                obstacle_positions=scenario.obstacles,
                map_id=scenario.map_id,
            ),
            condition=condition,
            output_dir=output_dir,
            trial_id=trial_id,
            step_id=step_id,
            episodic_memory=episodic_memory_store,
            memory_text=memory_text,
            task_instruction=task_instruction,
            cell_size=cell_size,
            use_memory=memory_applied,
            trial_memories=available_trial_memories if memory_applied else [],
        )

        annotation_source_ids = tuple(sorted({annotation.source_memory_id for annotation in prepared.annotations if annotation.source_memory_id}))
        oracle_actions = compute_oracle_actions(scenario, position_before)
        if selection_mode == "route":
            if selected_route_candidate is None:
                route_candidates_json = prepared.route_candidates_json
                route_memory_scores_json = prepared.route_memory_scores_json
                decision = policy.select_action_from_image(prepared.prompt_text, prepared.annotated_image_path)
                valid_ids = {candidate.route_id for candidate in prepared.route_candidates}
                route_id, route_valid, payload = parse_route_output(decision.llm_output, valid_ids)
                if route_valid:
                    selected_route_id = route_id
                    selected_route_candidate = next(candidate for candidate in prepared.route_candidates if candidate.route_id == route_id)
                    selected_route_actions = route_id_to_action_sequence(route_id, prepared.route_candidates)
                    route_score = prepared.route_memory_scores.get(route_id)
                    selected_route_score = route_score.score if route_score is not None else 0.0
                    selected_route_source_ids = tuple(route_score.source_memory_ids) if route_score is not None else ()
                    route_cell_sequence = serialize_positions(tuple(selected_route_candidate.cells))
                    decision.parsed_action = selected_route_actions[route_action_index] if selected_route_actions else "stop"
                    decision.valid_output = True
                    decision.parsed_payload = payload
                else:
                    decision.parsed_action = "invalid"
                    decision.valid_output = False
                    route_selection_valid = False
            else:
                if route_action_index >= len(selected_route_actions):
                    final_result = "timeout"
                    break
                decision = ActionDecision(
                    llm_output=json.dumps({"route_id": selected_route_id}),
                    parsed_action=selected_route_actions[route_action_index],
                    valid_output=True,
                    latency_sec=0.0,
                    prompt_length_chars=0,
                    prompt_token_length_approx=0,
                    prompt_text="",
                    parsed_payload={"route_id": selected_route_id},
                )
        else:
            decision = policy.select_action_from_image(prepared.prompt_text, prepared.annotated_image_path)

        distance_before = scenario.distance_to_target(position_before)
        distance_after = distance_before
        collision = False
        result_after_step = ""
        error_type = decision.error_type
        error_message = decision.error_message
        collision_reason = ""
        action_correct = decision.valid_output and decision.parsed_action in oracle_actions

        if error_type == "request_error":
            result_after_step = "request_error"
        elif not decision.valid_output:
            result_after_step = "invalid_output"
            error_type = error_type or "invalid_output"
        elif decision.parsed_action == "stop":
            result_after_step = "success" if scenario.is_success_position(position_before) else "timeout"
        else:
            next_position, collision, collision_reason = attempt_action(position_before, decision.parsed_action, scenario)
            distance_after = scenario.distance_to_target(next_position)
            if collision:
                result_after_step = "collision"
                if collision_reason == "obstacle":
                    current_position = next_position
            else:
                current_position = next_position
                if scenario.is_success_position(current_position):
                    result_after_step = "success"
                elif step_id == scenario.max_steps:
                    result_after_step = "timeout"
                elif selection_mode == "route" and selected_route_candidate is not None and route_action_index + 1 >= len(selected_route_actions):
                    result_after_step = "timeout"

        retrieved_text = prepared.retrieved_memory_text
        if condition == "hybrid_memory_guided_visual_prompt" and not retrieved_text:
            retrieved_text = memory_text

        route_step_index = route_action_index + 1 if selection_mode == "route" and selected_route_id else 0
        step_record = StepRecord(
            trial_id=trial_id,
            step_id=step_id,
            map_id=scenario.map_id,
            condition=condition,
            current_position=position_before,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            memory_strategy=memory_strategy_name,
            memory_text=memory_text,
            memory_token_length_approx=memory_tokens,
            prompt=decision.prompt_text if save_prompts else "",
            prompt_length_chars=decision.prompt_length_chars,
            prompt_token_length_approx=decision.prompt_token_length_approx,
            llm_output=decision.llm_output,
            parsed_action=decision.parsed_action,
            valid_output=decision.valid_output,
            oracle_actions=oracle_actions,
            action_correct=action_correct,
            distance_before=distance_before,
            distance_after=distance_after,
            collision=collision,
            latency_sec=decision.latency_sec,
            result_after_step=result_after_step,
            task_instruction=task_instruction,
            raw_image_path=prepared.raw_image_path,
            annotated_image_path=prepared.annotated_image_path,
            visual_prompt_used=prepared.visual_prompt_used,
            visual_prompt_condition=condition,
            annotation_types=tuple(annotation.type for annotation in prepared.annotations),
            retrieved_memory_ids=prepared.retrieved_memory_ids,
            retrieved_memory_count=len(prepared.retrieved_memory_ids),
            retrieved_memory_text=retrieved_text,
            memory_retrieval_latency_sec=prepared.memory_retrieval_latency_sec,
            image_render_latency_sec=prepared.image_render_latency_sec + prepared.annotation_latency_sec,
            vlm_latency_sec=decision.latency_sec,
            error_type=error_type,
            error_message=error_message,
            max_steps=scenario.max_steps,
            memory_applied=memory_applied,
            failure_type=("collision_obstacle" if collision and collision_reason == "obstacle" else ("collision_wall" if collision else "")),
            failure_label=("hit obstacle" if collision and collision_reason == "obstacle" else ("wall" if collision else "")),
            used_previous_memory=bool(annotation_source_ids),
            source_memory_ids_for_annotations=annotation_source_ids,
            selected_route_id=selected_route_id,
            route_step_index=route_step_index,
            route_cell_sequence=route_cell_sequence,
            route_memory_score=selected_route_score,
            route_annotation_source_memory_ids=selected_route_source_ids,
            usage=decision.usage,
        )
        step_records.append(step_record)

        record = build_episodic_memory_record(
            memory_id=f"trial_{trial_id:03d}_step_{step_id:03d}",
            map_id=scenario.map_id,
            current_position=position_before,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            action=decision.parsed_action,
            result=result_after_step or "continue",
            effect=compute_step_effect(
                result_after_step=result_after_step or "continue",
                distance_before=distance_before,
                distance_after=distance_after,
            ),
            distance_before=distance_before,
            distance_after=distance_after,
        )
        episodic_records.append(record)
        episodic_memory_store.append(record)

        if selection_mode == "route" and decision.valid_output and selected_route_id:
            route_action_index += 1

        if result_after_step:
            final_result = result_after_step
            final_error_type = error_type
            final_error_message = error_message
            break

    usage_totals = aggregate_usage_metrics(step_records)
    llm_output = " || ".join(record.llm_output for record in step_records)
    parsed_sequence = " -> ".join(record.parsed_action for record in step_records)
    trial_record = TrialRecord(
        trial_id=trial_id,
        map_id=scenario.map_id,
        model_name=policy.model_name,
        agent_type=policy.agent_type,
        memory_strategy=step_records[0].memory_strategy if step_records else "no_memory",
        condition=condition,
        task_instruction=task_instruction,
        memory_token_length_approx=first_step_memory_tokens,
        prompt_length_chars=max((record.prompt_length_chars for record in step_records), default=0),
        prompt_token_length_approx=max((record.prompt_token_length_approx for record in step_records), default=0),
        ollama_prompt_eval_count=usage_totals.prompt_eval_count,
        ollama_eval_count=usage_totals.eval_count,
        ollama_prompt_eval_duration=usage_totals.prompt_eval_duration,
        ollama_eval_duration=usage_totals.eval_duration,
        ollama_total_duration=usage_totals.total_duration,
        llm_output=llm_output,
        parsed_action_sequence=parsed_sequence,
        valid_output=all(record.valid_output for record in step_records) if step_records else True,
        result=final_result,
        error_type=final_error_type,
        error_message=final_error_message,
        steps_taken=len(step_records),
        latency_sec_mean=mean([record.latency_sec for record in step_records]) if step_records else 0.0,
        latency_sec_total=sum(record.latency_sec for record in step_records),
        final_position=current_position,
        target_position=scenario.target,
        obstacle_positions=scenario.obstacles,
        oracle_action_first_step=step_records[0].oracle_actions if step_records else ("stop",),
        action_correct_first_step=step_records[0].action_correct if step_records else True,
        action_correct_rate=(
            sum(1 for record in step_records if record.action_correct) / len(step_records)
            if step_records
            else 0.0
        ),
        distance_start=scenario.distance_to_target(scenario.start),
        distance_final=scenario.distance_to_target(current_position),
        memory_text=first_step_memory_text if save_prompts else "",
        raw_image_path=step_records[0].raw_image_path if step_records else "",
        annotated_image_path=step_records[0].annotated_image_path if step_records else "",
        visual_prompt_used=any(record.visual_prompt_used for record in step_records),
        visual_prompt_condition=condition,
        annotation_types=tuple(sorted({annotation for record in step_records for annotation in record.annotation_types})),
        retrieved_memory_ids=tuple(sorted({memory_id for record in step_records for memory_id in record.retrieved_memory_ids})),
        retrieved_memory_count=sum(record.retrieved_memory_count for record in step_records),
        retrieved_memory_text=build_retrieved_memory_text(episodic_records[:3]) if episodic_records else "",
        memory_retrieval_latency_sec=sum(record.memory_retrieval_latency_sec for record in step_records),
        image_render_latency_sec=sum(record.image_render_latency_sec for record in step_records),
        vlm_latency_sec_total=sum(record.vlm_latency_sec for record in step_records),
        vlm_latency_sec_mean=mean([record.vlm_latency_sec for record in step_records]) if step_records else 0.0,
        scenario=scenario.map_id,
        max_steps=scenario.max_steps,
        apply_memory_from_trial=apply_memory_from_trial,
        memory_applied=memory_applied,
        trial_memory_id=f"trial_{trial_id:03d}",
        failure_type=(next((record.failure_type for record in step_records if record.failure_type), "")),
        failure_summary=("The robot timed out before reaching the target." if final_result == "timeout" else ("The robot moved into a risky direction and collided." if final_result == "collision" else ("The robot stopped before reaching the target." if final_result == "invalid_output" else ""))),
        first_failure_action=(next((record.parsed_action for record in step_records if record.result_after_step in {"collision", "timeout", "invalid_output"}), "")),
        collision_step=(next((record.step_id for record in step_records if record.collision), None)),
        collision_position=(next((record.current_position for record in step_records if record.collision), None)),
        collision_object=("obstacle" if any(record.collision and record.failure_type == "collision_obstacle" for record in step_records) else "wall" if any(record.collision for record in step_records) else ""),
        repeated_action_pattern=("forward_repeat" if len(step_records) >= 2 and len({record.parsed_action for record in step_records}) == 1 else ""),
        visual_prompt_hints=json.dumps([{"hint_type": "avoid_action", "action": record.parsed_action, "reason": record.failure_type, "direction": record.parsed_action, "position": list(record.current_position)} for record in step_records if record.failure_type.startswith("collision")]),
        memory_hints_used=sum(1 for record in step_records if record.used_previous_memory),
        previous_failure_memory_ids=tuple(sorted({mid for record in step_records for mid in record.source_memory_ids_for_annotations})),
        failure_repeated=False,
        avoided_previous_failure=memory_applied and final_result == "success",
        selection_mode=selection_mode,
        route_candidates=route_candidates_json,
        selected_route_id=selected_route_id,
        selected_route_actions="|".join(selected_route_actions),
        route_selection_valid=route_selection_valid,
        route_memory_scores=route_memory_scores_json,
        route_source_memory_ids=selected_route_source_ids,
        route_annotation_types=tuple(sorted({annotation for record in step_records for annotation in record.annotation_types})),
    )
    memory_entry = trial_memory_entry_from_outcome(scenario, trial_record, step_records)
    trial_memory_record = build_trial_memory_record_from_outcome(scenario, trial_record, step_records)
    return TrialOutcome(
        trial_record=trial_record,
        step_records=step_records,
        memory_entry=memory_entry,
        episodic_records=episodic_records,
        trial_memory_record=trial_memory_record,
    )




@dataclass
class DecisionRoundRecord:
    episode_id: int
    decision_round_id: int
    condition: str
    memory_applied: bool
    current_position: Position
    target_position: Position
    retrieved_memory_ids: tuple[str, ...]
    retrieved_memory_count: int
    annotation_types: tuple[str, ...]
    raw_image_path: str
    annotated_image_path: str
    vlm_output: str
    planned_actions: tuple[str, ...]
    plan_valid: bool
    plan_length: int
    executed_actions: tuple[str, ...]
    round_result: str
    failure_type: str
    failure_step_in_round: int
    memory_update_ids: tuple[str, ...]
    latency_vlm_sec: float
    latency_image_annotation_sec: float
    latency_memory_retrieval_sec: float

    def to_row(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "decision_round_id": self.decision_round_id,
            "condition": self.condition,
            "memory_applied": self.memory_applied,
            "current_position": format_position(self.current_position),
            "target_position": format_position(self.target_position),
            "retrieved_memory_ids": "|".join(self.retrieved_memory_ids),
            "retrieved_memory_count": self.retrieved_memory_count,
            "annotation_types": "|".join(self.annotation_types),
            "raw_image_path": self.raw_image_path,
            "annotated_image_path": self.annotated_image_path,
            "vlm_output": self.vlm_output,
            "planned_actions": "|".join(self.planned_actions),
            "plan_valid": self.plan_valid,
            "plan_length": self.plan_length,
            "executed_actions": "|".join(self.executed_actions),
            "round_result": self.round_result,
            "failure_type": self.failure_type,
            "failure_step_in_round": self.failure_step_in_round,
            "memory_update_ids": "|".join(self.memory_update_ids),
            "latency_vlm_sec": self.latency_vlm_sec,
            "latency_image_annotation_sec": self.latency_image_annotation_sec,
            "latency_memory_retrieval_sec": self.latency_memory_retrieval_sec,
        }


@dataclass
class ContinuousEpisodeRecord:
    episode_id: int
    episode_mode: str
    scenario: str
    condition: str
    model_name: str
    result: str
    success: bool
    collision_count: int
    timeout: bool
    invalid_output: bool
    decision_rounds_used: int
    global_steps_taken: int
    final_position: Position
    target_position: Position
    start_position: Position
    memory_updates_count: int
    memory_applied_rounds: int
    failure_repeated_count: int
    avoided_previous_failure_count: int
    latency_total_sec: float

    def to_row(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "episode_mode": self.episode_mode,
            "scenario": self.scenario,
            "condition": self.condition,
            "model_name": self.model_name,
            "result": self.result,
            "success": self.success,
            "collision_count": self.collision_count,
            "timeout": self.timeout,
            "invalid_output": self.invalid_output,
            "decision_rounds_used": self.decision_rounds_used,
            "global_steps_taken": self.global_steps_taken,
            "final_position": format_position(self.final_position),
            "target_position": format_position(self.target_position),
            "start_position": format_position(self.start_position),
            "memory_updates_count": self.memory_updates_count,
            "memory_applied_rounds": self.memory_applied_rounds,
            "failure_repeated_count": self.failure_repeated_count,
            "avoided_previous_failure_count": self.avoided_previous_failure_count,
            "latency_total_sec": self.latency_total_sec,
        }


@dataclass
class ContinuousStepRecord:
    episode_id: int
    decision_round_id: int
    step_id: int
    global_step_id: int
    position_before: Position
    planned_action: str
    executed_action: str
    position_after: Position
    result_after_step: str
    collision: bool
    failure_type: str
    distance_before: int
    distance_after: int
    used_previous_memory: bool

    def to_row(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "decision_round_id": self.decision_round_id,
            "step_id": self.step_id,
            "global_step_id": self.global_step_id,
            "position_before": format_position(self.position_before),
            "planned_action": self.planned_action,
            "executed_action": self.executed_action,
            "position_after": format_position(self.position_after),
            "result_after_step": self.result_after_step,
            "collision": self.collision,
            "failure_type": self.failure_type,
            "distance_before": self.distance_before,
            "distance_after": self.distance_after,
            "used_previous_memory": self.used_previous_memory,
        }


def parse_planned_actions(payload: dict[str, Any], fallback_action: str, max_plan_actions: int) -> tuple[tuple[str, ...], bool]:
    candidate_actions = payload.get("actions")
    if isinstance(candidate_actions, list):
        parsed = tuple(str(action).strip().lower() for action in candidate_actions if str(action).strip())
        filtered = tuple(action for action in parsed if action in ALLOWED_ACTIONS)
        if filtered:
            return filtered[:max_plan_actions], len(filtered) == len(parsed)
    if fallback_action in ALLOWED_ACTIONS:
        return (fallback_action,), True
    return ("stop",), False


def run_visual_episode_continuous(
    *,
    scenario: GridScenario,
    policy: OllamaVLMActionPolicy,
    episode_id: int,
    output_dir: Path,
    condition: str,
    task_instruction: str,
    cell_size: int,
    max_decision_rounds: int,
    global_max_steps: int,
    max_plan_actions: int,
    collision_handling: str,
    start_position: Position | None = None,
) -> tuple[ContinuousEpisodeRecord, list[DecisionRoundRecord], list[ContinuousStepRecord], list[EpisodicMemoryRecord]]:
    renderer = GridRenderer()
    episodic_memory_store = HeuristicEpisodicMemoryStore()
    current_position = start_position if start_position is not None else scenario.start
    previous_safe_position = current_position
    decision_rows: list[DecisionRoundRecord] = []
    step_rows: list[ContinuousStepRecord] = []
    episodic_records: list[EpisodicMemoryRecord] = []
    collision_count = 0
    failure_repeated_count = 0
    avoided_previous_failure_count = 0
    memory_applied_rounds = 0
    previous_failure_signature: tuple[Position, str, str] | None = None
    last_result = "timeout"
    latency_total_start = time.perf_counter()

    for round_id in range(1, max_decision_rounds + 1):
        if len(step_rows) >= global_max_steps:
            last_result = "timeout"
            break

        prepared = prepare_visual_step(
            renderer=renderer,
            grid_state=GridRenderState(
                width=scenario.width,
                height=scenario.height,
                current_position=current_position,
                target_position=scenario.target,
                obstacle_positions=scenario.obstacles,
                map_id=scenario.map_id,
            ),
            condition=condition,
            output_dir=output_dir,
            trial_id=episode_id,
            step_id=round_id,
            episodic_memory=episodic_memory_store,
            memory_text="",
            task_instruction=task_instruction,
            cell_size=cell_size,
        )

        memory_applied = round_id > 1 and condition in {"memory_guided_visual_prompt", "hybrid_memory_guided_visual_prompt"}
        if memory_applied:
            memory_applied_rounds += 1

        decision = policy.select_action_from_image(prepared.prompt_text, prepared.annotated_image_path)
        planned_actions, plan_valid = parse_planned_actions(decision.parsed_payload, decision.parsed_action, max_plan_actions)

        round_executed_actions: list[str] = []
        round_result = "continue"
        failure_type = ""
        failure_step_in_round = 0
        memory_update_ids: list[str] = []

        if not decision.valid_output:
            round_result = "invalid_output"
            failure_type = "invalid_output"
            last_result = "invalid_output"
        else:
            for local_step_id, action in enumerate(planned_actions, start=1):
                if len(step_rows) >= global_max_steps:
                    round_result = "timeout"
                    failure_type = "global_max_steps"
                    last_result = "timeout"
                    break

                position_before = current_position
                distance_before = scenario.distance_to_target(position_before)
                next_position, collided, collision_reason = attempt_action(position_before, action, scenario)
                distance_after = scenario.distance_to_target(next_position)
                result_after_step = "continue"

                if collided:
                    collision_count += 1
                    failure_type = collision_reason
                    failure_step_in_round = local_step_id
                    result_after_step = "collision"
                    signature = (position_before, action, collision_reason)
                    if previous_failure_signature == signature:
                        failure_repeated_count += 1
                    previous_failure_signature = signature

                    if collision_handling == "stay":
                        current_position = position_before
                        distance_after = distance_before
                    elif collision_handling == "rollback":
                        current_position = previous_safe_position
                        distance_after = scenario.distance_to_target(current_position)
                    elif collision_handling == "stop_and_replan":
                        current_position = position_before
                        distance_after = distance_before
                        round_executed_actions.append("stop")
                    else:
                        current_position = position_before
                        distance_after = distance_before

                    round_result = "collision"
                else:
                    current_position = next_position
                    previous_safe_position = current_position
                    if previous_failure_signature is not None and action in {"left", "right", "forward"}:
                        avoided_previous_failure_count += 1
                        previous_failure_signature = None
                    if scenario.is_success_position(current_position):
                        result_after_step = "success"
                        round_result = "success"
                        last_result = "success"
                    else:
                        result_after_step = "continue"

                round_executed_actions.append(action)

                global_step_id = len(step_rows) + 1
                step_rows.append(
                    ContinuousStepRecord(
                        episode_id=episode_id,
                        decision_round_id=round_id,
                        step_id=local_step_id,
                        global_step_id=global_step_id,
                        position_before=position_before,
                        planned_action=action,
                        executed_action=action,
                        position_after=current_position,
                        result_after_step=result_after_step,
                        collision=collided,
                        failure_type=failure_type if collided else "",
                        distance_before=distance_before,
                        distance_after=distance_after,
                        used_previous_memory=memory_applied,
                    )
                )

                memory_id = f"episode_{episode_id:03d}_round_{round_id:03d}_step_{local_step_id:03d}"
                mem = build_episodic_memory_record(
                    memory_id=memory_id,
                    map_id=scenario.map_id,
                    current_position=position_before,
                    target_position=scenario.target,
                    obstacle_positions=scenario.obstacles,
                    action=action,
                    result=result_after_step,
                    effect=compute_step_effect(
                        result_after_step=result_after_step,
                        distance_before=distance_before,
                        distance_after=distance_after,
                    ),
                    distance_before=distance_before,
                    distance_after=distance_after,
                )
                episodic_records.append(mem)
                episodic_memory_store.append(mem)
                memory_update_ids.append(memory_id)

                if round_result == "success":
                    break
                if collided:
                    if collision_handling == "stop_and_replan":
                        break
                    if collision_handling in {"stay", "rollback"}:
                        break

            if round_result == "continue" and len(step_rows) >= global_max_steps:
                round_result = "timeout"
                failure_type = "global_max_steps"
                last_result = "timeout"

        decision_rows.append(
            DecisionRoundRecord(
                episode_id=episode_id,
                decision_round_id=round_id,
                condition=condition,
                memory_applied=memory_applied,
                current_position=current_position,
                target_position=scenario.target,
                retrieved_memory_ids=prepared.retrieved_memory_ids,
                retrieved_memory_count=len(prepared.retrieved_memory_ids),
                annotation_types=tuple(annotation.type for annotation in prepared.annotations),
                raw_image_path=prepared.raw_image_path,
                annotated_image_path=prepared.annotated_image_path,
                vlm_output=decision.llm_output,
                planned_actions=planned_actions,
                plan_valid=plan_valid,
                plan_length=len(planned_actions),
                executed_actions=tuple(round_executed_actions),
                round_result=round_result,
                failure_type=failure_type,
                failure_step_in_round=failure_step_in_round,
                memory_update_ids=tuple(memory_update_ids),
                latency_vlm_sec=decision.latency_sec,
                latency_image_annotation_sec=prepared.annotation_latency_sec,
                latency_memory_retrieval_sec=prepared.memory_retrieval_latency_sec,
            )
        )

        if round_result == "success":
            last_result = "success"
            break
        if round_result == "invalid_output":
            break
        if round_result == "timeout":
            break

    if last_result != "success" and len(step_rows) >= global_max_steps:
        last_result = "timeout"

    episode_record = ContinuousEpisodeRecord(
        episode_id=episode_id,
        episode_mode="continuous_task",
        scenario=scenario.map_id,
        condition=condition,
        model_name=policy.model_name,
        result=last_result,
        success=last_result == "success",
        collision_count=collision_count,
        timeout=last_result == "timeout",
        invalid_output=last_result == "invalid_output",
        decision_rounds_used=len(decision_rows),
        global_steps_taken=len(step_rows),
        final_position=current_position,
        target_position=scenario.target,
        start_position=start_position if start_position is not None else scenario.start,
        memory_updates_count=len(episodic_records),
        memory_applied_rounds=memory_applied_rounds,
        failure_repeated_count=failure_repeated_count,
        avoided_previous_failure_count=avoided_previous_failure_count,
        latency_total_sec=time.perf_counter() - latency_total_start,
    )
    return episode_record, decision_rows, step_rows, episodic_records


def run_visual_experiment_continuous(
    *,
    scenario: GridScenario,
    policy: OllamaVLMActionPolicy,
    output_dir: Path,
    condition: str,
    episodes: int,
    max_decision_rounds: int,
    global_max_steps: int,
    max_plan_actions: int,
    collision_handling: str,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    cell_size: int = 128,
) -> tuple[list[ContinuousEpisodeRecord], list[DecisionRoundRecord], list[ContinuousStepRecord]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_rows: list[ContinuousEpisodeRecord] = []
    decision_rows: list[DecisionRoundRecord] = []
    step_rows: list[ContinuousStepRecord] = []

    current_start = scenario.start
    for episode_id in range(1, episodes + 1):
        episode_record, round_rows, per_step_rows, _ = run_visual_episode_continuous(
            scenario=scenario,
            policy=policy,
            episode_id=episode_id,
            output_dir=output_dir,
            condition=condition,
            task_instruction=task_instruction,
            cell_size=cell_size,
            max_decision_rounds=max_decision_rounds,
            global_max_steps=global_max_steps,
            max_plan_actions=max_plan_actions,
            collision_handling=collision_handling,
            start_position=current_start,
        )
        episode_rows.append(episode_record)
        decision_rows.extend(round_rows)
        step_rows.extend(per_step_rows)
        current_start = episode_record.final_position

    return episode_rows, decision_rows, step_rows


def default_memory_strategy() -> MemoryStrategy:
    return RawAppendMemory()


def write_experiment_outputs(
    trial_outcomes: list[TrialOutcome],
    summary_path: Path,
    step_path: Path,
    metadata_path: Path,
) -> None:
    summary_rows = [outcome.trial_record.to_row() for outcome in trial_outcomes]
    step_rows = [record.to_row() for outcome in trial_outcomes for record in outcome.step_records]
    if summary_rows:
        save_csv(summary_path, summary_rows)
    if step_rows:
        save_csv(step_path, step_rows)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(
            {
                "trial_count": len(trial_outcomes),
                "memory_entries": [outcome.memory_entry.raw_text for outcome in trial_outcomes],
                "episodic_memory": [
                    record.to_dict()
                    for outcome in trial_outcomes
                    for record in outcome.episodic_records
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def resolve_output_paths(out: Path) -> tuple[Path, Path, Path]:
    if out.suffix == ".csv":
        summary_path = out
        step_path = out.with_name(f"{out.stem}_steps.csv")
        metadata_path = out.with_name(f"{out.stem}_metadata.json")
    else:
        summary_path = out / "trial_summary.csv"
        step_path = out / "step_log.csv"
        metadata_path = out / "metadata.json"
    return summary_path, step_path, metadata_path


def run_experiment(
    scenario: GridScenario,
    policy: ActionPolicy,
    num_trials: int,
    output_dir: Path,
    memory_strategy: MemoryStrategy | None = None,
    save_prompts: bool = False,
) -> list[TrialOutcome]:
    strategy = memory_strategy or default_memory_strategy()
    outcomes: list[TrialOutcome] = []
    for trial_id in range(1, num_trials + 1):
        outcome = run_trial_with_memory_strategy(
            scenario=scenario,
            policy=policy,
            trial_id=trial_id,
            memory_strategy=strategy,
            save_prompts=save_prompts,
        )
        outcomes.append(outcome)
        strategy.record_trial(outcome.memory_entry)
    write_experiment_outputs(outcomes, output_dir / "trial_summary.csv", output_dir / "step_log.csv", output_dir / "metadata.json")
    return outcomes


def run_visual_experiment(
    *,
    scenario: GridScenario,
    policy: OllamaVLMActionPolicy,
    num_trials: int,
    output_dir: Path,
    condition: str,
    save_prompts: bool = False,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    cell_size: int = 128,
    write_outputs: bool = True,
    apply_memory_from_trial: int = 2,
    selection_mode: str = "action",
) -> list[TrialOutcome]:
    raw_memory_strategy = RawAppendMemory()
    summary_memory_strategy = ShortNaturalSummaryMemory()
    episodic_memory_store = HeuristicEpisodicMemoryStore()
    trial_memories: list[TrialMemoryRecord] = []
    outcomes: list[TrialOutcome] = []
    for trial_id in range(1, num_trials + 1):
        outcome = run_visual_trial(
            scenario=scenario,
            policy=policy,
            trial_id=trial_id,
            condition=condition,
            output_dir=output_dir,
            raw_memory_strategy=raw_memory_strategy,
            summary_memory_strategy=summary_memory_strategy,
            episodic_memory_store=episodic_memory_store,
            save_prompts=save_prompts,
            task_instruction=task_instruction,
            cell_size=cell_size,
            apply_memory_from_trial=apply_memory_from_trial,
            selection_mode=selection_mode,
            trial_memories=trial_memories,
        )
        outcomes.append(outcome)
        raw_memory_strategy.record_trial(outcome.memory_entry)
        summary_memory_strategy.record_trial(outcome.memory_entry)
        if outcome.trial_memory_record is not None:
            trial_memories.append(outcome.trial_memory_record)
    if write_outputs:
        summary_path, step_path, metadata_path = resolve_output_paths(output_dir)
        write_experiment_outputs(outcomes, summary_path, step_path, metadata_path)
    return outcomes


def collect_summary_rows(input_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for summary_path in sorted(input_dir.glob("*.csv")):
        if summary_path.name.endswith("_steps.csv"):
            continue
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        default_summary = input_dir / "trial_summary.csv"
        if default_summary.exists():
            with default_summary.open("r", encoding="utf-8", newline="") as handle:
                rows.extend(csv.DictReader(handle))
    return rows


def build_condition_metrics(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("condition") or row.get("memory_strategy") or "unknown"].append(row)

    metrics: dict[str, dict[str, float]] = {}
    for condition, condition_rows in grouped.items():
        count = len(condition_rows)
        success = sum(row.get("result") == "success" for row in condition_rows)
        collision = sum(row.get("result") == "collision" for row in condition_rows)
        timeout = sum(row.get("result") == "timeout" for row in condition_rows)
        invalid = sum(row.get("result") == "invalid_output" for row in condition_rows)
        metrics[condition] = {
            "success_rate": success / count if count else 0.0,
            "collision_rate": collision / count if count else 0.0,
            "timeout_rate": timeout / count if count else 0.0,
            "invalid_output_rate": invalid / count if count else 0.0,
            "mean_steps": _mean_float(condition_rows, "steps_taken"),
            "mean_latency_sec": _mean_float(condition_rows, "latency_sec_total"),
            "mean_vlm_latency_sec": _mean_float(condition_rows, "vlm_latency_sec_total"),
            "mean_memory_retrieval_latency_sec": _mean_float(condition_rows, "memory_retrieval_latency_sec"),
            "mean_prompt_length": _mean_float(condition_rows, "prompt_length_chars"),
            "mean_retrieved_memory_count": _mean_float(condition_rows, "retrieved_memory_count"),
            "mean_action_correct_rate": _mean_float(condition_rows, "action_correct_rate"),
            "episode_success_rate": _mean_float(condition_rows, "success"),
            "mean_decision_rounds_to_success": _mean_float(condition_rows, "decision_rounds_used"),
            "mean_global_steps_to_success": _mean_float(condition_rows, "global_steps_taken"),
            "collision_count_mean": _mean_float(condition_rows, "collision_count"),
            "repeated_failure_rate": _mean_float(condition_rows, "failure_repeated_count"),
            "recovery_success_rate": _mean_float(condition_rows, "avoided_previous_failure_count"),
            "memory_applied_round_rate": _mean_float(condition_rows, "memory_applied_rounds"),
            "latency_per_decision_round": _mean_float(condition_rows, "latency_total_sec"),
            "failure_repetition_rate": _mean_float(condition_rows, "failure_repeated"),
            "avoided_previous_failure_rate": _mean_float(condition_rows, "avoided_previous_failure"),
            "memory_applied_rate": _mean_float(condition_rows, "memory_applied"),
            "collision_after_memory_rate": _mean_float([r for r in condition_rows if str(r.get("memory_applied","")) in {"True","true","1"}], "collision"),
            "success_after_failure_rate": _mean_float([r for r in condition_rows if (r.get("trial_id") not in {"", None} and str(r.get("trial_id")).isdigit() and int(r.get("trial_id")) >= 2)], "success"),
            "route_selection_valid_rate": _mean_float(condition_rows, "route_selection_valid"),
            "route_success_rate": _mean_float(condition_rows, "success"),
            "route_collision_rate": _mean_float(condition_rows, "collision"),
            "failure_route_repeated_rate": _mean_float(condition_rows, "failure_repeated"),
            "avoided_failed_route_rate": _mean_float(condition_rows, "avoided_previous_failure"),
        }
    return metrics


def _mean_float(rows: list[dict[str, str]], key: str) -> float:
    values = []
    for row in rows:
        raw = row.get(key, "")
        if raw in {"", None}:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return mean(values) if values else 0.0


def compare_conditions(metrics: dict[str, dict[str, float]], left: str, right: str) -> str:
    if left not in metrics or right not in metrics:
        return f"- {left} vs {right}: not enough data."
    left_metrics = metrics[left]
    right_metrics = metrics[right]
    if right == "memory_guided_visual_prompt" and left == "static_visual_prompt":
        if right_metrics["collision_rate"] < left_metrics["collision_rate"]:
            comment = "Memory-guided visual prompt reduced collisions versus static visual prompt, suggesting retrieved past failures helped risk avoidance."
        else:
            comment = "Static visual prompt and memory-guided visual prompt look similar, so current-image annotation alone may already capture most of the benefit."
    elif left == "memory_guided_visual_prompt" and right == "hybrid_memory_guided_visual_prompt":
        if right_metrics["success_rate"] > left_metrics["success_rate"]:
            comment = "Hybrid prompting outperformed pure memory-guided visual prompting, suggesting a short textual memory explanation still adds value."
        else:
            comment = "Hybrid prompting did not clearly exceed memory-guided visual prompting, so the visual hint itself may be carrying most of the benefit."
    else:
        comment = "This comparison highlights whether visual prompting or text memory better supports action selection under the same grid task."
    return (
        f"- {left} vs {right}: success_rate {left_metrics['success_rate']:.3f} -> {right_metrics['success_rate']:.3f}, "
        f"collision_rate {left_metrics['collision_rate']:.3f} -> {right_metrics['collision_rate']:.3f}. {comment}"
    )


def _selected_route_distribution(rows: list[dict[str, str]], condition: str) -> str:
    filtered = [row for row in rows if row.get("condition") == condition and row.get("selected_route_id")]
    if not filtered:
        return "(none)"
    counts = Counter(str(row.get("selected_route_id", "")).strip() for row in filtered if row.get("selected_route_id"))
    total = sum(counts.values()) or 1
    return ", ".join(f"{route_id}:{count / total:.2f}" for route_id, count in sorted(counts.items()))


def generate_markdown_report(metrics: dict[str, dict[str, float]], rows: list[dict[str, str]]) -> str:
    lines = ["# Visual Prompt Experiment Report", "", "## Condition Metrics", ""]
    for condition, values in sorted(metrics.items()):
        lines.append(f"### {condition}")
        for key, value in values.items():
            lines.append(f"- {key}: {value:.4f}")
        if condition in {"route_candidates", "memory_guided_route_candidates"}:
            lines.append(f"- selected_route_distribution: {_selected_route_distribution(rows, condition)}")
        lines.append("")
    lines.extend(
        [
            "## Key Comparisons",
            "",
            compare_conditions(metrics, "raw_image", "static_visual_prompt"),
            compare_conditions(metrics, "static_visual_prompt", "memory_guided_visual_prompt"),
            compare_conditions(metrics, "raw_text_memory", "memory_guided_visual_prompt"),
            compare_conditions(metrics, "summary_text_memory", "memory_guided_visual_prompt"),
            compare_conditions(metrics, "memory_guided_visual_prompt", "hybrid_memory_guided_visual_prompt"),
            compare_conditions(metrics, "route_candidates", "memory_guided_route_candidates"),
            f"- memory_guided_route_improvement: {metrics.get("memory_guided_route_candidates", {}).get("route_success_rate", 0.0) - metrics.get("route_candidates", {}).get("route_success_rate", 0.0):.3f}",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_results(input_dir: Path, out_path: Path) -> str:
    rows = collect_summary_rows(input_dir)
    metrics = build_condition_metrics(rows)
    report = generate_markdown_report(metrics, rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    return report


@dataclass
class RobotDemoLogRow:
    timestamp: str
    demo_id: str
    step_id: int
    model_name: str
    condition: str
    selection_mode: str
    robot_backend: str
    camera_backend: str
    enable_robot: bool
    speed: str
    selected_route_id: str
    selected_route_actions: str
    route_selection_valid: bool
    require_calibration: bool
    calibration_csv: str
    max_route_actions: int
    raw_image_path: str
    annotated_image_path: str
    retrieved_memory_ids: tuple[str, ...]
    retrieved_memory_count: int
    annotation_types: tuple[str, ...]
    prompt_text: str
    vlm_output: str
    parsed_action: str
    valid_output: bool
    safety_passed: bool
    executed: bool
    dry_run: bool
    execution_result: str
    operator_result: str
    operator_note: str
    latency_capture_sec: float
    latency_memory_retrieval_sec: float
    latency_image_annotation_sec: float
    latency_vlm_sec: float
    latency_execution_sec: float
    error_message: str

    def to_row(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "demo_id": self.demo_id,
            "step_id": self.step_id,
            "model_name": self.model_name,
            "condition": self.condition,
            "selection_mode": self.selection_mode,
            "robot_backend": self.robot_backend,
            "camera_backend": self.camera_backend,
            "enable_robot": self.enable_robot,
            "speed": self.speed,
            "selected_route_id": self.selected_route_id,
            "selected_route_actions": self.selected_route_actions,
            "route_selection_valid": self.route_selection_valid,
            "require_calibration": self.require_calibration,
            "calibration_csv": self.calibration_csv,
            "max_route_actions": self.max_route_actions,
            "raw_image_path": self.raw_image_path,
            "annotated_image_path": self.annotated_image_path,
            "retrieved_memory_ids": "|".join(self.retrieved_memory_ids),
            "retrieved_memory_count": self.retrieved_memory_count,
            "annotation_types": "|".join(self.annotation_types),
            "prompt_text": self.prompt_text,
            "vlm_output": self.vlm_output,
            "parsed_action": self.parsed_action,
            "valid_output": self.valid_output,
            "safety_passed": self.safety_passed,
            "executed": self.executed,
            "dry_run": self.dry_run,
            "execution_result": self.execution_result,
            "operator_result": self.operator_result,
            "operator_note": self.operator_note,
            "latency_capture_sec": self.latency_capture_sec,
            "latency_memory_retrieval_sec": self.latency_memory_retrieval_sec,
            "latency_image_annotation_sec": self.latency_image_annotation_sec,
            "latency_vlm_sec": self.latency_vlm_sec,
            "latency_execution_sec": self.latency_execution_sec,
            "error_message": self.error_message,
        }


def build_camera(camera_backend: str):
    if camera_backend == "dummy":
        return DummyCameraCapture()
    if camera_backend == "opencv":
        return OpenCVCameraCapture()
    if camera_backend == "lerobot":
        return LeRobotCameraCapture()
    raise ValueError(f"Unsupported camera backend: {camera_backend}")


def build_executor(robot_backend: str, enable_robot: bool, speed: str):
    if robot_backend == "dryrun" or not enable_robot:
        return DryRunRobotExecutor(), True
    if robot_backend == "lerobot":
        return LeRobotSOARMExecutor(enable_robot=enable_robot, speed=speed), False
    raise ValueError(f"Unsupported robot backend: {robot_backend}")


def _prompt_yes_no(prompt: str) -> bool:
    return input(prompt).strip().lower() in {"y", "yes"}


def _confirm_route_execution(route_id: str, actions: list[str], require_confirmation: bool) -> tuple[bool, str]:
    summary = summarize_selected_route(actions)
    print(f"Selected route: {route_id}")
    print(f"Action sequence: {' | '.join(actions)}")
    print(f"Action summary: {summary}")
    if not require_confirmation:
        return True, summary
    if not sys.stdin.isatty():
        return False, summary
    return _prompt_yes_no("Execute this route? [y/n] "), summary


def _collect_operator_feedback(interactive: bool) -> tuple[str, str]:
    if not interactive:
        return "", ""
    operator_result = input("Operator result: ").strip()
    operator_note = input("Operator note: ").strip()
    return operator_result, operator_note


def _estimate_pixel_displacement(before_image_path: str, after_image_path: str) -> float | None:
    try:
        from PIL import Image, ImageChops, ImageStat
        before = Image.open(before_image_path).convert("RGB")
        after = Image.open(after_image_path).convert("RGB")
    except Exception:  # noqa: BLE001
        return None
    if before.size != after.size:
        return None
    diff = ImageChops.difference(before, after).convert("L")
    return round(float(ImageStat.Stat(diff).mean[0]), 3)


def run_robot_vlm_demo(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    camera = build_camera(args.camera_backend)
    executor, dry_run = build_executor(args.robot_backend, args.enable_robot, args.speed)
    policy = OllamaVLMActionPolicy(
        model=args.model,
        endpoint=args.ollama_endpoint,
        json_mode=parse_bool_arg(args.json_mode),
    )
    scenario = DEFAULT_SCENARIOS[args.scenario]
    renderer = GridRenderer()
    summary_memory = ShortNaturalSummaryMemory()
    episodic_store = HeuristicEpisodicMemoryStore()
    rows: list[RobotDemoLogRow] = []
    demo_id = f"robot_demo_{int(time.time())}"
    require_confirmation = parse_bool_arg(args.require_confirmation)
    require_calibration = parse_bool_arg(args.require_calibration)

    capture_path = out_dir / "images" / f"{demo_id}_capture_001.png"
    capture_start = time.perf_counter()
    raw_capture = camera.capture(str(capture_path))
    capture_latency = time.perf_counter() - capture_start

    prepared = prepare_visual_step(
        renderer=renderer,
        grid_state=GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        ),
        condition=args.condition,
        output_dir=out_dir,
        trial_id=1,
        step_id=1,
        episodic_memory=episodic_store,
        memory_text=summary_memory.build_memory_text(scenario, scenario.start, 1, 1),
        task_instruction=DEFAULT_TASK_INSTRUCTION,
        cell_size=args.cell_size,
    )

    decision = policy.select_action_from_image(prepared.prompt_text, prepared.annotated_image_path or raw_capture)
    parsed_action = decision.parsed_action
    selected_route_id = ""
    selected_route_actions: list[str] = []
    route_selection_valid = True
    safety_passed = False
    safety_message = ""

    if args.selection_mode == "route":
        valid_ids = {candidate.route_id for candidate in prepared.route_candidates}
        selected_route_id, route_selection_valid, payload = parse_route_output(decision.llm_output, valid_ids)
        if route_selection_valid:
            selected_route_actions = route_id_to_action_sequence(selected_route_id, prepared.route_candidates)
            parsed_action = selected_route_actions[0] if selected_route_actions else "stop"
            decision.parsed_payload = payload
            safety_passed, safety_message = validate_route_action_sequence(selected_route_actions, args.max_route_actions)
            if safety_passed and require_calibration and args.enable_robot and args.robot_backend == "lerobot":
                safety_passed, safety_message = validate_calibration_for_actions(selected_route_actions, args.calibration_csv)
            if safety_passed:
                confirmed, _ = _confirm_route_execution(selected_route_id, selected_route_actions, require_confirmation)
                if not confirmed:
                    safety_passed = False
                    safety_message = "route execution was not confirmed"
        else:
            decision.valid_output = False
            parsed_action = "invalid"
            safety_message = "invalid route_id"
    else:
        confidence = None
        if isinstance(decision.parsed_payload.get("confidence"), (float, int)):
            confidence = float(decision.parsed_payload["confidence"])
        safety_passed, safety_message = validate_robot_command(
            action=parsed_action,
            confidence=confidence,
            min_confidence=args.min_confidence,
        )

    execution_start = time.perf_counter()
    executed = False
    execution_results: list[str] = []
    error_message = decision.error_message
    if decision.valid_output and safety_passed:
        actions_to_execute = selected_route_actions if args.selection_mode == "route" else [parsed_action]
        try:
            for action in actions_to_execute:
                execution_results.append(executor.execute(action))
            executed = True
        except Exception as exc:  # noqa: BLE001
            error_message = str(exc)
    else:
        error_message = error_message or safety_message or "invalid JSON output"
    execution_latency = time.perf_counter() - execution_start
    operator_result, operator_note = _collect_operator_feedback(require_confirmation and sys.stdin.isatty())

    row = RobotDemoLogRow(
        timestamp=datetime.now(timezone.utc).isoformat(),
        demo_id=demo_id,
        step_id=1,
        model_name=args.model,
        condition=args.condition,
        selection_mode=args.selection_mode,
        robot_backend=args.robot_backend,
        camera_backend=args.camera_backend,
        enable_robot=args.enable_robot,
        speed=args.speed,
        selected_route_id=selected_route_id,
        selected_route_actions="|".join(selected_route_actions),
        route_selection_valid=route_selection_valid,
        require_calibration=require_calibration,
        calibration_csv=args.calibration_csv,
        max_route_actions=args.max_route_actions,
        raw_image_path=prepared.raw_image_path or raw_capture,
        annotated_image_path=prepared.annotated_image_path or raw_capture,
        retrieved_memory_ids=prepared.retrieved_memory_ids,
        retrieved_memory_count=len(prepared.retrieved_memory_ids),
        annotation_types=tuple(annotation.type for annotation in prepared.annotations),
        prompt_text=decision.prompt_text if args.save_prompts else "",
        vlm_output=decision.llm_output,
        parsed_action=parsed_action,
        valid_output=decision.valid_output,
        safety_passed=safety_passed,
        executed=executed,
        dry_run=dry_run,
        execution_result="|".join(execution_results),
        operator_result=operator_result,
        operator_note=operator_note,
        latency_capture_sec=capture_latency,
        latency_memory_retrieval_sec=prepared.memory_retrieval_latency_sec,
        latency_image_annotation_sec=prepared.annotation_latency_sec,
        latency_vlm_sec=decision.latency_sec,
        latency_execution_sec=execution_latency,
        error_message=error_message,
    )
    rows.append(row)

    output_path = out_dir / "robot_vlm_demo.csv"
    save_csv(output_path, [row.to_row() for row in rows])
    return output_path


def run_robot_connection_check(args: argparse.Namespace) -> str:
    executor, dry_run = build_executor(args.robot_backend, args.enable_robot, getattr(args, "speed", "low"))
    if dry_run:
        return executor.execute("stop")
    return "Hardware executor instantiated."


def run_robot_motion_calibration(args: argparse.Namespace) -> Path:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_image_dir = out_path.parent / "calibration"
    calibration_image_dir.mkdir(parents=True, exist_ok=True)
    camera = build_camera(args.camera_backend)
    executor, dry_run = build_executor(args.robot_backend, args.enable_robot, args.speed)
    interactive = sys.stdin.isatty()
    rows: list[dict[str, Any]] = []

    for action in args.actions:
        for repeat_count in args.repeat_counts:
            stem = f"{action}_x{repeat_count}"
            before_image_path = calibration_image_dir / f"{stem}_before.png"
            after_image_path = calibration_image_dir / f"{stem}_after.png"
            camera.capture(str(before_image_path))
            error_message = ""
            try:
                for _ in range(repeat_count):
                    executor.execute(action)
            except Exception as exc:  # noqa: BLE001
                error_message = str(exc)
            camera.capture(str(after_image_path))

            operator_visible_change = ""
            operator_direction_correct = ""
            operator_safe = ""
            operator_note = ""
            if interactive:
                operator_visible_change = "true" if _prompt_yes_no("Is the motion visible in the camera image? [y/n] ") else "false"
                operator_direction_correct = "true" if _prompt_yes_no("Did it move in the intended direction? [y/n] ") else "false"
                operator_safe = "true" if _prompt_yes_no("Was the motion safe? [y/n] ") else "false"
                operator_note = input("Operator note: ").strip()

            rows.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "action": action,
                    "repeat_count": repeat_count,
                    "robot_backend": args.robot_backend,
                    "camera_backend": args.camera_backend,
                    "speed": args.speed,
                    "before_image_path": str(before_image_path),
                    "after_image_path": str(after_image_path),
                    "operator_visible_change": operator_visible_change,
                    "operator_direction_correct": operator_direction_correct,
                    "operator_safe": operator_safe,
                    "operator_note": operator_note,
                    "estimated_pixel_displacement": _estimate_pixel_displacement(str(before_image_path), str(after_image_path)),
                    "error_message": error_message,
                }
            )

    save_csv(out_path, rows)
    return out_path

def main_grid_experiment(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the original text-based local LLM grid experiment.")
    parser.add_argument("--agent", choices=("rule", "ollama"), default="rule")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--memory", choices=tuple(MEMORY_STRATEGY_BUILDERS.keys()), default="raw")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="simple_reach")
    parser.add_argument("--out", type=Path, default=Path("results/grid_experiment"))
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/generate")
    parser.add_argument("--json-mode", default="true")
    parser.add_argument("--recent-k", type=int, default=5)
    parser.add_argument("--retrieval-k", type=int, default=4)
    parser.add_argument("--save-prompts", default="false")
    args = parser.parse_args(argv)

    scenario = DEFAULT_SCENARIOS[args.scenario]
    if args.agent == "rule":
        policy: ActionPolicy = RuleBasedPolicy()
    else:
        policy = OllamaActionPolicy(
            model=args.model,
            base_url=args.ollama_endpoint,
            json_mode=parse_bool_arg(args.json_mode),
        )
    memory_strategy = MEMORY_STRATEGY_BUILDERS[args.memory](args)
    output_dir = args.out if args.out.suffix == "" else args.out.parent / args.out.stem
    run_experiment(
        scenario=scenario,
        policy=policy,
        num_trials=args.trials,
        output_dir=output_dir,
        memory_strategy=memory_strategy,
        save_prompts=parse_bool_arg(args.save_prompts),
    )
    return 0


def main_vlm_grid_experiment(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the VLM grid experiment with visual prompting conditions.")
    parser.add_argument("--agent", choices=("vlm",), default="vlm")
    parser.add_argument("--model", default="qwen2.5vl")
    parser.add_argument("--condition", choices=VISUAL_CONDITIONS, default="raw_image")
    parser.add_argument("--selection-mode", choices=("action", "route"), default="route")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--apply-memory-from-trial", type=int, default=2)
    parser.add_argument("--episode-mode", choices=("reset_trial", "continuous_task"), default="reset_trial")
    parser.add_argument("--decision-mode", choices=("step_level", "trial_level"), default="trial_level")
    parser.add_argument("--max-decision-rounds", type=int, default=5)
    parser.add_argument("--global-max-steps", type=int, default=30)
    parser.add_argument("--max-plan-actions", type=int, default=6)
    parser.add_argument("--collision-handling", choices=("stay", "rollback", "stop_and_replan"), default="stop_and_replan")
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="simple_reach")
    parser.add_argument("--out", type=Path, default=Path("results/vlm_grid_experiment.csv"))
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--json-mode", default="true")
    parser.add_argument("--save-prompts", default="false")
    parser.add_argument("--task-instruction", default=DEFAULT_TASK_INSTRUCTION)
    parser.add_argument("--cell-size", type=int, default=128)
    args = parser.parse_args(argv)

    summary_path, step_path, metadata_path = resolve_output_paths(args.out)
    output_dir = summary_path.parent if args.out.suffix == ".csv" else args.out
    policy = OllamaVLMActionPolicy(
        model=args.model,
        endpoint=args.ollama_endpoint,
        json_mode=parse_bool_arg(args.json_mode),
    )

    scenario = DEFAULT_SCENARIOS[args.scenario]
    if args.max_steps is not None:
        scenario = GridScenario(
            width=scenario.width,
            height=scenario.height,
            start=scenario.start,
            target=scenario.target,
            obstacles=scenario.obstacles,
            max_steps=args.max_steps,
            name=scenario.name,
            touch_radius=scenario.touch_radius,
            map_id=scenario.map_id,
        )

    if args.episode_mode == "continuous_task":
        episode_rows, decision_rows, step_rows = run_visual_experiment_continuous(
            scenario=scenario,
            policy=policy,
            output_dir=output_dir,
            condition=args.condition,
            episodes=args.trials,
            max_decision_rounds=args.max_decision_rounds,
            global_max_steps=args.global_max_steps,
            max_plan_actions=args.max_plan_actions,
            collision_handling=args.collision_handling,
            task_instruction=args.task_instruction,
            cell_size=args.cell_size,
        )
        save_csv(summary_path, [row.to_row() for row in episode_rows])
        decision_path = summary_path.with_name(f"{summary_path.stem}_decision_rounds.csv")
        save_csv(decision_path, [row.to_row() for row in decision_rows])
        save_csv(step_path, [row.to_row() for row in step_rows])
        metadata_path.write_text(
            json.dumps(
                {
                    "episode_mode": args.episode_mode,
                    "decision_mode": args.decision_mode,
                    "collision_handling": args.collision_handling,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        outcomes = run_visual_experiment(
            scenario=scenario,
            policy=policy,
            num_trials=args.trials,
            output_dir=output_dir,
            condition=args.condition,
            save_prompts=parse_bool_arg(args.save_prompts),
            task_instruction=args.task_instruction,
            cell_size=args.cell_size,
            write_outputs=False,
            apply_memory_from_trial=args.apply_memory_from_trial,
            selection_mode=args.selection_mode,
        )
        write_experiment_outputs(outcomes, summary_path, step_path, metadata_path)
    return 0


def main_visual_prompt_experiment(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a batch of VLM visual prompt experiments.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--conditions", nargs="+", choices=VISUAL_CONDITIONS, required=True)
    parser.add_argument("--selection-mode", choices=("action", "route"), default="route")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--apply-memory-from-trial", type=int, default=2)
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="simple_reach")
    parser.add_argument("--out-dir", type=Path, default=Path("results/visual_prompt_experiment"))
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--json-mode", default="true")
    parser.add_argument("--save-prompts", default="false")
    parser.add_argument("--cell-size", type=int, default=128)
    args = parser.parse_args(argv)

    for model in args.models:
        for condition in args.conditions:
            output_path = args.out_dir / f"{model.replace(':', '_')}_{condition}.csv"
            main_vlm_grid_experiment(
                [
                    "--model",
                    model,
                    "--condition",
                    condition,
                    "--selection-mode",
                    args.selection_mode,
                    "--trials",
                    str(args.trials),
                    "--scenario",
                    args.scenario,
                    "--out",
                    str(output_path),
                    "--ollama-endpoint",
                    args.ollama_endpoint,
                    "--json-mode",
                    str(args.json_mode),
                    "--save-prompts",
                    str(args.save_prompts),
                    "--cell-size",
                    str(args.cell_size),
                    "--apply-memory-from-trial",
                    str(args.apply_memory_from_trial),
                ] + (["--max-steps", str(args.max_steps)] if args.max_steps is not None else [])
            )
    return 0


def main_generate_grid_images(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate raw and annotated grid images for inspection.")
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="simple_reach")
    parser.add_argument("--out-dir", type=Path, default=Path("results/grid_images"))
    parser.add_argument("--cell-size", type=int, default=128)
    args = parser.parse_args(argv)
    scenario = DEFAULT_SCENARIOS[args.scenario]
    renderer = GridRenderer()
    memory_store = HeuristicEpisodicMemoryStore()
    for condition in ("raw_image", "static_visual_prompt", "memory_guided_visual_prompt"):
        prepare_visual_step(
            renderer=renderer,
            grid_state=GridRenderState(
                width=scenario.width,
                height=scenario.height,
                current_position=scenario.start,
                target_position=scenario.target,
                obstacle_positions=scenario.obstacles,
                map_id=scenario.map_id,
            ),
            condition=condition,
            output_dir=args.out_dir,
            trial_id=1,
            step_id=1,
            episodic_memory=memory_store,
            memory_text="",
            cell_size=args.cell_size,
        )
    return 0


def main_analyze_results(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aggregate experiment CSVs and write a Markdown report.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    analyze_results(args.input_dir, args.out)
    return 0


def main_robot_vlm_demo(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the dry-run-first robot VLM demo scaffold.")
    parser.add_argument("--model", default="qwen2.5vl")
    parser.add_argument("--condition", choices=VISUAL_CONDITIONS, default="memory_guided_route_candidates")
    parser.add_argument("--selection-mode", choices=("action", "route"), default="route")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--camera-backend", choices=("dummy", "opencv", "lerobot"), default="dummy")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--speed", default="low")
    parser.add_argument("--max-actions", type=int, default=5)
    parser.add_argument("--max-route-actions", type=int, default=5)
    parser.add_argument("--require-confirmation", default="false")
    parser.add_argument("--require-calibration", default="false")
    parser.add_argument("--calibration-csv", default="results/robot_motion_calibration.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("results/robot_vlm_demo"))
    parser.add_argument("--scenario", choices=tuple(DEFAULT_SCENARIOS.keys()), default="memory_detour_5x5")
    parser.add_argument("--ollama-endpoint", default="http://localhost:11434/api/chat")
    parser.add_argument("--json-mode", default="true")
    parser.add_argument("--save-prompts", action="store_true")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--cell-size", type=int, default=128)
    args = parser.parse_args(argv)
    run_robot_vlm_demo(args)
    return 0


def main_test_robot_connection(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check dry-run or hardware robot executor availability.")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--speed", default="low")
    args = parser.parse_args(argv)
    if args.dry_run:
        args.enable_robot = False
        args.robot_backend = "dryrun"
    print(run_robot_connection_check(args))
    return 0


def main_calibrate_robot_motions(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exercise fixed action primitives in dry-run or scaffolded hardware mode.")
    parser.add_argument("--robot-backend", choices=("dryrun", "lerobot"), default="dryrun")
    parser.add_argument("--camera-backend", choices=("dummy", "opencv", "lerobot"), default="dummy")
    parser.add_argument("--enable-robot", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--speed", default="low")
    parser.add_argument("--actions", nargs="+", default=list(ALLOWED_ACTIONS))
    parser.add_argument("--repeat-counts", nargs="+", type=int, default=[1])
    parser.add_argument("--out", default="results/robot_motion_calibration.csv")
    args = parser.parse_args(argv)
    if args.dry_run:
        args.enable_robot = False
        args.robot_backend = "dryrun"
    run_robot_motion_calibration(args)
    return 0


__all__ = [
    "ActionDecision",
    "ActionPolicy",
    "GridScenario",
    "KeywordStatsMemory",
    "NoMemory",
    "OllamaActionPolicy",
    "OllamaVLMActionPolicy",
    "RawAppendMemory",
    "RecentKMemory",
    "RuleBasedPolicy",
    "ShortNaturalSummaryMemory",
    "SimpleRetrievalMemory",
    "TooShortSummaryMemory",
    "compute_oracle_actions",
    "main_analyze_results",
    "main_calibrate_robot_motions",
    "main_generate_grid_images",
    "main_grid_experiment",
    "main_robot_vlm_demo",
    "main_test_robot_connection",
    "main_visual_prompt_experiment",
    "main_vlm_grid_experiment",
    "parse_action_output",
    "run_experiment",
    "run_trial",
    "run_visual_experiment",
    "run_visual_experiment_continuous",
]

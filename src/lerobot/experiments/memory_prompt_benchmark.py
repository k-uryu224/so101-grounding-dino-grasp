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

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any, Protocol

import requests
import torch

from lerobot.utils.import_utils import _transformers_available, require_package

if TYPE_CHECKING or _transformers_available:
    from transformers import AutoModelForCausalLM, AutoTokenizer
else:
    AutoModelForCausalLM = None
    AutoTokenizer = None


ACTIONS = ("LEFT", "RIGHT", "INSPECT", "DONE")
DEFAULT_STATIONS = ("HOME", "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO")
DIAGNOSTIC_NOTES = (
    "Diagnostic note: rail vibration nominal.",
    "Diagnostic note: gripper current nominal.",
    "Diagnostic note: camera heartbeat received.",
    "Diagnostic note: bus latency within expected bounds.",
    "Diagnostic note: motor temperature stable.",
)


@dataclass
class MemoryPromptBenchmarkConfig:
    """Configuration for the lightweight memory-prompt benchmark."""

    policy_type: str = "local_llm"
    model_path: str = ""
    model_name: str = ""
    output_dir: str = "outputs/memory_prompt_benchmark"
    episodes: int = 12
    max_steps: int = 24
    route_length: int = 1
    station_count: int = 5
    seed: int = 0
    task_variant: str = "single_target_return"
    task_style: str = "natural"
    include_structured_progress: bool = True
    history_mode: str = "full"
    history_window: int = 8
    prompt_noise_lines: int = 0
    per_step_noise_lines: int = 1
    local_files_only: bool = True
    device: str = "cpu"
    temperature: float = 0.0
    max_new_tokens: int = 24
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_s: float = 60.0
    ollama_keep_alive: str = "5m"
    stagnation_patience: int = 0
    show_progress: bool = True
    print_prompts: bool = False

    def validate(self) -> None:
        if self.policy_type not in {"local_llm", "ollama", "oracle"}:
            raise ValueError(f"Unsupported policy_type: {self.policy_type}")
        if self.task_variant not in {"single_target_return", "multi_target_route"}:
            raise ValueError(f"Unsupported task_variant: {self.task_variant}")
        if self.task_style not in {"natural", "symbolic"}:
            raise ValueError(f"Unsupported task_style: {self.task_style}")
        if self.history_mode not in {"full", "recent", "summary"}:
            raise ValueError(f"Unsupported history_mode: {self.history_mode}")
        if self.station_count < 2:
            raise ValueError("station_count must be at least 2")
        if self.station_count > len(DEFAULT_STATIONS):
            raise ValueError(f"station_count must be <= {len(DEFAULT_STATIONS)}")
        if self.route_length < 1:
            raise ValueError("route_length must be at least 1")
        if self.route_length >= self.station_count:
            raise ValueError("route_length must be smaller than station_count")
        if self.max_steps < self.route_length + 2:
            raise ValueError("max_steps is too small for the route length")
        if self.history_window < 1:
            raise ValueError("history_window must be at least 1")
        if self.policy_type == "local_llm" and not self.model_path:
            raise ValueError("model_path is required when policy_type=local_llm")
        if self.policy_type == "ollama" and not self.model_name:
            raise ValueError("model_name is required when policy_type=ollama")
        if self.stagnation_patience < 0:
            raise ValueError("stagnation_patience must be >= 0")


@dataclass
class RailMission:
    stations: tuple[str, ...]
    route: tuple[str, ...]
    instruction: str
    symbolic_instruction: str


@dataclass
class RailObservation:
    station: str
    last_event: str
    step_index: int
    left_station: str | None
    right_station: str | None


@dataclass
class RailStepResult:
    observation: RailObservation
    reward: float
    done: bool
    success: bool
    info: dict[str, Any]


@dataclass
class StepLog:
    step_index: int
    station: str
    action: str
    event: str
    prompt_chars: int
    prompt_tokens: int
    decision_latency_s: float
    completed_targets: int
    valid_action: bool


class RailMemoryEnv:
    """Tiny 1-D rail robot environment where task progress lives in prompt memory."""

    def __init__(self, mission: RailMission, max_steps: int):
        self.mission = mission
        self.max_steps = max_steps
        self.reset()

    def reset(self) -> RailObservation:
        self.position = 0
        self.completed_targets = 0
        self.step_index = 0
        self.done = False
        self.success = False
        self.last_event = "episode_reset"
        return self.observe()

    def observe(self) -> RailObservation:
        left_station = self.mission.stations[self.position - 1] if self.position > 0 else None
        right_station = (
            self.mission.stations[self.position + 1] if self.position < len(self.mission.stations) - 1 else None
        )
        return RailObservation(
            station=self.mission.stations[self.position],
            last_event=self.last_event,
            step_index=self.step_index,
            left_station=left_station,
            right_station=right_station,
        )

    @property
    def current_target(self) -> str | None:
        if self.completed_targets >= len(self.mission.route):
            return None
        return self.mission.route[self.completed_targets]

    def step(self, action: str) -> RailStepResult:
        if self.done:
            raise RuntimeError("Environment already finished")

        self.step_index += 1
        reward = -0.01
        success = False

        if action == "LEFT":
            if self.position == 0:
                self.last_event = "bumped_left_edge"
            else:
                self.position -= 1
                self.last_event = f"moved_left_to_{self.mission.stations[self.position]}"
        elif action == "RIGHT":
            if self.position == len(self.mission.stations) - 1:
                self.last_event = "bumped_right_edge"
            else:
                self.position += 1
                self.last_event = f"moved_right_to_{self.mission.stations[self.position]}"
        elif action == "INSPECT":
            target = self.current_target
            current_station = self.mission.stations[self.position]
            if target is not None and current_station == target:
                self.completed_targets += 1
                reward = 1.0
                self.last_event = f"inspection_complete_at_{current_station}"
            else:
                reward = -0.5
                self.last_event = f"wrong_inspection_at_{current_station}"
        elif action == "DONE":
            current_station = self.mission.stations[self.position]
            if self.current_target is None and current_station == "HOME":
                reward = 2.0
                success = True
                self.done = True
                self.success = True
                self.last_event = "mission_complete"
            else:
                reward = -1.0
                self.done = True
                self.last_event = "premature_done"
        else:
            reward = -1.0
            self.done = True
            self.last_event = f"invalid_action_{action}"

        if not self.done and self.step_index >= self.max_steps:
            self.done = True
            self.last_event = "timeout"

        observation = self.observe()
        info = {
            "target_progress": self.completed_targets,
            "remaining_targets": list(self.mission.route[self.completed_targets :]),
            "current_target": self.current_target,
        }
        return RailStepResult(
            observation=observation,
            reward=reward,
            done=self.done,
            success=success,
            info=info,
        )


@dataclass
class PromptMemory:
    history_mode: str
    history_window: int
    prompt_noise_lines: int
    per_step_noise_lines: int
    rng: Random
    summary_notes: list[str] = field(default_factory=list)
    history_lines: list[str] = field(default_factory=list)

    def initial_notes(self) -> list[str]:
        notes = []
        for index in range(self.prompt_noise_lines):
            note = DIAGNOSTIC_NOTES[index % len(DIAGNOSTIC_NOTES)]
            notes.append(f"Boot log {index + 1:02d}: {note}")
        return notes

    def remember(self, step_log: StepLog) -> None:
        self.history_lines.append(
            f"Step {step_log.step_index:02d}: station={step_log.station}; action={step_log.action}; event={step_log.event}"
        )
        for offset in range(self.per_step_noise_lines):
            note = self.rng.choice(DIAGNOSTIC_NOTES)
            self.history_lines.append(f"Step {step_log.step_index:02d} note {offset + 1}: {note}")
        if step_log.event.startswith("inspection_complete_at_"):
            station = step_log.event.removeprefix("inspection_complete_at_")
            self.summary_notes.append(f"Inspection already completed at {station}.")

    def render(self) -> str:
        lines = self.initial_notes()
        if self.history_mode == "full":
            lines.extend(self.history_lines)
        elif self.history_mode == "recent":
            lines.extend(self.history_lines[-self.history_window :])
        elif self.history_mode == "summary":
            lines.extend(self.summary_notes[-self.history_window :])
            lines.extend(self.history_lines[-self.history_window :])
        if not lines:
            return "No memory entries yet."
        return "\n".join(lines)


class ActionPolicy(Protocol):
    def reset(self, mission: RailMission) -> None: ...

    def select_action(
        self,
        prompt: str,
        observation: RailObservation,
        env: RailMemoryEnv,
    ) -> str: ...

    last_prompt_tokens: int | None


class OracleRailPolicy:
    """Deterministic policy used to validate the benchmark harness."""

    last_prompt_tokens: int | None = None

    def reset(self, mission: RailMission) -> None:
        self.mission = mission
        self.last_prompt_tokens = None

    def select_action(self, prompt: str, observation: RailObservation, env: RailMemoryEnv) -> str:
        target = env.current_target or "HOME"
        current_index = env.mission.stations.index(observation.station)
        target_index = env.mission.stations.index(target)
        if env.current_target is None and observation.station == "HOME":
            return "DONE"
        if current_index < target_index:
            return "RIGHT"
        if current_index > target_index:
            return "LEFT"
        if env.current_target is None:
            return "LEFT" if current_index > 0 else "DONE"
        return "INSPECT"


class LocalLlmRailPolicy:
    """Thin wrapper around a local causal LLM for discrete action selection."""

    def __init__(self, config: MemoryPromptBenchmarkConfig):
        require_package("transformers", "transformers-dep")
        if AutoTokenizer is None or AutoModelForCausalLM is None:
            raise ImportError("transformers is required for LocalLlmRailPolicy")

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path,
            local_files_only=config.local_files_only,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float32
        if config.device.startswith("cuda") and torch.cuda.is_available():
            dtype = torch.bfloat16

        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            local_files_only=config.local_files_only,
            torch_dtype=dtype,
        )
        self.device = torch.device(config.device)
        self.last_prompt_tokens: int | None = None
        self.model.to(self.device)
        self.model.eval()

    def reset(self, mission: RailMission) -> None:
        self.mission = mission
        self.last_prompt_tokens = None

    def select_action(self, prompt: str, observation: RailObservation, env: RailMemoryEnv) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        self.last_prompt_tokens = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                do_sample=self.config.temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = generated[0, inputs["input_ids"].shape[1] :]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return extract_action(raw_text)


class OllamaRailPolicy:
    """HTTP client policy wrapper for local inference through Ollama."""

    def __init__(self, config: MemoryPromptBenchmarkConfig):
        self.config = config
        self.base_url = config.ollama_base_url.rstrip("/")
        self.generate_url = f"{self.base_url}/api/generate"
        self.last_prompt_tokens: int | None = None

    def reset(self, mission: RailMission) -> None:
        self.mission = mission
        self.last_prompt_tokens = None

    def select_action(self, prompt: str, observation: RailObservation, env: RailMemoryEnv) -> str:
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.config.ollama_keep_alive,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_new_tokens,
            },
        }
        try:
            response = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.config.ollama_timeout_s,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise RuntimeError(
                "Failed to query Ollama. Ensure `ollama serve` is running and the model is available locally."
            ) from error

        body = response.json()
        self.last_prompt_tokens = body.get("prompt_eval_count")
        raw_text = str(body.get("response", "")).strip()
        return extract_action(raw_text)


def extract_action(text: str) -> str:
    match = re.search(r"\b(LEFT|RIGHT|INSPECT|DONE)\b", text.upper())
    if match:
        return match.group(1)
    return "DONE"


def estimate_prompt_tokens(prompt: str, policy: ActionPolicy) -> int:
    cached_prompt_tokens = getattr(policy, "last_prompt_tokens", None)
    if cached_prompt_tokens is not None:
        return int(cached_prompt_tokens)
    tokenizer = getattr(policy, "tokenizer", None)
    if tokenizer is not None:
        return int(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]))
    return len(prompt.split())


def build_prompt(
    mission: RailMission,
    task_style: str,
    memory: PromptMemory,
    observation: RailObservation,
    env: RailMemoryEnv,
    include_structured_progress: bool,
) -> str:
    instruction = mission.instruction if task_style == "natural" else mission.symbolic_instruction
    memory_text = memory.render()
    transition_hint = build_transition_hint(mission.stations)
    progress_text = ""
    if include_structured_progress:
        progress_text = (
            "Structured progress:\n"
            f"completed_targets={env.completed_targets}\n"
            f"remaining_targets={list(mission.route[env.completed_targets:])}\n"
            f"current_target={env.current_target}\n"
        )
    return (
        "You are controlling a simple rail robot.\n"
        "Return exactly one action token from this set: LEFT, RIGHT, INSPECT, DONE.\n"
        "Never explain your answer.\n"
        "Rail transitions:\n"
        f"{transition_hint}\n"
        f"Mission:\n{instruction}\n"
        "Current observation:\n"
        f"station={observation.station}\n"
        f"last_event={observation.last_event}\n"
        f"left_station={observation.left_station}\n"
        f"right_station={observation.right_station}\n"
        f"{progress_text}"
        f"Memory log:\n{memory_text}\n"
        "Action:"
    )


def build_natural_instruction(route: tuple[str, ...]) -> str:
    if len(route) == 1:
        station = route[0]
        return (
            "Operate carefully on the rail. Start from HOME. "
            f"Visit {station}, inspect the marker there, then return to HOME and reply with DONE. "
            "You may move only one station left or right at a time."
        )
    phases = [f"visit {station} and inspect the marker there" for station in route]
    joined = ", then ".join(phases)
    return (
        "Operate carefully on the rail. Start from HOME. "
        f"{joined}. After every inspection is complete, return to HOME and reply with DONE. "
        "You may move only one station left or right at a time, and the order must be preserved exactly."
    )


def build_symbolic_instruction(route: tuple[str, ...]) -> str:
    segments = ["HOME"] + [f"{station}:INSPECT" for station in route] + ["HOME:DONE"]
    return " > ".join(segments)


def build_transition_hint(stations: tuple[str, ...]) -> str:
    parts = []
    for index, station in enumerate(stations):
        left_station = stations[index - 1] if index > 0 else "WALL"
        right_station = stations[index + 1] if index < len(stations) - 1 else "WALL"
        parts.append(f"{station}: LEFT->{left_station}, RIGHT->{right_station}")
    return " | ".join(parts)


def make_mission(config: MemoryPromptBenchmarkConfig, rng: Random) -> RailMission:
    stations = DEFAULT_STATIONS[: config.station_count]
    route_pool = list(stations[1:])
    rng.shuffle(route_pool)
    route_length = 1 if config.task_variant == "single_target_return" else config.route_length
    route = tuple(route_pool[:route_length])
    return RailMission(
        stations=stations,
        route=route,
        instruction=build_natural_instruction(route),
        symbolic_instruction=build_symbolic_instruction(route),
    )


def make_policy(config: MemoryPromptBenchmarkConfig) -> ActionPolicy:
    if config.policy_type == "oracle":
        return OracleRailPolicy()
    if config.policy_type == "ollama":
        return OllamaRailPolicy(config)
    return LocalLlmRailPolicy(config)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_progress(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=True)


def estimate_remaining_seconds(
    elapsed_s: float,
    completed_steps: int,
    completed_episodes: int,
    total_episodes: int,
    max_steps: int,
) -> float | None:
    if completed_steps <= 0 or elapsed_s <= 0:
        return None
    steps_per_second = completed_steps / elapsed_s
    if steps_per_second <= 0:
        return None
    conservative_total_steps = max(total_episodes * max_steps, completed_episodes * max_steps)
    remaining_steps = max(conservative_total_steps - completed_steps, 0)
    return remaining_steps / steps_per_second


def run_benchmark(
    config: MemoryPromptBenchmarkConfig,
    policy: ActionPolicy | None = None,
) -> dict[str, Any]:
    config.validate()
    rng = Random(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    policy = policy or make_policy(config)

    steps_path = output_dir / "steps.jsonl"
    episodes_path = output_dir / "episodes.jsonl"
    progress_path = output_dir / "progress.json"
    for path in [steps_path, episodes_path]:
        path.write_text("", encoding="utf-8")

    prompt_chars_total = 0
    prompt_tokens_total = 0
    total_steps = 0
    successes = 0
    timeout_episodes = 0
    premature_done_episodes = 0
    stagnation_abort_episodes = 0
    completed_targets_total = 0
    max_completed_targets = 0
    decision_latency_total = 0.0
    max_decision_latency_s = 0.0
    started_at = time.perf_counter()

    for episode_index in range(config.episodes):
        mission = make_mission(config, rng)
        env = RailMemoryEnv(mission=mission, max_steps=config.max_steps)
        memory = PromptMemory(
            history_mode=config.history_mode,
            history_window=config.history_window,
            prompt_noise_lines=config.prompt_noise_lines,
            per_step_noise_lines=config.per_step_noise_lines,
            rng=rng,
        )
        policy.reset(mission)
        observation = env.reset()
        stagnation_steps = 0
        last_stagnation_signature: tuple[str, str, str, int] | None = None

        while not env.done:
            prompt = build_prompt(
                mission,
                config.task_style,
                memory,
                observation,
                env,
                config.include_structured_progress,
            )
            prompt_chars = len(prompt)
            if config.print_prompts:
                print(f"\n--- Episode {episode_index} Step {observation.step_index} ---\n{prompt}\n")
            step_started_at = time.perf_counter()
            action = policy.select_action(prompt, observation, env)
            decision_latency_s = time.perf_counter() - step_started_at
            prompt_tokens = estimate_prompt_tokens(prompt, policy)
            valid_action = action in ACTIONS
            previous_completed_targets = env.completed_targets
            result = env.step(action)
            stagnation_signature = (
                result.observation.station,
                action,
                result.observation.last_event,
                result.info["target_progress"],
            )
            if result.info["target_progress"] > previous_completed_targets:
                stagnation_steps = 0
                last_stagnation_signature = None
            elif stagnation_signature == last_stagnation_signature:
                stagnation_steps += 1
            else:
                stagnation_steps = 1
                last_stagnation_signature = stagnation_signature
            if (
                config.stagnation_patience > 0
                and not result.done
                and stagnation_steps >= config.stagnation_patience
            ):
                env.done = True
                env.last_event = "stagnation_abort"
                result.done = True
                result.observation.last_event = "stagnation_abort"
            log = StepLog(
                step_index=observation.step_index,
                station=observation.station,
                action=action,
                event=result.observation.last_event,
                prompt_chars=prompt_chars,
                prompt_tokens=prompt_tokens,
                decision_latency_s=decision_latency_s,
                completed_targets=result.info["target_progress"],
                valid_action=valid_action,
            )
            memory.remember(log)
            step_row = {
                "episode_index": episode_index,
                "task_style": config.task_style,
                "history_mode": config.history_mode,
                "route": list(mission.route),
                **asdict(log),
                "reward": result.reward,
                "done": result.done,
                "success": result.success,
                "remaining_targets": result.info["remaining_targets"],
            }
            append_jsonl(steps_path, step_row)
            prompt_chars_total += prompt_chars
            prompt_tokens_total += prompt_tokens
            total_steps += 1
            decision_latency_total += decision_latency_s
            max_decision_latency_s = max(max_decision_latency_s, decision_latency_s)
            if config.show_progress:
                elapsed_s = time.perf_counter() - started_at
                eta_s = estimate_remaining_seconds(
                    elapsed_s=elapsed_s,
                    completed_steps=total_steps,
                    completed_episodes=episode_index,
                    total_episodes=config.episodes,
                    max_steps=config.max_steps,
                )
                progress_payload = {
                    "status": "running",
                    "episodes_total": config.episodes,
                    "episodes_completed": episode_index,
                    "current_episode_index": episode_index,
                    "current_step_index": observation.step_index,
                    "elapsed_s": elapsed_s,
                    "estimated_remaining_s": eta_s,
                    "last_prompt_tokens": prompt_tokens,
                    "last_decision_latency_s": decision_latency_s,
                }
                write_progress(progress_path, progress_payload)
                eta_text = f"{eta_s:.1f}s" if eta_s is not None else "unknown"
                print(
                    f"[memory-benchmark] episode {episode_index + 1}/{config.episodes} "
                    f"step {observation.step_index + 1}/{config.max_steps} "
                    f"action={action} event={result.observation.last_event} "
                    f"latency={decision_latency_s:.2f}s eta={eta_text}",
                    flush=True,
                )
            observation = result.observation

        successes += int(env.success)
        episode_row = {
            "episode_index": episode_index,
            "success": env.success,
            "steps": env.step_index,
            "completed_targets": env.completed_targets,
            "timed_out": env.last_event == "timeout",
            "premature_done": env.last_event == "premature_done",
            "stagnation_abort": env.last_event == "stagnation_abort",
            "route": list(mission.route),
            "task_instruction": mission.instruction,
            "symbolic_instruction": mission.symbolic_instruction,
        }
        append_jsonl(episodes_path, episode_row)
        completed_targets_total += env.completed_targets
        max_completed_targets = max(max_completed_targets, env.completed_targets)
        timeout_episodes += int(env.last_event == "timeout")
        premature_done_episodes += int(env.last_event == "premature_done")
        stagnation_abort_episodes += int(env.last_event == "stagnation_abort")

    summary = {
        "policy_type": config.policy_type,
        "episodes": config.episodes,
        "successes": successes,
        "success_rate": successes / config.episodes if config.episodes else 0.0,
        "mean_steps": total_steps / config.episodes if config.episodes else 0.0,
        "mean_prompt_chars": prompt_chars_total / total_steps if total_steps else 0.0,
        "mean_prompt_tokens": prompt_tokens_total / total_steps if total_steps else 0.0,
        "mean_decision_latency_s": decision_latency_total / total_steps if total_steps else 0.0,
        "max_decision_latency_s": max_decision_latency_s,
        "mean_completed_targets": completed_targets_total / config.episodes if config.episodes else 0.0,
        "max_completed_targets": max_completed_targets,
        "timeout_episodes": timeout_episodes,
        "premature_done_episodes": premature_done_episodes,
        "stagnation_abort_episodes": stagnation_abort_episodes,
        "task_style": config.task_style,
        "history_mode": config.history_mode,
        "output_dir": str(output_dir),
    }

    with (output_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(asdict(config), file, indent=2, ensure_ascii=True)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=True)
    write_progress(
        progress_path,
        {
            "status": "completed",
            "episodes_total": config.episodes,
            "episodes_completed": config.episodes,
            "elapsed_s": time.perf_counter() - started_at,
            "summary": summary,
        },
    )

    return summary

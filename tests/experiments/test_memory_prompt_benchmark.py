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

import json
from pathlib import Path
from random import Random
from unittest.mock import Mock, patch

from lerobot.experiments.memory_prompt_benchmark import (
    MemoryPromptBenchmarkConfig,
    OllamaRailPolicy,
    OracleRailPolicy,
    PromptMemory,
    RailMemoryEnv,
    StepLog,
    build_prompt,
    make_mission,
    run_benchmark,
)
from lerobot.scripts.lerobot_memory_prompt_sweep import parse_int_list, parse_str_list


def test_symbolic_instruction_is_shorter_than_natural() -> None:
    cfg = MemoryPromptBenchmarkConfig(policy_type="oracle")
    mission = make_mission(cfg, Random(0))

    assert len(mission.symbolic_instruction) < len(mission.instruction)
    assert "HOME" in mission.symbolic_instruction
    assert all(station in mission.instruction for station in mission.route)


def test_recent_history_prompt_is_shorter_than_full_history() -> None:
    cfg = MemoryPromptBenchmarkConfig(policy_type="oracle")
    mission = make_mission(cfg, Random(0))
    env = RailMemoryEnv(mission=mission, max_steps=8)
    observation = env.reset()

    full_memory = PromptMemory("full", history_window=2, prompt_noise_lines=0, per_step_noise_lines=1, rng=Random(0))
    recent_memory = PromptMemory(
        "recent", history_window=2, prompt_noise_lines=0, per_step_noise_lines=1, rng=Random(0)
    )
    for step_index in range(4):
        log = StepLog(
            step_index=step_index,
            station="HOME",
            action="RIGHT",
            event="moved_right_to_ALPHA",
            prompt_chars=0,
            prompt_tokens=0,
            decision_latency_s=0.0,
            completed_targets=0,
            valid_action=True,
        )
        full_memory.remember(log)
        recent_memory.remember(log)

    full_prompt = build_prompt(mission, "natural", full_memory, observation, env, True)
    recent_prompt = build_prompt(mission, "natural", recent_memory, observation, env, True)

    assert len(full_prompt) > len(recent_prompt)
    assert "Structured progress" in full_prompt


def test_single_target_variant_creates_single_goal() -> None:
    cfg = MemoryPromptBenchmarkConfig(policy_type="oracle", task_variant="single_target_return", route_length=3)
    mission = make_mission(cfg, Random(0))

    assert len(mission.route) == 1
    assert "then return to HOME" in mission.instruction


def test_oracle_policy_solves_environment() -> None:
    cfg = MemoryPromptBenchmarkConfig(policy_type="oracle", route_length=2, station_count=4, max_steps=12)
    mission = make_mission(cfg, Random(1))
    env = RailMemoryEnv(mission=mission, max_steps=cfg.max_steps)
    policy = OracleRailPolicy()
    policy.reset(mission)
    observation = env.reset()

    while not env.done:
        action = policy.select_action("unused", observation, env)
        observation = env.step(action).observation

    assert env.success is True
    assert env.completed_targets == len(mission.route)


def test_benchmark_writes_summary_files(tmp_path: Path) -> None:
    cfg = MemoryPromptBenchmarkConfig(
        policy_type="oracle",
        output_dir=str(tmp_path),
        episodes=3,
        route_length=2,
        station_count=4,
        max_steps=12,
        history_mode="summary",
        show_progress=False,
    )

    summary = run_benchmark(cfg)

    assert summary["success_rate"] == 1.0
    assert (tmp_path / "steps.jsonl").is_file()
    assert (tmp_path / "episodes.jsonl").is_file()
    assert (tmp_path / "summary.json").is_file()

    saved_summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["history_mode"] == "summary"
    assert saved_summary["mean_completed_targets"] >= 0.0
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "progress.json").is_file()


def test_ollama_policy_uses_prompt_eval_count() -> None:
    cfg = MemoryPromptBenchmarkConfig(
        policy_type="ollama",
        model_name="qwen2.5:3b-instruct",
    )
    mission = make_mission(MemoryPromptBenchmarkConfig(policy_type="oracle"), Random(0))
    env = RailMemoryEnv(mission=mission, max_steps=8)
    observation = env.reset()
    policy = OllamaRailPolicy(cfg)
    policy.reset(mission)

    mock_response = Mock()
    mock_response.json.return_value = {
        "response": "RIGHT",
        "prompt_eval_count": 77,
    }
    mock_response.raise_for_status.return_value = None

    with patch("lerobot.experiments.memory_prompt_benchmark.requests.post", return_value=mock_response) as post_mock:
        action = policy.select_action("Prompt text", observation, env)

    assert action == "RIGHT"
    assert policy.last_prompt_tokens == 77
    post_mock.assert_called_once()


def test_sweep_parsers() -> None:
    assert parse_int_list("0, 2,4") == [0, 2, 4]
    assert parse_str_list("full,recent") == ["full", "recent"]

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

"""
Sweep memory-growth conditions while keeping the task format fixed.

Example:

```shell
uv run python -m lerobot.scripts.lerobot_memory_prompt_sweep \
  --policy_type=ollama \
  --model_name=qwen2.5:7b \
  --episodes=4 \
  --task_style=natural \
  --history_modes=full,recent \
  --prompt_noise_lines_values=0,4 \
  --per_step_noise_lines_values=0,2
```
"""

import csv
import json
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from lerobot.configs import parser
from lerobot.experiments.memory_prompt_benchmark import MemoryPromptBenchmarkConfig, run_benchmark


def parse_int_list(raw_value: str) -> list[int]:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected a comma-separated list of integers")
    return [int(item) for item in values]


def parse_str_list(raw_value: str) -> list[str]:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected a comma-separated list of strings")
    return values


@dataclass
class MemoryPromptSweepConfig:
    policy_type: str = "ollama"
    model_path: str = ""
    model_name: str = ""
    output_dir: str = "outputs/memory_prompt_sweep"
    episodes: int = 4
    max_steps: int = 24
    route_length: int = 3
    station_count: int = 5
    seed: int = 0
    task_variant: str = "single_target_return"
    task_style: str = "natural"
    include_structured_progress: bool = True
    history_modes: str = "full,recent"
    history_windows: str = "8"
    prompt_noise_lines_values: str = "0,4,8"
    per_step_noise_lines_values: str = "0,1,2"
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


def make_run_config(base: MemoryPromptSweepConfig, condition_index: int, **overrides) -> MemoryPromptBenchmarkConfig:
    output_dir = Path(base.output_dir) / f"condition_{condition_index:03d}"
    return MemoryPromptBenchmarkConfig(
        policy_type=base.policy_type,
        model_path=base.model_path,
        model_name=base.model_name,
        output_dir=str(output_dir),
        episodes=base.episodes,
        max_steps=base.max_steps,
        route_length=base.route_length,
        station_count=base.station_count,
        seed=base.seed,
        task_variant=base.task_variant,
        task_style=base.task_style,
        include_structured_progress=base.include_structured_progress,
        local_files_only=base.local_files_only,
        device=base.device,
        temperature=base.temperature,
        max_new_tokens=base.max_new_tokens,
        ollama_base_url=base.ollama_base_url,
        ollama_timeout_s=base.ollama_timeout_s,
        ollama_keep_alive=base.ollama_keep_alive,
        stagnation_patience=base.stagnation_patience,
        show_progress=base.show_progress,
        print_prompts=base.print_prompts,
        **overrides,
    )


@parser.wrap()
def main(cfg: MemoryPromptSweepConfig) -> None:
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    history_modes = parse_str_list(cfg.history_modes)
    history_windows = parse_int_list(cfg.history_windows)
    prompt_noise_lines_values = parse_int_list(cfg.prompt_noise_lines_values)
    per_step_noise_lines_values = parse_int_list(cfg.per_step_noise_lines_values)

    aggregate_rows: list[dict] = []
    aggregate_jsonl_path = output_dir / "aggregate.jsonl"
    aggregate_jsonl_path.write_text("", encoding="utf-8")
    progress_path = output_dir / "progress.json"
    condition_index = 0
    total_conditions = (
        len(history_modes)
        * len(history_windows)
        * len(prompt_noise_lines_values)
        * len(per_step_noise_lines_values)
    )
    started_at = time.perf_counter()
    for history_mode, history_window, prompt_noise_lines, per_step_noise_lines in product(
        history_modes,
        history_windows,
        prompt_noise_lines_values,
        per_step_noise_lines_values,
    ):
        run_cfg = make_run_config(
            cfg,
            condition_index=condition_index,
            history_mode=history_mode,
            history_window=history_window,
            prompt_noise_lines=prompt_noise_lines,
            per_step_noise_lines=per_step_noise_lines,
        )
        summary = run_benchmark(run_cfg)
        aggregate_rows.append(
            {
                "condition_index": condition_index,
                "history_mode": history_mode,
                "history_window": history_window,
                "prompt_noise_lines": prompt_noise_lines,
                "per_step_noise_lines": per_step_noise_lines,
                **summary,
            }
        )
        with aggregate_jsonl_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(aggregate_rows[-1], ensure_ascii=True) + "\n")
        if cfg.show_progress:
            elapsed_s = time.perf_counter() - started_at
            avg_condition_s = elapsed_s / (condition_index + 1)
            remaining_s = avg_condition_s * (total_conditions - condition_index - 1)
            with progress_path.open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "status": "running",
                        "conditions_total": total_conditions,
                        "conditions_completed": condition_index + 1,
                        "elapsed_s": elapsed_s,
                        "estimated_remaining_s": remaining_s,
                        "last_condition": aggregate_rows[-1],
                    },
                    file,
                    indent=2,
                    ensure_ascii=True,
                )
            print(
                f"[memory-sweep] condition {condition_index + 1}/{total_conditions} "
                f"history_mode={history_mode} prompt_noise={prompt_noise_lines} "
                f"per_step_noise={per_step_noise_lines} eta={remaining_s:.1f}s",
                flush=True,
            )
        condition_index += 1

    csv_path = output_dir / "aggregate.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    with (output_dir / "sweep_config.json").open("w", encoding="utf-8") as file:
        json.dump(asdict(cfg), file, indent=2, ensure_ascii=True)
    with progress_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "status": "completed",
                "conditions_total": total_conditions,
                "conditions_completed": total_conditions,
                "elapsed_s": time.perf_counter() - started_at,
            },
            file,
            indent=2,
            ensure_ascii=True,
        )

    print(json.dumps(aggregate_rows, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

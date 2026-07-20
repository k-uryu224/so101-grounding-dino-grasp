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
Run a lightweight local-LLM memory benchmark for instruction-following robots.

Example:

```shell
uv run python -m lerobot.scripts.lerobot_memory_prompt_benchmark \
  --policy_type=oracle \
  --episodes=4 \
  --history_mode=full \
  --task_style=natural
```

```shell
uv run python -m lerobot.scripts.lerobot_memory_prompt_benchmark \
  --policy_type=ollama \
  --model_name=qwen2.5:3b-instruct \
  --device=cpu \
  --episodes=12 \
  --history_mode=full \
  --prompt_noise_lines=4 \
  --per_step_noise_lines=2
```
"""

import json

from lerobot.configs import parser
from lerobot.experiments.memory_prompt_benchmark import MemoryPromptBenchmarkConfig, run_benchmark


@parser.wrap()
def main(cfg: MemoryPromptBenchmarkConfig) -> None:
    summary = run_benchmark(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

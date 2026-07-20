<p align="center">
  <img alt="LeRobot, Hugging Face Robotics Library" src="./media/readme/lerobot-logo-thumbnail.png" width="100%">
</p>

<div align="center">

[![Tests](https://github.com/huggingface/lerobot/actions/workflows/latest_deps_tests.yml/badge.svg?branch=main)](https://github.com/huggingface/lerobot/actions/workflows/latest_deps_tests.yml?query=branch%3Amain)
[![Tests](https://github.com/huggingface/lerobot/actions/workflows/docker_publish.yml/badge.svg?branch=main)](https://github.com/huggingface/lerobot/actions/workflows/docker_publish.yml?query=branch%3Amain)
[![Python versions](https://img.shields.io/pypi/pyversions/lerobot)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/huggingface/lerobot/blob/main/LICENSE)
[![Status](https://img.shields.io/pypi/status/lerobot)](https://pypi.org/project/lerobot/)
[![Version](https://img.shields.io/pypi/v/lerobot)](https://pypi.org/project/lerobot/)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-v2.1-ff69b4.svg)](https://github.com/huggingface/lerobot/blob/main/CODE_OF_CONDUCT.md)
[![Discord](https://img.shields.io/badge/Discord-Join_Us-5865F2?style=flat&logo=discord&logoColor=white)](https://discord.gg/q8Dzzpym3f)

</div>

**LeRobot** aims to provide models, datasets, and tools for real-world robotics in PyTorch. The goal is to lower the barrier to entry so that everyone can contribute to and benefit from shared datasets and pretrained models.

🤗 A hardware-agnostic, Python-native interface that standardizes control across diverse platforms, from low-cost arms (SO-100) to humanoids.

🤗 A standardized, scalable LeRobotDataset format (Parquet + MP4 or images) hosted on the Hugging Face Hub, enabling efficient storage, streaming and visualization of massive robotic datasets.

🤗 State-of-the-art policies that have been shown to transfer to the real-world ready for training and deployment.

🤗 Comprehensive support for the open-source ecosystem to democratize physical AI.

## Quick Start

LeRobot can be installed directly from PyPI.

```bash
pip install lerobot
lerobot-info
```

> [!IMPORTANT]
> For detailed installation guide, please see the [Installation Documentation](https://huggingface.co/docs/lerobot/installation).

## Robots & Control

<div align="center">
  <img src="./media/readme/robots_control_video.webp" width="640px" alt="Reachy 2 Demo">
</div>

LeRobot provides a unified `Robot` class interface that decouples control logic from hardware specifics. It supports a wide range of robots and teleoperation devices.

```python
from lerobot.robots.myrobot import MyRobot

# Connect to a robot
robot = MyRobot(config=...)
robot.connect()

# Read observation and send action
obs = robot.get_observation()
action = model.select_action(obs)
robot.send_action(action)
```

**Supported Hardware:** SO100, LeKiwi, Koch, HopeJR, OMX, EarthRover, Reachy2, Gamepads, Keyboards, Phones, OpenARM, Unitree G1.

While these devices are natively integrated into the LeRobot codebase, the library is designed to be extensible. You can easily implement the Robot interface to utilize LeRobot's data collection, training, and visualization tools for your own custom robot.

For detailed hardware setup guides, see the [Hardware Documentation](https://huggingface.co/docs/lerobot/integrate_hardware).

## LeRobot Dataset

To solve the data fragmentation problem in robotics, we utilize the **LeRobotDataset** format.

- **Structure:** Synchronized MP4 videos (or images) for vision and Parquet files for state/action data.
- **HF Hub Integration:** Explore thousands of robotics datasets on the [Hugging Face Hub](https://huggingface.co/lerobot).
- **Tools:** Seamlessly delete episodes, split by indices/fractions, add/remove features, and merge multiple datasets.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Load a dataset from the Hub
dataset = LeRobotDataset("lerobot/aloha_mobile_cabinet")

# Access data (automatically handles video decoding)
episode_index=0
print(f"{dataset[episode_index]['action'].shape=}\n")
```

Learn more about it in the [LeRobotDataset Documentation](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)

## SoTA Models

LeRobot implements state-of-the-art policies in pure PyTorch, covering Imitation Learning, Reinforcement Learning, and Vision-Language-Action (VLA) models, with more coming soon. It also provides you with the tools to instrument and inspect your training process.

<p align="center">
  <img alt="Gr00t Architecture" src="./media/readme/VLA_architecture.jpg" width="640px">
</p>

Training a policy is as simple as running a script configuration:

```bash
lerobot-train \
  --policy=act \
  --dataset.repo_id=lerobot/aloha_mobile_cabinet
```

| Category                   | Models                                                                                                                                                                                                                  |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Imitation Learning**     | [ACT](./docs/source/policy_act_README.md), [Diffusion](./docs/source/policy_diffusion_README.md), [VQ-BeT](./docs/source/policy_vqbet_README.md), [Multitask DiT Policy](./docs/source/policy_multi_task_dit_README.md) |
| **Reinforcement Learning** | [HIL-SERL](./docs/source/hilserl.mdx), [TDMPC](./docs/source/policy_tdmpc_README.md) & QC-FQL (coming soon)                                                                                                             |
| **VLAs Models**            | [Pi0Fast](./docs/source/pi0fast.mdx), [Pi0.5](./docs/source/pi05.mdx), [GR00T N1.5](./docs/source/policy_groot_README.md), [SmolVLA](./docs/source/policy_smolvla_README.md), [XVLA](./docs/source/xvla.mdx)            |

Similarly to the hardware, you can easily implement your own policy & leverage LeRobot's data collection, training, and visualization tools, and share your model to the HF Hub

For detailed policy setup guides, see the [Policy Documentation](https://huggingface.co/docs/lerobot/bring_your_own_policies). For GPU/RAM requirements and expected training time per policy, see the [Compute Hardware Guide](https://huggingface.co/docs/lerobot/hardware_guide).

## Inference & Evaluation

Evaluate your policies in simulation or on real hardware using the unified evaluation script. LeRobot supports standard benchmarks like **LIBERO**, **MetaWorld** and more to come.

```bash
# Evaluate a policy on the LIBERO benchmark
lerobot-eval \
  --policy.path=lerobot/pi0_libero_finetuned \
  --env.type=libero \
  --env.task=libero_object \
  --eval.n_episodes=10
```

Learn how to implement your own simulation environment or benchmark and distribute it from the HF Hub by following the [EnvHub Documentation](https://huggingface.co/docs/lerobot/envhub)

## Resources

- **[Documentation](https://huggingface.co/docs/lerobot/index):** The complete guide to tutorials & API.
- **[Chinese Tutorials: LeRobot+SO-ARM101中文教程-同济子豪兄](https://zihao-ai.feishu.cn/wiki/space/7589642043471924447)** Detailed doc for assembling, teleoperate, dataset, train, deploy. Verified by Seed Studio and 5 global hackathon players.
- **[Discord](https://discord.gg/q8Dzzpym3f):** Join the `LeRobot` server to discuss with the community.
- **[X](https://x.com/LeRobotHF):** Follow us on X to stay up-to-date with the latest developments.
- **[Robot Learning Tutorial](https://huggingface.co/spaces/lerobot/robot-learning-tutorial):** A free, hands-on course to learn robot learning using LeRobot.

## Citation

If you use LeRobot in your project, please cite the GitHub repository to acknowledge the ongoing development and contributors:

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

If you are referencing our research or the academic paper, please also cite our ICLR publication:

<details>
<summary><b>ICLR 2026 Paper</b></summary>

```bibtex
@inproceedings{cadenelerobot,
  title={LeRobot: An Open-Source Library for End-to-End Robot Learning},
  author={Cadene, Remi and Alibert, Simon and Capuano, Francesco and Aractingi, Michel and Zouitine, Adil and Kooijmans, Pepijn and Choghari, Jade and Russi, Martino and Pascal, Caroline and Palma, Steven and Shukor, Mustafa and Moss, Jess and Soare, Alexander and Aubakirova, Dana and Lhoest, Quentin and Gallou\'edec, Quentin and Wolf, Thomas},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://arxiv.org/abs/2602.22818}
}
```

</details>

## Contribute

We welcome contributions from everyone in the community! To get started, please read our [CONTRIBUTING.md](https://github.com/huggingface/lerobot/blob/main/CONTRIBUTING.md) guide. Whether you're adding a new feature, improving documentation, or fixing a bug, your help and feedback are invaluable. We're incredibly excited about the future of open-source robotics and can't wait to work with you on what's next—thank you for your support!

<p align="center">
  <img alt="SO101 Video" src="./media/readme/so100_video.webp" width="640px">
</p>

<div align="center">
<sub>Built by the <a href="https://huggingface.co/lerobot">LeRobot</a> team at <a href="https://huggingface.co">Hugging Face</a> with ❤️</sub>
</div>


## Research Prototype: Grid Memory Summaries

This repository also contains a lightweight research prototype for studying how different memory summarization strategies affect LLM-based robot action selection in a simple 2D grid before moving to SO-ARM101 fixed-motion demos.

This prototype does not prove that long-term memory is bad.
It evaluates the failure modes of naive append-only natural-language memory and simple non-symbolic summaries when used for LLM-based robot action selection.
The final symbolic protocol is intentionally left for a later research stage.

このプロトタイプは、長期メモリそのものが悪いことを示すものではない。
未圧縮・未検索・未構造化な自然文メモリや、単純な非記号的要約を
LLMベースのロボット行動選択に用いた場合の課題を観測するものである。
最終的な symbolic protocol は、次の研究段階で導入する。

### Scope

- Phase 1 extends the existing working 2D grid experiment with richer CSV logging, oracle comparison, and explicit separation between `invalid_output` and `request_error`.
- Phase 2 compares `NoMemory`, `RawAppendMemory`, `RecentKMemory`, `ShortNaturalSummaryMemory`, `KeywordStatsMemory`, `SimpleRetrievalMemory`, and `TooShortSummaryMemory`.
- Phase 3 adds a dry-run-first robot executor scaffold so the same fixed action names can later be connected to SO-ARM101 / LeRobot motions.
- `SymbolicProtocolMemory` is intentionally not implemented in this prototype and raises `NotImplementedError`.

### Key Files

- `src/lerobot/research/local_llm_grid.py`: core environment, policies, memory strategies, CSV logging, analysis helpers, and robot executor scaffold.
- `scripts/run_grid_experiment.py`: single-condition runner.
- `scripts/run_summary_experiment.py`: multi-condition batch runner.
- `scripts/analyze_results.py`: Markdown report generator.
- `scripts/run_robot_demo.py`: dry-run or scaffolded SO-ARM101 demo entrypoint.

### Memory Strategies and Their Roles

- `RawAppendMemory`: preserves the full natural-language history and exposes prompt growth, latency growth, and instruction dilution.
- `RecentKMemory`: limits prompt size by keeping only the latest `k` memories, but can forget older useful information.
- `ShortNaturalSummaryMemory`: keeps a compact heuristic natural-language summary, but may lose state-specific detail.
- `KeywordStatsMemory`: compresses behavior into readable action statistics, but drops spatial structure and fine causality.
- `SimpleRetrievalMemory`: selects heuristically relevant memories, but depends on retrieval rules.
- `TooShortSummaryMemory`: intentionally over-compresses the history so we can observe failure from excessive abstraction.

### Result Interpretation

- `invalid_output` means the model returned malformed JSON or an action outside `left`, `right`, `forward`, `stop`.
- `request_error` means the environment or API failed, such as missing Ollama models, connection failures, HTTP errors, or incompatible endpoints.
- `request_error` should not be interpreted as a reasoning failure when analyzing model behavior.


## Route selection mode

In route selection mode, the VLM does not choose the next low-level action.
Instead, the system draws candidate routes A/B/C on the whole image, and the VLM selects one route ID.

This avoids repeated local forward decisions and lets the VLM reason over the whole path.
Memory-guided visual prompts are attached to route candidates and failure points instead of floating near the robot only.

route selection mode では、VLMは次の1手を選ばない。
システムが画像全体に候補ルート A/B/C を描画し、VLMはどのルートを選ぶかだけを判断する。

これにより、毎stepの局所的な forward 偏重を避け、経路全体に対する過去失敗・成功経験を評価できる。
memory-guided visual prompt は、ロボット周辺ではなく、候補ルートと失敗地点に紐づけて描画する。

## Fixed motion calibration

Before running route selection on the real SO-ARM101, fixed motion calibration should be performed.
If fixed motions do not create visible and safe changes in the camera image, route selection may not be meaningful on the real robot.

実機 SO-ARM101 で route selection を行う前に、固定モーション calibration を行う。
固定モーションがカメラ画像上で十分に見える変化を作らない場合、VLM による route selection を実機に接続しても意味が弱くなる。

## Real Robot Bring-up

Step 1: camera scan

```bash
uv run python -m scripts.scan_cameras \
  --max-index 10 \
  --save-preview true \
  --out-dir results/camera_scan
```

Step 2: overhead camera adjustment

```bash
uv run python -m scripts.adjust_camera_position \
  --camera-index 1 \
  --camera-role overhead \
  --show-grid true \
  --show-center true \
  --grid-rows 5 \
  --grid-cols 5 \
  --out-dir results/camera_adjustment
```

Step 3: robot wiring inspection

```bash
uv run python -m scripts.inspect_robot_wiring \
  --robot-backend lerobot \
  --enable-robot \
  --read-observation true \
  --print-action-template true
```

Step 4: stop action

```bash
uv run python -m scripts.run_robot_vlm_demo \
  --robot-backend lerobot \
  --enable-robot \
  --selection-mode action \
  --forced-action stop \
  --speed low \
  --max-actions 1 \
  --require-confirmation true \
  --out-dir results/robot_stop_test
```

Step 5: forward x1

```bash
uv run python -m scripts.run_robot_vlm_demo \
  --robot-backend lerobot \
  --enable-robot \
  --selection-mode action \
  --forced-action forward \
  --speed low \
  --max-actions 1 \
  --require-confirmation true \
  --out-dir results/robot_forward_x1
```

Step 6: forced route B real

```bash
uv run python -m scripts.run_robot_vlm_demo \
  --robot-backend lerobot \
  --enable-robot \
  --selection-mode route \
  --forced-route B \
  --condition memory_guided_route_candidates \
  --speed low \
  --max-route-actions 5 \
  --require-confirmation true \
  --out-dir results/robot_route_B_real
```

Step 7: VLM route real with overhead camera

```bash
uv run python -m scripts.run_robot_vlm_demo \
  --model gemma4:latest \
  --robot-backend lerobot \
  --camera-backend opencv \
  --camera-index 1 \
  --camera-role overhead \
  --observation-source camera \
  --enable-robot \
  --selection-mode route \
  --condition memory_guided_route_candidates \
  --speed low \
  --max-route-actions 5 \
  --require-confirmation true \
  --out-dir results/robot_vlm_route_real
```

### Example Commands

Phase 1 baseline:

```bash
python -m scripts.run_grid_experiment \
  --agent rule \
  --memory no_memory \
  --trials 20 \
  --out results/rule_baseline.csv
```

Phase 2 summary experiment:

```bash
python -m scripts.run_summary_experiment \
  --models llama3.2 qwen2.5 \
  --memory-strategies no_memory raw recent_k short_summary keyword_stats retrieval too_short_summary \
  --trials 30 \
  --json-mode true \
  --out-dir results/summary_experiment
```

Analysis:

```bash
python -m scripts.analyze_results \
  --input-dir results/summary_experiment \
  --out reports/summary_experiment_report.md
```

Phase 3 dry-run robot demo:

```bash
python -m scripts.run_robot_demo \
  --memory short_summary \
  --agent ollama \
  --model llama3.2 \
  --dry-run \
  --max-actions 10
```

### Ollama Notes

- The default endpoint is `http://localhost:11434/api/generate`.
- If `/api/chat` is explicitly used and returns `404`, the prototype falls back to `/api/generate`.
- The runner checks `/api/tags` before use so model absence can be logged as `request_error` rather than `invalid_output`.
- When available, the CSV logs keep `prompt_eval_count`, `eval_count`, `prompt_eval_duration`, `eval_duration`, and `total_duration`.

### Safety Notes for SO-ARM101 / LeRobot Demos

- The default executor is always dry-run.
- `--enable-robot` is required before any non-dry-run path is attempted.
- The LLM never outputs joint angles, coordinates, trajectories, or motor commands.
- Only the fixed action names `left`, `right`, `forward`, `stop` are exposed to the model.
- The current `LeRobotSOARMExecutor` is a scaffold and should be wired to safe low-speed fixed motions before real hardware use.

### CSV Highlights

The trial-level CSV includes fields such as `trial_id`, `map_id`, `model_name`, `agent_type`, `memory_strategy`, `memory_token_length_approx`, `prompt_length_chars`, `prompt_token_length_approx`, `result`, `error_type`, `error_message`, `steps_taken`, `latency_sec_total`, `oracle_action_first_step`, `action_correct_rate`, and `memory_text`.

The step-level CSV includes fields such as `current_position`, `target_position`, `obstacle_positions`, `prompt`, `parsed_action`, `oracle_actions`, `action_correct`, `distance_before`, `distance_after`, `collision`, `latency_sec`, `error_type`, and `error_message`.

### TODO

- Add a richer multi-map curriculum for stronger retrieval experiments.
- Add a more faithful LeRobot SO-ARM101 fixed-motion adapter once hardware configuration is available.
- Implement the later-phase symbolic protocol separately from this prototype.

## Research Prototype: Experience-Grounded Visual Prompting

This repository also contains a VLM-oriented extension of the existing 2D grid experiment.
This prototype is not only about improving VLM accuracy a little.
Its goal is to test whether failures can be avoided by grounding past experience back into the current visual input when the current image alone is ambiguous.

このプロトタイプは、VLM の精度を少し上げることだけを目的としない。
目的は、現在画像だけでは判断しにくい状況において、
過去経験を現在の視覚入力へ接地することで、
同じ失敗を避けられるかを検証することである。

Memory-guided visual prompting is not just image annotation.
Static visual prompting uses only the current image.
Memory-guided visual prompting uses retrieved past experiences
from an external episodic memory store to decide which visual hints
should be overlaid on the current image.

メモリ誘導型視覚プロンプティングは、単なる画像加工ではない。
通常の画像加工は現在画像だけに基づいてマークを付ける。
一方、メモリ誘導型視覚プロンプティングは、
外部エピソードメモリから検索した過去経験に基づいて、
現在画像に危険方向や有望方向を重ねる。

### Conditions

- `raw_image`: current grid image plus the task instruction.
- `raw_text_memory`: raw grid image plus natural-language memory.
- `summary_text_memory`: raw grid image plus short natural-language summary memory.
- `static_visual_prompt`: image annotations derived only from the current grid state.
- `memory_guided_visual_prompt`: image annotations driven by retrieved episodic memories.
- `hybrid_memory_guided_visual_prompt`: memory-guided image annotations plus a short memory explanation.
- `route_candidates`: draw route candidates A/B/C from the current image only.
- `memory_guided_route_candidates`: draw route candidates with memory-guided risk/success symbols.


In route selection mode, the VLM does not choose the next low-level action.
Instead, the system draws multiple candidate routes on the image, and the VLM selects one route ID.

This is used because step-by-step VLM action selection often leads to repeated forward actions and local failures.
Route candidate selection allows the VLM to reason over the whole path and makes memory-guided visual prompts easier to evaluate.

route selection mode では、VLMは次の1手を選ばない。
システムが画像上に候補ルート A/B/C を描画し、VLMはどのルートを選ぶかだけを判断する。

これは、毎stepの action 選択では forward 偏重や局所判断が起きやすいためである。
候補ルート選択にすることで、経路全体に対して過去失敗や成功経験を視覚的に重ねられる。

### Example Commands

```bash
uv run python -m scripts.run_vlm_grid_experiment \
  --model gemma4:latest \
  --condition memory_guided_route_candidates \
  --selection-mode route \
  --scenario memory_detour_5x5 \
  --trials 5 \
  --max-steps 8 \
  --apply-memory-from-trial 2 \
  --cell-size 64 \
  --json-mode true \
  --out results/vlm_gemma4_memory_routes.csv
```

```bash
uv run python -m scripts.run_vlm_grid_experiment \
  --model gemma4:latest \
  --condition route_candidates \
  --selection-mode route \
  --scenario memory_detour_5x5 \
  --trials 5 \
  --max-steps 8 \
  --cell-size 64 \
  --json-mode true \
  --out results/vlm_gemma4_static_routes.csv
```

```bash
uv run python -m scripts.calibrate_robot_motions \
  --robot-backend dryrun \
  --camera-backend dummy \
  --actions left right forward stop \
  --repeat-counts 1 2 3 \
  --speed low \
  --out results/robot_motion_calibration_dryrun.csv
```

VLA is not the main implementation in this prototype.
Trajectory generation, trajectory candidate selection, and VLA fine-tuning are reserved for future work.

### Robot Demo Safety

- VLM does not output joint angles, coordinates, or trajectories directly.
- VLM output is limited to the high-level actions `left`, `right`, `forward`, and `stop`.
- Execution is restricted to fixed Python-side motion primitives.
- The default mode is dry-run.
- Real execution requires `--enable-robot`.
- The default speed should remain `low`.
- `--max-actions 5` or lower is recommended.
- A human should be able to inspect each run when needed.
- We do not run experiments that intentionally cause physical collisions.


### Episode Modes: Reset vs Continuous

`reset_trial` mode restarts from the same initial position for each trial.
This is useful for controlled comparisons, but it does not represent practical task continuation.

`continuous_task` mode keeps the robot in the same episode without a full reset,
stores failure experiences, and replans on the next decision round using memory-guided visual prompts.
In this prototype we prioritize `continuous_task` for practical evaluation.

reset_trial mode は、同じ初期条件から再試行する制御実験である。
これはメモリの効果を比較しやすい一方で、実用的なタスク継続とは異なる。

continuous_task mode は、ロボットが元の位置に戻らず、
同じepisode内で失敗経験を保存し、次のdecision_roundで再計画する設定である。
本研究では、実用性に近い評価として continuous_task mode を重視する。

本研究で重要なのは、環境を暗記することではなく、
現在のタスク遂行中に得た失敗経験を、次の視覚判断へ反映することである。
そのため、continuous_task mode では、失敗後に完全リセットせず、
現在位置または安全位置から再計画を行う。

from __future__ import annotations

import argparse
import json
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = (
    REPO_ROOT
    / "configs"
    / "so101_lab"
    / "rollout"
    / "act_object_target_grasp_v1_10demo_200step_safety_rollout.json"
)
TIMESTAMP_PLACEHOLDER = "<TIMESTAMP>"


def build_timestamped_dataset_root(base_root: str | Path, timestamp: str | None = None) -> Path:
    """Resolve a unique dataset root for a rollout run.

    If ``base_root`` contains ``<TIMESTAMP>`` the placeholder is replaced.
    Otherwise the timestamp is appended to the final path component.
    """
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_root_str = str(base_root)
    if TIMESTAMP_PLACEHOLDER in base_root_str:
        return Path(base_root_str.replace(TIMESTAMP_PLACEHOLDER, stamp))
    base_root_path = Path(base_root_str)
    return base_root_path.parent / f"{base_root_path.name}_{stamp}"


def build_so101_act_policy_safety_rollout_payload(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Load the safety rollout config and resolve runtime-only fields."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Safety rollout config not found: {config_path}")

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    rollout = payload.get("rollout", {})
    dataset = rollout.get("dataset", {})
    policy = payload.get("policy", {})
    resolved_dataset_root = build_timestamped_dataset_root(dataset.get("root", ""), timestamp=timestamp)
    resolved_dataset_repo_id = _resolve_dataset_repo_id(dataset.get("repo_id", ""))

    payload["resolved_dataset_root"] = str(resolved_dataset_root)
    payload["resolved_dataset_repo_id"] = resolved_dataset_repo_id
    dataset["root"] = str(resolved_dataset_root)
    dataset["repo_id"] = resolved_dataset_repo_id
    dataset["push_to_hub"] = False
    rollout["dataset"] = dataset
    payload["rollout"] = rollout
    payload["policy_input_features"] = _resolve_policy_feature_map(
        policy.get("input_features"),
        default=_default_policy_input_features(),
    )
    payload["policy_output_features"] = _resolve_policy_feature_map(
        policy.get("output_features"),
        default=_default_policy_output_features(),
    )
    command_argv = _build_command_argv(payload, resolved_dataset_root)
    payload["command_argv"] = command_argv
    payload["command_candidate"] = shlex.join(command_argv)
    payload["notes"] = (
        "この safety rollout は dry-run 段階です。dataset.root は実行時にタイムスタンプ付きへ解決し、"
        "dataset.episode_time_s を sentry の episode_duration に反映します。"
    )
    return payload


def run_so101_act_policy_safety_rollout(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a SO101 ACT safety rollout dry-run.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--timestamp", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true", default=True)
    args = parser.parse_args(argv)

    payload = build_so101_act_policy_safety_rollout_payload(config_path=args.config_path, timestamp=args.timestamp)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload.get("command_candidate"):
        print(payload["command_candidate"])
    return 0


def _build_command_candidate(payload: dict[str, Any], resolved_dataset_root: Path) -> str:
    return shlex.join(_build_command_argv(payload, resolved_dataset_root))


def _build_command_argv(payload: dict[str, Any], resolved_dataset_root: Path) -> list[str]:
    checkpoint_path = payload.get("checkpoint_path", "<CHECKPOINT_PATH>")
    robot_cfg = payload.get("robot", {})
    rollout_cfg = payload.get("rollout", {})
    dataset_cfg = rollout_cfg.get("dataset", {})
    strategy_cfg = rollout_cfg.get("strategy", {})
    policy_pretrained_path = str(checkpoint_path)
    policy_input_features = json.dumps(
        payload.get("policy_input_features") or _default_policy_input_features(),
        ensure_ascii=False,
    )
    policy_output_features = json.dumps(
        payload.get("policy_output_features") or _default_policy_output_features(),
        ensure_ascii=False,
    )
    return [
        "./.venv/bin/lerobot-rollout",
        f"--robot.type={robot_cfg.get('type', 'so101_follower')}",
        f"--robot.port={robot_cfg.get('port', '')}",
        "--robot.id=so101_follower",
        f"--robot.skip_motor_check={str(bool(robot_cfg.get('skip_motor_check', True))).lower()}",
        f"--robot.disable_torque_on_disconnect={str(bool(robot_cfg.get('disable_torque_on_disconnect', False))).lower()}",
        "--policy.type=act",
        f"--policy.pretrained_path={policy_pretrained_path}",
        f"--policy.input_features={policy_input_features}",
        f"--policy.output_features={policy_output_features}",
        f"--strategy.type={strategy_cfg.get('type', 'sentry')}",
        f"--dataset.repo_id={dataset_cfg.get('repo_id', '')}",
        f"--dataset.root={resolved_dataset_root}",
        f"--dataset.episode_time_s={dataset_cfg.get('episode_time_s', 10)}",
        f"--dataset.num_episodes={dataset_cfg.get('num_episodes', 1)}",
        "--dataset.push_to_hub=false",
        f"--fps={dataset_cfg.get('fps', 10)}",
        "--inference.type=sync",
    ]


def _resolve_dataset_repo_id(repo_id: str) -> str:
    if not repo_id:
        return repo_id
    if "/" in repo_id:
        return repo_id
    return f"k-uryu/{repo_id}"


def _default_policy_input_features() -> dict[str, dict[str, Any]]:
    return {
        "observation.state": {"type": "STATE", "shape": [6]},
        "observation.environment_state": {"type": "ENV", "shape": [6]},
    }


def _default_policy_output_features() -> dict[str, dict[str, Any]]:
    return {"action": {"type": "ACTION", "shape": [6]}}


def _resolve_policy_feature_map(
    maybe_map: Any,
    *,
    default: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if isinstance(maybe_map, dict) and maybe_map:
        return maybe_map
    return default


if __name__ == "__main__":
    raise SystemExit(run_so101_act_policy_safety_rollout())

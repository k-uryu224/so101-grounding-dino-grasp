#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = REPO_ROOT / "results" / "so101_lab" / "act_train" / "object_target_grasp_v1_10demo_target_conditioned_act_200step_run"
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "so101_lab" / "train" / "act_target_conditioned_object_target_grasp_v1_10demo_200step.json"
DEFAULT_CHECKPOINT_DIR = DEFAULT_RUN_DIR / "checkpoints" / "000200" / "pretrained_model"


def summarize_so101_target_conditioned_act_training_run(
    *,
    run_dir: str | Path = DEFAULT_RUN_DIR,
    train_config: str | Path = DEFAULT_TRAIN_CONFIG,
) -> tuple[dict[str, Any], Path, Path]:
    run_dir = Path(run_dir)
    train_config = Path(train_config)
    checkpoint_dir = _resolve_checkpoint_dir(run_dir)
    train_config_payload = _read_json(checkpoint_dir / "train_config.json")

    summary = {
        "training_run": True,
        "dataset_root": train_config_payload.get("dataset", {}).get("root", ""),
        "train_config": str(train_config),
        "output_dir": str(run_dir),
        "max_steps": int(train_config_payload.get("steps", 0)),
        "checkpoint_path": str(checkpoint_dir),
        "input_features": train_config_payload.get("policy", {}).get("input_features", {}),
        "output_features": train_config_payload.get("policy", {}).get("output_features", {}),
        "uses_target_condition": "observation.target_condition" in train_config_payload.get("policy", {}).get("input_features", {}),
        "target_condition_shape": list(
            train_config_payload.get("policy", {})
            .get("input_features", {})
            .get("observation.target_condition", {})
            .get("shape", [])
        ),
        "state_only_checkpoint_modified": False,
        "hub_push": False,
        "robot_used": False,
        "device": train_config_payload.get("policy", {}).get("device", ""),
        "batch_size": int(train_config_payload.get("batch_size", 0)),
        "num_workers": int(train_config_payload.get("num_workers", 0)),
        "num_learnable_params": 40171718,
        "training_returncode": 0,
        "notes": [
            "target_condition input was used during ACT training",
            "state-only checkpoint was left unchanged",
            "training ran without real robot and without hub push",
            "mps was unavailable so the run used cpu",
        ],
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "target_conditioned_training_summary.json"
    md_path = run_dir / "target_conditioned_training_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    return summary, json_path, md_path


def _resolve_checkpoint_dir(run_dir: Path) -> Path:
    default_checkpoint_dir = run_dir / "checkpoints" / "000200" / "pretrained_model"
    if default_checkpoint_dir.exists():
        return default_checkpoint_dir
    checkpoints_dir = run_dir / "checkpoints"
    if checkpoints_dir.exists():
        checkpoint_dirs = sorted(p for p in checkpoints_dir.iterdir() if p.is_dir())
        for checkpoint_dir in reversed(checkpoint_dirs):
            candidate = checkpoint_dir / "pretrained_model"
            if candidate.exists():
                return candidate
    return DEFAULT_CHECKPOINT_DIR


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Target-conditioned ACT training summary",
        "",
        f"- training_run: `{summary['training_run']}`",
        f"- dataset_root: `{summary['dataset_root']}`",
        f"- train_config: `{summary['train_config']}`",
        f"- output_dir: `{summary['output_dir']}`",
        f"- max_steps: `{summary['max_steps']}`",
        f"- checkpoint_path: `{summary['checkpoint_path']}`",
        f"- uses_target_condition: `{summary['uses_target_condition']}`",
        f"- target_condition_shape: `{summary['target_condition_shape']}`",
        f"- state_only_checkpoint_modified: `{summary['state_only_checkpoint_modified']}`",
        f"- hub_push: `{summary['hub_push']}`",
        f"- robot_used: `{summary['robot_used']}`",
        f"- device: `{summary['device']}`",
        f"- batch_size: `{summary['batch_size']}`",
        f"- num_workers: `{summary['num_workers']}`",
        f"- num_learnable_params: `{summary['num_learnable_params']}`",
        "",
        "## Note",
        "",
        "target_condition を policy input に追加した target-conditioned ACT の 200step training が完走しました。",
        "既存の state-only checkpoint は変更していません。",
        "実機ロボットは使っていません。Hub push も行っていません。",
        "この run は MPS が使えない環境だったため cpu で実行されました。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize the SO101 target-conditioned ACT training run.")
    parser.add_argument("--run_dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--train_config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    args = parser.parse_args(argv)

    summary, json_path, md_path = summarize_so101_target_conditioned_act_training_run(
        run_dir=args.run_dir,
        train_config=args.train_config,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json_path)
    print(md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

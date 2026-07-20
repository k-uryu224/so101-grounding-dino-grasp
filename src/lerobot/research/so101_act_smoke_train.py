from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lerobot.research.so101_act_dataset_prep import (
    DEFAULT_OUTPUT_DIR as ACT_DATASET_PREP_OUTPUT_DIR,
    generate_so101_act_dataset_prep_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "so101_lab" / "training" / "act_object_target_grasp_v1_10demo_smoke.json"
DEFAULT_BASELINE_PATH = REPO_ROOT / "configs" / "so101_lab" / "baselines" / "object_target_grasp_v1_10demo_set.json"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "so101_lab" / "training_manifests" / "object_target_grasp_v1_10demo_manifest.json"
DEFAULT_AUDIT_PATH = ACT_DATASET_PREP_OUTPUT_DIR / "object_target_grasp_v1_10demo_act_dataset_prep_audit.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "so101_lab" / "act_smoke_train"
DEFAULT_TRAIN_HELP_PATH = DEFAULT_OUTPUT_DIR / "lerobot_train_help_direct_venv.txt"
DEFAULT_TRAIN_ALT_HELP_PATH = DEFAULT_OUTPUT_DIR / "lerobot_scripts_train_help.txt"
SMOKE_PLAN_NAME = "object_target_grasp_v1_10demo_act_smoke_plan"


def generate_so101_act_smoke_train_plan(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    baseline_path: str | Path = DEFAULT_BASELINE_PATH,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    audit_path: str | Path = DEFAULT_AUDIT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[dict[str, Any], Path, Path, Path]:
    config_path = Path(config_path)
    baseline_path = Path(baseline_path)
    manifest_path = Path(manifest_path)
    audit_path = Path(audit_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not audit_path.exists():
        _, _, generated_audit_path, _ = generate_so101_act_dataset_prep_audit(
            baseline_path=baseline_path,
            manifest_path=manifest_path,
            output_dir=audit_path.parent,
        )
        audit_path = generated_audit_path

    config_payload = _read_json(config_path) or {}
    audit_payload = _read_json(audit_path) or {}
    summary = audit_payload.get("summary", {}) if isinstance(audit_payload, dict) else {}
    rows = audit_payload.get("rows", []) if isinstance(audit_payload, dict) else []

    plan = {
        "plan_name": SMOKE_PLAN_NAME,
        "config_path": str(config_path),
        "dataset_set_name": config_payload.get("set_name", "object_target_grasp_v1_10demo_set"),
        "policy_type": config_payload.get("policy_type", "ACT"),
        "train_cli_entrypoint": config_payload.get("train_cli_entrypoint", "lerobot-train"),
        "train_cli_help_path": _choose_cli_help_path(config_payload),
        "train_runs": config_payload.get("train_runs", []),
        "val_runs": config_payload.get("val_runs", []),
        "dataset_roots": [row.get("dataset_root", "") for row in rows],
        "readiness_summary": {
            "total_demos": summary.get("total_demos", 0),
            "pen_count": summary.get("pen_count", 0),
            "white_box_count": summary.get("white_box_count", 0),
            "target_lift_success_count": summary.get("target_lift_success_count", 0),
            "release_drop_at_end_count": summary.get("release_drop_at_end_count", 0),
            "train_count": summary.get("train_count", 0),
            "val_count": summary.get("val_count", 0),
            "act_ready_status_counts_json": summary.get("act_ready_status_counts_json", "{}"),
        },
        "target_balance_summary": {
            "overall": config_payload.get("target_balance", {}),
            "train": config_payload.get("train_target_balance", {}),
            "val": config_payload.get("val_target_balance", {}),
        },
        "mapping_summary": {
            "observation_mapping": config_payload.get("observation_mapping", {}),
            "action_mapping": config_payload.get("action_mapping", {}),
            "camera_mapping": config_payload.get("camera_mapping", {}),
            "target_condition_keys": config_payload.get("target_condition_keys", []),
        },
        "smoke_command_candidates": _build_command_candidates(config_payload, summary),
        "command_status": _build_command_status(config_payload),
        "confirmed_options_json": _build_confirmed_options(config_payload),
        "uncertain_options_json": _build_uncertain_options(config_payload),
        "missing_requirements_json": _build_missing_requirements(config_payload),
        "next_required_step": config_payload.get("next_required_step", "manual_check_train_cli"),
        "manual_checks_before_running": [
            "Verify the dataset merge or equivalent dataset source exists before invoking lerobot-train.",
            "Confirm lerobot-train --help for the exact CLI options on this checkout.",
            "Ensure the wrapper-level camera mapping is not mistaken for dataset image keys.",
            "Keep the run short: 10 steps, batch size 2, minimal eval/save, wandb disabled.",
        ],
        "known_warnings": _build_known_warnings(config_payload, summary),
        "not_full_training_statement": "This is a smoke training plan only. It is not full ACT training and should not be used as a benchmark run.",
        "train_cli_source_note": config_payload.get(
            "train_cli_source_note",
            "The CLI candidate is inferred from src/lerobot/scripts/lerobot_train.py, pyproject.toml, and the existing training docs because the live help command could not be captured in this environment.",
        ),
        "config_snapshot": config_payload,
        "audit_snapshot": {
            "path": str(audit_path),
            "summary": summary,
        },
    }

    json_path = output_dir / f"{SMOKE_PLAN_NAME}.json"
    md_path = output_dir / f"{SMOKE_PLAN_NAME}.md"
    readme_path = output_dir / "README.md"

    json_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = _build_markdown(plan)
    md_path.write_text(md_text, encoding="utf-8")
    readme_path.write_text(_build_readme(plan), encoding="utf-8")
    return plan, json_path, md_path, readme_path


def run_prepare_so101_act_smoke_train(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a smoke ACT training plan for the SO101 target grasp demo set.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--baseline-path", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--audit-path", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    _, json_path, md_path, readme_path = generate_so101_act_smoke_train_plan(
        config_path=args.config_path,
        baseline_path=args.baseline_path,
        manifest_path=args.manifest_path,
        audit_path=args.audit_path,
        output_dir=args.output_dir,
    )
    print(json_path)
    print(md_path)
    print(readme_path)
    return 0


def _build_command_candidates(config_payload: dict[str, Any], summary: dict[str, Any]) -> list[dict[str, Any]]:
    merged_repo = config_payload.get("merged_dataset_repo_id", "<MERGED_OBJECT_TARGET_GRASP_V1_10DEMO_REPO>")
    merged_root = config_payload.get("merged_dataset_root", "<MERGED_OBJECT_TARGET_GRASP_V1_10DEMO_ROOT>")
    policy_repo = config_payload.get("smoke_policy_repo_id", "k-uryu/so101-act-object-target-grasp-v1-10demo-smoke")
    train_runs = config_payload.get("train_runs", [])
    val_runs = config_payload.get("val_runs", [])
    return [
        {
            "candidate": True,
            "command": (
                "./.venv/bin/lerobot-train "
                f"--dataset.repo_id={merged_repo} "
                f"--dataset.root={merged_root} "
                f"--policy.repo_id={policy_repo} "
                "--policy.push_to_hub=false "
                "--steps=10 "
                "--batch_size=2 "
                "--output_dir=results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run "
                "--save_freq=10 "
                "--wandb.enable=false"
            ),
            "notes": (
                "これは実際に 10 step 完走した primary command です。dataset.episodes は外しています。"
            ),
            "assumptions": {
                "train_runs": train_runs,
                "val_runs": val_runs,
                "policy.repo_id": policy_repo,
                "policy.push_to_hub": False,
                "steps": 10,
                "batch_size": 2,
                "output_dir": "results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run",
                "save_freq": 10,
                "wandb.enable": False,
            },
        }
        ,
        {
            "candidate": False,
            "command": (
                "./.venv/bin/lerobot-train "
                f"--dataset.repo_id={merged_repo} "
                f"--dataset.root={merged_root} "
                f"--policy.repo_id={policy_repo} "
                "--policy.push_to_hub=false "
                "'--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]' "
                "--steps=10 "
                "--batch_size=2 "
                "--output_dir=results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run "
                "--save_freq=10 "
                "--wandb.enable=false"
            ),
            "notes": "これは optional command candidate です。zsh では dataset.episodes をクオートしてください。",
            "assumptions": {
                "train_runs": train_runs,
                "val_runs": val_runs,
                "policy.repo_id": policy_repo,
                "policy.push_to_hub": False,
                "steps": 10,
                "batch_size": 2,
                "output_dir": "results/so101_lab/act_smoke_train/object_target_grasp_v1_10demo_act_smoke_run",
                "save_freq": 10,
                "wandb.enable": False,
                "dataset.episodes": "[0,1,2,3,4,5,6,7,8,9]",
                "zsh_quote_required": True,
            },
        },
    ]


def _build_known_warnings(config_payload: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    warnings = list(config_payload.get("expected_limitations", []))
    if summary.get("blocked_count", 0):
        warnings.append("Dataset prep audit reports blocked rows; do not proceed to smoke training yet.")
    warnings.append("Camera mapping is wrapper-artifact-oriented; the current dataset prep audit does not prove image observations exist in the dataset schema.")
    warnings.append("This smoke plan does not create the merged training dataset itself.")
    return warnings


def _build_command_status(config_payload: dict[str, Any]) -> str:
    help_path = Path(_choose_cli_help_path(config_payload))
    if help_path.exists() and help_path.stat().st_size > 0:
        return config_payload.get("command_status", "likely_candidate")
    return config_payload.get("command_status", "blocked_needs_manual_cli_check")


def _build_confirmed_options(config_payload: dict[str, Any]) -> dict[str, list[str]]:
    return config_payload.get(
        "confirmed_options_json",
        {
            "entrypoint": ["lerobot-train"],
            "dataset": ["dataset.repo_id", "dataset.root"],
            "policy": ["policy.repo_id", "policy.push_to_hub"],
            "training": ["steps", "batch_size", "output_dir", "save_freq"],
            "logging": ["wandb.enable"],
        },
    )


def _build_uncertain_options(config_payload: dict[str, Any]) -> dict[str, list[str]]:
    return config_payload.get(
        "uncertain_options_json",
        {
            "dataset": ["dataset.episodes exact serialization", "dataset.episodes glob escaping in zsh"],
            "training": ["use_policy_training_preset", "eval_freq", "save_checkpoint", "wandb.mode"],
            "environment": ["env.* keys for this smoke plan"],
        },
    )


def _build_missing_requirements(config_payload: dict[str, Any]) -> list[str]:
    missing = config_payload.get("missing_requirements_json")
    if isinstance(missing, list):
        return missing
    return ["merged_dataset_export", "train_cli_help_capture"]


def _choose_cli_help_path(config_payload: dict[str, Any]) -> str:
    for candidate in (
        config_payload.get("train_cli_help_path"),
        str(DEFAULT_TRAIN_HELP_PATH),
        str(DEFAULT_TRAIN_ALT_HELP_PATH),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return str(DEFAULT_TRAIN_HELP_PATH)


def _build_markdown(plan: dict[str, Any]) -> str:
    lines = [
        f"# {plan['plan_name']}",
        "",
        "このファイルは ACT smoke training の準備メモです。full training ではありません。",
        "",
        "## Summary",
        f"- config_path: `{plan['config_path']}`",
        f"- dataset_set_name: `{plan['dataset_set_name']}`",
        f"- policy_type: `{plan['policy_type']}`",
        f"- train_cli_entrypoint: `{plan['train_cli_entrypoint']}`",
        f"- train_cli_help_path: `{plan['train_cli_help_path']}`",
        f"- command_status: `{plan['command_status']}`",
        f"- train_count: {plan['readiness_summary']['train_count']}",
        f"- val_count: {plan['readiness_summary']['val_count']}",
        f"- target_balance_summary: `{json.dumps(plan['target_balance_summary'], ensure_ascii=False)}`",
        "",
        "## CLI Summary",
        f"- confirmed_options_json: `{json.dumps(plan['confirmed_options_json'], ensure_ascii=False)}`",
        f"- uncertain_options_json: `{json.dumps(plan['uncertain_options_json'], ensure_ascii=False)}`",
        f"- missing_requirements_json: `{json.dumps(plan['missing_requirements_json'], ensure_ascii=False)}`",
        f"- next_required_step: `{plan['next_required_step']}`",
        "",
        "## Mapping",
        f"- observation_mapping: `{json.dumps(plan['mapping_summary']['observation_mapping'], ensure_ascii=False)}`",
        f"- action_mapping: `{json.dumps(plan['mapping_summary']['action_mapping'], ensure_ascii=False)}`",
        f"- camera_mapping: `{json.dumps(plan['mapping_summary']['camera_mapping'], ensure_ascii=False)}`",
        "",
        "## Command Candidates",
    ]
    for index, item in enumerate(plan["smoke_command_candidates"], start=1):
        label = "Primary" if index == 1 else "Optional"
        lines.append(f"- {label}: `{item['command']}`")
        lines.append(f"  - {item['notes']}")
    lines.extend(
        [
            "",
            "## Manual Checks",
        ]
    )
    for item in plan["manual_checks_before_running"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            "## Known Warnings",
        ]
    )
    for item in plan["known_warnings"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append(plan["not_full_training_statement"])
    return "\n".join(lines) + "\n"


def _build_readme(plan: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# ACT smoke train plan",
            "",
            f"- 目的: {plan['plan_name']}",
            f"- 使う 10 demo set: `{plan['dataset_set_name']}`",
            f"- train / val split: {len(plan['train_runs'])} / {len(plan['val_runs'])}",
            f"- train_cli_entrypoint: `{plan['train_cli_entrypoint']}`",
            f"- train_cli_help_path: `{plan['train_cli_help_path']}`",
            f"- command_status: `{plan['command_status']}`",
            "- primary command は `--dataset.episodes` を含みません。",
            "- zsh では `--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]` が glob と解釈されるため、optional candidate を使う場合は `'--dataset.episodes=[0,1,2,3,4,5,6,7,8,9]'` のようにクオートしてください。",
            "- mapping は smoke plan JSON を確認してください",
            "- 実行前チェックは merged dataset の export、CLI options の確認、camera key の扱いです",
            "- full training ではありません",
            "- candidate command は `./.venv/bin/lerobot-train` ベースで最終確認が必要です",
            f"- next_required_step: `{plan['next_required_step']}`",
            "",
        ]
    )


def _read_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

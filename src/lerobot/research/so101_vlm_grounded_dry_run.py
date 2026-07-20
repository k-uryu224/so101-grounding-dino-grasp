from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from lerobot.research.so101_target_condition import TARGET_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TARGET_NAMES_CONFIG = REPO_ROOT / "configs" / "so101_lab" / "target_condition" / "target_names_v1.json"
DEFAULT_LOG_DIR = REPO_ROOT / "results" / "so101_lab" / "vlm_grounded_dry_run"


@dataclass(frozen=True)
class GroundedStepRecord:
    step: int
    instruction: str
    raw_vlm_output: dict[str, Any]
    raw_target_name: str | None
    normalized_target_name: str
    target_name_match: bool
    instruction_target_match: bool | str | None
    target_visible: bool
    confidence: float
    target_location: str
    target_grid: dict[str, Any]
    selected_primitive: str
    simulated_target_grid_before: dict[str, Any]
    simulated_target_grid_after: dict[str, Any]
    dry_run: bool
    executed: bool


def build_grounded_vlm_prompt(instruction: str, target_name: str | None = None) -> str:
    target_names_text = ", ".join(TARGET_NAMES)
    prompt = (
        "You are observing a robot workspace.\n"
        "Given the user instruction, identify the target object in the image.\n"
        "Return a strict JSON object.\n\n"
        f"User instruction:\n{instruction}\n\n"
        f"Canonical target names: {target_names_text}\n"
    )
    if target_name:
        prompt += f"Requested target name hint: {target_name}\n"
    prompt += (
        "\nReturn:\n"
        "{\n"
        '  "target_name": string,\n'
        '  "target_visible": boolean,\n'
        '  "target_location": string,\n'
        '  "confidence": number,\n'
        '  "reason": string,\n'
        '  "matched_from_instruction": boolean | \"ambiguous\",\n'
        '  "instruction_text": string\n'
        "}\n"
    )
    return prompt


def normalize_grounded_target_name(raw_target_name: str | None, requested_target_name: str | None = None) -> str:
    normalized_raw = _normalize_text(raw_target_name)
    if not normalized_raw:
        requested = _normalize_text(requested_target_name)
        return requested if requested in TARGET_NAMES else "unknown"

    if any(token in normalized_raw for token in _PEN_ALIASES):
        return "pen"
    if any(token in normalized_raw for token in _WHITE_BOX_ALIASES):
        return "white_box"
    requested = _normalize_text(requested_target_name)
    if requested in TARGET_NAMES and requested in normalized_raw:
        return requested
    if normalized_raw in TARGET_NAMES:
        return normalized_raw
    return "unknown"


def infer_instruction_target_match(instruction: str, normalized_target_name: str) -> bool | str | None:
    explicit_target = _infer_instruction_target(instruction)
    if explicit_target is None or explicit_target == "ambiguous":
        return "ambiguous"
    return explicit_target == normalized_target_name


def parse_target_location_to_grid(target_location: str) -> dict[str, Any]:
    normalized = _normalize_text(target_location)
    x = 0.0
    x_label = "center"
    if _contains_any(normalized, ("left", "left side", "leftside", "左", "左側", "左側の")):
        x = -1.0
        x_label = "left"
    elif _contains_any(normalized, ("right", "right side", "rightside", "右", "右側", "右側の")):
        x = 1.0
        x_label = "right"

    y = 0.0
    y_label = "center"
    if _contains_any(normalized, ("front", "near", "前", "手前")):
        y = 1.0
        y_label = "front"
    elif _contains_any(normalized, ("back", "far", "rear", "奥", "後", "後方")):
        y = -1.0
        y_label = "back"
    elif _contains_any(normalized, ("middle", "center", "centre", "middle center", "中央", "中央付近", "unknown", "不明")):
        y = 0.0
        y_label = "center"

    if _contains_any(normalized, ("center", "centre", "middle", "中央")) and not _contains_any(normalized, ("front", "near", "back", "far", "rear")):
        x = 0.0
        x_label = "center"

    if not normalized or normalized == "unknown":
        x = 0.0
        y = 0.0
        x_label = "center"
        y_label = "center"

    return {"x": x, "y": y, "x_label": x_label, "y_label": y_label}


def select_primitive_from_grounded_target(
    *,
    target_visible: bool,
    confidence: float,
    instruction_target_match: bool | str | None,
    target_grid: dict[str, Any],
    confidence_threshold: float,
) -> str:
    if not target_visible:
        return "reobserve_or_stop"
    if confidence < confidence_threshold:
        return "stop_low_confidence"
    if instruction_target_match is False:
        return "stop_instruction_target_mismatch"
    x = float(target_grid.get("x", 0.0))
    y = float(target_grid.get("y", 0.0))
    if x < 0:
        return "move_left_small"
    if x > 0:
        return "move_right_small"
    if y > 0:
        return "move_forward_small"
    if y < 0:
        return "move_back_small"
    return "centered_candidate"


def _run_so101_vlm_grounded_dry_run_impl(
    *,
    instruction: str,
    target_name: str | None = None,
    max_steps: int = 5,
    confidence_threshold: float = 0.6,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    image_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_dir = log_dir / f"grounded_dry_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    prompt = build_grounded_vlm_prompt(instruction, target_name)
    inferred_target_name = _infer_instruction_target(instruction)
    requested_target_name = _normalize_text(target_name) if target_name else (
        inferred_target_name if inferred_target_name in TARGET_NAMES else "pen"
    )
    raw_target_name = _mock_raw_target_name(instruction, requested_target_name)
    normalized_target_name = normalize_grounded_target_name(raw_target_name, requested_target_name)
    target_name_match = normalized_target_name != "unknown"
    instruction_target_match = infer_instruction_target_match(instruction, normalized_target_name)
    if instruction_target_match == "ambiguous" and requested_target_name in TARGET_NAMES:
        raw_target_name = _mock_raw_target_name(instruction, requested_target_name)
        normalized_target_name = normalize_grounded_target_name(raw_target_name, requested_target_name)
    target_visible = True
    confidence = 0.82
    target_location = _mock_target_location(instruction, normalized_target_name)
    target_grid = parse_target_location_to_grid(target_location)

    steps: list[GroundedStepRecord] = []
    primitive_sequence: list[str] = []
    simulated_grid = dict(target_grid)
    final_selected_primitive = "centered_candidate"
    target_reached_candidate = False

    for step_index in range(max_steps):
        selected_primitive = select_primitive_from_grounded_target(
            target_visible=target_visible,
            confidence=confidence,
            instruction_target_match=instruction_target_match,
            target_grid=simulated_grid,
            confidence_threshold=confidence_threshold,
        )
        final_selected_primitive = selected_primitive
        primitive_sequence.append(selected_primitive)
        before_grid = dict(simulated_grid)
        after_grid = dict(simulated_grid)
        if selected_primitive == "move_left_small":
            after_grid["x"] = min(0.0, float(after_grid["x"]) + 1.0)
            after_grid["x_label"] = "center" if after_grid["x"] == 0.0 else "left"
        elif selected_primitive == "move_right_small":
            after_grid["x"] = max(0.0, float(after_grid["x"]) - 1.0)
            after_grid["x_label"] = "center" if after_grid["x"] == 0.0 else "right"
        elif selected_primitive == "move_forward_small":
            after_grid["y"] = max(0.0, float(after_grid["y"]) - 1.0)
            after_grid["y_label"] = "center" if after_grid["y"] == 0.0 else "front"
        elif selected_primitive == "move_back_small":
            after_grid["y"] = min(0.0, float(after_grid["y"]) + 1.0)
            after_grid["y_label"] = "center" if after_grid["y"] == 0.0 else "back"
        else:
            after_grid = dict(simulated_grid)

        raw_vlm_output = {
            "target_name": raw_target_name,
            "target_visible": target_visible,
            "target_location": target_location,
            "confidence": confidence,
            "reason": _mock_reason_from_instruction(instruction, normalized_target_name, target_location),
            "matched_from_instruction": instruction_target_match,
            "instruction_text": instruction,
        }
        steps.append(
            GroundedStepRecord(
                step=step_index,
                instruction=instruction,
                raw_vlm_output=raw_vlm_output,
                raw_target_name=raw_target_name,
                normalized_target_name=normalized_target_name,
                target_name_match=target_name_match,
                instruction_target_match=instruction_target_match,
                target_visible=target_visible,
                confidence=confidence,
                target_location=target_location,
                target_grid=dict(target_grid),
                selected_primitive=selected_primitive,
                simulated_target_grid_before=before_grid,
                simulated_target_grid_after=after_grid,
                dry_run=True,
                executed=False,
            )
        )
        simulated_grid = after_grid
        if selected_primitive in {
            "reobserve_or_stop",
            "stop_low_confidence",
            "stop_instruction_target_mismatch",
            "centered_candidate",
        }:
            if selected_primitive == "centered_candidate":
                target_reached_candidate = True
            break

    step_log_path = run_dir / "steps.jsonl"
    summary_path = run_dir / "summary.json"
    markdown_path = run_dir / "summary.md"
    metadata_path = run_dir / "metadata.json"

    step_log_path.write_text(
        "\n".join(json.dumps(_step_record_to_dict(step), ensure_ascii=False) for step in steps) + "\n",
        encoding="utf-8",
    )

    summary = {
        "phase": "grounded_dry_run",
        "instruction": instruction,
        "requested_target_name": _normalize_text(target_name) if target_name else "",
        "raw_target_name": raw_target_name,
        "normalized_target_name": normalized_target_name,
        "target_name_match": target_name_match,
        "instruction_target_match": instruction_target_match,
        "instruction_target_expected": _infer_instruction_target(instruction),
        "target_visible": target_visible,
        "confidence": confidence,
        "target_location": target_location,
        "target_grid": target_grid,
        "max_steps": max_steps,
        "confidence_threshold": confidence_threshold,
        "steps_evaluated": len(steps),
        "final_selected_primitive": final_selected_primitive,
        "primitive_sequence": primitive_sequence,
        "target_reached_candidate": target_reached_candidate,
        "completed": True,
        "dry_run": True,
        "executed": False,
        "log_dir": str(log_dir),
        "run_dir": str(run_dir),
        "step_log_path": str(step_log_path),
        "summary_path": str(summary_path),
        "metadata_path": str(metadata_path),
        "prompt": prompt,
        "image_path": str(image_path) if image_path is not None else "",
        "target_names_config": str(DEFAULT_TARGET_NAMES_CONFIG),
    }

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(_build_markdown(summary), encoding="utf-8")
    metadata = {
        **summary,
        "steps": [_step_record_to_dict(step) for step in steps],
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary, summary_path, markdown_path


def run_so101_vlm_grounded_dry_run(
    *,
    instruction: str,
    target_name: str | None = None,
    max_steps: int = 5,
    confidence_threshold: float = 0.6,
    log_dir: str | Path = DEFAULT_LOG_DIR,
    image_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    return _run_so101_vlm_grounded_dry_run_impl(
        instruction=instruction,
        target_name=target_name,
        max_steps=max_steps,
        confidence_threshold=confidence_threshold,
        log_dir=log_dir,
        image_path=image_path,
    )


def run_so101_vlm_grounded_dry_run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a SO101 grounded VLM dry-run.")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--target-name", default=None)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--image-path", default=None)
    args = parser.parse_args(argv)

    summary, summary_path, markdown_path = _run_so101_vlm_grounded_dry_run_impl(
        instruction=args.instruction,
        target_name=args.target_name,
        max_steps=args.max_steps,
        confidence_threshold=args.confidence_threshold,
        log_dir=args.log_dir,
        image_path=args.image_path,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary_path)
    print(markdown_path)
    return 0


def _mock_raw_target_name(instruction: str, requested_target_name: str) -> str:
    explicit = _infer_instruction_target(instruction)
    if explicit == "white_box":
        return "white box"
    if explicit == "pen":
        if _contains_any(_normalize_text(instruction), ("左", "left", "細長い", "slender", "long")):
            return "the pen"
        return "pen"
    if requested_target_name == "white_box":
        return "white box"
    if requested_target_name == "pen":
        return "pen"
    return "object"


def _mock_target_location(instruction: str, normalized_target_name: str) -> str:
    normalized = _normalize_text(instruction)
    x_part = "center"
    if _contains_any(normalized, ("left", "左")):
        x_part = "left"
    elif _contains_any(normalized, ("right", "右")):
        x_part = "right"

    y_part = "center"
    if _contains_any(normalized, ("front", "手前", "近", "near")):
        y_part = "front"
    elif _contains_any(normalized, ("back", "奥", "far", "rear")):
        y_part = "back"

    if x_part == "center" and y_part == "center":
        if normalized_target_name == "pen":
            return "front center"
        if normalized_target_name == "white_box":
            return "front center"
    if x_part == "center":
        return y_part if y_part != "center" else "center"
    if y_part == "center":
        return x_part
    return f"{x_part} {y_part}"


def _mock_reason_from_instruction(instruction: str, normalized_target_name: str, target_location: str) -> str:
    if _infer_instruction_target(instruction) == "ambiguous":
        return f"Instruction is ambiguous; using {normalized_target_name} at {target_location} as the grounded candidate."
    return f"Grounded {normalized_target_name} at {target_location} from the instruction."


def _infer_instruction_target(instruction: str) -> str | None | str:
    normalized = _normalize_text(instruction)
    if not normalized:
        return None

    explicit_pen = _contains_any(
        normalized,
        (
            "pen",
            "ペン",
            "細長い",
            "細い",
            "slender",
            "long thin",
            "long object",
            "long thing",
        ),
    )
    explicit_white_box = _contains_any(
        normalized,
        (
            "white box",
            "white_box",
            "whitebox",
            "white object",
            "white cube",
            "white rectangular",
            "box",
            "箱",
            "白い箱",
            "白箱",
            "eraser",
            "消しゴム",
        ),
    )
    if explicit_pen and explicit_white_box:
        return "ambiguous"
    if explicit_pen:
        return "pen"
    if explicit_white_box:
        return "white_box"
    if _contains_any(normalized, ("左", "left", "右", "right", "中央", "center", "middle", "真ん中", "front", "back", "前", "後", "奥", "手前", "細長いもの", "物体", "もの", "object")):
        return "ambiguous"
    return None


def _normalize_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


_PEN_ALIASES = (
    "pen",
    "ペン",
    "black pen",
    "the pen",
    "long thin",
    "slender",
    "細長い",
    "細い",
)

_WHITE_BOX_ALIASES = (
    "white_box",
    "white box",
    "whitebox",
    "white object",
    "white cube",
    "white rectangular",
    "box",
    "箱",
    "白い箱",
    "白箱",
    "eraser",
    "消しゴム",
)


def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(pattern in text for pattern in patterns)


def _step_record_to_dict(step: GroundedStepRecord) -> dict[str, Any]:
    payload = {
        "step": step.step,
        "instruction": step.instruction,
        "raw_vlm_output": step.raw_vlm_output,
        "raw_target_name": step.raw_target_name,
        "normalized_target_name": step.normalized_target_name,
        "target_name_match": step.target_name_match,
        "instruction_target_match": step.instruction_target_match,
        "target_visible": step.target_visible,
        "confidence": step.confidence,
        "target_location": step.target_location,
        "target_grid": step.target_grid,
        "selected_primitive": step.selected_primitive,
        "simulated_target_grid_before": step.simulated_target_grid_before,
        "simulated_target_grid_after": step.simulated_target_grid_after,
        "dry_run": step.dry_run,
        "executed": step.executed,
    }
    return payload


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 grounded dry-run",
        "",
        f"- instruction: `{summary['instruction']}`",
        f"- requested_target_name: `{summary['requested_target_name']}`",
        f"- raw_target_name: `{summary['raw_target_name']}`",
        f"- normalized_target_name: `{summary['normalized_target_name']}`",
        f"- target_name_match: `{summary['target_name_match']}`",
        f"- instruction_target_match: `{summary['instruction_target_match']}`",
        f"- target_visible: `{summary['target_visible']}`",
        f"- confidence: `{summary['confidence']}`",
        f"- target_location: `{summary['target_location']}`",
        f"- target_grid: `{summary['target_grid']}`",
        f"- max_steps: `{summary['max_steps']}`",
        f"- steps_evaluated: `{summary['steps_evaluated']}`",
        f"- final_selected_primitive: `{summary['final_selected_primitive']}`",
        f"- target_reached_candidate: `{summary['target_reached_candidate']}`",
        f"- completed: `{summary['completed']}`",
        f"- dry_run: `{summary['dry_run']}`",
        f"- executed: `{summary['executed']}`",
        "",
        "## Primitive Sequence",
        "",
        ", ".join(f"`{primitive}`" for primitive in summary["primitive_sequence"]) or "`(empty)`",
    ]
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- テキスト指示から対象物を粗く grounding し、grid と primitive 候補に変換する dry-run です。",
            "- 実機 primitive 実行はしません。",
            "- instruction が曖昧な場合は `ambiguous` として扱い、即 mismatch stop しません。",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(run_so101_vlm_grounded_dry_run_cli())

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (REPO_ROOT, SCRIPT_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


PHASE7_MAKING_POINTS = [
    "ACT baseline は state-only であり、VLM は action に介入しません。",
    "VLM は rollout 前の scene observation と audit metadata を作る補助です。",
    "target-conditioned な評価ログを残すために、scene observation と rollout 結果を対応づけます。",
]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"comparison summary not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _format_bool(value: Any) -> str:
    return "true" if bool(value) else "false"


def build_phase7_research_summary(comparison_summary_path: Path) -> dict[str, Any]:
    comparison_summary = _read_json(comparison_summary_path)
    runs = comparison_summary.get("runs", [])
    targets = comparison_summary.get("targets", {})
    successful_runs = int(comparison_summary.get("success_count", 0))
    slow_loop_warning_count = int(comparison_summary.get("slow_loop_warning_count", 0))

    summary = {
        "phase": "phase7_research_summary",
        "act_baseline": "state-only",
        "vlm_role": "metadata_only",
        "vlm_affects_action": False,
        "targets": ["pen", "white_box"],
        "successful_runs": successful_runs,
        "slow_loop_warning_count": slow_loop_warning_count,
        "comparison_summary_path": str(comparison_summary_path),
        "runs": runs,
        "targets_summary": targets,
        "research_positioning": {
            "line_1": "ACT baseline は state-only です。",
            "line_2": "VLM は action に使わず、scene observation と audit metadata に留めています。",
            "line_3": "これは VLA / vision-conditioned policy への橋渡し段階です。",
        },
        "experimental_constraints": [
            "実機ロボットは動かさない。",
            "ACT checkpoint は変更しない。",
            "training はしない。",
            "hub push はしない。",
        ],
        "next_research_steps": [
            "VLM metadata を rollout 成功/失敗ラベルと対応づける。",
            "target_visible=false の場合の rollout を記録して比較する。",
            "VLM による事前安全チェックを追加する。",
            "その後、VLM output を action selection へ弱く接続する。",
            "本命は VLA / vision-conditioned policy である。",
        ],
    }
    return summary


def _build_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SO101 VLM rollout research summary",
        "",
        "## 研究上の位置づけ",
        "",
        "ここでは、Phase 5/6 の結果を研究メモとして固定します。",
        "",
        *[f"- {line}" for line in PHASE7_MAKING_POINTS],
        "",
        "## 実装済み pipeline",
        "",
        "- overhead camera capture",
        "- pasaana / llava:latest scene observer",
        "- target_name requested label enforcement",
        "- batch eval",
        "- rollout metadata attachment",
        "- audit summary",
        "- comparison summary",
        "",
        "## 成功した実機評価",
        "",
        f"- 成功 run 数: `{summary['successful_runs']}`",
        f"- targets: `{', '.join(summary['targets'])}`",
        f"- slow_loop_warning_count: `{summary['slow_loop_warning_count']}`",
        "",
        "### 実験結果表",
        "",
        "| target_name | target_visible | confidence | target_name_match | validation_valid | rollout_executed | rollout_returncode | episode_saved | rollout_finished | slow_loop_warning_detected |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in summary["runs"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(run.get("target_name")),
                    str(run.get("target_visible")),
                    str(run.get("confidence")),
                    str(run.get("target_name_match")),
                    str(run.get("validation_valid")),
                    str(run.get("rollout_executed")),
                    str(run.get("rollout_returncode")),
                    str(run.get("episode_saved")),
                    str(run.get("rollout_finished")),
                    str(run.get("slow_loop_warning_detected")),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## 重要な制約",
            "",
            "- 現時点では VLM は行動に未介入です。",
            "- ACT は画像も言語も見ていない state-only baseline です。",
            "- ここで扱っているのは target-conditioned policy ではなく、target-conditioned audit metadata です。",
            "- VLA / vision-conditioned policy への橋渡し段階です。",
            "",
            "## 次の研究ステップ",
            "",
            "- VLM metadata を rollout 成功/失敗ラベルと対応づける。",
            "- target_visible=false の場合の rollout を記録して比較する。",
            "- VLM による事前安全チェックを追加する。",
            "- その後、VLM output を action selection へ弱く接続する。",
            "- 本命は VLA / vision-conditioned policy です。",
            "",
            "## 比較元",
            "",
            f"- comparison_summary_path: `{summary['comparison_summary_path']}`",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def write_phase7_research_summary(comparison_summary_path: Path, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_phase7_research_summary(comparison_summary_path)
    json_path = output_dir / "phase7_research_summary.json"
    md_path = output_dir / "phase7_research_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_build_markdown(summary), encoding="utf-8")
    summary["phase7_research_summary_json_path"] = str(json_path)
    summary["phase7_research_summary_md_path"] = str(md_path)
    return summary


def build_so101_vlm_rollout_research_summary(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a SO101 VLM rollout research summary.")
    parser.add_argument("--comparison_summary", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)

    summary = write_phase7_research_summary(args.comparison_summary, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(summary["phase7_research_summary_json_path"])
    print(summary["phase7_research_summary_md_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(build_so101_vlm_rollout_research_summary())

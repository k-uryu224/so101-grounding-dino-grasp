#!/usr/bin/env python

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from lerobot.research.episodic_memory import HeuristicEpisodicMemoryStore, TrialMemoryRecord, build_retrieved_memory_text
from lerobot.research.grid_renderer import GridRenderState, GridRenderer
from lerobot.research.route_candidates import (
    RouteCandidate,
    RouteCandidateGenerator,
    RouteMemoryScore,
    build_route_annotations,
    compute_route_memory_scores,
    route_candidates_to_json,
)
from lerobot.research.visual_prompt import (
    MemoryGuidedVisualPromptGenerator,
    StaticVisualPromptGenerator,
    VisualAnnotation,
)
from lerobot.research.vlm_prompts import DEFAULT_TASK_INSTRUCTION, build_vlm_route_system_prompt, build_vlm_route_user_prompt, build_vlm_system_prompt, build_vlm_user_prompt


VISUAL_CONDITIONS = (
    "raw_image",
    "raw_text_memory",
    "summary_text_memory",
    "static_visual_prompt",
    "memory_guided_visual_prompt",
    "hybrid_memory_guided_visual_prompt",
    "route_candidates",
    "memory_guided_route_candidates",
)


@dataclass
class PreparedVisualStep:
    raw_image_path: str
    annotated_image_path: str
    annotations: list[VisualAnnotation]
    retrieved_memory_ids: tuple[str, ...]
    retrieved_memory_text: str
    memory_retrieval_latency_sec: float
    image_render_latency_sec: float
    annotation_latency_sec: float
    prompt_text: str
    visual_prompt_used: bool
    route_candidates_json: str = ""
    route_memory_scores_json: str = ""
    route_candidates: list[RouteCandidate] = field(default_factory=list)
    route_memory_scores: dict[str, RouteMemoryScore] = field(default_factory=dict)
    route_source_memory_ids: tuple[str, ...] = ()


def prepare_visual_step(
    *,
    renderer: GridRenderer,
    grid_state: GridRenderState,
    condition: str,
    output_dir: Path,
    trial_id: int,
    step_id: int,
    episodic_memory: HeuristicEpisodicMemoryStore,
    memory_text: str,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    cell_size: int = 128,
    use_memory: bool = True,
    trial_memories: list[TrialMemoryRecord] | None = None,
) -> PreparedVisualStep:
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    raw_image_path = image_dir / f"trial_{trial_id:03d}_step_{step_id:03d}_raw.png"
    annotated_suffix = {
        "raw_image": "raw",
        "raw_text_memory": "raw_text",
        "summary_text_memory": "summary_text",
        "static_visual_prompt": "static",
        "memory_guided_visual_prompt": "memory_guided",
        "hybrid_memory_guided_visual_prompt": "hybrid",
        "route_candidates": "route_candidates",
        "memory_guided_route_candidates": "memory_guided_route_candidates",
    }[condition]
    annotated_image_path = image_dir / f"trial_{trial_id:03d}_step_{step_id:03d}_{annotated_suffix}.png"

    render_start = time.perf_counter()
    renderer.render(grid_state, str(raw_image_path), annotations=None, cell_size=cell_size)
    image_render_latency_sec = time.perf_counter() - render_start

    retrieval_start = time.perf_counter()
    retrieved = []
    if use_memory and condition in {"memory_guided_visual_prompt", "hybrid_memory_guided_visual_prompt"}:
        retrieved = episodic_memory.retrieve(
            map_id=grid_state.map_id,
            current_position=grid_state.current_position,
            target_position=grid_state.target_position,
            obstacle_positions=grid_state.obstacle_positions,
        )
    memory_retrieval_latency_sec = time.perf_counter() - retrieval_start
    retrieved_text = build_retrieved_memory_text(retrieved)

    annotation_start = time.perf_counter()
    annotations: list[VisualAnnotation] = []
    route_candidates: list[RouteCandidate] = []
    route_memory_scores: dict[str, RouteMemoryScore] = {}
    route_candidates_json = ""
    route_memory_scores_json = ""
    route_source_memory_ids: tuple[str, ...] = ()
    route_trial_memories = trial_memories or []

    if condition == "static_visual_prompt":
        annotations = StaticVisualPromptGenerator().generate(grid_state)
    elif condition in {"memory_guided_visual_prompt", "hybrid_memory_guided_visual_prompt"}:
        annotations = MemoryGuidedVisualPromptGenerator().generate(grid_state, retrieved)
    elif condition in {"route_candidates", "memory_guided_route_candidates"}:
        route_candidates = RouteCandidateGenerator().generate(grid_state)
        route_memory_scores = compute_route_memory_scores(
            route_candidates,
            route_trial_memories if condition == "memory_guided_route_candidates" and use_memory else [],
        )
        annotations = build_route_annotations(
            route_candidates,
            route_memory_scores,
            memory_guided=condition == "memory_guided_route_candidates" and use_memory,
            memories=route_trial_memories if use_memory else [],
        )
        route_candidates_json = route_candidates_to_json(route_candidates)
        route_memory_scores_json = json.dumps(
            {
                route_id: {
                    "score": score.score,
                    "failure_count": score.failure_count,
                    "success_count": score.success_count,
                    "collision_risk_count": score.collision_risk_count,
                    "timeout_count": score.timeout_count,
                    "loop_count": score.loop_count,
                    "source_memory_ids": score.source_memory_ids,
                }
                for route_id, score in route_memory_scores.items()
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        route_source_memory_ids = tuple(
            sorted(
                {
                    memory_id
                    for score in route_memory_scores.values()
                    for memory_id in score.source_memory_ids
                }
            )
        )

    if annotations:
        renderer.render(grid_state, str(annotated_image_path), annotations=annotations, cell_size=cell_size)
    else:
        annotated_image_path = raw_image_path
    annotation_latency_sec = time.perf_counter() - annotation_start

    effective_memory_text = memory_text
    if condition == "hybrid_memory_guided_visual_prompt":
        effective_memory_text = retrieved_text or memory_text
    elif condition not in {"raw_text_memory", "summary_text_memory"}:
        effective_memory_text = ""

    if condition in {"route_candidates", "memory_guided_route_candidates"}:
        prompt_text = build_vlm_route_system_prompt() + "\n\n" + build_vlm_route_user_prompt(
            task_instruction=task_instruction,
            condition=condition,
            route_candidates_json=route_candidates_json,
        )
    else:
        prompt_text = build_vlm_system_prompt() + "\n\n" + build_vlm_user_prompt(
            task_instruction=task_instruction,
            condition=condition,
            memory_text=effective_memory_text,
        )

    return PreparedVisualStep(
        raw_image_path=str(raw_image_path),
        annotated_image_path=str(annotated_image_path),
        annotations=annotations,
        retrieved_memory_ids=tuple(memory.memory_id for memory in retrieved),
        retrieved_memory_text=retrieved_text,
        memory_retrieval_latency_sec=memory_retrieval_latency_sec,
        image_render_latency_sec=image_render_latency_sec,
        annotation_latency_sec=annotation_latency_sec,
        prompt_text=prompt_text,
        visual_prompt_used=bool(annotations),
        route_candidates_json=route_candidates_json,
        route_memory_scores_json=route_memory_scores_json,
        route_candidates=route_candidates,
        route_memory_scores=route_memory_scores,
        route_source_memory_ids=route_source_memory_ids,
    )

#!/usr/bin/env python

from pathlib import Path

import requests

from lerobot.research.grid_renderer import GridRenderState, GridRenderer
from lerobot.research.local_llm_grid import (
    ActionDecision,
    ActionPolicy,
    GridScenario,
    KeywordStatsMemory,
    NoMemory,
    OllamaActionPolicy,
    OllamaVLMActionPolicy,
    RawAppendMemory,
    RecentKMemory,
    RuleBasedPolicy,
    ShortNaturalSummaryMemory,
    SimpleRetrievalMemory,
    TooShortSummaryMemory,
    compute_oracle_actions,
    parse_action_output,
    run_experiment,
    run_trial,
    run_visual_experiment,
)
from lerobot.research.robot_safety import validate_robot_command
from lerobot.research.visual_prompt import (
    MemoryGuidedVisualPromptGenerator,
    StaticVisualPromptGenerator,
    VisualAnnotation,
)
from lerobot.research.episodic_memory import HeuristicEpisodicMemoryStore, TrialMemoryRecord, build_episodic_memory_record
from lerobot.research.vlm_client import OllamaVLMClient
from lerobot.research.route_candidates import (
    RouteCandidateGenerator,
    compute_route_memory_scores,
    parse_route_output,
)


class StaticPolicy(ActionPolicy):
    def __init__(self, decisions: list[ActionDecision], name: str = "static") -> None:
        self._decisions = decisions
        self._name = name
        self._index = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def agent_type(self) -> str:
        return "static"

    @property
    def model_name(self) -> str:
        return self._name

    def select_action(self, scenario, current_position, memory_text, trial_id, step_id):
        decision = self._decisions[min(self._index, len(self._decisions) - 1)]
        self._index += 1
        return decision


class DummyResponse:
    def __init__(self, status_code: int, payload: dict, url: str) -> None:
        self.status_code = status_code
        self._payload = payload
        self.url = url

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error for url: {self.url}")


class DummySession:
    def __init__(self, get_responses: list[DummyResponse], post_responses: list[DummyResponse]) -> None:
        self.get_responses = get_responses
        self.post_responses = post_responses
        self.get_calls: list[str] = []
        self.post_calls: list[tuple[str, dict]] = []

    def get(self, url, timeout):
        self.get_calls.append(url)
        return self.get_responses[len(self.get_calls) - 1]

    def post(self, url, json, timeout):
        self.post_calls.append((url, json))
        return self.post_responses[len(self.post_calls) - 1]


def make_decision(
    action: str,
    *,
    valid: bool = True,
    error_type: str = "",
    error_message: str = "",
) -> ActionDecision:
    return ActionDecision(
        llm_output=f'{{"action":"{action}"}}' if valid else "not-json",
        parsed_action=action,
        valid_output=valid,
        latency_sec=0.01,
        prompt_length_chars=42,
        prompt_token_length_approx=10,
        error_type=error_type,
        error_message=error_message,
        parsed_payload={"action": action} if valid else {},
    )


def simple_scenario() -> GridScenario:
    return GridScenario(
        width=3,
        height=3,
        start=(0, 0),
        target=(2, 2),
        obstacles=((1, 1),),
        max_steps=6,
        map_id="simple_reach",
    )


def test_rule_based_policy_reaches_target():
    outcome = run_trial(simple_scenario(), RuleBasedPolicy(), trial_id=1, memory_text="")
    assert outcome.trial_record.result == "success"
    assert outcome.trial_record.final_position == (2, 2)
    assert outcome.trial_record.steps_taken == 4


def test_compute_oracle_actions_allows_multiple_shortest_moves():
    oracle_actions = compute_oracle_actions(simple_scenario(), (0, 0))
    assert set(oracle_actions) == {"right", "forward"}


def test_collision_detection_with_wall():
    policy = StaticPolicy([make_decision("left")])
    outcome = run_trial(simple_scenario(), policy, trial_id=1, memory_text="")
    assert outcome.trial_record.result == "collision"
    assert outcome.step_records[0].collision


def test_invalid_output_ends_trial():
    policy = StaticPolicy([make_decision("invalid", valid=False)])
    outcome = run_trial(simple_scenario(), policy, trial_id=1, memory_text="")
    assert outcome.trial_record.result == "invalid_output"
    assert not outcome.trial_record.valid_output


def test_request_error_is_classified_separately():
    policy = StaticPolicy([
        make_decision(
            "invalid",
            valid=False,
            error_type="request_error",
            error_message="connection refused",
        )
    ])
    outcome = run_trial(simple_scenario(), policy, trial_id=1, memory_text="")
    assert outcome.trial_record.result == "request_error"
    assert outcome.trial_record.error_type == "request_error"
    assert "connection refused" in outcome.trial_record.error_message


def test_parse_action_output_extracts_wrapped_json():
    action, valid, payload = parse_action_output('Answer: {"action":"right"}')
    assert action == "right"
    assert valid
    assert payload["action"] == "right"


def test_raw_append_memory_grows_between_trials(tmp_path: Path):
    policy = StaticPolicy(
        [
            make_decision("right"),
            make_decision("right"),
            make_decision("forward"),
            make_decision("forward"),
        ]
    )
    outcomes = run_experiment(
        scenario=simple_scenario(),
        policy=policy,
        num_trials=2,
        output_dir=tmp_path / "experiment",
        memory_strategy=RawAppendMemory(),
    )
    assert outcomes[0].trial_record.memory_token_length_approx == 0
    assert outcomes[1].trial_record.memory_token_length_approx > 0
    assert (tmp_path / "experiment" / "trial_summary.csv").is_file()
    assert (tmp_path / "experiment" / "step_log.csv").is_file()


def test_recent_k_memory_keeps_recent_entries_only():
    strategy = RecentKMemory(k=1)
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 1, "").memory_entry)
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 2, "").memory_entry)
    memory_text = strategy.build_memory_text(simple_scenario(), (0, 0), 3, 1)
    assert "Trial 2" in memory_text
    assert "Trial 1" not in memory_text


def test_short_summary_mentions_action_trends():
    strategy = ShortNaturalSummaryMemory()
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 1, "").memory_entry)
    summary = strategy.build_memory_text(simple_scenario(), (0, 0), 2, 1)
    assert "Short summary of past trials" in summary
    assert "Right" in summary or "Forward" in summary


def test_keyword_stats_memory_formats_counts():
    strategy = KeywordStatsMemory()
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 1, "").memory_entry)
    summary = strategy.build_memory_text(simple_scenario(), (0, 0), 2, 1)
    assert "Action statistics:" in summary
    assert "right:" in summary


def test_retrieval_memory_returns_matching_entries():
    strategy = SimpleRetrievalMemory(k=1)
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 1, "").memory_entry)
    memory_text = strategy.build_memory_text(simple_scenario(), (0, 0), 2, 1)
    assert "Trial 1" in memory_text


def test_too_short_summary_is_compact():
    strategy = TooShortSummaryMemory()
    strategy.record_trial(run_trial(simple_scenario(), RuleBasedPolicy(), 1, "").memory_entry)
    memory_text = strategy.build_memory_text(simple_scenario(), (0, 0), 2, 1)
    assert memory_text == "Move safely toward the target. Avoid danger. Choose a good action."


def test_no_memory_stays_empty():
    assert NoMemory().build_memory_text(simple_scenario(), (0, 0), 1, 1) == ""


def test_ollama_policy_falls_back_to_generate_endpoint():
    session = DummySession(
        get_responses=[
            DummyResponse(200, {"models": [{"name": "gemma4:latest"}]}, "http://example.test/api/tags")
        ],
        post_responses=[
            DummyResponse(404, {}, "http://example.test/api/chat"),
            DummyResponse(200, {"response": '{"action":"right"}', "prompt_eval_count": 12}, "http://example.test/api/generate"),
        ],
    )
    policy = OllamaActionPolicy(
        model="gemma4:latest",
        base_url="http://example.test/api/chat",
        session=session,
    )
    decision = policy.select_action(simple_scenario(), (0, 0), "", 1, 1)
    assert decision.valid_output
    assert decision.parsed_action == "right"
    assert [url for url, _ in session.post_calls] == [
        "http://example.test/api/chat",
        "http://example.test/api/generate",
    ]


def test_ollama_policy_marks_missing_model_as_request_error():
    session = DummySession(
        get_responses=[
            DummyResponse(200, {"models": [{"name": "gemma4:latest"}]}, "http://example.test/api/tags")
        ],
        post_responses=[],
    )
    policy = OllamaActionPolicy(
        model="llama3.2",
        base_url="http://example.test/api/generate",
        session=session,
    )
    decision = policy.select_action(simple_scenario(), (0, 0), "", 1, 1)
    assert not decision.valid_output
    assert decision.error_type == "request_error"


def test_grid_renderer_saves_image(tmp_path: Path):
    renderer = GridRenderer()
    output = renderer.render(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((1, 1),),
        ),
        str(tmp_path / "grid.png"),
    )
    assert Path(output).is_file()


def test_visual_annotation_can_be_drawn(tmp_path: Path):
    renderer = GridRenderer()
    output = renderer.render(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((1, 1),),
        ),
        str(tmp_path / "annotated.png"),
        annotations=[VisualAnnotation(type="risk_cross", direction="forward", color="red")],
    )
    assert Path(output).is_file()


def test_static_visual_prompt_generator_marks_target_and_obstacles():
    annotations = StaticVisualPromptGenerator().generate(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((1, 1),),
        )
    )
    types = {annotation.type for annotation in annotations}
    assert "target_box" in types
    assert "obstacle_box" in types


def test_memory_guided_visual_prompt_generator_creates_risk_cross():
    memory = build_episodic_memory_record(
        memory_id="trial_001_step_001",
        map_id="simple_reach",
        current_position=(0, 0),
        target_position=(2, 2),
        obstacle_positions=((0, 1),),
        action="forward",
        result="collision",
        effect="hit_obstacle",
        distance_before=4,
        distance_after=4,
    )
    annotations = MemoryGuidedVisualPromptGenerator().generate(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((0, 1),),
        ),
        [memory],
    )
    assert any(annotation.type == "risk_cross" and annotation.direction == "forward" for annotation in annotations)


def test_memory_guided_visual_prompt_generator_creates_promising_arrow():
    memory = build_episodic_memory_record(
        memory_id="trial_001_step_002",
        map_id="simple_reach",
        current_position=(0, 0),
        target_position=(2, 2),
        obstacle_positions=((1, 1),),
        action="right",
        result="continue",
        effect="closer_to_target",
        distance_before=4,
        distance_after=3,
    )
    annotations = MemoryGuidedVisualPromptGenerator().generate(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((1, 1),),
        ),
        [memory],
    )
    assert any(annotation.type == "promising_arrow" and annotation.direction == "right" for annotation in annotations)


def test_ollama_vlm_client_builds_base64_payload(tmp_path: Path):
    image_path = tmp_path / "tiny.png"
    image_path.write_bytes(b"png-bytes")
    client = OllamaVLMClient(model="qwen2.5vl")
    payload = client.build_payload("hello", [str(image_path)])
    assert payload["messages"][0]["content"] == "hello"
    assert payload["messages"][0]["images"]


def test_visual_experiment_logs_image_paths_and_condition(tmp_path: Path):
    session = DummySession(
        get_responses=[
            DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")
        ],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}, "prompt_eval_count": 8}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"forward"}'}, "prompt_eval_count": 8}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}, "prompt_eval_count": 8}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"forward"}'}, "prompt_eval_count": 8}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    run_visual_experiment(
        scenario=simple_scenario(),
        policy=policy,
        num_trials=1,
        output_dir=tmp_path / "vlm",
        condition="static_visual_prompt",
        save_prompts=True,
    )
    summary_csv = (tmp_path / "vlm" / "trial_summary.csv").read_text(encoding="utf-8")
    step_csv = (tmp_path / "vlm" / "step_log.csv").read_text(encoding="utf-8")
    assert "static_visual_prompt" in summary_csv
    assert "raw_image_path" in step_csv
    assert "annotated_image_path" in step_csv


def test_robot_safety_rejects_low_confidence():
    valid, message = validate_robot_command(action="left", confidence=0.2, min_confidence=0.5)
    assert not valid
    assert "below min-confidence" in message



def test_continuous_task_episode_is_generated(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"forward"}'}}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    episodes, rounds, steps = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "continuous",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=2,
        global_max_steps=6,
        max_plan_actions=3,
        collision_handling="stop_and_replan",
    )
    assert episodes
    assert rounds
    assert steps


def test_continuous_task_collision_updates_memory(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    episodes, rounds, steps = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "continuous_collision",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=2,
        global_max_steps=6,
        max_plan_actions=3,
        collision_handling="stay",
    )
    assert episodes[0].collision_count >= 1
    assert episodes[0].memory_updates_count >= 1


def test_continuous_task_round2_memory_applied(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    _, rounds, _ = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "continuous_round2",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=2,
        global_max_steps=6,
        max_plan_actions=3,
        collision_handling="stay",
    )
    assert len(rounds) >= 2
    assert rounds[1].memory_applied


def test_collision_handling_stay_keeps_position(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat")],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    episodes, _, steps = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "stay",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=1,
        global_max_steps=3,
        max_plan_actions=1,
        collision_handling="stay",
    )
    assert steps[0].position_before == steps[0].position_after


def test_collision_handling_rollback_returns_to_safe_position(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"forward"}'}}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    _, _, steps = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "rollback",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=2,
        global_max_steps=4,
        max_plan_actions=1,
        collision_handling="rollback",
    )
    assert steps[-1].position_after == (0, 1)


def test_collision_handling_stop_and_replan_advances_round(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[
            DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat"),
            DummyResponse(200, {"message": {"content": '{"action":"right"}'}}, "http://example.test/api/chat"),
        ],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    _, rounds, _ = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "replan",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=2,
        global_max_steps=4,
        max_plan_actions=1,
        collision_handling="stop_and_replan",
    )
    assert len(rounds) >= 2


def test_continuous_task_times_out_on_global_max_steps(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[DummyResponse(200, {"message": {"content": '{"action":"forward"}'}}, "http://example.test/api/chat")],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    episodes, _, _ = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "timeout_steps",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=5,
        global_max_steps=1,
        max_plan_actions=1,
        collision_handling="stay",
    )
    assert episodes[0].timeout


def test_continuous_task_times_out_on_max_decision_rounds(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[DummyResponse(200, {"message": {"content": '{"action":"left"}'}}, "http://example.test/api/chat")],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous
    episodes, rounds, _ = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "timeout_rounds",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=1,
        global_max_steps=10,
        max_plan_actions=1,
        collision_handling="stay",
    )
    assert len(rounds) == 1
    assert not episodes[0].success


def test_continuous_task_saves_episode_round_step_csv(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[DummyResponse(200, {"message": {"content": '{"action":"right"}'}}, "http://example.test/api/chat")],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    from lerobot.research.local_llm_grid import run_visual_experiment_continuous, save_csv
    episodes, rounds, steps = run_visual_experiment_continuous(
        scenario=simple_scenario(),
        policy=policy,
        output_dir=tmp_path / "csvs",
        condition="memory_guided_visual_prompt",
        episodes=1,
        max_decision_rounds=1,
        global_max_steps=3,
        max_plan_actions=1,
        collision_handling="stay",
    )
    episode_path = tmp_path / "csvs" / "episode.csv"
    round_path = tmp_path / "csvs" / "decision_round.csv"
    step_path = tmp_path / "csvs" / "step.csv"
    save_csv(episode_path, [row.to_row() for row in episodes])
    save_csv(round_path, [row.to_row() for row in rounds])
    save_csv(step_path, [row.to_row() for row in steps])
    assert episode_path.is_file()
    assert round_path.is_file()
    assert step_path.is_file()


def test_route_candidates_generated_for_memory_detour_5x5():
    from lerobot.research.local_llm_grid import DEFAULT_SCENARIOS
    scenario = DEFAULT_SCENARIOS["memory_detour_5x5"]
    generator = RouteCandidateGenerator()
    candidates = generator.generate(
        GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        )
    )
    route_ids = {c.route_id for c in candidates}
    assert route_ids == {"A", "B", "C"}


def test_parse_route_output_valid_and_invalid():
    route_id, valid, _ = parse_route_output('{"route_id":"B"}', {"A", "B", "C"})
    assert valid and route_id == "B"
    route_id, valid, _ = parse_route_output('{"route_id":"Z"}', {"A", "B", "C"})
    assert not valid and route_id == "Z"


def test_route_memory_score_counts_collision():
    memory = build_episodic_memory_record(
        memory_id="trial_001_step_001",
        map_id="simple_reach",
        current_position=(0, 0),
        target_position=(2, 2),
        obstacle_positions=((0, 1),),
        action="forward",
        result="collision",
        effect="hit_obstacle",
        distance_before=4,
        distance_after=4,
    )
    generator = RouteCandidateGenerator()
    candidates = generator.generate(
        GridRenderState(
            width=3,
            height=3,
            current_position=(0, 0),
            target_position=(2, 2),
            obstacle_positions=((0, 1),),
            map_id="simple_reach",
        )
    )
    scores = compute_route_memory_scores(candidates, [memory])
    assert any(score.failure_count > 0 for score in scores.values())


def test_route_candidate_annotation_renders(tmp_path: Path):
    from lerobot.research.image_experiment import prepare_visual_step
    renderer = GridRenderer()
    prepared = prepare_visual_step(
        renderer=renderer,
        grid_state=GridRenderState(
            width=5,
            height=5,
            current_position=(0, 0),
            target_position=(4, 4),
            obstacle_positions=((1, 1),),
            map_id="memory_detour_5x5",
        ),
        condition="route_candidates",
        output_dir=tmp_path / "route_img",
        trial_id=1,
        step_id=1,
        episodic_memory=HeuristicEpisodicMemoryStore(),
        memory_text="",
        cell_size=64,
    )
    assert Path(prepared.annotated_image_path).is_file()
    assert prepared.route_candidates_json


def test_route_mode_condition_runs(tmp_path: Path):
    session = DummySession(
        get_responses=[DummyResponse(200, {"models": [{"name": "qwen2.5vl"}]}, "http://example.test/api/tags")],
        post_responses=[DummyResponse(200, {"message": {"content": '{"route_id":"B"}'}, "prompt_eval_count": 8}, "http://example.test/api/chat")],
    )
    policy = OllamaVLMActionPolicy(model="qwen2.5vl", endpoint="http://example.test/api/chat", session=session)
    outcomes = run_visual_experiment(
        scenario=simple_scenario(),
        policy=policy,
        num_trials=1,
        output_dir=tmp_path / "route_mode",
        condition="memory_guided_route_candidates",
        save_prompts=True,
        selection_mode="route",
    )
    assert outcomes
    assert outcomes[0].trial_record.selection_mode == "route"


def test_route_id_to_action_sequence_returns_candidate_actions():
    from lerobot.research.local_llm_grid import DEFAULT_SCENARIOS
    from lerobot.research.route_candidates import route_id_to_action_sequence

    scenario = DEFAULT_SCENARIOS["memory_detour_5x5"]
    candidates = RouteCandidateGenerator().generate(
        GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        )
    )
    assert route_id_to_action_sequence("B", candidates)


def test_trial_memory_failure_marks_route_a_with_fail_icon():
    from lerobot.research.route_candidates import build_route_annotations

    scenario = simple_scenario()
    candidates = RouteCandidateGenerator().generate(
        GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        )
    )
    memory = TrialMemoryRecord(
        memory_id="trial_001",
        trial_id="1",
        map_id=scenario.map_id,
        scenario=scenario.map_id,
        task_instruction="Reach target",
        start_position=scenario.start,
        final_position=(1, 0),
        target_position=scenario.target,
        obstacle_positions=list(scenario.obstacles),
        action_sequence=["right"],
        position_sequence=[scenario.start, (1, 0)],
        result="collision",
        success=False,
        collision=True,
        timeout=False,
        invalid_output=False,
        collision_step=1,
        collision_position=(1, 0),
        collision_object="obstacle",
        first_failure_action="right",
        repeated_action_pattern=None,
        shortest_oracle_actions=["forward", "right"],
        action_correct_rate=0.0,
        failure_type="collision_obstacle",
        failure_summary="hit obstacle",
        visual_prompt_hints=[{"hint_type": "avoid_action", "action": "right", "position": [1, 0]}],
        created_at="2026-05-29T00:00:00+00:00",
    )
    scores = compute_route_memory_scores(candidates, [memory])
    annotations = build_route_annotations(candidates, scores, memory_guided=True, memories=[memory])
    assert any(annotation.type == "route_symbol" and annotation.route_id == "A" and annotation.icon == "fail" for annotation in annotations)
    assert any(annotation.type == "point_symbol" and annotation.position == (1, 0) and annotation.icon == "fail" for annotation in annotations)


def test_memory_guided_route_annotations_include_route_labels_and_legend(tmp_path: Path):
    from lerobot.research.image_experiment import prepare_visual_step

    scenario = simple_scenario()
    prepared = prepare_visual_step(
        renderer=GridRenderer(),
        grid_state=GridRenderState(
            width=scenario.width,
            height=scenario.height,
            current_position=scenario.start,
            target_position=scenario.target,
            obstacle_positions=scenario.obstacles,
            map_id=scenario.map_id,
        ),
        condition="memory_guided_route_candidates",
        output_dir=tmp_path / "route_legend",
        trial_id=2,
        step_id=1,
        episodic_memory=HeuristicEpisodicMemoryStore(),
        memory_text="",
        cell_size=64,
        use_memory=True,
        trial_memories=[
            TrialMemoryRecord(
                memory_id="trial_001",
                trial_id="1",
                map_id=scenario.map_id,
                scenario=scenario.map_id,
                task_instruction="Reach target",
                start_position=scenario.start,
                final_position=(1, 0),
                target_position=scenario.target,
                obstacle_positions=list(scenario.obstacles),
                action_sequence=["right"],
                position_sequence=[scenario.start, (1, 0)],
                result="collision",
                success=False,
                collision=True,
                timeout=False,
                invalid_output=False,
                collision_step=1,
                collision_position=(1, 0),
                collision_object="obstacle",
                first_failure_action="right",
                repeated_action_pattern=None,
                shortest_oracle_actions=["forward", "right"],
                action_correct_rate=0.0,
                failure_type="collision_obstacle",
                failure_summary="hit obstacle",
                visual_prompt_hints=[],
                created_at="2026-05-29T00:00:00+00:00",
            )
        ],
    )
    assert any(annotation.type == "route_label" for annotation in prepared.annotations)
    assert any(annotation.type == "legend" for annotation in prepared.annotations)


def test_run_robot_motion_calibration_dry_run(tmp_path: Path):
    from argparse import Namespace
    from lerobot.research.local_llm_grid import run_robot_motion_calibration

    out_path = tmp_path / "robot_motion_calibration.csv"
    result = run_robot_motion_calibration(
        Namespace(
            robot_backend="dryrun",
            camera_backend="dummy",
            enable_robot=False,
            speed="low",
            actions=["left", "forward"],
            repeat_counts=[1, 2],
            out=str(out_path),
        )
    )
    assert result.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "before_image_path" in content
    assert "left" in content


def test_validate_route_action_sequence_rejects_too_many_actions():
    from lerobot.research.robot_safety import validate_route_action_sequence

    valid, message = validate_route_action_sequence(["forward"] * 6, max_route_actions=5)
    assert not valid
    assert "max-route-actions" in message


def test_validate_calibration_for_actions_rejects_missing_csv(tmp_path: Path):
    from lerobot.research.robot_safety import validate_calibration_for_actions

    valid, message = validate_calibration_for_actions(["forward"], tmp_path / "missing.csv")
    assert not valid
    assert "Calibration CSV" in message

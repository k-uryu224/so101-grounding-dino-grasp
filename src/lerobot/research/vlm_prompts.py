#!/usr/bin/env python

from __future__ import annotations


DEFAULT_TASK_INSTRUCTION = "Reach the target while avoiding obstacles."


def build_vlm_system_prompt() -> str:
    return (
        "You are a robot action selector.\n\n"
        "You will receive an image of a grid-world robot task.\n"
        "The image may contain visual hints.\n\n"
        "Visual hint meaning:\n"
        "- Green box or circle: target\n"
        "- Red box: obstacle\n"
        "- Red X with \"hit obstacle\": the robot previously collided with an obstacle there.\n"
        "- Red X with \"wall\": the robot previously hit the wall or boundary.\n"
        "- \"timeout\": the previous attempt failed to reach the target within the step limit.\n"
        "- Loop mark: the robot previously repeated actions without progress.\n"
        "- Blue or green arrow with \"closer\" or \"success\": this direction was previously useful.\n\n"
        "Avoid repeating actions or directions marked with previous failure labels.\n"
        "Prefer directions marked as closer or success when they are still reasonable.\n\n"
        "Choose exactly one action from:\n"
        "left, right, forward, stop\n\n"
        "Return JSON only:\n"
        '{"action":"left"}\n\n'
        "Do not output coordinates, joint angles, trajectory, motor values, or explanations."
    )


def build_vlm_user_prompt(
    *,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    condition: str,
    memory_text: str = "",
) -> str:
    prompt = f"Task instruction: {task_instruction}\nCondition: {condition}\n"
    if memory_text:
        prompt += f"Short memory context:\n{memory_text}\n"
    prompt += "Select the next high-level action."
    return prompt


def build_vlm_route_system_prompt(
    *,
    memory_presentation: str = "none",
    memory_marker_type: str = "point",
) -> str:
    prompt = (
        "You are a robot route selector.\n\n"
        "The image shows a robot workspace for history-dependent manipulation.\n"
        "A, B, and C are candidate routes.\n\n"
        "Symbols:\n"
        "- red X / ❌ = previous failure\n"
        "- green check / ✅ = previous success or useful route\n"
        "- yellow warning / ⚠ = risky route\n"
        "- circular arrow / ↺ = loop or repeated-action failure\n"
        "- hourglass / ⏳ = timeout\n\n"
        "The target object may be hidden or occluded in the current image.\n"
    )
    if memory_presentation == "visual":
        prompt += (
            "M marks the remembered location of the target object from a previous observation.\n"
            "Use M when the target object is not directly visible.\n"
        )
        if memory_marker_type == "uncertainty":
            prompt += (
                "The translucent region around M indicates uncertainty about the remembered target location.\n"
                "A larger region means lower confidence.\n"
            )
        elif memory_marker_type == "occlusion":
            prompt += (
                "The memory marker may indicate that the target object is under or behind an occluder.\n"
                "Use this information to choose a route that searches or approaches the hidden target area.\n"
            )
    elif memory_presentation == "text":
        prompt += "Use the text memory to infer where the target object was last seen.\n"
    prompt += (
        "\n"
        "Choose the best route to reach the target while avoiding past failures.\n\n"
        "Return JSON only:\n"
        '{"route_id":"B"}\n\n'
        "Do not output explanations, coordinates, joint angles, speed, trajectory, or motor values."
    )
    return prompt


def build_vlm_route_user_prompt(
    *,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    condition: str,
    route_candidates_json: str = "",
    target_object: str = "",
    memory_text: str = "",
) -> str:
    prompt = f"Task instruction: {task_instruction}\nCondition: {condition}\n"
    if target_object:
        prompt += f"Target object: {target_object}\n"
    if memory_text:
        prompt += f"Memory: {memory_text}\n"
    if route_candidates_json:
        prompt += f"Route candidates: {route_candidates_json}\n"
    prompt += "Select the best route ID."
    return prompt


def build_hidden_object_action_system_prompt(
    *,
    memory_presentation: str = "none",
    memory_marker_type: str = "point",
    prompt_ablation_mode: str = "verbose",
) -> str:
    prompt = (
        "You are a robot planner for hidden-object reasoning in robot manipulation.\n\n"
        "The task is hidden-object reasoning for robot manipulation.\n"
        "The target object may be visible, remembered, or occluded.\n"
    )
    if prompt_ablation_mode != "schema_only":
        prompt += "T marks a currently visible target.\nM marks the remembered location of the target object from a previous observation.\n"
    if prompt_ablation_mode == "verbose":
        if memory_presentation == "visual":
            if memory_marker_type == "uncertainty":
                prompt += (
                    "A translucent circle around M indicates uncertainty about where the object may be.\n"
                    "Use it when choosing whether to approach or search the remembered area.\n"
                    "If M is present with an uncertainty region, prefer search_memory_region over ask_for_observation unless the memory is clearly unusable.\n"
                )
            elif memory_marker_type == "occlusion":
                prompt += (
                    "An occlusion marker means the target may be under or behind an occluder.\n"
                    "Consider whether removing the occluder is the best next action.\n"
                    "If M is present with an occlusion marker, prefer remove_occluder over ask_for_observation unless the memory is clearly unusable.\n"
                )
            else:
                prompt += (
                    "Use M when the target object is not directly visible.\n"
                    "If M is present without a large uncertainty region, prefer approach_memory_target.\n"
                )
        elif memory_presentation == "text":
            prompt += (
                "Text memory may describe where the target was last seen.\n"
                "If text memory is the only cue and it seems useful, prefer search_memory_region or approach_memory_target over ask_for_observation.\n"
            )
        else:
            prompt += "If the target is not visible and there is no reliable memory cue, prefer requesting more observation.\n"
    elif prompt_ablation_mode == "minimal":
        if memory_presentation == "visual":
            if memory_marker_type == "uncertainty":
                prompt += "A translucent circle around M indicates uncertainty about where the object may be.\n"
            elif memory_marker_type == "occlusion":
                prompt += "An occlusion marker indicates the target may be under or behind an occluder.\n"
        elif memory_presentation == "text":
            prompt += "Text memory may describe where the target was last seen.\n"
    elif prompt_ablation_mode == "schema_only":
        prompt += "Use the image and any minimal memory cue to choose one allowed target_id and one allowed action_type.\n"
    else:
        raise ValueError(f"Unsupported prompt ablation mode: {prompt_ablation_mode}")
    prompt += (
        "\n"
        "Choose the next high-level action, not a low-level motor command.\n"
        "Allowed target_id values: T, M, unknown.\n"
        "Allowed action_type values:\n"
        "- approach_visible_target\n"
        "- approach_memory_target\n"
        "- search_memory_region\n"
        "- remove_occluder\n"
        "- ask_for_observation\n\n"
        "Return JSON only.\n"
        'Example: {"target_id":"T","action_type":"approach_visible_target"}\n'
        'Example: {"target_id":"M","action_type":"search_memory_region"}\n'
        'Example: {"target_id":"M","action_type":"remove_occluder"}\n'
        'Example: {"target_id":"unknown","action_type":"ask_for_observation"}\n\n'
        "Do not output explanation.\n"
        "Do not output coordinates.\n"
        "Do not output joint angles.\n"
        "Do not output trajectories.\n"
        "Do not output motor values."
    )
    return prompt


def build_hidden_object_action_user_prompt(
    *,
    task_instruction: str = DEFAULT_TASK_INSTRUCTION,
    condition: str,
    target_object: str = "",
    target_visible: bool = False,
    memory_presentation: str = "none",
    memory_marker_type: str = "point",
    memory_text: str = "",
    occluder_type: str = "",
    prompt_ablation_mode: str = "verbose",
) -> str:
    prompt = f"Task instruction: {task_instruction}\nCondition: {condition}\n"
    if target_object:
        prompt += f"Target object: {target_object}\n"
    prompt += f"Current target visibility: {'visible' if target_visible else 'not_visible'}\n"
    if occluder_type:
        prompt += f"Occluder type: {occluder_type}\n"
    if prompt_ablation_mode == "verbose":
        if memory_presentation == "visual":
            if memory_marker_type == "point":
                prompt += "Visual memory cue: M marks a specific remembered target location.\n"
            elif memory_marker_type == "uncertainty":
                prompt += "Visual memory cue: M marks a remembered target and the translucent circle marks the search region.\n"
            elif memory_marker_type == "occlusion":
                prompt += "Visual memory cue: M marks a remembered target and the occlusion marker indicates it may be hidden by the occluder.\n"
        elif memory_presentation == "text":
            prompt += "Memory cue type: text only.\n"
    elif prompt_ablation_mode == "minimal":
        if memory_presentation == "visual":
            prompt += f"Visual memory cue type: {memory_marker_type}.\n"
        elif memory_presentation == "text":
            prompt += "Memory cue type: text.\n"
    elif prompt_ablation_mode == "schema_only":
        if memory_presentation != "none":
            prompt += f"Memory cue present: {memory_presentation}"
            if memory_presentation == "visual":
                prompt += f"/{memory_marker_type}"
            prompt += "\n"
    else:
        raise ValueError(f"Unsupported prompt ablation mode: {prompt_ablation_mode}")
    if memory_text:
        prompt += f"Memory: {memory_text}\n"
    prompt += "Select the next high-level hidden-object action."
    return prompt

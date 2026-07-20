#!/usr/bin/env python

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True)
class ObjectMemoryRecord:
    memory_id: str
    object_name: str
    last_seen_x: int | None = None
    last_seen_y: int | None = None
    last_seen_norm_x: float | None = None
    last_seen_norm_y: float | None = None
    camera_role: str = "overhead"
    visibility_state: str = "visible"
    occluder_type: str | None = None
    confidence: float = 1.0
    source: str = "manual"
    source_image: str | None = None
    source_episode: str | None = None
    note: str | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        if not payload["created_at"]:
            payload["created_at"] = datetime.now(timezone.utc).isoformat()
        return payload


_OBJECT_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    ("pen", ("ペン", "pen")),
    ("bottle", ("ボトル", "bottle")),
    ("cup", ("コップ", "cup", "カップ")),
    ("box", ("箱", "box")),
    ("cloth", ("布", "cloth")),
]


def extract_target_object(task_instruction: str) -> str:
    normalized = task_instruction.strip().lower()
    for canonical, patterns in _OBJECT_PATTERNS:
        if any(pattern.lower() in normalized for pattern in patterns):
            return canonical
    ascii_tokens = re.findall(r"[a-zA-Z]+", normalized)
    return ascii_tokens[0].lower() if ascii_tokens else "target"


def load_object_memory(path: str | Path) -> list[ObjectMemoryRecord]:
    memory_path = Path(path)
    if not memory_path.exists():
        return []
    records: list[ObjectMemoryRecord] = []
    for line in memory_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        records.append(ObjectMemoryRecord(**payload))
    return records


def append_object_memory(path: str | Path, record: ObjectMemoryRecord) -> None:
    memory_path = Path(path)
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    with memory_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def find_latest_object_memory(
    records: list[ObjectMemoryRecord],
    *,
    object_name: str,
    camera_role: str | None = None,
) -> ObjectMemoryRecord | None:
    matches = [record for record in records if record.object_name == object_name]
    if camera_role:
        same_role = [record for record in matches if record.camera_role == camera_role]
        if same_role:
            matches = same_role
    if not matches:
        return None
    return matches[-1]

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

_GROUNDING_DINO_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def resolve_grounding_dino_device(requested_device: str | None) -> str:
    requested = str(requested_device or "auto").strip().lower()
    if requested and requested != "auto":
        return requested
    try:
        import torch
    except Exception:
        return "cpu"
    if bool(torch.cuda.is_available()):
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and bool(mps_backend.is_available()):
        return "mps"
    return "cpu"


def _load_grounding_dino(model_id: str, device: str) -> tuple[Any, Any]:
    cache_key = (str(model_id), str(device))
    cached = _GROUNDING_DINO_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Grounding DINO dependencies are missing. Install transformers and torch."
        ) from exc
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
    model.to(device)
    model.eval()
    _GROUNDING_DINO_CACHE[cache_key] = (processor, model)
    return processor, model


def detect_grounding_dino_objects(
    *,
    image_path: str | Path,
    labels: str,
    model_id: str,
    device: str,
    box_threshold: float,
    text_threshold: float,
    max_detections: int,
) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Grounding DINO dependencies are missing. Install transformers and torch."
        ) from exc
    resolved_device = resolve_grounding_dino_device(device)
    processor, model = _load_grounding_dino(model_id, resolved_device)
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, text=labels, return_tensors="pt")
    inputs = {key: value.to(resolved_device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    processed = processor.post_process_grounded_object_detection(
        outputs,
        inputs.get("input_ids"),
        box_threshold=float(box_threshold),
        text_threshold=float(text_threshold),
        target_sizes=[image.size[::-1]],
    )
    result = processed[0] if processed else {}
    boxes = result.get("boxes", [])
    scores = result.get("scores", [])
    labels_out = result.get("labels", [])
    detections: list[dict[str, Any]] = []
    for box, score, label in zip(boxes, scores, labels_out, strict=False):
        raw_box = box.tolist() if hasattr(box, "tolist") else list(box)
        bbox_xyxy = [int(round(float(value))) for value in raw_box[:4]]
        center_xy = [
            (float(bbox_xyxy[0]) + float(bbox_xyxy[2])) / 2.0,
            (float(bbox_xyxy[1]) + float(bbox_xyxy[3])) / 2.0,
        ]
        detections.append(
            {
                "label": str(label),
                "score": float(score.item() if hasattr(score, "item") else score),
                "box_xyxy": bbox_xyxy,
                "center_xy": center_xy,
            }
        )
    detections = sorted(detections, key=lambda item: float(item.get("score", 0.0)), reverse=True)
    if max_detections > 0:
        detections = detections[:max_detections]
    return {
        "model_id": str(model_id),
        "device": resolved_device,
        "labels": str(labels),
        "raw_detections": detections,
    }

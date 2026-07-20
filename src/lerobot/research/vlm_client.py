#!/usr/bin/env python

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import requests


def encode_image_base64(image_path: str) -> str:
    return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")


class OllamaVLMClient:
    def __init__(
        self,
        model: str,
        endpoint: str = "http://localhost:11434/api/chat",
        timeout_sec: float = 120.0,
        temperature: float = 0.0,
        json_mode: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.requested_model = model
        self.model = model
        self.resolved_model = model
        self.endpoint = endpoint.rstrip("/")
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.json_mode = json_mode
        self.session = session or requests.Session()
        self._preflight_checked = False
        self._preflight_ok = True
        self._preflight_message = ""
        self.model_normalized = False

    def build_payload(self, prompt: str, image_paths: list[str]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.resolved_model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [encode_image_base64(path) for path in image_paths],
                }
            ],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if self.json_mode:
            payload["format"] = "json"
        return payload

    def _root_url(self) -> str:
        if self.endpoint.endswith("/api/chat"):
            return self.endpoint[: -len("/api/chat")]
        if self.endpoint.endswith("/api/generate"):
            return self.endpoint[: -len("/api/generate")]
        return self.endpoint

    def tags_url(self) -> str:
        return self._root_url() + "/api/tags"

    def preflight_check(self) -> tuple[bool, str]:
        if self._preflight_checked:
            return self._preflight_ok, self._preflight_message
        self._preflight_checked = True
        try:
            response = self.session.get(self.tags_url(), timeout=self.timeout_sec)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            self._preflight_ok = False
            self._preflight_message = f"Failed to reach Ollama tags endpoint {self.tags_url()}: {exc}"
            return self._preflight_ok, self._preflight_message

        models = sorted(
            {
                model.get("name") or model.get("model")
                for model in data.get("models", [])
                if model.get("name") or model.get("model")
            }
        )
        resolved_model = self._resolve_model_name(self.requested_model, models)
        if resolved_model is None:
            self._preflight_ok = False
            self._preflight_message = (
                f"Model '{self.requested_model}' was not found at {self.tags_url()}. "
                f"Available models: {', '.join(models) or '(none)'}"
            )
            return self._preflight_ok, self._preflight_message

        self.resolved_model = resolved_model
        self.model = resolved_model
        self.model_normalized = self.resolved_model != self.requested_model
        if self.model_normalized:
            self._preflight_message = (
                f"Normalized model '{self.requested_model}' to '{self.resolved_model}' using tags endpoint {self.tags_url()}"
            )
        else:
            self._preflight_message = ""
        return self._preflight_ok, self._preflight_message

    @staticmethod
    def _resolve_model_name(requested_model: str, available_models: list[str]) -> str | None:
        requested = requested_model.strip()
        available = {model.strip() for model in available_models if model and model.strip()}
        if requested in available:
            return requested
        if ":" not in requested:
            latest_candidate = f"{requested}:latest"
            if latest_candidate in available:
                return latest_candidate
        if requested.endswith(":latest"):
            base_candidate = requested[: -len(":latest")]
            if base_candidate in available:
                return base_candidate
        return None

    def chat(self, prompt: str, image_paths: list[str]) -> dict[str, Any]:
        response = self.session.post(
            self.endpoint,
            json=self.build_payload(prompt, image_paths),
            timeout=self.timeout_sec,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            body_text = ""
            try:
                body_text = response.text.strip()
            except Exception:
                body_text = ""
            if not body_text:
                try:
                    body_text = json.dumps(response.json(), ensure_ascii=False)
                except Exception:
                    body_text = ""
            detail = f"{exc}"
            if body_text:
                detail = f"{detail} response_body={body_text}"
            raise requests.HTTPError(detail, response=response) from exc
        return response.json()

    def extract_text(self, payload: dict[str, Any]) -> str:
        return payload.get("message", {}).get("content", "") or payload.get("response", "")

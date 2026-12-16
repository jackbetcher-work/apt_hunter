"""Gemini REST API client for the central ReAct loop."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import DEFAULT_GEMINI_MODEL

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


@dataclass
class ReActDecision:
    thought: str
    action: str | None = None
    action_input: dict[str, Any] = field(default_factory=dict)
    final_answer: str | None = None


class GeminiLLM:
    """Calls Gemini generateContent over REST using requests and x-goog-api-key."""

    def __init__(self, api_key: str, model: str = DEFAULT_GEMINI_MODEL) -> None:
        if not (api_key or "").strip():
            raise ValueError(
                "GEMINI_API_KEY is required. Add your key to .env or set GEMINI_API_KEY in the environment."
            )
        self.api_key = api_key.strip()
        self.model = model
        self.name = f"gemini:{model}"

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        """Call Gemini generateContent and return a parsed JSON object."""
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                body = resp.json()
                candidates = body.get("candidates") or []
                if not candidates:
                    raise RuntimeError(f"Gemini returned no candidates: {body}")
                parts = (candidates[0].get("content") or {}).get("parts") or []
                text = "".join(p.get("text", "") for p in parts).strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(?:json)?\s*", "", text)
                    text = re.sub(r"\s*```$", "", text)
                parsed = json.loads(text)
                if not isinstance(parsed, dict):
                    raise ValueError(f"Expected JSON object from Gemini, got {type(parsed).__name__}")
                return parsed
            except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RuntimeError(f"Gemini API call failed after retries: {exc}") from exc
        raise RuntimeError(f"Gemini API call failed: {last_err}")

    def decide(
        self,
        *,
        system_prompt: str,
        goal: str,
        history: list[dict[str, Any]],
    ) -> ReActDecision:
        transcript_parts = [f"USER GOAL:\n{goal}\n"]
        if history:
            transcript_parts.append("PREVIOUS STEPS:")
            for idx, step in enumerate(history, 1):
                transcript_parts.append(
                    f"Step {idx}:\n"
                    f"  Thought: {step.get('thought')}\n"
                    f"  Action: {step.get('action')}\n"
                    f"  Action Input: {json.dumps(step.get('action_input', {}), ensure_ascii=False)}\n"
                    f"  Observation: {json.dumps(step.get('observation'), ensure_ascii=False)}\n"
                )
        transcript_parts.append(
            "Respond with a single JSON object matching: "
            '{"thought": "...", "action": "<tool_name_or_null>", "action_input": {...}, '
            '"final_answer": "<string_or_null>"}. '
            "Set either action OR final_answer (not both)."
        )
        data = self.generate_json(
            system_prompt=system_prompt,
            user_prompt="\n".join(transcript_parts),
            temperature=0.2,
        )
        thought = str(data.get("thought") or "").strip()
        action = data.get("action")
        if action is not None:
            action = str(action).strip() or None
        action_input = data.get("action_input")
        if not isinstance(action_input, dict):
            action_input = {}
        final_answer = data.get("final_answer")
        if final_answer is not None:
            final_answer = str(final_answer).strip() or None
        return ReActDecision(
            thought=thought,
            action=action,
            action_input=action_input,
            final_answer=final_answer,
        )

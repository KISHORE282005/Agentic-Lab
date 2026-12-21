"""Shared Groq LLM client wrapper.

Why a wrapper?
- Keeps provider-specific code in one place (replaceable later).
- Centralizes retries, JSON parsing, and logging.
- Agents call this instead of duplicating Groq boilerplate.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Type, TypeVar

from groq import Groq
from pydantic import BaseModel, ValidationError

from config.settings import settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMClient:
    """Thin wrapper around Groq chat completions."""

    def __init__(self) -> None:
        settings.validate()
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.groq_model

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=settings.groq_temperature if temperature is None else temperature,
            max_tokens=settings.groq_max_tokens if max_tokens is None else max_tokens,
        )
        content = response.choices[0].message.content or ""
        if not content.strip():
            raise ValueError("LLM returned an empty response.")
        return content

    @staticmethod
    def _extract_json(text: str) -> str:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # remove opening fence like ```json
            first_newline = cleaned.find("\n")
            if first_newline != -1:
                cleaned = cleaned[first_newline + 1 :]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        # If model wrapped JSON in text, try to locate first {...} or [...]
        if not (cleaned.startswith("{") or cleaned.startswith("[")):
            start_obj = cleaned.find("{")
            start_arr = cleaned.find("[")
            starts = [s for s in [start_obj, start_arr] if s != -1]
            if starts:
                start = min(starts)
                end_obj = cleaned.rfind("}")
                end_arr = cleaned.rfind("]")
                end = max(end_obj, end_arr)
                if end > start:
                    cleaned = cleaned[start : end + 1]
        return cleaned

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: int = 1,
    ) -> T:
        """Ask LLM for JSON and validate against a Pydantic schema."""
        last_error: Optional[Exception] = None
        prompt = user_prompt
        for attempt in range(retries + 1):
            raw = self.complete(
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            try:
                parsed = json.loads(self._extract_json(raw))
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning("Structured LLM output failed validation (attempt %s): %s", attempt + 1, exc)
                prompt = (
                    user_prompt
                    + "\n\nIMPORTANT: Your previous response was invalid. "
                    + f"Error: {exc}. Return ONLY valid JSON matching the schema."
                )
        raise ValueError(f"LLM did not return valid structured output: {last_error}")


def get_llm_client() -> LLMClient:
    return LLMClient()

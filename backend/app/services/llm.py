"""Thin LLM abstraction so the pipeline can be tested without network access."""
from __future__ import annotations

import json
import re
from typing import Protocol

from openai import OpenAI

from ..config import Settings


class LLM(Protocol):
    def json_chat(self, system: str, user: str, max_tokens: int = 2000) -> dict: ...


def parse_json_loose(text: str) -> dict:
    """Parse a JSON object even if the model wrapped it in markdown fences."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class AzureLLM:
    def __init__(self, settings: Settings):
        missing = settings.missing()
        if missing:
            raise RuntimeError("Missing configuration: " + ", ".join(missing))
        self._model = settings.azure_deployment
        self._client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.azure_api_key,
            max_retries=6,
            timeout=120,
        )

    def json_chat(self, system: str, user: str, max_tokens: int = 2000) -> dict:
        last: Exception | None = None
        for _ in range(2):  # one retry if the model returns malformed JSON
            r = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            try:
                return parse_json_loose(r.choices[0].message.content or "")
            except json.JSONDecodeError as e:
                last = e
        raise ValueError(f"Model returned invalid JSON: {last}")

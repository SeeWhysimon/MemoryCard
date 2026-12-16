from __future__ import annotations

import os
import copy
import time
from dataclasses import dataclass
from typing import Any

from .clock import elapsed_time


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    latency_ms: int = 0
    api_calls: int = 0
    cache_hit: bool = False
    response_model: str | None = None
    system_fingerprint: str | None = None
    cost_usd: float | None = None
    error: str | None = None
    finish_reason: str | None = None


class DeepSeekClient:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        settings = config["model"]
        key = os.environ.get(settings["api_key_env"])
        if not key:
            raise RuntimeError(f"Missing API key environment variable: {settings['api_key_env']}")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install the shared dependencies with: pip install -r requirements/common.txt") from exc
        self.client = OpenAI(
            api_key=key,
            base_url=settings["base_url"],
            timeout=float(settings["timeout_sec"]),
            max_retries=0,
        )

    def for_memory(self, settings: dict[str, Any]) -> DeepSeekClient:
        """Share the connection while giving structured memory its own output budget."""
        client = copy.copy(self)
        client.config = copy.deepcopy(self.config)
        client.config["model"]["max_tokens"] = int(settings.get("llm_max_tokens", 1200))
        client.config["model"]["temperature"] = float(settings.get("llm_temperature", 0.0))
        return client

    def _request_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        model = self.config["model"]
        return {
            "model": model["name"],
            "messages": messages,
            "temperature": float(model["temperature"]),
            "max_tokens": int(model["max_tokens"]),
            "stream": False,
            "extra_body": {"thinking": {"type": model.get("thinking", "disabled")}},
        }

    def complete(self, messages: list[dict[str, str]]) -> LLMResult:
        payload = self._request_payload(messages)
        started = elapsed_time()
        calls = 0
        last_error: Exception | None = None
        for attempt in range(int(self.config["model"]["max_retries"]) + 1):
            calls += 1
            try:
                response = self.client.chat.completions.create(**payload)
                usage = response.usage
                details = getattr(usage, "prompt_tokens_details", None)
                hit = int(
                    getattr(usage, "prompt_cache_hit_tokens", None)
                    or getattr(details, "cached_tokens", 0)
                    or 0
                )
                prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                miss = int(getattr(usage, "prompt_cache_miss_tokens", None) or max(0, prompt - hit))
                result = LLMResult(
                    text=response.choices[0].message.content or "",
                    prompt_tokens=prompt,
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                    prompt_cache_hit_tokens=hit,
                    prompt_cache_miss_tokens=miss,
                    latency_ms=round((elapsed_time() - started) * 1000),
                    api_calls=calls,
                    response_model=getattr(response, "model", None),
                    system_fingerprint=getattr(response, "system_fingerprint", None),
                    finish_reason=getattr(response.choices[0], "finish_reason", None),
                )
                result.cost_usd = self._cost(result)
                return result
            except Exception as exc:
                last_error = exc
                if attempt < int(self.config["model"]["max_retries"]):
                    time.sleep(min(4.0, 2.0**attempt))
        return LLMResult(
            text="",
            latency_ms=round((elapsed_time() - started) * 1000),
            api_calls=calls,
            error=f"{type(last_error).__name__}: {last_error}",
        )

    def _cost(self, result: LLMResult) -> float | None:
        pricing = self.config.get("pricing", {})
        rates = (
            pricing.get("input_cache_hit_per_million_usd"),
            pricing.get("input_cache_miss_per_million_usd"),
            pricing.get("output_per_million_usd"),
        )
        if any(rate is None for rate in rates):
            return None
        hit_rate, miss_rate, output_rate = (float(rate) for rate in rates)
        return (
            result.prompt_cache_hit_tokens * hit_rate
            + result.prompt_cache_miss_tokens * miss_rate
            + result.completion_tokens * output_rate
        ) / 1_000_000

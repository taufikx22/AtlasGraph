"""Provider-agnostic LLM abstraction for Groq, NVIDIA NIM, Munito, and deterministic offline synthesis.

Note: Gemini is intentionally excluded per project configuration.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.config.settings import Settings, load_dotenv_safe

logger = logging.getLogger("atlasgraph.llm")


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float


class LLMProvider(Protocol):
    model_name: str
    provider_name: str

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 800) -> LLMResponse: ...


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    label: str
    env_key: str
    base_url: str
    model: str
    input_cost_per_1k: float
    output_cost_per_1k: float


def get_provider_specs(settings: Settings) -> dict[str, ProviderSpec]:
    load_dotenv_safe()
    return {
        "groq": ProviderSpec(
            name="groq",
            label="Groq",
            env_key="GROQ_API_KEY",
            base_url=os.getenv("GROQ_BASE_URL") or settings.groq_base_url,
            model=os.getenv("ATLASGRAPH_GROQ_MODEL") or settings.groq_model,
            input_cost_per_1k=settings.groq_input_cost_per_1k,
            output_cost_per_1k=settings.groq_output_cost_per_1k,
        ),
        "nvidia": ProviderSpec(
            name="nvidia",
            label="NVIDIA NIM",
            env_key="NVIDIA_API_KEY",
            base_url=os.getenv("NVIDIA_BASE_URL") or settings.nvidia_base_url,
            model=os.getenv("ATLASGRAPH_NVIDIA_MODEL") or settings.nvidia_model,
            input_cost_per_1k=settings.nvidia_input_cost_per_1k,
            output_cost_per_1k=settings.nvidia_output_cost_per_1k,
        ),
        "munito": ProviderSpec(
            name="munito",
            label="Munito (EU)",
            env_key="MUNITO_API_KEY",
            base_url=os.getenv("MUNITO_BASE_URL") or settings.munito_base_url,
            model=os.getenv("ATLASGRAPH_MUNITO_MODEL") or settings.munito_model,
            input_cost_per_1k=settings.munito_input_cost_per_1k,
            output_cost_per_1k=settings.munito_output_cost_per_1k,
        ),
    }


def list_available_providers(settings: Settings) -> list[dict[str, Any]]:
    """Return provider metadata safely without ever exposing API keys."""
    specs = get_provider_specs(settings)
    items: list[dict[str, Any]] = [
        {
            "name": "deterministic",
            "label": "Deterministic (Offline)",
            "configured": True,
            "model": "deterministic-grounded-v1",
            "base_url": "local",
        }
    ]
    for name in ("groq", "nvidia", "munito"):
        spec = specs[name]
        items.append(
            {
                "name": spec.name,
                "label": spec.label,
                "configured": bool(os.getenv(spec.env_key)),
                "model": spec.model,
                "base_url": spec.base_url,
            }
        )
    return items


class OpenAICompatibleProvider:
    """Lightweight httpx client for OpenAI-compatible chat endpoints (Groq, NVIDIA NIM, Munito)."""

    def __init__(self, spec: ProviderSpec, api_key: str, *, timeout: float = 30.0) -> None:
        self.provider_name = spec.name
        self.model_name = f"{spec.name}:{spec.model}"
        self._model_id = spec.model
        self._base_url = spec.base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout
        self._in_cost = spec.input_cost_per_1k
        self._out_cost = spec.output_cost_per_1k

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 800) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "AtlasGraph/0.1",
        }
        payload = {
            "model": self._model_id,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        text = str(content).strip()
        # Normalize full-width citation brackets emitted by some open-weight models
        text = text.replace("【", "[").replace("】", "]")
        if not text:
            raise RuntimeError(f"Provider {self.provider_name} returned empty content (reasoning truncated?)")

        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or _estimate_tokens(system_prompt + user_prompt))
        out_tok = int(usage.get("completion_tokens") or _estimate_tokens(text))
        cost = (in_tok / 1000.0) * self._in_cost + (out_tok / 1000.0) * self._out_cost
        return LLMResponse(
            text=text,
            model=self.model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            estimated_cost_usd=cost,
        )


class FallbackLLMProvider:
    """Tries configured providers in order (e.g., groq -> nvidia -> munito)."""

    def __init__(self, providers: list[OpenAICompatibleProvider]) -> None:
        self._providers = providers
        self.provider_name = "auto"
        self.model_name = providers[0].model_name if providers else "deterministic-grounded-v1"

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 800) -> LLMResponse:
        last_err: Exception | None = None
        for prov in self._providers:
            try:
                return prov.generate(system_prompt, user_prompt, max_tokens=max_tokens)
            except Exception as exc:
                last_err = exc
                logger.warning("LLM provider %s failed (%s); trying next fallback", prov.provider_name, type(exc).__name__)
        raise RuntimeError(f"All configured LLM providers failed: {last_err}")


def resolve_llm_provider(settings: Settings, override: str | None = None) -> LLMProvider | None:
    """Resolve an active LLMProvider for a given name (None means deterministic offline mode)."""
    choice = (override or settings.llm_provider or "deterministic").lower().strip()
    if choice == "deterministic":
        return None

    specs = get_provider_specs(settings)
    if choice == "auto":
        chain: list[OpenAICompatibleProvider] = []
        for name in ("groq", "nvidia", "munito"):
            spec = specs[name]
            key = os.getenv(spec.env_key, "")
            if key:
                chain.append(OpenAICompatibleProvider(spec, key, timeout=settings.llm_timeout_seconds))
        if not chain:
            return None
        return FallbackLLMProvider(chain)

    spec = specs.get(choice)
    if spec is None:
        return None
    key = os.getenv(spec.env_key, "")
    if not key:
        return None
    return OpenAICompatibleProvider(spec, key, timeout=settings.llm_timeout_seconds)


def get_optional_llm_provider(settings: Settings) -> LLMProvider | None:
    return resolve_llm_provider(settings)

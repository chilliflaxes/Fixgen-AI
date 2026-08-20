"""Layer 4c — the LLM abstraction.

Four providers behind one `generate()` call, selected by LLM_PROVIDER:

  offline : deterministic template-based synthesiser (no network, no API key).
            This is classical template-based repair in the Getafix lineage,
            driven by the retrieved fix's template label. It exists so the demo
            works with the wifi unplugged, which has saved more viva demos than
            any other single decision. It is NOT an LLM and is never described
            as one in the UI.
  ollama  : local models (qwen2.5-coder, codellama) via http://localhost:11434
  groq    : free tier, llama-3.3-70b
  gemini  : free tier

Swapping providers is one line in .env. Nothing else in the codebase changes.
"""
from __future__ import annotations

import logging

import httpx

from app.config import settings

log = logging.getLogger(__name__)


class LLMResponse:
    def __init__(self, text: str, model: str, ok: bool = True, error: str | None = None):
        self.text = text
        self.model = model
        self.ok = ok
        self.error = error


class BaseProvider:
    name = "base"

    def generate(self, system: str, user: str, temperature: float, n: int) -> list[LLMResponse]:
        raise NotImplementedError


class OllamaProvider(BaseProvider):
    name = "ollama"

    def generate(self, system, user, temperature, n):
        out = []
        for i in range(n):
            try:
                r = httpx.post(
                    f"{settings.ollama_base_url}/api/chat",
                    json={
                        "model": settings.llm_model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "stream": False,
                        "options": {"temperature": temperature + 0.05 * i},
                    },
                    timeout=settings.llm_timeout,
                )
                r.raise_for_status()
                out.append(LLMResponse(r.json()["message"]["content"], settings.llm_model))
            except Exception as exc:
                log.warning("ollama call failed: %s", exc)
                out.append(LLMResponse("", settings.llm_model, ok=False, error=str(exc)))
        return out


class GroqProvider(BaseProvider):
    name = "groq"

    def generate(self, system, user, temperature, n):
        out = []
        for i in range(n):
            try:
                r = httpx.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                    json={
                        "model": settings.llm_model,
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "temperature": temperature + 0.05 * i,
                        "max_tokens": 1400,
                    },
                    timeout=settings.llm_timeout,
                )
                r.raise_for_status()
                out.append(
                    LLMResponse(r.json()["choices"][0]["message"]["content"], settings.llm_model)
                )
            except Exception as exc:
                log.warning("groq call failed: %s", exc)
                out.append(LLMResponse("", settings.llm_model, ok=False, error=str(exc)))
        return out


class GeminiProvider(BaseProvider):
    name = "gemini"

    def generate(self, system, user, temperature, n):
        model = settings.llm_model or "gemini-2.0-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={settings.llm_api_key}"
        )
        out = []
        for i in range(n):
            try:
                r = httpx.post(
                    url,
                    json={
                        "system_instruction": {"parts": [{"text": system}]},
                        "contents": [{"parts": [{"text": user}]}],
                        "generationConfig": {"temperature": temperature + 0.05 * i},
                    },
                    timeout=settings.llm_timeout,
                )
                r.raise_for_status()
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                out.append(LLMResponse(text, model))
            except Exception as exc:
                log.warning("gemini call failed: %s", exc)
                out.append(LLMResponse("", model, ok=False, error=str(exc)))
        return out


PROVIDERS = {"ollama": OllamaProvider, "groq": GroqProvider, "gemini": GeminiProvider}


def get_provider(name: str | None = None) -> BaseProvider | None:
    """Returns None for the offline provider — synthesis is handled by
    generator.py, which needs the source file and does not go over HTTP."""
    name = (name or settings.llm_provider).lower()
    cls = PROVIDERS.get(name)
    return cls() if cls else None

"""Pooled HTTP LLM client for RAPTOR cluster summarization.

Reuses the shared persistent ``httpx.Client`` connection pool from
:func:`generation.get_http_client`, retries only transient errors
(HTTP 429, HTTP 5xx, timeouts, and transport failures) with exponential
backoff, jitter, and ``Retry-After`` support, and caches summaries by
SHA-256 content hash.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from indexing.config import DEFAULT_MAX_SUMMARY_TOKENS, SUMMARY_PROMPT_VERSION

TRANSIENT_STATUS_CODES = frozenset({429})
DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_BACKOFF_SECONDS = 0.5
DEFAULT_MAX_BACKOFF_SECONDS = 30.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0

_PROVIDER_CONFIG: dict[str, tuple[str, str, str | None, str | None]] = {
    "groq": ("groq_base_url", "groq_model", "groq_api_key", None),
    "ollama": ("ollama_base_url", "ollama_model", None, None),
    "llamacpp": ("llamacpp_base_url", "llamacpp_model", None, None),
    "local": ("llamacpp_base_url", "llamacpp_model", None, None),
    "openai": (
        "openai_base_url",
        "openai_model",
        "openai_api_key",
        "https://api.openai.com/v1",
    ),
}


def summary_cache_key(
    prompt: str,
    *,
    model: str = "",
    prompt_version: str = SUMMARY_PROMPT_VERSION,
) -> str:
    """Return a deterministic SHA-256 digest for caching cluster summaries."""
    payload = json.dumps(
        {"v": prompt_version, "model": model, "prompt": prompt},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_transient_status(status_code: int) -> bool:
    return status_code in TRANSIENT_STATUS_CODES or 500 <= status_code < 600


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is None:
        return None
    try:
        delay = float(str(raw).strip())
    except ValueError:
        return None
    return max(0.0, delay)


class SummaryLLMClient:
    """OpenAI-compatible pooled HTTP client for hierarchical summarization."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        base_backoff_seconds: float = DEFAULT_BASE_BACKOFF_SECONDS,
        max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS,
        prompt_version: str = SUMMARY_PROMPT_VERSION,
        enable_cache: bool = True,
        http_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        cleaned_url = str(base_url or "").strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must be a non-empty URL")
        cleaned_model = str(model or "").strip()
        if not cleaned_model:
            raise ValueError("model must be a non-empty string")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")

        self.base_url = cleaned_url
        self.url = f"{cleaned_url}/chat/completions"
        self.model = cleaned_model
        self.api_key = str(api_key).strip() if api_key else None
        self.max_tokens = max_tokens
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max_retries
        self.base_backoff_seconds = float(base_backoff_seconds)
        self.max_backoff_seconds = float(max_backoff_seconds)
        self.prompt_version = prompt_version
        self.enable_cache = enable_cache
        self._http_client = http_client
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn
        self._cache: dict[str, str] = {}
        self._cache_lock = threading.Lock()

    @classmethod
    def from_settings(cls, **overrides: Any) -> SummaryLLMClient:
        """Construct a ``SummaryLLMClient`` from ``config.settings``."""
        from config import settings

        provider = str(overrides.pop("provider", None) or settings.llm_provider).strip().lower()
        if provider not in _PROVIDER_CONFIG:
            raise ValueError(
                f"Unsupported HTTP summary provider {provider!r}; "
                f"expected one of {sorted(_PROVIDER_CONFIG)}"
            )
        url_attr, model_attr, key_attr, fallback_url = _PROVIDER_CONFIG[provider]
        base_url = (
            overrides.pop("base_url", None) or getattr(settings, url_attr, None) or fallback_url
        )
        model = overrides.pop("model", None) or getattr(settings, model_attr, "")
        api_key = overrides.pop("api_key", None)
        if api_key is None and key_attr is not None:
            api_key = getattr(settings, key_attr, None)
        if key_attr is not None and (not api_key or not str(api_key).strip()):
            raise ValueError(f"Configure settings.{key_attr} before using {provider}.")
        timeout = overrides.pop("timeout_seconds", float(settings.llm_timeout_seconds))
        return cls(
            base_url=str(base_url or ""),
            model=str(model),
            api_key=str(api_key) if api_key else None,
            timeout_seconds=float(timeout),
            **overrides,
        )

    def _client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        # Imported lazily to break generation -> retrieval -> vector_store -> indexing cycle.
        from generation import get_http_client

        return get_http_client()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        retry_after = _parse_retry_after(response.headers) if response is not None else None
        if retry_after is not None:
            return min(self.max_backoff_seconds, retry_after)
        exp = min(self.max_backoff_seconds, self.base_backoff_seconds * (2**attempt))
        jitter = max(0.0, float(self._jitter_fn(0.0, exp * 0.25)))
        return float(min(self.max_backoff_seconds, exp + jitter))

    def summarize(self, prompt: str) -> str:
        """Send *prompt* to the chat-completions endpoint with bounded transient retries."""
        key = summary_cache_key(prompt, model=self.model, prompt_version=self.prompt_version)
        if self.enable_cache:
            with self._cache_lock:
                cached = self._cache.get(key)
            if cached is not None:
                return cached

        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        headers = self._headers()
        client = self._client()
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.post(
                    self.url,
                    headers=headers,
                    json=body,
                    timeout=self.timeout_seconds,
                )
            except (
                httpx.TimeoutException,
                httpx.TransportError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    err_name = type(exc).__name__
                    raise RuntimeError(
                        f"Summary LLM request failed after {attempt + 1} attempts: {err_name}"
                    ) from exc
                self._sleep_fn(self._retry_delay(attempt))
                continue

            status = int(response.status_code)
            if status >= 400:
                if _is_transient_status(status) and attempt < self.max_retries:
                    last_error = httpx.HTTPStatusError(
                        f"HTTP {status}",
                        request=response.request,
                        response=response,
                    )
                    self._sleep_fn(self._retry_delay(attempt, response))
                    continue
                raise RuntimeError(f"Summary LLM request rejected with HTTP {status}.")

            data = response.json()
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise RuntimeError("Summary LLM returned an empty response.")
            result = text.strip()
            if self.enable_cache:
                with self._cache_lock:
                    self._cache[key] = result
            return result

        raise RuntimeError("Summary LLM request exhausted retries.") from last_error

    def generate(self, prompt: str) -> str:
        """Alias for :meth:`summarize` compatible with ``RecursiveSummarizer``."""
        return self.summarize(prompt)

    def __call__(self, prompt: str) -> str:
        return self.summarize(prompt)


__all__ = ["SummaryLLMClient", "summary_cache_key"]

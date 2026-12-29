"""Generation — synthesizes the final answer from query + retrieved context + module outputs.

Contract: docs/interfaces.md sections 8–9.
Without an injected client, synthesis remains deterministic and offline.
Use create_llm_client() explicitly to select a configured external provider.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import re
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from modules.base import ModuleResult
from retrieval import pack_hierarchical_context

MAX_CONTEXT_CHUNKS = 5
#: Default ceiling for the whole synthesis prompt. Local servers with a small
#: context can lower this through ``LLM_MAX_PROMPT_CHARS``.
MAX_PROMPT_CHARS = 16000
#: When the full module JSON does not fit, keep a compact version first: drop
#: duplicate evidence and truncate each result to this many characters.
MAX_COMPACT_MODULE_CHARS = 500
#: Keep the instruction free of a short refusal phrase. Small local models were
#: echoing "Insufficient evidence" back even when the context contained the
#: answer; without that phrase they answer from context and still decline when
#: the context is unrelated.
GROUNDING_INSTRUCTION = (
    "Answer concisely using only the provided context. Do not use outside knowledge."
)

_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|confidential|internal use only)\s*$",
    re.IGNORECASE,
)

#: Providers served by an OpenAI-compatible /chat/completions endpoint.
#: Maps provider name to (base URL setting, model setting, API-key setting).
_HTTP_PROVIDERS: dict[str, tuple[str, str, str | None]] = {
    "groq": ("groq_base_url", "groq_model", "groq_api_key"),
    "ollama": ("ollama_base_url", "ollama_model", None),
    "llamacpp": ("llamacpp_base_url", "llamacpp_model", None),
}

#: Common spellings accepted for llama.cpp.
_PROVIDER_ALIASES = {
    "llama.cpp": "llamacpp",
    "llama-cpp": "llamacpp",
    "llama_cpp": "llamacpp",
}


@dataclass(frozen=True, slots=True)
class TierPromptBudget:
    n_results: int
    max_prompt_chars: int
    max_tokens: int
    include_modules: bool
    compact_modules: bool


def get_tier_budget(complexity: str | None) -> TierPromptBudget | None:
    """Return adaptive retrieval/prompt/decode budgets for *complexity*, or None."""
    if not complexity:
        return None
    from config import settings

    tier = complexity.strip().lower()
    if tier == "simple":
        return TierPromptBudget(
            n_results=settings.simple_n_results,
            max_prompt_chars=settings.simple_max_prompt_chars,
            max_tokens=settings.simple_max_tokens,
            include_modules=False,
            compact_modules=True,
        )
    if tier == "moderate":
        return TierPromptBudget(
            n_results=settings.moderate_n_results,
            max_prompt_chars=settings.moderate_max_prompt_chars,
            max_tokens=settings.moderate_max_tokens,
            include_modules=True,
            compact_modules=True,
        )
    if tier == "complex":
        return TierPromptBudget(
            n_results=settings.complex_n_results,
            max_prompt_chars=settings.complex_max_prompt_chars,
            max_tokens=settings.complex_max_tokens,
            include_modules=True,
            compact_modules=True,
        )
    return None


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base (core tiktoken dependency), falling back to len//4."""
    if not text:
        return 0
    try:
        import tiktoken

        return len(tiktoken.get_encoding("cl100k_base").encode(text, disallowed_special=()))
    except Exception:
        return max(1, len(text) // 4)


def _clean_prompt_text(text: str) -> str:
    """Strip boilerplate header/footer lines and collapse redundant blank lines."""
    if not text:
        return ""
    kept = [ln.strip() for ln in text.splitlines() if not _BOILERPLATE_LINE_RE.match(ln)]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(ln for ln in kept if ln))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _dedup_context(context: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deduplicate passages by chunk_id and multi-word normalized text up to *limit*."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    unique: list[dict[str, Any]] = []
    for chunk in context:
        cid = str(chunk.get("chunk_id") or chunk.get("node_id") or "")
        cleaned = _clean_prompt_text(str(chunk.get("text") or ""))
        dedup_by_text = bool(cleaned) and (not cid or len(cleaned.split()) > 1)
        digest = (
            hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest() if dedup_by_text else ""
        )
        if cid and cid in seen_ids:
            continue
        if digest and digest in seen_hashes:
            continue
        if cid:
            seen_ids.add(cid)
        if digest:
            seen_hashes.add(digest)
        item = dict(chunk)
        item["text"] = cleaned
        unique.append(item)
        if len(unique) >= limit:
            break
    return unique


def _strip_duplicate_module_evidence(
    module_results: list[dict[str, Any]],
    selected_context: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove passage text from module_results.evidence already present in Retrieved context."""
    ctx_ids = {
        str(c.get("chunk_id") or c.get("node_id"))
        for c in selected_context
        if c.get("chunk_id") or c.get("node_id")
    }
    ctx_texts = {_clean_prompt_text(str(c.get("text") or "")).lower() for c in selected_context}
    ctx_texts.discard("")

    sanitized: list[dict[str, Any]] = []
    for mr in module_results:
        copy = dict(mr)
        ev_list = copy.get("evidence")
        if isinstance(ev_list, list):
            filtered_ev: list[Any] = []
            for ev in ev_list:
                if not isinstance(ev, dict):
                    filtered_ev.append(ev)
                    continue
                ev_id = str(ev.get("chunk_id") or ev.get("node_id") or "")
                ev_text = _clean_prompt_text(str(ev.get("text") or "")).lower()
                if (ev_id and ev_id in ctx_ids) or (ev_text and ev_text in ctx_texts):
                    continue
                filtered_ev.append(ev)
            copy["evidence"] = filtered_ev
        sanitized.append(copy)
    return sanitized


def _render_prompt(
    query: str,
    passages: str,
    modules_json: str | None = None,
) -> str:
    base = (
        f"{GROUNDING_INSTRUCTION}\n\n"
        f"User query:\n{query}\n\n"
        f"Retrieved context:\n{passages or '(No context provided)'}"
    )
    if modules_json is None:
        return base
    return f"{base}\n\nModule results (JSON):\n{modules_json}"


def _select_passages(
    query: str,
    context: list[dict[str, Any]],
    modules_json: str | None,
    budget: int,
    max_context_chunks: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Select ranked deduplicated hits in a single O(k) length pass."""
    chunk_limit = MAX_CONTEXT_CHUNKS if max_context_chunks is None else max_context_chunks
    if chunk_limit < 1:
        raise ValueError("max_context_chunks must be >= 1")

    candidates = _dedup_context(context, chunk_limit)
    empty_len = len(_render_prompt(query, "", modules_json))
    overhead = empty_len - len("(No context provided)")

    selected_lines: list[str] = []
    selected_items: list[dict[str, Any]] = []
    used = overhead

    for index, chunk in enumerate(candidates, start=1):
        text = str(chunk.get("text") or "")
        entry = f"[{index}] {text}"
        sep = 2 if selected_lines else 0
        if used + sep + len(entry) <= budget:
            selected_lines.append(entry)
            selected_items.append(chunk)
            used += sep + len(entry)
            continue
        if not selected_lines:
            room = max(1, budget - overhead - len(f"[{index}] "))
            selected_lines.append(f"[{index}] {text[:room]}")
            selected_items.append(chunk)
        break

    return "\n\n".join(selected_lines), selected_items


def _compact_modules(module_results: list[dict[str, Any]]) -> str:
    """Compact single-line JSON without duplicated evidence objects."""
    compact: list[dict[str, Any]] = []
    for module in module_results:
        item: dict[str, Any] = {}
        if "module" in module:
            item["module"] = module["module"]
        if "confidence" in module:
            item["confidence"] = module["confidence"]
        if "result" in module:
            value = module["result"]
            if isinstance(value, str):
                text = value
            else:
                try:
                    text = json.dumps(
                        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                    )
                except (TypeError, ValueError):
                    text = str(value)
            item["result"] = text[:MAX_COMPACT_MODULE_CHARS]
        compact.append(item)
    return json.dumps(compact, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def build_prompt(
    query: str,
    context: list[dict[str, Any]],
    module_results: list[dict[str, Any]],
    max_chars: int | None = None,
    max_context_chunks: int | None = None,
    *,
    complexity: str | None = None,
) -> str:
    """Build a deduplicated, tier-budgeted prompt in O(k) without redundant re-renders."""
    tier_budget = get_tier_budget(complexity)
    budget = (
        max(max_chars, 1)
        if max_chars is not None
        else (tier_budget.max_prompt_chars if tier_budget is not None else MAX_PROMPT_CHARS)
    )
    chunk_limit = (
        max_context_chunks
        if max_context_chunks is not None
        else (tier_budget.n_results if tier_budget is not None else MAX_CONTEXT_CHUNKS)
    )

    ordered_context = pack_hierarchical_context(
        context,
        complexity=complexity,
        max_chunks=chunk_limit,
    )

    if tier_budget is not None and not tier_budget.include_modules:
        passages, _ = _select_passages(query, ordered_context, None, budget, chunk_limit)
        return _render_prompt(query, passages, None)[:budget]

    if tier_budget is not None and tier_budget.compact_modules:
        modules_str = _compact_modules(module_results)
    else:
        deduped_for_full = _strip_duplicate_module_evidence(
            module_results, _dedup_context(ordered_context, chunk_limit)
        )
        modules_str = json.dumps(deduped_for_full, indent=2, sort_keys=True, ensure_ascii=False)

    if len(_render_prompt(query, "", modules_str)) > budget:
        modules_str = _compact_modules(module_results)
    if len(_render_prompt(query, "", modules_str)) > budget:
        modules_str = "[]"

    base = _render_prompt("", "", modules_str)
    if len(base) >= budget:
        return base[:budget]
    if len(_render_prompt(query, "", modules_str)) > budget:
        query = query[: max(0, budget - len(base))]

    passages, _ = _select_passages(query, ordered_context, modules_str, budget, chunk_limit)
    return _render_prompt(query, passages, modules_str)[:budget]


import inspect  # noqa: E402

_HTTP_CLIENT: Any | None = None
_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP2_AVAILABLE = importlib.util.find_spec("h2") is not None


def get_http_client() -> Any:
    """Return a shared persistent httpx.Client with connection pooling."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is not None and not getattr(_HTTP_CLIENT, "is_closed", False):
        return _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None or getattr(_HTTP_CLIENT, "is_closed", False):
            import httpx

            from config import settings

            _HTTP_CLIENT = httpx.Client(
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
                http2=_HTTP2_AVAILABLE,
                timeout=float(settings.llm_timeout_seconds),
            )
        return _HTTP_CLIENT


def close_http_client() -> None:
    """Close and reset the shared persistent httpx.Client pool."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENT
        _HTTP_CLIENT = None
    if client is not None:
        client.close()


def _create_http_client(provider: str) -> Callable[..., str]:
    """Build a client for an OpenAI-compatible chat-completions server.

    Reuses the shared ``httpx.Client`` connection pool and exposes ``.stream``
    for real token-by-token SSE streaming.
    """
    from config import settings

    base_url_attr, model_attr, key_attr = _HTTP_PROVIDERS[provider]
    base_url = str(getattr(settings, base_url_attr, "") or "").strip().rstrip("/")
    model = str(getattr(settings, model_attr, "") or "").strip()
    if not base_url:
        raise ValueError(f"Configure settings.{base_url_attr} before using {provider}.")
    if not model:
        raise ValueError(f"Configure settings.{model_attr} before using {provider}.")

    key: str | None = None
    if key_attr is not None:
        raw_key = getattr(settings, key_attr, None)
        if not raw_key or not str(raw_key).strip():
            raise ValueError(f"Configure settings.{key_attr} before using {provider}.")
        key = str(raw_key).strip()

    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    timeout = float(settings.llm_timeout_seconds)

    def generate(prompt: str, *, max_tokens: int | None = None) -> str:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        try:
            http_client = get_http_client()
            response = http_client.post(url, headers=headers, json=body, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except Exception:
            # Transport and server errors can echo credentials; never propagate them.
            raise RuntimeError(f"The {provider} LLM request failed.") from None

        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"The {provider} LLM returned an empty response.")
        return text

    def generate_stream(prompt: str, *, max_tokens: int | None = None) -> Iterator[str]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        }
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        http_client = get_http_client()
        try:
            with http_client.stream(
                "POST", url, headers=headers, json=body, timeout=timeout
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    raw_line = line.strip()
                    if not raw_line.startswith("data:"):
                        continue
                    payload = raw_line[5:].strip()
                    if payload == "[DONE]":
                        break
                    chunk = json.loads(payload)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token = delta.get("content")
                    if isinstance(token, str) and token:
                        yield token
        except GeneratorExit:
            return
        except Exception:
            raise RuntimeError(f"The {provider} LLM request failed.") from None

    generate.stream = generate_stream  # type: ignore[attr-defined]
    return generate


def create_llm_client() -> Callable[..., str]:
    """Explicitly initialise settings.llm_provider; never called by the fallback.

    Gemini and OpenAI use their optional SDKs. Groq, Ollama, and llama.cpp use
    an OpenAI-compatible HTTP endpoint. ``local`` still means an injected
    callable; use ``ollama`` or ``llamacpp`` for those servers.
    """
    from config import settings

    provider = settings.llm_provider.strip().lower()
    provider = _PROVIDER_ALIASES.get(provider, provider)
    if provider == "local":
        raise ValueError("Local models require an injected callable or .generate(prompt) client.")
    if provider in _HTTP_PROVIDERS:
        return _create_http_client(provider)
    if provider not in {"gemini", "openai"}:
        raise ValueError("llm_provider must be gemini, openai, groq, ollama, llamacpp, or local")
    key = settings.gemini_api_key if provider == "gemini" else settings.openai_api_key
    if not key or not key.strip():
        raise ValueError(f"Configure settings.{provider}_api_key before using this provider.")
    try:
        sdk = importlib.import_module("google.genai" if provider == "gemini" else "openai")
    except ImportError:
        package = "google-genai" if provider == "gemini" else "openai"
        raise RuntimeError(f"Install the optional {package} package to use {provider}.") from None

    try:
        client = sdk.Client(api_key=key) if provider == "gemini" else sdk.OpenAI(api_key=key)
    except Exception:
        raise RuntimeError(f"Could not initialise the {provider} LLM client.") from None
    model = settings.gemini_model if provider == "gemini" else settings.openai_model

    def generate(prompt: str, *, max_tokens: int | None = None) -> str:
        try:
            if provider == "gemini":
                cfg = {"max_output_tokens": int(max_tokens)} if max_tokens is not None else None
                gem_kwargs: dict[str, Any] = {"config": cfg} if cfg is not None else {}
                text = client.models.generate_content(
                    model=model, contents=prompt, **gem_kwargs
                ).text
            else:
                oai_kwargs: dict[str, Any] = {}
                if max_tokens is not None:
                    oai_kwargs["max_tokens"] = int(max_tokens)
                response = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], **oai_kwargs
                )
                text = response.choices[0].message.content
        except Exception:
            # SDK error messages can contain credentials; do not propagate them.
            raise RuntimeError(f"The {provider} LLM request failed.") from None

        # Both SDKs can return None for an empty completion (a blocked prompt, a
        # safety filter, or no candidate). Returning that unchecked would hand a
        # None to synthesize(), which is annotated to return str.
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"The {provider} LLM returned an empty response.")
        return text

    def generate_stream(prompt: str, *, max_tokens: int | None = None) -> Iterator[str]:
        stream_obj: Any = None
        try:
            if provider == "gemini":
                cfg = {"max_output_tokens": int(max_tokens)} if max_tokens is not None else None
                gem_kwargs: dict[str, Any] = {"config": cfg} if cfg is not None else {}
                stream_obj = client.models.generate_content_stream(
                    model=model, contents=prompt, **gem_kwargs
                )
                for chunk in stream_obj:
                    piece = getattr(chunk, "text", None)
                    if isinstance(piece, str) and piece:
                        yield piece
            else:
                oai_kwargs: dict[str, Any] = {"stream": True}
                if max_tokens is not None:
                    oai_kwargs["max_tokens"] = int(max_tokens)
                stream_obj = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], **oai_kwargs
                )
                for chunk in stream_obj:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    piece = getattr(delta, "content", None)
                    if isinstance(piece, str) and piece:
                        yield piece
        except GeneratorExit:
            return
        except Exception:
            raise RuntimeError(f"The {provider} LLM request failed.") from None
        finally:
            close_fn = getattr(stream_obj, "close", None)
            if callable(close_fn):
                close_fn()

    generate.stream = generate_stream  # type: ignore[attr-defined]
    return generate


def _supports_max_tokens(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "max_tokens" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def synthesize(
    request_id: str,
    query: str,
    context: list[dict[str, Any]],
    module_results: Sequence[ModuleResult | dict[str, Any]],
    llm_client: Any = None,
    max_context_chunks: int | None = None,
    *,
    complexity: str | None = None,
) -> dict[str, Any]:
    """Build a final response dict compatible with docs/interfaces.md section 9.

    Returns {"request_id": ..., "answer": ..., "evidence": [...]}.
    llm_client accepts a callable or an object with generate(prompt), returning str.
    None preserves the original deterministic priority rules without provider loading.
    """
    if not request_id or not str(request_id).strip():
        raise ValueError("request_id must be a non-empty string")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    # Normalise module_results to dicts
    normalised: list[dict[str, Any]] = []
    for r in module_results:
        if isinstance(r, ModuleResult):
            normalised.append(r.to_dict())
        elif isinstance(r, dict):
            normalised.append(dict(r))
        else:
            raise TypeError("module_results must contain ModuleResult or dict")

    # Evidence is union of retrieval context + module evidence, deduped by chunk_id
    evidence_map: dict[str, dict[str, Any]] = {}
    for c in context:
        cid = str(c.get("chunk_id") or c.get("node_id") or f"ctx_{len(evidence_map)}")
        evidence_map.setdefault(cid, c)
    for mr in normalised:
        for ev in mr.get("evidence") or []:
            if isinstance(ev, dict):
                cid = str(ev.get("chunk_id") or ev.get("node_id") or f"ev_{len(evidence_map)}")
                evidence_map.setdefault(cid, ev)

    evidence = list(evidence_map.values())

    if llm_client is not None:
        generate = llm_client if callable(llm_client) else getattr(llm_client, "generate", None)
        if not callable(generate):
            raise TypeError("llm_client must be callable or expose .generate(prompt)")
        from config import settings

        tier_budget = get_tier_budget(complexity)
        max_chars = (
            min(settings.llm_max_prompt_chars, tier_budget.max_prompt_chars)
            if tier_budget is not None
            else settings.llm_max_prompt_chars
        )
        prompt = build_prompt(
            query,
            context,
            normalised,
            max_chars=max_chars,
            max_context_chunks=max_context_chunks,
            complexity=complexity,
        )
        try:
            if tier_budget is not None and _supports_max_tokens(generate):
                llm_answer = generate(prompt, max_tokens=tier_budget.max_tokens)
            else:
                llm_answer = generate(prompt)
        except Exception:
            raise RuntimeError("LLM answer synthesis failed.") from None
        if not isinstance(llm_answer, str) or not llm_answer.strip():
            raise ValueError("llm_client must return a non-empty string")
        return {"request_id": request_id, "answer": llm_answer, "evidence": evidence}

    # Stub answer: prioritise contradiction summary if present, else fact_lookup result,
    # else first context passage.
    answer: str
    for mr in normalised:
        if mr.get("module") == "contradiction_detection":
            result = mr.get("result")
            conflicts = result.get("conflicts") if isinstance(result, dict) else None
            if conflicts:
                answer = str((mr.get("result") or {}).get("summary") or mr.get("result"))
                break
    else:
        answer = ""

    if not answer:
        for mr in normalised:
            if mr.get("module") == "fact_lookup":
                answer = str(mr.get("result") or "")
                break

    if not answer:
        if normalised and isinstance(normalised[0].get("result"), str):
            answer = str(normalised[0]["result"])
        elif context:
            answer = str(context[0].get("text", ""))[:1200]
        else:
            answer = "No answer could be generated from the available context."

    return {"request_id": request_id, "answer": answer, "evidence": evidence}


def synthesize_stream(
    request_id: str,
    query: str,
    context: list[dict[str, Any]],
    module_results: Sequence[ModuleResult | dict[str, Any]],
    llm_client: Any = None,
    max_context_chunks: int | None = None,
    *,
    complexity: str | None = None,
) -> tuple[list[dict[str, Any]], Iterator[str]]:
    """Return ``(evidence, token_iterator)`` streaming real LLM tokens when available."""
    if not request_id or not str(request_id).strip():
        raise ValueError("request_id must be a non-empty string")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    stream_fn = getattr(llm_client, "stream", None) if llm_client is not None else None
    if callable(stream_fn):
        normalised: list[dict[str, Any]] = [
            r.to_dict() if isinstance(r, ModuleResult) else dict(r) for r in module_results
        ]
        evidence_map: dict[str, dict[str, Any]] = {}
        for c in context:
            cid = str(c.get("chunk_id") or c.get("node_id") or f"ctx_{len(evidence_map)}")
            evidence_map.setdefault(cid, c)
        for mr in normalised:
            for ev in mr.get("evidence") or []:
                if isinstance(ev, dict):
                    cid = str(ev.get("chunk_id") or ev.get("node_id") or f"ev_{len(evidence_map)}")
                    evidence_map.setdefault(cid, ev)
        evidence = list(evidence_map.values())

        from config import settings

        tier_budget = get_tier_budget(complexity)
        max_chars = (
            min(settings.llm_max_prompt_chars, tier_budget.max_prompt_chars)
            if tier_budget is not None
            else settings.llm_max_prompt_chars
        )
        prompt = build_prompt(
            query,
            context,
            normalised,
            max_chars=max_chars,
            max_context_chunks=max_context_chunks,
            complexity=complexity,
        )

        def _token_iter() -> Iterator[str]:
            if tier_budget is not None and _supports_max_tokens(stream_fn):
                upstream = stream_fn(prompt, max_tokens=tier_budget.max_tokens)
            else:
                upstream = stream_fn(prompt)
            try:
                yield from upstream
            finally:
                close_fn = getattr(upstream, "close", None)
                if callable(close_fn):
                    close_fn()

        return evidence, _token_iter()

    final = synthesize(
        request_id,
        query,
        context,
        module_results,
        llm_client=llm_client,
        max_context_chunks=max_context_chunks,
        complexity=complexity,
    )
    answer = str(final.get("answer") or "")

    def _single_iter() -> Iterator[str]:
        if answer:
            yield answer

    return list(final.get("evidence") or []), _single_iter()


__all__ = [
    "TierPromptBudget",
    "build_prompt",
    "close_http_client",
    "count_tokens",
    "create_llm_client",
    "get_http_client",
    "get_tier_budget",
    "synthesize",
    "synthesize_stream",
]

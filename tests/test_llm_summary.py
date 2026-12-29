"""Unit tests for indexing.llm_summary.SummaryLLMClient."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

import httpx

from indexing import SummaryLLMClient
from indexing.llm_summary import summary_cache_key


def _make_response(
    status_code: int,
    *,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code, json=json_body, headers=headers, request=req)


class _ScriptedHttpClient:
    def __init__(self, outcomes: list[httpx.Response | Exception]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class SummaryLLMClientTests(unittest.TestCase):
    def test_uses_pooled_get_http_client_by_default(self) -> None:
        fake_pool = _ScriptedHttpClient(
            [
                _make_response(
                    200,
                    json_body={"choices": [{"message": {"content": "Pooled summary"}}]},
                )
            ]
        )
        client = SummaryLLMClient(
            base_url="https://api.example.com/v1",
            model="test-model",
            api_key="secret",
        )
        with patch("indexing.llm_summary.get_http_client", return_value=fake_pool) as pool_spy:
            out = client.summarize("Summarize this cluster.")
        self.assertEqual(out, "Pooled summary")
        pool_spy.assert_called_once()
        self.assertEqual(len(fake_pool.calls), 1)
        self.assertEqual(fake_pool.calls[0]["headers"]["Authorization"], "Bearer secret")

    def test_retries_429_with_retry_after_header(self) -> None:
        fake_http = _ScriptedHttpClient(
            [
                _make_response(429, headers={"Retry-After": "1.75"}),
                _make_response(
                    200,
                    json_body={"choices": [{"message": {"content": "Recovered after 429"}}]},
                ),
            ]
        )
        sleeps: list[float] = []
        client = SummaryLLMClient(
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=2,
            http_client=fake_http,
            sleep_fn=sleeps.append,
        )
        out = client("Prompt body")
        self.assertEqual(out, "Recovered after 429")
        self.assertEqual(len(fake_http.calls), 2)
        self.assertEqual(sleeps, [1.75])

    def test_retries_5xx_and_timeouts_with_exponential_backoff(self) -> None:
        fake_http = _ScriptedHttpClient(
            [
                httpx.ReadTimeout("timed out"),
                _make_response(503),
                _make_response(
                    200,
                    json_body={"choices": [{"message": {"content": "Recovered"}}]},
                ),
            ]
        )
        sleeps: list[float] = []
        client = SummaryLLMClient(
            base_url="https://api.example.com/v1",
            model="test-model",
            max_retries=3,
            base_backoff_seconds=0.5,
            http_client=fake_http,
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: hi,  # deterministic upper-bound jitter
        )
        self.assertEqual(client.generate("Cluster text"), "Recovered")
        self.assertEqual(len(fake_http.calls), 3)
        self.assertEqual(sleeps, [0.625, 1.25])

    def test_does_not_retry_non_transient_4xx(self) -> None:
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                fake_http = _ScriptedHttpClient([_make_response(status)])
                sleeps: list[float] = []
                client = SummaryLLMClient(
                    base_url="https://api.example.com/v1",
                    model="test-model",
                    max_retries=3,
                    http_client=fake_http,
                    sleep_fn=sleeps.append,
                )
                with self.assertRaises(RuntimeError) as ctx:
                    client.summarize("Bad prompt")
                self.assertIn(f"HTTP {status}", str(ctx.exception))
                self.assertEqual(len(fake_http.calls), 1)
                self.assertEqual(sleeps, [])

    def test_sha256_cache_hits_avoid_duplicate_http_calls(self) -> None:
        fake_http = _ScriptedHttpClient(
            [
                _make_response(
                    200,
                    json_body={"choices": [{"message": {"content": "Cached answer"}}]},
                )
            ]
        )
        client = SummaryLLMClient(
            base_url="https://api.example.com/v1",
            model="test-model",
            http_client=fake_http,
        )
        first = client.summarize("Identical cluster prompt")
        second = client.summarize("Identical cluster prompt")
        self.assertEqual(first, "Cached answer")
        self.assertEqual(second, "Cached answer")
        self.assertEqual(len(fake_http.calls), 1)
        self.assertEqual(len(summary_cache_key("Identical cluster prompt", model="test-model")), 64)


if __name__ == "__main__":
    unittest.main()

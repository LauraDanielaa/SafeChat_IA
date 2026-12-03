"""Pruebas locales del adaptador Gemini sin solicitudes externas."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safechat import llm_client


class _FakeModels:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


def _provider(monkeypatch, outcomes):
    models = _FakeModels(outcomes)
    monkeypatch.setattr(
        llm_client.genai,
        "Client",
        lambda **kwargs: SimpleNamespace(models=models),
    )
    provider = llm_client._GeminiProvider("test-key", "test-model", 10)
    return provider, models


def test_gemini_maps_few_shot_roles_and_requests_json(monkeypatch):
    provider, models = _provider(monkeypatch, ['{"ok": true}'])

    result = provider.complete(
        "system prompt",
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        json_mode=True,
    )

    assert result == '{"ok": true}'
    request = models.calls[0]
    assert request["contents"] == [
        {"role": "user", "parts": [{"text": "question"}]},
        {"role": "model", "parts": [{"text": "answer"}]},
    ]
    assert request["config"].system_instruction == "system prompt"
    assert request["config"].temperature == 0
    assert request["config"].response_mime_type == "application/json"


def test_gemini_retries_429_with_increasing_delays(monkeypatch):
    rate_limit_error = errors.APIError(
        429,
        {"error": {"message": "Requests per minute quota exceeded."}},
    )
    provider, models = _provider(
        monkeypatch,
        [rate_limit_error, rate_limit_error, rate_limit_error, "OK"],
    )
    delays = []
    monkeypatch.setattr(llm_client.time, "sleep", delays.append)

    assert provider.complete("system", [{"role": "user", "content": "hello"}]) == "OK"
    assert len(models.calls) == 4
    assert delays == [1, 2, 4]


def test_gemini_daily_quota_error_reports_requests_made(monkeypatch):
    daily_error = errors.APIError(
        429,
        {"error": {"message": "GenerateRequestsPerDay quota exceeded."}},
    )
    provider, models = _provider(monkeypatch, [daily_error])

    with pytest.raises(
        llm_client.DailyQuotaExceededError,
        match="cuota diaria.*1 solicitudes",
    ):
        provider.complete("system", [{"role": "user", "content": "hello"}])

    assert len(models.calls) == 1


def test_gemini_rate_limiter_enforces_rolling_minute(monkeypatch):
    clock = [0.0]
    waits = []

    def advance_clock(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(llm_client.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(llm_client.time, "sleep", advance_clock)
    limiter = llm_client._GeminiRateLimiter(requests_per_minute=2)

    limiter.wait_for_slot()
    limiter.wait_for_slot()
    limiter.wait_for_slot()

    assert waits == [60.0]

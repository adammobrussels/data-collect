"""Tests DeepSeek LLM : non-thinking vs low, U+0020/length retries, HTTP codes, KV cache, coûts & budget."""

import json

import httpx
import pytest

from config import AppConfig
from llm import DeepSeekClient
from prompts import build_classification_messages
from utils import AuthOrQuotaError, BudgetExceededError, BudgetTracker

VALID_JSON_STR = json.dumps(
    {
        "verdict": "certain_oui",
        "categorie": "Editeur SaaS IA",
        "langue_site": "fr",
        "indices": ["plateforme SaaS IA"],
        "justification": "L'entreprise vend une plateforme SaaS basée sur le machine learning.",
    }
)


def test_deprecated_deepseek_aliases_rejected():
    cfg = AppConfig(deepseek_api_key="sk-test")
    for bad in ("deepseek-chat", "deepseek-reasoner"):
        with pytest.raises(ValueError):
            DeepSeekClient(cfg, model=bad)


def test_payload_non_thinking_default_vs_reasoning_low():
    cfg = AppConfig(deepseek_api_key="sk-test", deepseek_model="deepseek-flash")
    msgs = build_classification_messages("Acme AI", "acme.be", "Machine learning SaaS")

    client_default = DeepSeekClient(cfg, reasoning_effort="none")
    p_default = client_default.build_payload(msgs)
    assert p_default["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in p_default
    assert p_default["temperature"] == 0
    assert p_default["max_tokens"] == 1024
    assert p_default["response_format"] == {"type": "json_object"}
    assert p_default["stream"] is False

    client_low = DeepSeekClient(cfg, reasoning_effort="low")
    p_low = client_low.build_payload(msgs)
    assert "thinking" not in p_low
    assert "temperature" not in p_low
    assert p_low["reasoning_effort"] == "low"
    assert p_low["max_tokens"] == 2048
    assert p_low["response_format"] == {"type": "json_object"}


def test_kv_cache_prefix_strictly_identical_byte_for_byte():
    m1 = build_classification_messages("Alpha SRL", "alpha.be", "Texte A")
    m2 = build_classification_messages("Beta SA", "beta.be", "Texte B")
    # Tous les messages avant le dernier (system + 3 paires few-shot) doivent être strictement identiques
    prefix1 = json.dumps(m1[:-1], ensure_ascii=False).encode("utf-8")
    prefix2 = json.dumps(m2[:-1], ensure_ascii=False).encode("utf-8")
    assert prefix1 == prefix2
    assert len(m1[:-1]) == 7  # 1 system + 6 few-shot


@pytest.mark.asyncio
async def test_deepseek_retries_on_whitespace_u0020_and_length_truncation():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            # Dérive d'espaces blancs U+0020 avec finish_reason == "stop"
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "     \u0020\u0020  "}}],
                    "usage": {"prompt_cache_hit_tokens": 500, "prompt_cache_miss_tokens": 100, "completion_tokens": 20},
                },
            )
        if calls["n"] == 2:
            # Troncature finish_reason == "length"
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "length", "message": {"content": '{"verdict": "certain_oui"'}}],
                    "usage": {"prompt_cache_hit_tokens": 550, "prompt_cache_miss_tokens": 50, "completion_tokens": 1024},
                },
            )
        # 3e tentative (2e retry) : succès
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": VALID_JSON_STR}}],
                "usage": {"prompt_cache_hit_tokens": 580, "prompt_cache_miss_tokens": 20, "completion_tokens": 80},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test")
        client = DeepSeekClient(cfg, client=http_client, retry_delay_seconds=0.0)
        res = await client.classify("Acme AI", "acme.be", "SaaS IA")

    assert calls["n"] == 3
    assert res.statut == "ok"
    assert res.output is not None
    assert res.output.verdict == "certain_oui"
    assert res.prompt_cache_hit_tokens == 500 + 550 + 580
    assert res.prompt_cache_miss_tokens == 100 + 50 + 20
    assert res.completion_tokens == 20 + 1024 + 80
    assert res.estimated_llm_cost_usd > 0


@pytest.mark.asyncio
async def test_deepseek_whitespace_exhausted_returns_error():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "   "}}],
                "usage": {"prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 50, "completion_tokens": 10},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test")
        client = DeepSeekClient(cfg, client=http_client, retry_delay_seconds=0.0)
        res = await client.classify("Acme AI", "acme.be", "SaaS IA")

    assert calls["n"] == 3  # 1 initial + 2 retries
    assert res.statut == "error"
    assert "empty_whitespace_response" in (res.raison_erreur or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 402])
async def test_deepseek_401_402_immediate_stop_no_retry(status_code: int):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status_code, json={"error": {"message": "Fatal auth/balance"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test")
        client = DeepSeekClient(cfg, client=http_client, retry_delay_seconds=0.0)
        with pytest.raises(AuthOrQuotaError):
            await client.classify("Acme AI", "acme.be", "SaaS IA")

    assert calls["n"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 413, 422])
async def test_deepseek_400_413_422_no_retry_returns_error(status_code: int):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status_code, json={"error": {"message": "Bad request"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test")
        client = DeepSeekClient(cfg, client=http_client, retry_delay_seconds=0.0)
        res = await client.classify("Acme AI", "acme.be", "SaaS IA")

    assert calls["n"] == 1
    assert res.statut == "error"
    assert f"http_{status_code}" in (res.raison_erreur or "")


@pytest.mark.asyncio
async def test_deepseek_retries_on_429_503_and_enforces_budget_cap():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "Overloaded"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": VALID_JSON_STR}}],
                "usage": {
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 500_000,
                    "completion_tokens": 100_000,
                },
            },
        )

    # Plafond très bas pour vérifier le déclenchement immédiat
    budget = BudgetTracker(max_cost_usd=0.01)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test")
        client = DeepSeekClient(cfg, budget_tracker=budget, client=http_client, retry_delay_seconds=0.0)
        with pytest.raises(BudgetExceededError):
            await client.classify("Acme AI", "acme.be", "SaaS IA")

    assert calls["n"] == 2

"""Tests DeepSeek Search & Fetch API (`/v1/tools/search` & `/v1/tools/fetch`)."""

import httpx
import pytest

from config import AppConfig
from deepseek_tools import (
    DeepSeekFetchClient,
    DeepSeekSearchClient,
    build_deepseek_search_query,
    validate_localization_ip,
)
from utils import AsyncRateLimiter, AuthOrQuotaError, BudgetTracker


class TestDeepSeekSearchQueryAndLocalization:
    def test_query_never_exceeds_128_chars(self):
        q_short = build_deepseek_search_query("example.be", "keywords")
        assert len(q_short) <= 128
        assert '"machine learning"' in q_short

        # Domaine de ~95 chars : keywords complet dépasse 128 -> repli sur `site:{d} AI`
        long_domain = ("a" * 88) + ".be"
        q_fallback_ai = build_deepseek_search_query(long_domain, "keywords")
        assert len(q_fallback_ai) <= 128
        assert q_fallback_ai == f"site:{long_domain} AI"

        # Domaine de 122 chars : `site:{d} AI` dépasse 128 -> repli sur `site:{d}`
        very_long_domain = ("b" * 119) + ".be"
        q_fallback_base = build_deepseek_search_query(very_long_domain, "keywords")
        assert len(q_fallback_base) <= 128
        assert q_fallback_base == f"site:{very_long_domain}"

    def test_localization_must_be_ip_or_empty(self):
        assert validate_localization_ip("") == ""
        assert validate_localization_ip("81.240.12.34") == "81.240.12.34"
        with pytest.raises(ValueError):
            validate_localization_ip("BE")


@pytest.mark.asyncio
async def test_deepseek_search_billable_only_when_non_empty_results():
    def handler_empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": []})

    budget = BudgetTracker(max_cost_usd=5.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_empty)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test", deepseek_search_qps=100.0)
        client = DeepSeekSearchClient(cfg, budget_tracker=budget, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        res_empty = await client.search_domain("empty.be")

    assert res_empty.statut == "no_hits"
    assert res_empty.billable is False
    assert res_empty.estimated_search_cost_usd == 0.0
    assert budget.total_cost_usd == 0.0

    def handler_non_empty(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "ML Corp",
                        "url": "https://mlcorp.be/solutions",
                        "summary": "Custom machine learning models for Belgian healthcare.",
                        "snippet": "Short snippet",
                        "rerank_score": 2.45,
                        "authority": 3,
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_non_empty)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test", deepseek_search_qps=100.0)
        client = DeepSeekSearchClient(cfg, budget_tracker=budget, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        res_ok = await client.search_domain("mlcorp.be")

    assert res_ok.statut == "ok"
    assert res_ok.billable is True
    assert res_ok.estimated_search_cost_usd == pytest.approx(0.00075)
    assert res_ok.max_rerank_score == pytest.approx(2.45)
    assert "Custom machine learning models" in res_ok.text
    assert budget.total_cost_usd == pytest.approx(0.00075)


@pytest.mark.asyncio
async def test_deepseek_fetch_validation_and_billing():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "title": "DeepTech BE",
                "content": "Nous développons des algorithmes de deep learning et vision par ordinateur. " * 6,
            },
        )

    budget = BudgetTracker(max_cost_usd=5.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test", deepseek_fetch_qps=100.0)
        client = DeepSeekFetchClient(cfg, budget_tracker=budget, client=http_client, rate_limiter=AsyncRateLimiter(100.0))

        # URL avec user:pass rejetée AVANT appel HTTP
        bad_cred = await client.fetch("https://alice:secret@deeptech.be/")
        assert bad_cred.ok is False
        assert calls["n"] == 0

        # URL > 8192 rejetée AVANT appel HTTP
        bad_len = await client.fetch("https://deeptech.be/" + ("x" * 8200))
        assert bad_len.ok is False
        assert calls["n"] == 0

        # URL valide -> succès et billable=True
        ok_res = await client.fetch("https://deeptech.be/")
        assert ok_res.ok is True
        assert ok_res.billable is True
        assert ok_res.estimated_cost_usd == pytest.approx(0.00075)
        assert calls["n"] == 1


@pytest.mark.asyncio
async def test_deepseek_fetch_401_stops_and_404_no_retry():
    calls = {"n": 0}

    def handler_404(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, json={"error": {"message": "Not found"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_404)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test", deepseek_fetch_qps=100.0)
        client = DeepSeekFetchClient(cfg, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        res = await client.fetch("https://missing.be/")
    assert res.ok is False
    assert res.http_status == 404
    assert calls["n"] == 1

    def handler_402(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"message": "Insufficient balance"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_402)) as http_client:
        cfg = AppConfig(deepseek_api_key="sk-test", deepseek_fetch_qps=100.0)
        client = DeepSeekFetchClient(cfg, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        with pytest.raises(AuthOrQuotaError):
            await client.fetch("https://example.be/")

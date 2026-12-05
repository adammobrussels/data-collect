"""Tests Brave Search API : X-RateLimit-* multi-valeurs, RATE_LIMITED vs QUOTA_LIMITED/402."""

import httpx
import pytest

from brave import BraveSearchClient, parse_brave_ratelimit_headers
from config import AppConfig
from utils import AsyncRateLimiter, AuthOrQuotaError


class TestBraveRateLimitHeaders:
    def test_parse_two_values(self):
        headers = {
            "X-RateLimit-Limit": "1, 2000",
            "X-RateLimit-Remaining": "0, 1985",
            "X-RateLimit-Reset": "1, 14200",
        }
        info = parse_brave_ratelimit_headers(headers)
        assert info.limits == [1, 2000]
        assert info.remaining == [0, 1985]
        assert info.monthly_remaining == 1985
        assert info.per_second_reset == 1.0

    def test_parse_monthly_limit_zero_ignores_second_remaining(self):
        headers = {
            "X-RateLimit-Limit": "20, 0, 50000",
            "X-RateLimit-Remaining": "19, 0, 49900",
            "X-RateLimit-Reset": "1, 0, 86400",
        }
        info = parse_brave_ratelimit_headers(headers)
        assert info.limits == [20, 0, 50000]
        assert info.remaining[1] is None
        assert info.monthly_remaining is None
        assert info.remaining[2] == 49900


@pytest.mark.asyncio
async def test_brave_rate_limited_retries_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                headers={
                    "X-RateLimit-Limit": "1, 2000",
                    "X-RateLimit-Remaining": "0, 1999",
                    "X-RateLimit-Reset": "0.01, 3600",
                },
                json={"error": {"code": "RATE_LIMITED", "detail": "Too many requests/sec"}},
            )
        return httpx.Response(
            200,
            headers={
                "X-RateLimit-Limit": "1, 2000",
                "X-RateLimit-Remaining": "0, 1998",
                "X-RateLimit-Reset": "1, 3600",
            },
            json={
                "web": {
                    "results": [
                        {
                            "title": "AI Belgium",
                            "url": "https://aibelgium.be/",
                            "description": "Machine learning platform in Belgium.",
                            "extra_snippets": ["Deep learning models for enterprises."],
                        },
                        {
                            "title": "Off-domain hit",
                            "url": "https://other.be/aibelgium",
                            "description": "Should be filtered out.",
                        },
                    ]
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        cfg = AppConfig(brave_api_key="test-key", brave_qps=100.0)
        client = BraveSearchClient(cfg, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        res = await client.search_domain("aibelgium.be", query_mode="neutral")

    assert calls["n"] == 2
    assert res.statut == "ok"
    assert res.raw_hits_count == 2
    assert res.domain_hits_count == 1
    assert "Deep learning models" in res.text
    assert "Off-domain" not in res.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status_code,code",
    [
        (429, "QUOTA_LIMITED"),
        (402, "CREDIT_EXHAUSTED"),
        (402, "USAGE_LIMIT_EXCEEDED"),
        (401, "UNAUTHORIZED"),
        (403, "FORBIDDEN"),
    ],
)
async def test_brave_quota_and_payment_errors_stop_immediately_no_retry(status_code: int, code: str):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(status_code, json={"error": {"code": code, "detail": "Stop now"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        cfg = AppConfig(brave_api_key="test-key", brave_qps=100.0)
        client = BraveSearchClient(cfg, client=http_client, rate_limiter=AsyncRateLimiter(100.0))
        with pytest.raises(AuthOrQuotaError):
            await client.search_domain("example.be")

    assert calls["n"] == 1

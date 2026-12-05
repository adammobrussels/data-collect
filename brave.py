"""Client Brave Search API (Passe 1) avec parsing X-RateLimit-* multi-valeurs et gestion quota."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from config import BRAVE_SEARCH_COST_PER_1000_USD, BRAVE_SEARCH_ENDPOINT, AppConfig
from search_base import SearchHit, SearchProvider, SearchResult, filter_and_assemble_hits
from utils import AsyncRateLimiter, AuthOrQuotaError, normalize_domain

logger = logging.getLogger(__name__)

BRAVE_KEYWORDS_CLAUSE = (
    '(IA OR AI OR "intelligence artificielle" OR "artificial intelligence" '
    'OR "artificiële intelligentie" OR "kunstmatige intelligentie" '
    'OR "machine learning" OR LLM)'
)


@dataclass
class BraveRateLimitInfo:
    """Représentation parsée des en-têtes `X-RateLimit-*` multi-valeurs de Brave."""

    limits: list[int]
    remaining: list[int | None]
    reset: list[float]

    @property
    def per_second_reset(self) -> float:
        return self.reset[0] if self.reset else 1.0

    @property
    def monthly_remaining(self) -> int | None:
        if len(self.remaining) >= 2:
            return self.remaining[1]
        return None


def _parse_csv_numbers(raw: str | None, as_float: bool = False) -> list[Any]:
    if not raw:
        return []
    out: list[Any] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            out.append(float(token) if as_float else int(float(token)))
        except ValueError:
            continue
    return out


def parse_brave_ratelimit_headers(headers: httpx.Headers | dict[str, str]) -> BraveRateLimitInfo:
    """Parse `X-RateLimit-Limit`, `X-RateLimit-Remaining` et `X-RateLimit-Reset`.

    Les valeurs sont séparées par des virgules (`seconde, mois`, voire 3e valeur organisation).
    Si la limite mensuelle (`limits[1]`) vaut `0`, la 2e valeur de `Remaining` est ignorée (`None`).
    """
    # Accès insensible à la casse
    lower_map = {k.lower(): v for k, v in headers.items()}
    limits = _parse_csv_numbers(lower_map.get("x-ratelimit-limit"), as_float=False)
    raw_rem = _parse_csv_numbers(lower_map.get("x-ratelimit-remaining"), as_float=False)
    resets = _parse_csv_numbers(lower_map.get("x-ratelimit-reset"), as_float=True)

    remaining: list[int | None] = list(raw_rem)
    if len(limits) >= 2 and limits[1] == 0 and len(remaining) >= 2:
        remaining[1] = None

    return BraveRateLimitInfo(limits=limits, remaining=remaining, reset=resets)


def build_brave_query(domain: str, query_mode: str = "neutral") -> str:
    clean = normalize_domain(domain) or domain.strip().lower()
    if query_mode == "keywords":
        return f"site:{clean} {BRAVE_KEYWORDS_CLAUSE}"
    return f"site:{clean}"


class _BraveTransientError(RuntimeError):
    def __init__(self, status_code: int, message: str, reset_seconds: float = 0.0) -> None:
        self.status_code = status_code
        self.reset_seconds = reset_seconds
        super().__init__(f"Brave HTTP {status_code}: {message}")


def _extract_brave_error_code_and_message(resp: httpx.Response) -> tuple[str, str]:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or "").strip().upper()
                msg = str(err.get("detail") or err.get("message") or code or data)
                return code, msg
            if data.get("code"):
                return str(data["code"]).strip().upper(), str(data.get("message") or data)
    except Exception:
        pass
    return "", (resp.text or "").strip()[:300]


class BraveSearchClient(SearchProvider):
    """Client asynchrone pour Brave Search API."""

    source_name = "brave"

    def __init__(
        self,
        config: AppConfig,
        client: httpx.AsyncClient | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        endpoint: str = BRAVE_SEARCH_ENDPOINT,
    ) -> None:
        self.config = config
        self.api_key = config.brave_api_key
        self.endpoint = endpoint
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0))
        self.rate_limiter = rate_limiter or AsyncRateLimiter(config.brave_qps)
        self.last_ratelimit: BraveRateLimitInfo | None = None

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get_with_retries(self, params: dict[str, Any]) -> httpx.Response:
        if not self.api_key:
            raise AuthOrQuotaError("BRAVE_API_KEY manquante.")

        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self.api_key,
        }

        async for attempt in AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential_jitter(initial=1.0, max=15.0, jitter=0.5),
            retry=retry_if_exception_type((_BraveTransientError, httpx.TimeoutException, httpx.TransportError)),
        ):
            with attempt:
                await self.rate_limiter.acquire()
                resp = await self._client.get(self.endpoint, headers=headers, params=params)
                rl = parse_brave_ratelimit_headers(resp.headers)
                self.last_ratelimit = rl
                if rl.monthly_remaining is not None:
                    logger.debug("Brave quota mensuel restant : %d", rl.monthly_remaining)

                status = resp.status_code
                if status in {401, 403}:
                    code, msg = _extract_brave_error_code_and_message(resp)
                    raise AuthOrQuotaError(f"Brave auth refusée (HTTP {status}, {code}): {msg}")

                if status == 402:
                    code, msg = _extract_brave_error_code_and_message(resp)
                    raise AuthOrQuotaError(
                        f"Brave crédit/quota épuisé (HTTP 402, {code or 'PAYMENT_REQUIRED'}): {msg}"
                    )

                if status == 429:
                    code, msg = _extract_brave_error_code_and_message(resp)
                    if code == "QUOTA_LIMITED":
                        raise AuthOrQuotaError(f"Brave QUOTA_LIMITED (HTTP 429): {msg}")
                    if code == "RATE_LIMITED" or not code:
                        wait_s = max(0.5, rl.per_second_reset)
                        await self.rate_limiter.backoff_for(wait_s)
                        await asyncio.sleep(wait_s)
                        raise _BraveTransientError(429, f"{code or 'RATE_LIMITED'}: {msg}", reset_seconds=wait_s)
                    # Autre code 429 lié au quota -> arrêt propre
                    raise AuthOrQuotaError(f"Brave HTTP 429 ({code}): {msg}")

                if 500 <= status < 600:
                    code, msg = _extract_brave_error_code_and_message(resp)
                    raise _BraveTransientError(status, f"{code}: {msg}")

                return resp

        raise RuntimeError("Unreachable Brave retry loop end")

    async def search_domain(self, domain: str, query_mode: str = "neutral") -> SearchResult:
        clean_domain = normalize_domain(domain)
        if not clean_domain:
            return SearchResult(
                source=self.source_name,
                query="",
                query_mode=query_mode,
                statut="error",
                raison_erreur="invalid_domain",
            )

        query = build_brave_query(clean_domain, query_mode=query_mode)
        params = {
            "q": query,
            "count": 10,
            "text_decorations": "false",
            "extra_snippets": "true",
            "country": "BE",
        }
        start = time.perf_counter()
        try:
            resp = await self._get_with_retries(params)
        except AuthOrQuotaError:
            raise
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            return SearchResult(
                source=self.source_name,
                query=query,
                query_mode=query_mode,
                duration_ms=duration_ms,
                statut="error",
                raison_erreur=f"brave_request_error: {exc}",
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        if resp.status_code >= 400:
            code, msg = _extract_brave_error_code_and_message(resp)
            return SearchResult(
                source=self.source_name,
                query=query,
                query_mode=query_mode,
                duration_ms=duration_ms,
                statut="error",
                raison_erreur=f"http_{resp.status_code}: {code} {msg}".strip(),
            )

        data = resp.json()
        raw_items = ((data.get("web") or {}).get("results")) or []
        hits: list[SearchHit] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            desc = str(item.get("description") or "").strip()
            extra = item.get("extra_snippets") or []
            extra_parts = [str(s).strip() for s in extra if isinstance(s, str) and s.strip()]
            text = " ".join(p for p in [desc, *extra_parts] if p)
            hits.append(SearchHit(title=title, url=url, text=text))

        kept, assembled, _ = filter_and_assemble_hits(hits, clean_domain)
        cost = round(BRAVE_SEARCH_COST_PER_1000_USD / 1000.0, 8)
        statut = "ok" if kept and assembled else "no_hits"

        return SearchResult(
            source=self.source_name,
            query=query,
            query_mode=query_mode,
            raw_hits_count=len(raw_items),
            domain_hits_count=len(kept),
            max_rerank_score=None,
            text=assembled,
            text_len=len(assembled),
            duration_ms=duration_ms,
            billable=True,
            estimated_search_cost_usd=cost,
            statut=statut,
            hits=kept,
        )

    async def discover_url(self, company_name: str) -> str | None:
        query = f'"{company_name.strip()}" (Belgique OR België)'
        params = {
            "q": query,
            "count": 5,
            "text_decorations": "false",
            "country": "BE",
        }
        try:
            resp = await self._get_with_retries(params)
        except AuthOrQuotaError:
            raise
        except Exception as exc:
            logger.warning("Brave discover_url échec pour %s : %s", company_name, exc)
            return None

        if resp.status_code >= 400:
            return None
        raw_items = ((resp.json().get("web") or {}).get("results")) or []
        for item in raw_items:
            url = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
            if url.startswith(("http://", "https://")):
                return url
        return None

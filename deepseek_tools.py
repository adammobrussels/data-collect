"""Clients DeepSeek Search (`/v1/tools/search`) et DeepSeek Fetch (`/v1/tools/fetch`)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from config import (
    DEEPSEEK_FETCH_ENDPOINT,
    DEEPSEEK_SEARCH_ENDPOINT,
    DEEPSEEK_SEARCH_MAX_QUERY_LEN,
    MAX_TEXT_CHARS,
    MIN_USEFUL_TEXT_CHARS,
    AppConfig,
)
from search_base import SearchHit, SearchProvider, SearchResult, filter_and_assemble_hits
from utils import (
    AsyncRateLimiter,
    AuthOrQuotaError,
    BudgetTracker,
    clean_and_truncate_text,
    compute_deepseek_fetch_cost,
    compute_deepseek_search_cost,
    is_valid_ip,
    normalize_domain,
    validate_deepseek_fetch_url,
)

logger = logging.getLogger(__name__)

_DS_RETRYABLE_STATUS = frozenset({408, 429, 500, 503, 504})
_DS_FATAL_STATUS = frozenset({401, 402})
_DS_SEARCH_NON_RETRYABLE = frozenset({400, 413, 422})
_DS_FETCH_NON_RETRYABLE = frozenset({400, 403, 404, 413, 422})


class _DeepSeekToolTransientError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"DeepSeek Tool HTTP {status_code}: {message}")


def _extract_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err.get("code") or data)
            if err:
                return str(err)
            if data.get("message"):
                return str(data["message"])
    except Exception:
        pass
    return (resp.text or "").strip()[:300]


def build_deepseek_search_query(domain: str, query_mode: str = "neutral") -> str:
    """Construit la requête DeepSeek Search en garantissant strictement `1 <= len(query) <= 128`.

    - `neutral` : `site:{domaine}`
    - `keywords` : `site:{domaine} (IA OR AI OR "machine learning" OR LLM)`
      Si > 128 caractères : replie sur `site:{domaine} AI`, puis `site:{domaine}`.
    """
    clean = (normalize_domain(domain) or domain.strip().lower()).strip()
    base = f"site:{clean}"
    if query_mode == "keywords":
        full_kw = f'{base} (IA OR AI OR "machine learning" OR LLM)'
        if len(full_kw) <= DEEPSEEK_SEARCH_MAX_QUERY_LEN:
            return full_kw
        short_kw = f"{base} AI"
        if len(short_kw) <= DEEPSEEK_SEARCH_MAX_QUERY_LEN:
            return short_kw

    if len(base) <= DEEPSEEK_SEARCH_MAX_QUERY_LEN:
        return base
    # Cas extrême d'un domaine > 123 caractères : coupe proprement pour ne jamais dépasser 128
    return base[:DEEPSEEK_SEARCH_MAX_QUERY_LEN]


def build_deepseek_discover_query(company_name: str) -> str:
    """Construit la requête `--discover-urls` bornée strictement à 128 caractères Unicode."""
    suffix = " (Belgique OR België)"
    max_name = DEEPSEEK_SEARCH_MAX_QUERY_LEN - len(suffix) - 2
    name_clean = company_name.strip()[: max(1, max_name)]
    q = f'"{name_clean}"{suffix}'
    return q[:DEEPSEEK_SEARCH_MAX_QUERY_LEN]


def validate_localization_ip(localization: str) -> str:
    """Valide `localization` : chaîne vide ou adresse IP valide (jamais un code pays comme 'BE')."""
    val = (localization or "").strip()
    if not val:
        return ""
    if not is_valid_ip(val):
        raise ValueError(
            f"DEEPSEEK_LOCALIZATION_IP invalide : {val!r}. "
            "Doit être une chaîne vide ou une adresse IP (jamais un code pays comme 'BE')."
        )
    return val


class DeepSeekSearchClient(SearchProvider):
    """Client asynchrone pour DeepSeek Search API (`POST /v1/tools/search`)."""

    source_name = "deepseek_search"

    def __init__(
        self,
        config: AppConfig,
        budget_tracker: BudgetTracker | None = None,
        client: httpx.AsyncClient | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        endpoint: str = DEEPSEEK_SEARCH_ENDPOINT,
    ) -> None:
        self.config = config
        self.api_key = config.deepseek_api_key
        self.need_content = config.deepseek_need_content
        self.localization = validate_localization_ip(config.deepseek_localization_ip)
        self.budget_tracker = budget_tracker
        self.endpoint = endpoint
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        self.rate_limiter = rate_limiter or AsyncRateLimiter(config.deepseek_search_qps)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _post_with_retries(self, payload: dict[str, Any]) -> httpx.Response:
        if not self.api_key:
            raise AuthOrQuotaError("DEEPSEEK_API_KEY manquante.")
        if self.budget_tracker is not None:
            self.budget_tracker.check_before_call()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        async for attempt in AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential_jitter(initial=1.0, max=20.0, jitter=1.0),
            retry=retry_if_exception_type((_DeepSeekToolTransientError, httpx.TimeoutException, httpx.TransportError)),
        ):
            with attempt:
                await self.rate_limiter.acquire()
                resp = await self._client.post(self.endpoint, headers=headers, json=payload)
                status = resp.status_code
                if status in _DS_FATAL_STATUS:
                    msg = _extract_error(resp)
                    raise AuthOrQuotaError(f"DeepSeek Search HTTP {status}: {msg}")
                if status in _DS_RETRYABLE_STATUS:
                    raise _DeepSeekToolTransientError(status, _extract_error(resp))
                return resp

        raise RuntimeError("Unreachable DeepSeek Search retry loop end")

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

        query = build_deepseek_search_query(clean_domain, query_mode=query_mode)
        assert 1 <= len(query) <= DEEPSEEK_SEARCH_MAX_QUERY_LEN

        payload = {
            "query": query,
            "count": 10,
            "need_content": self.need_content,
            "localization": self.localization,
        }
        start = time.perf_counter()
        try:
            resp = await self._post_with_retries(payload)
        except AuthOrQuotaError:
            raise
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            return SearchResult(
                source=self.source_name,
                query=query,
                query_mode=query_mode,
                duration_ms=duration_ms,
                billable=False,
                estimated_search_cost_usd=0.0,
                statut="error",
                raison_erreur=f"deepseek_search_error: {exc}",
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        if resp.status_code in _DS_SEARCH_NON_RETRYABLE or resp.status_code >= 400:
            return SearchResult(
                source=self.source_name,
                query=query,
                query_mode=query_mode,
                duration_ms=duration_ms,
                billable=False,
                estimated_search_cost_usd=0.0,
                statut="error",
                raison_erreur=f"http_{resp.status_code}: {_extract_error(resp)}",
            )

        data = resp.json()
        raw_results = data.get("results") or []
        # Facturable UNIQUEMENT si HTTP 200 ET len(results) > 0
        billable = resp.status_code == 200 and len(raw_results) > 0
        cost = compute_deepseek_search_cost(billable)
        if billable and self.budget_tracker is not None:
            await self.budget_tracker.add(search=cost)

        hits: list[SearchHit] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            summary = str(item.get("summary") or "").strip()
            snippet = str(item.get("snippet") or "").strip()
            content = str(item.get("content") or "").strip() if self.need_content else ""

            primary = summary if summary else snippet
            parts = [primary] if primary else []
            if content:
                parts.append(content[:1200])
            text = " ".join(parts)

            raw_score = item.get("rerank_score")
            score = float(raw_score) if isinstance(raw_score, (int, float)) else None
            raw_auth = item.get("authority")
            authority = int(raw_auth) if isinstance(raw_auth, int) else None

            hits.append(
                SearchHit(
                    title=title,
                    url=url,
                    text=text,
                    rerank_score=score,
                    authority=authority,
                )
            )

        kept, assembled, max_score = filter_and_assemble_hits(hits, clean_domain)
        statut = "ok" if kept and assembled else "no_hits"

        return SearchResult(
            source=self.source_name,
            query=query,
            query_mode=query_mode,
            raw_hits_count=len(raw_results),
            domain_hits_count=len(kept),
            max_rerank_score=max_score,
            text=assembled,
            text_len=len(assembled),
            duration_ms=duration_ms,
            billable=billable,
            estimated_search_cost_usd=cost,
            statut=statut,
            hits=kept,
        )

    async def discover_url(self, company_name: str) -> str | None:
        query = build_deepseek_discover_query(company_name)
        payload = {
            "query": query,
            "count": 5,
            "need_content": False,
            "localization": self.localization,
        }
        try:
            resp = await self._post_with_retries(payload)
        except AuthOrQuotaError:
            raise
        except Exception as exc:
            logger.warning("DeepSeek discover_url échec pour %s : %s", company_name, exc)
            return None

        if resp.status_code != 200:
            return None
        raw_results = resp.json().get("results") or []
        if raw_results and self.budget_tracker is not None:
            await self.budget_tracker.add(search=compute_deepseek_search_cost(True))
        for item in raw_results:
            url = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
            if url.startswith(("http://", "https://")):
                return url
        return None


@dataclass
class DeepSeekFetchOutcome:
    """Résultat d'un appel `POST /v1/tools/fetch`."""

    ok: bool
    text: str = ""
    text_len: int = 0
    duration_ms: int = 0
    billable: bool = False
    estimated_cost_usd: float = 0.0
    http_status: int | None = None
    raison_erreur: str | None = None


class DeepSeekFetchClient:
    """Client asynchrone pour DeepSeek Fetch API (`POST /v1/tools/fetch`)."""

    source_name = "deepseek_fetch"

    def __init__(
        self,
        config: AppConfig,
        budget_tracker: BudgetTracker | None = None,
        client: httpx.AsyncClient | None = None,
        rate_limiter: AsyncRateLimiter | None = None,
        endpoint: str = DEEPSEEK_FETCH_ENDPOINT,
    ) -> None:
        self.config = config
        self.api_key = config.deepseek_api_key
        self.budget_tracker = budget_tracker
        self.endpoint = endpoint
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        self.rate_limiter = rate_limiter or AsyncRateLimiter(config.deepseek_fetch_qps)

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch(self, url: str) -> DeepSeekFetchOutcome:
        valid, err = validate_deepseek_fetch_url(url)
        if not valid:
            return DeepSeekFetchOutcome(
                ok=False,
                billable=False,
                raison_erreur=f"invalid_fetch_url: {err}",
            )

        if not self.api_key:
            raise AuthOrQuotaError("DEEPSEEK_API_KEY manquante.")
        if self.budget_tracker is not None:
            self.budget_tracker.check_before_call()

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"url": url}
        start = time.perf_counter()

        try:
            resp = await self._post_with_retries(headers, payload)
        except AuthOrQuotaError:
            raise
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            return DeepSeekFetchOutcome(
                ok=False,
                duration_ms=duration_ms,
                billable=False,
                raison_erreur=f"deepseek_fetch_error: {exc}",
            )

        duration_ms = int((time.perf_counter() - start) * 1000)
        if resp.status_code in _DS_FETCH_NON_RETRYABLE or resp.status_code >= 400:
            return DeepSeekFetchOutcome(
                ok=False,
                duration_ms=duration_ms,
                billable=False,
                http_status=resp.status_code,
                raison_erreur=f"http_{resp.status_code}: {_extract_error(resp)}",
            )

        data = resp.json()
        title = str(data.get("title") or "").strip()
        content = str(data.get("content") or "").strip()
        useful_content = clean_and_truncate_text(content, max_chars=MAX_TEXT_CHARS)

        if len(useful_content) < MIN_USEFUL_TEXT_CHARS:
            return DeepSeekFetchOutcome(
                ok=False,
                text=useful_content,
                text_len=len(useful_content),
                duration_ms=duration_ms,
                billable=False,
                estimated_cost_usd=0.0,
                http_status=resp.status_code,
                raison_erreur=f"content_too_short ({len(useful_content)} < {MIN_USEFUL_TEXT_CHARS})",
            )

        combined_parts = [f"Titre : {title}"] if title else []
        combined_parts.append(useful_content)
        final_text = clean_and_truncate_text("\n\n".join(combined_parts), max_chars=MAX_TEXT_CHARS)

        cost = compute_deepseek_fetch_cost(True)
        if self.budget_tracker is not None:
            await self.budget_tracker.add(fetch=cost)

        return DeepSeekFetchOutcome(
            ok=True,
            text=final_text,
            text_len=len(final_text),
            duration_ms=duration_ms,
            billable=True,
            estimated_cost_usd=cost,
            http_status=resp.status_code,
        )

    async def _post_with_retries(self, headers: dict[str, str], payload: dict[str, Any]) -> httpx.Response:
        async for attempt in AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential_jitter(initial=1.0, max=20.0, jitter=1.0),
            retry=retry_if_exception_type((_DeepSeekToolTransientError, httpx.TimeoutException, httpx.TransportError)),
        ):
            with attempt:
                await self.rate_limiter.acquire()
                resp = await self._client.post(self.endpoint, headers=headers, json=payload)
                status = resp.status_code
                if status in _DS_FATAL_STATUS:
                    raise AuthOrQuotaError(f"DeepSeek Fetch HTTP {status}: {_extract_error(resp)}")
                if status in _DS_RETRYABLE_STATUS:
                    raise _DeepSeekToolTransientError(status, _extract_error(resp))
                return resp

        raise RuntimeError("Unreachable DeepSeek Fetch retry loop end")

"""Passe 2 : Collecte directe (robots.txt async, httpx local, DeepSeek Fetch, Patchright headless)."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import urllib.robotparser
from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup

from config import INTERNAL_PATHS, MAX_TEXT_CHARS, MIN_USEFUL_TEXT_CHARS, AppConfig
from deepseek_tools import DeepSeekFetchClient
from utils import (
    AuthOrQuotaError,
    BudgetTracker,
    clean_and_truncate_text,
    is_domain_match,
    normalize_domain,
    normalize_http_url,
)

logger = logging.getLogger(__name__)

# User-Agent navigateur courant utilisé UNIQUEMENT pour httpx local (jamais pour Patchright)
LOCAL_HTTP_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_BLOCKED_RESOURCE_TYPES = frozenset({"image", "stylesheet", "media", "font"})

_SPA_SHELL_PATTERNS = (
    re.compile(r'<div\s+id=["\'](?:root|app|__next|__nuxt)["\']\s*>\s*</div>', re.IGNORECASE),
    re.compile(r"enable\s+javascript\s+to\s+run\s+this\s+app", re.IGNORECASE),
    re.compile(r"javascript\s+(?:is\s+required|est\s+requis|moet\s+ingeschakeld)", re.IGNORECASE),
)

_CAPTCHA_OR_LOGIN_MARKERS = (
    "cf-turnstile",
    "g-recaptcha",
    "h-captcha",
    "verify you are human",
    "attention required! | cloudflare",
    "just a moment...",
)


@dataclass
class FetchOutcome:
    """Résultat unifié de la collecte directe Passe 2."""

    source: str  # "httpx" | "deepseek_fetch" | "patchright"
    statut: str  # "ok" | "blocked_robots" | "error"
    text: str = ""
    text_len: int = 0
    duration_ms: int = 0
    billable: bool = False
    estimated_cost_usd: float = 0.0
    raison_erreur: str | None = None


class RobotsCache:
    """Cache mémoire async de `robots.txt` par domaine (timeout 5 s, parsing via stdlib sans bloquer asyncio)."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        allow_on_missing_or_timeout: bool = True,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._client = client
        self._allow_default = allow_on_missing_or_timeout
        self._timeout = timeout_seconds
        self._cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _get_parser(self, domain: str, scheme: str = "https") -> urllib.robotparser.RobotFileParser | None:
        if domain in self._cache:
            return self._cache[domain]

        lock = self._locks.setdefault(domain, asyncio.Lock())
        async with lock:
            if domain in self._cache:
                return self._cache[domain]

            robots_url = f"{scheme}://{domain}/robots.txt"
            parser: urllib.robotparser.RobotFileParser | None = None
            try:
                resp = await self._client.get(
                    robots_url,
                    timeout=self._timeout,
                    follow_redirects=True,
                )
                if resp.status_code == 200 and resp.text:
                    rp = urllib.robotparser.RobotFileParser()
                    rp.set_url(robots_url)
                    rp.parse(resp.text.splitlines())
                    parser = rp
                else:
                    # 404 ou autre absence -> autorisé selon configuration
                    parser = None
            except Exception as exc:
                logger.debug("robots.txt indisponible pour %s (%s) -> défaut=%s", domain, exc, self._allow_default)
                parser = None

            self._cache[domain] = parser
            return parser

    async def can_fetch(self, url: str, user_agent: str = "*") -> bool:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        if not host:
            return False
        scheme = parsed.scheme.lower() if parsed.scheme in {"http", "https"} else "https"
        parser = await self._get_parser(host, scheme=scheme)
        if parser is None:
            return self._allow_default
        try:
            return parser.can_fetch(user_agent, url)
        except Exception:
            return self._allow_default


def extract_prioritized_text(html: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Extrait le texte priorisé : title, meta description, h1, h2, puis premiers paragraphes utiles (<= 4 000 car.)."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "html.parser")
    sections: list[str] = []
    seen_lower: set[str] = set()

    def _add(prefix: str, value: str) -> None:
        cleaned = clean_and_truncate_text(value, max_chars=max_chars)
        if not cleaned:
            return
        key = cleaned.lower()
        if key in seen_lower:
            return
        seen_lower.add(key)
        sections.append(f"{prefix}{cleaned}" if prefix else cleaned)

    # 1. Title
    if soup.title and soup.title.string:
        _add("Titre : ", soup.title.string)

    # 2. Meta description / og:description
    for attrs in (
        {"name": re.compile(r"^description$", re.I)},
        {"property": re.compile(r"^og:description$", re.I)},
    ):
        meta = soup.find("meta", attrs=attrs)
        if meta and meta.get("content"):
            _add("Description : ", str(meta["content"]))
            break

    # 3. H1 & H2 (limités aux premiers titres significatifs)
    h1_texts = [h.get_text(" ", strip=True) for h in soup.find_all("h1")[:5]]
    h1_joined = " | ".join(t for t in h1_texts if t)
    if h1_joined:
        _add("H1 : ", h1_joined)

    h2_texts = [h.get_text(" ", strip=True) for h in soup.find_all("h2")[:8]]
    h2_joined = " | ".join(t for t in h2_texts if t)
    if h2_joined:
        _add("H2 : ", h2_joined)

    # 4. Extraction principale via trafilatura (sans commentaires)
    body_text = ""
    try:
        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            favor_precision=False,
        )
        if extracted:
            body_text = extracted
    except Exception as exc:
        logger.debug("trafilatura fallback sur BeautifulSoup : %s", exc)

    # Repli sur les paragraphes <p> si trafilatura ne renvoie rien
    if not body_text.strip():
        for tag in soup(["script", "style", "noscript", "svg", "footer"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        body_text = "\n".join(p for p in paragraphs if len(p) >= 25)

    if body_text.strip():
        _add("", body_text)

    return clean_and_truncate_text("\n\n".join(sections), max_chars=max_chars)


def is_empty_spa_or_insufficient(html: str, extracted_text: str) -> bool:
    """Détecte une page trop courte (< 200 car.) ou une coquille SPA vide nécessitant un rendu navigateur."""
    text_len = len(extracted_text.strip())
    if text_len < MIN_USEFUL_TEXT_CHARS:
        return True
    if text_len < 400:
        for pat in _SPA_SHELL_PATTERNS:
            if pat.search(html):
                return True
    return False


def find_best_internal_url(html: str, base_url: str, target_domain: str) -> str | None:
    """Sélectionne au plus 1 page interne pertinente présente dans les liens de la page d'accueil."""
    soup = BeautifulSoup(html, "html.parser")
    candidates: dict[str, str] = {}

    for a in soup.find_all("a", href=True):
        href = str(a["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        full_url = urljoin(base_url, href)
        if not is_domain_match(full_url, target_domain):
            continue
        parsed = urlparse(full_url)
        path_norm = parsed.path.rstrip("/").lower()
        for target_path in INTERNAL_PATHS:
            if path_norm == target_path or path_norm.endswith(target_path):
                candidates.setdefault(target_path, full_url)

    for target_path in INTERNAL_PATHS:
        if target_path in candidates:
            return candidates[target_path]
    return None


def _looks_like_captcha_or_wall(html: str, text: str) -> str | None:
    low_html = (html or "").lower()
    if len(text.strip()) < MIN_USEFUL_TEXT_CHARS:
        for marker in _CAPTCHA_OR_LOGIN_MARKERS:
            if marker in low_html:
                return f"captcha_or_anti_bot ({marker})"
    return None


class LocalHttpFetcher:
    """Étage A : GET asynchrone via `httpx` + extraction `trafilatura` / `beautifulsoup4`."""

    source_name = "httpx"

    def __init__(
        self,
        config: AppConfig,
        robots_cache: RobotsCache,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.robots_cache = robots_cache
        self._sem = asyncio.Semaphore(config.local_http_concurrency)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(15.0, connect=8.0),
            follow_redirects=True,
            headers={"User-Agent": LOCAL_HTTP_USER_AGENT},
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def fetch(self, url: str) -> FetchOutcome:
        start = time.perf_counter()
        if not await self.robots_cache.can_fetch(url):
            return FetchOutcome(
                source=self.source_name,
                statut="blocked_robots",
                duration_ms=int((time.perf_counter() - start) * 1000),
                raison_erreur="disallowed_by_robots_txt",
            )

        async with self._sem:
            try:
                resp = await self._client.get(url)
            except Exception as exc:
                return FetchOutcome(
                    source=self.source_name,
                    statut="error",
                    duration_ms=int((time.perf_counter() - start) * 1000),
                    raison_erreur=f"httpx_error: {exc}",
                )

        duration_ms = int((time.perf_counter() - start) * 1000)
        if resp.status_code in {403, 503}:
            return FetchOutcome(
                source=self.source_name,
                statut="error",
                duration_ms=duration_ms,
                raison_erreur=f"http_{resp.status_code}",
            )
        if resp.status_code >= 400:
            return FetchOutcome(
                source=self.source_name,
                statut="error",
                duration_ms=duration_ms,
                raison_erreur=f"http_{resp.status_code}",
            )

        content_type = (resp.headers.get("content-type") or "").lower()
        if content_type and "html" not in content_type and "text" not in content_type and "xml" not in content_type:
            return FetchOutcome(
                source=self.source_name,
                statut="error",
                duration_ms=duration_ms,
                raison_erreur=f"unsupported_content_type: {content_type[:80]}",
            )

        html = resp.text or ""
        text = extract_prioritized_text(html, max_chars=MAX_TEXT_CHARS)
        if is_empty_spa_or_insufficient(html, text):
            return FetchOutcome(
                source=self.source_name,
                statut="error",
                text=text,
                text_len=len(text),
                duration_ms=duration_ms,
                raison_erreur=f"insufficient_or_spa_shell (len={len(text)})",
            )

        return FetchOutcome(
            source=self.source_name,
            statut="ok",
            text=text,
            text_len=len(text),
            duration_ms=duration_ms,
        )


class PatchrightFetcher:
    """Étage C : Chromium headless via `patchright` (sans User-Agent ni en-têtes custom, 2-3 contextes max)."""

    source_name = "patchright"

    def __init__(self, config: AppConfig, robots_cache: RobotsCache) -> None:
        self.config = config
        self.robots_cache = robots_cache
        self._sem = asyncio.Semaphore(max(1, min(3, config.patchright_concurrency)))
        self._pw: Any = None
        self._browser: Any = None
        self._start_lock = asyncio.Lock()

    async def _ensure_browser(self) -> Any:
        if self._browser is not None:
            return self._browser
        async with self._start_lock:
            if self._browser is not None:
                return self._browser
            from patchright.async_api import async_playwright

            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True)
            return self._browser

    async def close(self) -> None:
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._pw is not None:
            try:
                await self._pw.stop()
            except Exception:
                pass
            self._pw = None

    async def fetch(self, url: str) -> FetchOutcome:
        start = time.perf_counter()
        if not await self.robots_cache.can_fetch(url):
            return FetchOutcome(
                source=self.source_name,
                statut="blocked_robots",
                duration_ms=int((time.perf_counter() - start) * 1000),
                raison_erreur="disallowed_by_robots_txt",
            )

        domain = normalize_domain(url) or ""
        async with self._sem:
            context = None
            try:
                browser = await self._ensure_browser()
                # IMPORTANT : ne PAS injecter de user_agent ni d'en-têtes custom
                context = await browser.new_context()
                page = await context.new_page()

                async def _route_handler(route: Any) -> None:
                    if route.request.resource_type in _BLOCKED_RESOURCE_TYPES:
                        await route.abort()
                    else:
                        await route.continue_()

                await page.route("**/*", _route_handler)

                response = await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                if response is not None and response.status >= 400:
                    return FetchOutcome(
                        source=self.source_name,
                        statut="error",
                        duration_ms=int((time.perf_counter() - start) * 1000),
                        raison_erreur=f"patchright_http_{response.status}",
                    )

                # Laisse un bref délai au rendu client SPA sans attendre un networkidle bloquant
                try:
                    await page.wait_for_load_state("networkidle", timeout=3500)
                except Exception:
                    pass

                home_html = await page.content()
                home_text = extract_prioritized_text(home_html, max_chars=MAX_TEXT_CHARS)

                wall = _looks_like_captcha_or_wall(home_html, home_text)
                if wall:
                    return FetchOutcome(
                        source=self.source_name,
                        statut="error",
                        duration_ms=int((time.perf_counter() - start) * 1000),
                        raison_erreur=wall,
                    )

                combined_parts = [home_text] if home_text else []

                # Au plus 1 page interne (vérifiée contre robots.txt)
                internal_url = find_best_internal_url(home_html, page.url or url, domain)
                if internal_url and internal_url.rstrip("/") != (page.url or url).rstrip("/"):
                    if await self.robots_cache.can_fetch(internal_url):
                        try:
                            resp2 = await page.goto(internal_url, wait_until="domcontentloaded", timeout=15000)
                            if resp2 is None or resp2.status < 400:
                                try:
                                    await page.wait_for_load_state("networkidle", timeout=2500)
                                except Exception:
                                    pass
                                internal_html = await page.content()
                                internal_text = extract_prioritized_text(internal_html, max_chars=MAX_TEXT_CHARS)
                                if internal_text:
                                    combined_parts.append(f"[Page interne : {internal_url}]\n{internal_text}")
                        except Exception as exc:
                            logger.debug("Patchright page interne %s ignorée : %s", internal_url, exc)

                final_text = clean_and_truncate_text("\n\n".join(combined_parts), max_chars=MAX_TEXT_CHARS)
                duration_ms = int((time.perf_counter() - start) * 1000)
                if len(final_text) < MIN_USEFUL_TEXT_CHARS:
                    return FetchOutcome(
                        source=self.source_name,
                        statut="error",
                        text=final_text,
                        text_len=len(final_text),
                        duration_ms=duration_ms,
                        raison_erreur=f"patchright_text_too_short (len={len(final_text)})",
                    )

                return FetchOutcome(
                    source=self.source_name,
                    statut="ok",
                    text=final_text,
                    text_len=len(final_text),
                    duration_ms=duration_ms,
                )
            except Exception as exc:
                return FetchOutcome(
                    source=self.source_name,
                    statut="error",
                    duration_ms=int((time.perf_counter() - start) * 1000),
                    raison_erreur=f"patchright_error: {exc}",
                )
            finally:
                if context is not None:
                    try:
                        await context.close()
                    except Exception:
                        pass


class Pass2Fetcher:
    """Orchestrateur Passe 2 selon `--fetch-mode local|deepseek|hybrid`."""

    def __init__(
        self,
        config: AppConfig,
        fetch_mode: str = "local",
        budget_tracker: BudgetTracker | None = None,
    ) -> None:
        self.config = config
        self.fetch_mode = fetch_mode.strip().lower()
        if self.fetch_mode not in {"local", "deepseek", "hybrid"}:
            raise ValueError(f"fetch_mode invalide : {self.fetch_mode!r}")

        self._robots_client = httpx.AsyncClient(
            timeout=httpx.Timeout(5.0, connect=4.0),
            follow_redirects=True,
            headers={"User-Agent": LOCAL_HTTP_USER_AGENT},
        )
        self.robots_cache = RobotsCache(
            client=self._robots_client,
            allow_on_missing_or_timeout=config.robots_allow_on_missing_or_timeout,
        )
        self.local_http = LocalHttpFetcher(config=config, robots_cache=self.robots_cache)
        self.deepseek_fetch = (
            DeepSeekFetchClient(config=config, budget_tracker=budget_tracker)
            if self.fetch_mode in {"deepseek", "hybrid"}
            else None
        )
        self.patchright = (
            PatchrightFetcher(config=config, robots_cache=self.robots_cache)
            if self.fetch_mode in {"local", "hybrid"}
            else None
        )

    async def close(self) -> None:
        await self.local_http.close()
        if self.deepseek_fetch is not None:
            await self.deepseek_fetch.close()
        if self.patchright is not None:
            await self.patchright.close()
        await self._robots_client.aclose()

    async def fetch_company_url(self, raw_url: str | None, domain_clean: str | None) -> FetchOutcome:
        url = normalize_http_url(raw_url) or (f"https://{domain_clean}" if domain_clean else None)
        if not url:
            return FetchOutcome(source="httpx", statut="error", raison_erreur="invalid_or_missing_url")

        # Mode deepseek pur : uniquement DeepSeek Fetch API
        if self.fetch_mode == "deepseek":
            assert self.deepseek_fetch is not None
            ds_res = await self.deepseek_fetch.fetch(url)
            if ds_res.ok:
                return FetchOutcome(
                    source="deepseek_fetch",
                    statut="ok",
                    text=ds_res.text,
                    text_len=ds_res.text_len,
                    duration_ms=ds_res.duration_ms,
                    billable=ds_res.billable,
                    estimated_cost_usd=ds_res.estimated_cost_usd,
                )
            return FetchOutcome(
                source="deepseek_fetch",
                statut="error",
                text=ds_res.text,
                text_len=ds_res.text_len,
                duration_ms=ds_res.duration_ms,
                billable=False,
                estimated_cost_usd=0.0,
                raison_erreur=ds_res.raison_erreur or f"http_{ds_res.http_status}",
            )

        # Modes local et hybrid : Étage A (httpx local)
        http_res = await self.local_http.fetch(url)
        if http_res.statut in {"ok", "blocked_robots"}:
            return http_res

        # Mode hybrid : Étage B (DeepSeek Fetch API) avant Patchright
        if self.fetch_mode == "hybrid" and self.deepseek_fetch is not None:
            try:
                ds_res = await self.deepseek_fetch.fetch(url)
            except AuthOrQuotaError:
                raise
            if ds_res.ok:
                return FetchOutcome(
                    source="deepseek_fetch",
                    statut="ok",
                    text=ds_res.text,
                    text_len=ds_res.text_len,
                    duration_ms=ds_res.duration_ms,
                    billable=ds_res.billable,
                    estimated_cost_usd=ds_res.estimated_cost_usd,
                )

        # Modes local et hybrid : Étage C (Patchright headless)
        assert self.patchright is not None
        return await self.patchright.fetch(url)

"""Utilitaires : normalisation BCE/domaines/URLs, tarifs DeepSeek, budgets, rate-limiting et arrêt propre."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

from config import (
    DEEPSEEK_FETCH_COST_PER_1000_USD,
    DEEPSEEK_FETCH_MAX_URL_LEN,
    DEEPSEEK_LLM_PRICING_USD_PER_1M,
    DEEPSEEK_SEARCH_COST_PER_1000_USD,
    MAX_TEXT_CHARS,
)

# ---------------------------------------------------------------------------
# Exceptions typées
# ---------------------------------------------------------------------------


class FatalStopError(RuntimeError):
    """Erreur critique imposant un arrêt propre immédiat avec sauvegarde."""


class AuthOrQuotaError(FatalStopError):
    """Clé API invalide (401/403), solde insuffisant (402) ou quota épuisé."""


class BudgetExceededError(FatalStopError):
    """Plafond budgétaire de session (--max-cost-usd) atteint."""


class OffPeakViolationError(FatalStopError):
    """Démarrage refusé car --off-peak-only est actif pendant les heures pleines UTC."""


class ModelNotFoundError(FatalStopError):
    """Modèle demandé introuvable dans Ollama."""


class RecoverableLLMError(RuntimeError):
    """Erreur LLM récupérable par retry (réponse vide/U+0020, troncature, JSON/schéma invalide)."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


# ---------------------------------------------------------------------------
# Horodatage & Heures pleines / creuses DeepSeek
# ---------------------------------------------------------------------------


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().isoformat(timespec="seconds")


def is_deepseek_peak_hour(dt: datetime | None = None) -> bool:
    """Retourne True si `dt` (UTC) tombe dans une plage heures pleines DeepSeek (tarif x2).

    Règle UTC conservatrice :
    - Lundi au vendredi (`weekday()` 0..4)
    - `01:00–04:00` UTC (`1 <= hour < 4`) et `06:00–10:00` UTC (`6 <= hour < 10`)
    """
    ref = dt if dt is not None else utc_now()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    else:
        ref = ref.astimezone(timezone.utc)

    if ref.weekday() >= 5:  # Samedi (5) ou Dimanche (6)
        return False
    return (1 <= ref.hour < 4) or (6 <= ref.hour < 10)


def compute_deepseek_llm_cost(
    model: str,
    cache_hit_tokens: int,
    cache_miss_tokens: int,
    completion_tokens: int,
    is_peak: bool,
    pricing_table: dict[str, dict[str, dict[str, float]]] | None = None,
) -> float:
    """Calcule le coût USD d'un appel DeepSeek Chat Completions."""
    table = pricing_table or DEEPSEEK_LLM_PRICING_USD_PER_1M
    model_rates = table.get(model) or table.get("deepseek-flash")
    assert model_rates is not None
    rates = model_rates["peak" if is_peak else "off_peak"]
    cost = (
        (max(0, cache_hit_tokens) * rates["hit"])
        + (max(0, cache_miss_tokens) * rates["miss"])
        + (max(0, completion_tokens) * rates["out"])
    ) / 1_000_000.0
    return round(cost, 8)


def compute_deepseek_search_cost(billable: bool) -> float:
    return round(DEEPSEEK_SEARCH_COST_PER_1000_USD / 1000.0, 8) if billable else 0.0


def compute_deepseek_fetch_cost(billable: bool) -> float:
    return round(DEEPSEEK_FETCH_COST_PER_1000_USD / 1000.0, 8) if billable else 0.0


# ---------------------------------------------------------------------------
# Normalisation BCE, domaines, URLs et texte
# ---------------------------------------------------------------------------

_NON_DIGIT_RE = re.compile(r"\D+")
_CLOSING_SITE_CONTENT_RE = re.compile(r"</\s*site_content\s*>", re.IGNORECASE)
_WHITESPACE_COLLAPSE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_bce(raw: str | None) -> tuple[str | None, bool]:
    """Normalise un numéro BCE belge sur 10 chiffres en conservant le zéro initial.

    Retourne `(bce_clean, is_anomaly)`:
    - Supprime tous les caractères non numériques.
    - Si longueur == 9 : complète à gauche avec `0` (`zfill(10)`).
    - Si longueur == 10 : valide (`is_anomaly = False`).
    - Sinon : `(None, True)`.
    """
    if raw is None:
        return None, True
    digits = _NON_DIGIT_RE.sub("", str(raw).strip())
    if len(digits) == 9:
        digits = digits.zfill(10)
    if len(digits) == 10:
        return digits, False
    return None, True


def normalize_domain(raw_url: str | None) -> str | None:
    """Extrait un nom de domaine propre (minuscules, sans protocole, `www.`, port ni chemin)."""
    if not raw_url:
        return None
    s = str(raw_url).strip()
    if not s:
        return None

    # Rejette les chaînes manifestement non-URL (espaces internes, emails purs)
    if " " in s or ("@" in s and "://" not in s):
        return None

    candidate = s if "://" in s else f"https://{s}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return None

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return None
    if host.startswith("www."):
        host = host[4:]

    # Doit ressembler à un domaine valide contenant au moins un point
    if "." not in host or host.startswith(".") or ".." in host:
        return None
    return host


def normalize_http_url(raw_url: str | None) -> str | None:
    """Normalise une URL pour un appel HTTP/HTTPS (ajoute `https://` si absent)."""
    if not raw_url:
        return None
    s = str(raw_url).strip()
    if not s or " " in s:
        return None
    if "://" not in s:
        s = f"https://{s}"
    try:
        parsed = urlparse(s)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"}:
        return None
    if not parsed.hostname or "." not in parsed.hostname:
        return None
    return s


def validate_deepseek_fetch_url(url: str) -> tuple[bool, str | None]:
    """Valide une URL avant envoi à `/v1/tools/fetch`.

    Règles :
    - Schéma `http` ou `https` avec hostname valide
    - Longueur <= 8 192 caractères
    - Aucune information d'authentification `user:pass` dans l'URL
    """
    if not url or not isinstance(url, str):
        return False, "empty_url"
    if len(url) > DEEPSEEK_FETCH_MAX_URL_LEN:
        return False, f"url_too_long ({len(url)} > {DEEPSEEK_FETCH_MAX_URL_LEN})"
    try:
        parsed = urlparse(url)
    except ValueError as exc:
        return False, f"invalid_url: {exc}"

    if parsed.scheme.lower() not in {"http", "https"}:
        return False, f"unsupported_scheme: {parsed.scheme}"
    if not parsed.hostname:
        return False, "missing_hostname"
    if parsed.username is not None or parsed.password is not None or "@" in (parsed.netloc or ""):
        return False, "credentials_in_url_forbidden"
    return True, None


def is_domain_match(result_url: str | None, target_domain: str | None) -> bool:
    """Vérifie strictement que le hostname de `result_url` est `{domaine}` ou `*.{domaine}`."""
    if not result_url or not target_domain:
        return False
    target = normalize_domain(target_domain)
    if not target:
        return False

    try:
        parsed = urlparse(result_url if "://" in result_url else f"https://{result_url}")
    except ValueError:
        return False

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host.startswith("www."):
        host = host[4:]

    return host == target or host.endswith(f".{target}")


def matches_tld(domain: str | None, tld: str) -> bool:
    """Vérifie si un domaine correspond au TLD filtré (ex: `.be`), ou `all`."""
    if not domain:
        return False
    tld_clean = tld.strip().lower()
    if tld_clean in {"", "all", "*"}:
        return True
    if not tld_clean.startswith("."):
        tld_clean = f".{tld_clean}"
    return domain.lower().endswith(tld_clean)


def is_valid_ip(value: str) -> bool:
    """Vérifie qu'une chaîne est une adresse IP valide (IPv4 ou IPv6)."""
    if not value:
        return False
    try:
        ipaddress.ip_address(value.strip())
        return True
    except ValueError:
        return False


def escape_site_content(text: str) -> str:
    """Échappe toute balise de fermeture `</site_content>` (anti-injection de prompt)."""
    if not text:
        return ""
    return _CLOSING_SITE_CONTENT_RE.sub("&lt;/site_content&gt;", text)


def clean_and_truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Normalise les espaces superflus et tronque strictement à `max_chars` caractères."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _WHITESPACE_COLLAPSE_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip()


def verdict_to_est_ia(verdict: str | None) -> str:
    """Mappage final demandé : true / false / chaîne vide."""
    if verdict in {"certain_oui", "probable_oui"}:
        return "true"
    if verdict in {"certain_non", "probable_non"}:
        return "false"
    return ""


def should_escalate_pass1(verdict: str | None) -> bool:
    """En Passe 1, seuls `certain_oui` et `certain_non` sont validés sans escalade."""
    return verdict not in {"certain_oui", "certain_non"}


def is_a_verifier_pass2(verdict: str | None) -> bool:
    """En Passe 2, `probable_*` ou `incertain` marquent `a_verifier = true`."""
    return verdict in {"probable_oui", "probable_non", "incertain"}


# ---------------------------------------------------------------------------
# Contrôle de budget, arrêt propre & rate-limiting asynchrone
# ---------------------------------------------------------------------------


class BudgetTracker:
    """Cumule le coût estimé DeepSeek de la session (LLM + Search + Fetch) et impose `--max-cost-usd`."""

    def __init__(self, max_cost_usd: float | None = None) -> None:
        self.max_cost_usd = max_cost_usd
        self.llm_cost_usd = 0.0
        self.search_cost_usd = 0.0
        self.fetch_cost_usd = 0.0
        self._lock = asyncio.Lock()

    @property
    def total_cost_usd(self) -> float:
        return round(self.llm_cost_usd + self.search_cost_usd + self.fetch_cost_usd, 8)

    def _check_exceeded(self) -> None:
        if self.max_cost_usd is not None and self.max_cost_usd > 0 and self.total_cost_usd >= self.max_cost_usd:
            raise BudgetExceededError(
                f"Plafond budgétaire de session atteint : "
                f"${self.total_cost_usd:.4f} >= ${self.max_cost_usd:.4f}"
            )

    def add_sync(self, *, llm: float = 0.0, search: float = 0.0, fetch: float = 0.0) -> float:
        self.llm_cost_usd += max(0.0, llm)
        self.search_cost_usd += max(0.0, search)
        self.fetch_cost_usd += max(0.0, fetch)
        self._check_exceeded()
        return self.total_cost_usd

    async def add(self, *, llm: float = 0.0, search: float = 0.0, fetch: float = 0.0) -> float:
        async with self._lock:
            return self.add_sync(llm=llm, search=search, fetch=fetch)

    def check_before_call(self) -> None:
        self._check_exceeded()


class StopController:
    """Coordonne l'arrêt propre du pipeline asynchrone (SIGINT, 401/402, quota, budget)."""

    def __init__(self) -> None:
        self.event = asyncio.Event()
        self.reason: str | None = None
        self.fatal_error: BaseException | None = None

    def trigger(self, reason: str, error: BaseException | None = None) -> None:
        if not self.event.is_set():
            self.reason = reason
            self.fatal_error = error
            self.event.set()

    @property
    def stopped(self) -> bool:
        return self.event.is_set()


class AsyncRateLimiter:
    """Rate-limiter simple basé sur un intervalle minimal entre départs d'appels + cooldown dynamique."""

    def __init__(self, qps: float) -> None:
        self.qps = max(0.05, qps)
        self._min_interval = 1.0 / self.qps
        self._next_allowed = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self._min_interval

    async def backoff_for(self, seconds: float) -> None:
        if seconds <= 0:
            return
        async with self._lock:
            target = time.monotonic() + seconds
            if target > self._next_allowed:
                self._next_allowed = target

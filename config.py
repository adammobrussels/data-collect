"""Configuration centralisée et tarifs API pour le classifieur d'entreprises IA belges."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Constantes métier et limites API
MAX_TEXT_CHARS = 4000
MIN_USEFUL_TEXT_CHARS = 200
DEEPSEEK_SEARCH_MAX_QUERY_LEN = 128
DEEPSEEK_FETCH_MAX_URL_LEN = 8192
MAX_SEARCH_HITS_KEPT = 5

DEPRECATED_DEEPSEEK_MODELS = frozenset({"deepseek-chat", "deepseek-reasoner"})

INTERNAL_PATHS: tuple[str, ...] = (
    "/about",
    "/a-propos",
    "/over-ons",
    "/wie-zijn-wij",
    "/solutions",
    "/oplossingen",
    "/products",
    "/producten",
    "/technologie",
    "/technology",
)

# Tarifs DeepSeek centralisés (USD par 1M tokens)
# Modifiables ici sans toucher à la logique métier.
DEEPSEEK_LLM_PRICING_USD_PER_1M: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "off_peak": {"hit": 0.003, "miss": 0.15, "out": 0.60},
        "peak": {"hit": 0.006, "miss": 0.30, "out": 1.20},
    },
    "deepseek-v4-pro": {
        "off_peak": {"hit": 0.022, "miss": 0.66, "out": 1.98},
        "peak": {"hit": 0.044, "miss": 1.32, "out": 3.96},
    },
}

# Tarifs fixes DeepSeek Search & Fetch (USD pour 1 000 requêtes réussies facturables)
DEEPSEEK_SEARCH_COST_PER_1000_USD = 0.75
DEEPSEEK_FETCH_COST_PER_1000_USD = 0.75

# Tarifs indicatifs Brave Search (optionnel, 0.0 par défaut si plan variable)
BRAVE_SEARCH_COST_PER_1000_USD = 0.0

# Endpoints officiels
OLLAMA_DEFAULT_URL = "http://localhost:11434"
DEEPSEEK_CHAT_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_BALANCE_ENDPOINT = "https://api.deepseek.com/user/balance"
DEEPSEEK_SEARCH_ENDPOINT = "https://api.deepseek.com/v1/tools/search"
DEEPSEEK_FETCH_ENDPOINT = "https://api.deepseek.com/v1/tools/fetch"
BRAVE_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

LLMProviderName = Literal["ollama", "deepseek"]
SearchProviderName = Literal["brave", "deepseek"]
QueryModeName = Literal["neutral", "keywords"]
FetchModeName = Literal["local", "deepseek", "hybrid"]
ReasoningEffortName = Literal["none", "low"]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on", "oui"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw.strip())


@dataclass
class AppConfig:
    """Configuration complète chargée depuis `.env` et surchargée par la CLI."""

    # Clés API
    brave_api_key: str = ""
    deepseek_api_key: str = ""

    # LLM
    llm_provider: str = "deepseek"
    deepseek_model: str = "deepseek-flash"
    deepseek_llm_concurrency: int = 10
    reasoning_effort: str = "none"
    off_peak_only: bool = False
    max_session_cost_usd: float = 5.0

    ollama_url: str = OLLAMA_DEFAULT_URL
    ollama_model: str = "qwen3.5:9b-q4_K_M"
    ollama_fallback_model: str = "qwen3.5:4b-q4_K_M"
    ollama_num_ctx: int = 4096
    ollama_keep_alive: str = "30m"

    # Recherche & Collecte
    search_provider: str = "brave"
    search_query_mode: str = "neutral"
    fetch_mode: str = "local"

    brave_qps: float = 1.0
    deepseek_search_qps: float = 5.0
    deepseek_fetch_qps: float = 5.0
    deepseek_need_content: bool = False
    deepseek_localization_ip: str = ""

    local_http_concurrency: int = 5
    patchright_concurrency: int = 2
    robots_allow_on_missing_or_timeout: bool = True

    # Stockage & CSV
    state_db_path: str = "state.db"
    store_source_text: bool = True
    csv_col_nom: str = "nom"
    csv_col_bce: str = "bce"
    csv_col_url: str = "url"

    # Tarifs personnalisables
    deepseek_pricing: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=lambda: {
            k: {p: dict(v) for p, v in periods.items()}
            for k, periods in DEEPSEEK_LLM_PRICING_USD_PER_1M.items()
        }
    )

    def active_llm_model(self, provider: str | None = None) -> str:
        prov = (provider or self.llm_provider).lower()
        if prov == "ollama":
            return self.ollama_model
        if prov == "deepseek":
            return self.deepseek_model
        raise ValueError(f"Fournisseur LLM inconnu : {prov}")

    def validate_deepseek_model(self, model: str | None = None) -> str:
        chosen = (model or self.deepseek_model).strip()
        if chosen in DEPRECATED_DEEPSEEK_MODELS:
            raise ValueError(
                f"Le modèle DeepSeek '{chosen}' est un ancien alias retiré et interdit. "
                "Utilisez 'deepseek-flash' ou 'deepseek-v4-pro'."
            )
        return chosen


def load_config(env_path: str | Path | None = None) -> AppConfig:
    """Charge `.env` puis retourne une instance `AppConfig`."""
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    return AppConfig(
        brave_api_key=os.getenv("BRAVE_API_KEY", "").strip(),
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "deepseek").strip().lower(),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip(),
        deepseek_llm_concurrency=max(1, _env_int("DEEPSEEK_LLM_CONCURRENCY", 10)),
        max_session_cost_usd=max(0.0, _env_float("MAX_SESSION_COST_USD", 5.0)),
        ollama_url=os.getenv("OLLAMA_URL", OLLAMA_DEFAULT_URL).strip().rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b-q4_K_M").strip(),
        ollama_fallback_model=os.getenv("OLLAMA_FALLBACK_MODEL", "qwen3.5:4b-q4_K_M").strip(),
        ollama_num_ctx=max(512, _env_int("OLLAMA_NUM_CTX", 4096)),
        ollama_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m").strip(),
        search_provider=os.getenv("SEARCH_PROVIDER", "brave").strip().lower(),
        search_query_mode=os.getenv("SEARCH_QUERY_MODE", "neutral").strip().lower(),
        fetch_mode=os.getenv("FETCH_MODE", "local").strip().lower(),
        brave_qps=max(0.1, _env_float("BRAVE_QPS", 1.0)),
        deepseek_search_qps=max(0.1, _env_float("DEEPSEEK_SEARCH_QPS", 5.0)),
        deepseek_fetch_qps=max(0.1, _env_float("DEEPSEEK_FETCH_QPS", 5.0)),
        deepseek_need_content=_env_bool("DEEPSEEK_NEED_CONTENT", False),
        deepseek_localization_ip=os.getenv("DEEPSEEK_LOCALIZATION_IP", "").strip(),
        local_http_concurrency=max(1, _env_int("LOCAL_HTTP_CONCURRENCY", 5)),
        patchright_concurrency=max(1, _env_int("PATCHRIGHT_CONCURRENCY", 2)),
        robots_allow_on_missing_or_timeout=_env_bool("ROBOTS_ALLOW_ON_MISSING_OR_TIMEOUT", True),
        state_db_path=os.getenv("STATE_DB_PATH", "state.db").strip(),
        store_source_text=_env_bool("STORE_SOURCE_TEXT", True),
        csv_col_nom=os.getenv("CSV_COL_NOM", "nom").strip(),
        csv_col_bce=os.getenv("CSV_COL_BCE", "bce").strip(),
        csv_col_url=os.getenv("CSV_COL_URL", "url").strip(),
    )

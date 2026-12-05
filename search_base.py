"""Interface commune des fournisseurs de recherche (Passe 1) et filtrage strict par domaine."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

from config import MAX_SEARCH_HITS_KEPT, MAX_TEXT_CHARS
from utils import clean_and_truncate_text, is_domain_match


@dataclass
class SearchHit:
    """Un résultat individuel retourné par un moteur de recherche."""

    title: str
    url: str
    text: str
    rerank_score: float | None = None
    authority: int | None = None


@dataclass
class SearchResult:
    """Résultat agrégé d'une recherche Passe 1 sur un domaine."""

    source: str  # "brave" | "deepseek_search"
    query: str
    query_mode: str  # "neutral" | "keywords"
    raw_hits_count: int = 0
    domain_hits_count: int = 0
    max_rerank_score: float | None = None
    text: str = ""
    text_len: int = 0
    duration_ms: int = 0
    billable: bool = False
    estimated_search_cost_usd: float = 0.0
    statut: str = "ok"  # "ok" | "no_hits" | "error"
    raison_erreur: str | None = None
    hits: list[SearchHit] = field(default_factory=list)


def filter_and_assemble_hits(
    hits: list[SearchHit],
    target_domain: str,
    max_hits: int = MAX_SEARCH_HITS_KEPT,
    max_chars: int = MAX_TEXT_CHARS,
) -> tuple[list[SearchHit], str, float | None]:
    """Filtre strictement sur `{domaine}` ou `*.{domaine}`, conserve max 5 hits et tronque à 4 000 car."""
    matched: list[SearchHit] = [h for h in hits if is_domain_match(h.url, target_domain)]
    kept = matched[:max_hits]

    scores = [h.rerank_score for h in kept if h.rerank_score is not None]
    max_score = max(scores) if scores else None

    blocks: list[str] = []
    for idx, hit in enumerate(kept, start=1):
        parts: list[str] = []
        if hit.title.strip():
            parts.append(hit.title.strip())
        if hit.text.strip():
            parts.append(hit.text.strip())
        if parts:
            blocks.append(f"[{idx}] " + " — ".join(parts))

    assembled = clean_and_truncate_text("\n\n".join(blocks), max_chars=max_chars)
    return kept, assembled, max_score


class SearchProvider(abc.ABC):
    """Interface abstraite pour Brave Search et DeepSeek Search."""

    source_name: str

    @abc.abstractmethod
    async def search_domain(self, domain: str, query_mode: str = "neutral") -> SearchResult:
        """Recherche les pages indexées d'un domaine selon le mode `neutral` ou `keywords`."""

    @abc.abstractmethod
    async def discover_url(self, company_name: str) -> str | None:
        """Option `--discover-urls` : propose une URL candidate via `"{nom}" (Belgique OR België)`."""

    @abc.abstractmethod
    async def close(self) -> None:
        """Ferme le client HTTP sous-jacent."""

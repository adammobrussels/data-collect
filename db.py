"""Couche SQLite (mode WAL), import CSV sans perte du zéro BCE, idempotence et export priorisé."""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from config import MAX_TEXT_CHARS, AppConfig
from utils import clean_and_truncate_text, normalize_bce, normalize_domain, utc_now_iso, verdict_to_est_ia

logger = logging.getLogger(__name__)

VALID_SOURCES = ("brave", "deepseek_search", "httpx", "deepseek_fetch", "patchright")
VALID_LLM_PROVIDERS = ("ollama", "deepseek", "none")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS companies (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    row_index      INTEGER NOT NULL UNIQUE,
    raw_row_json   TEXT NOT NULL,
    nom            TEXT NOT NULL,
    bce_raw        TEXT NOT NULL,
    bce_clean      TEXT,
    bce_anomaly    INTEGER NOT NULL DEFAULT 0,
    url_raw        TEXT NOT NULL DEFAULT '',
    domain_clean   TEXT,
    url_candidate  TEXT,
    global_status  TEXT NOT NULL DEFAULT 'pending',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS results (
    id                         INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id                 INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    source                     TEXT NOT NULL CHECK (source IN ('brave','deepseek_search','httpx','deepseek_fetch','patchright')),
    llm_provider               TEXT NOT NULL CHECK (llm_provider IN ('ollama','deepseek','none')),
    verdict                    TEXT,
    categorie                  TEXT,
    justification              TEXT,
    indices                    TEXT,
    langue_site                TEXT,
    duration_ms                INTEGER,
    statut                     TEXT NOT NULL,
    raison_erreur              TEXT,
    model_name                 TEXT,
    query_mode                 TEXT,
    raw_hits_count             INTEGER,
    domain_hits_count          INTEGER,
    max_rerank_score           REAL,
    text_len                   INTEGER NOT NULL DEFAULT 0,
    billable                   INTEGER NOT NULL DEFAULT 0,
    prompt_cache_hit_tokens    INTEGER NOT NULL DEFAULT 0,
    prompt_cache_miss_tokens   INTEGER NOT NULL DEFAULT 0,
    completion_tokens          INTEGER NOT NULL DEFAULT 0,
    estimated_search_cost_usd  REAL NOT NULL DEFAULT 0.0,
    estimated_llm_cost_usd     REAL NOT NULL DEFAULT 0.0,
    is_peak_hour               INTEGER,
    a_verifier                 INTEGER NOT NULL DEFAULT 0,
    created_at                 TEXT NOT NULL,
    source_text                TEXT,
    UNIQUE (company_id, source, llm_provider)
);

CREATE INDEX IF NOT EXISTS idx_companies_status ON companies(global_status);
CREATE INDEX IF NOT EXISTS idx_companies_domain ON companies(domain_clean);
CREATE INDEX IF NOT EXISTS idx_companies_bce    ON companies(bce_clean);
CREATE INDEX IF NOT EXISTS idx_results_lookup   ON results(source, llm_provider, statut);
CREATE INDEX IF NOT EXISTS idx_results_company  ON results(company_id);
"""


def select_best_result(
    rows: list[dict[str, Any]],
    prefer_search_provider: str = "brave",
    prefer_llm_provider: str = "deepseek",
) -> dict[str, Any] | None:
    """Sélectionne le meilleur résultat pour une entreprise selon la priorité d'export exacte.

    Règles :
    - Ignore `llm_provider == 'none'` sauf s'il est seul.
    - Priorité source : `patchright` > `deepseek_fetch` > `httpx` > `prefer_search_provider` > autre recherche.
    - À source égale : priorité à `prefer_llm_provider`, puis l'autre fournisseur LLM réel, puis `none`.
    """
    if not rows:
        return None

    with_llm = [r for r in rows if r.get("llm_provider") != "none"]
    candidates = with_llm if with_llm else rows

    pref_search_src = "brave" if prefer_search_provider == "brave" else "deepseek_search"
    other_search_src = "deepseek_search" if pref_search_src == "brave" else "brave"

    source_rank = {
        "patchright": 5,
        "deepseek_fetch": 4,
        "httpx": 3,
        pref_search_src: 2,
        other_search_src: 1,
    }

    def _llm_rank(prov: str | None) -> int:
        if prov == prefer_llm_provider:
            return 2
        if prov in {"ollama", "deepseek"}:
            return 1
        return 0

    def _status_bonus(row: dict[str, Any]) -> int:
        # À source+provider égaux ou comparables, un résultat avec verdict valide prime si besoin
        return 1 if row.get("verdict") else 0

    return max(
        candidates,
        key=lambda r: (
            source_rank.get(r.get("source", ""), 0),
            _llm_rank(r.get("llm_provider")),
            _status_bonus(r),
            r.get("created_at") or "",
        ),
    )


class StateDB:
    """Gestionnaire SQLite (mode WAL) pour les entreprises et résultats multi-providers."""

    def __init__(self, db_path: str | Path = "state.db", store_source_text: bool = True) -> None:
        self.db_path = Path(db_path)
        self.store_source_text = store_source_text
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def _init_pragmas_and_schema(self) -> None:
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self.conn.execute("PRAGMA busy_timeout=5000;")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> StateDB:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Meta & Import CSV
    # ------------------------------------------------------------------

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value),
        )
        self.conn.commit()

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def get_csv_columns(self) -> list[str]:
        raw = self.get_meta("csv_columns")
        if raw:
            return json.loads(raw)
        row = self.conn.execute("SELECT raw_row_json FROM companies ORDER BY row_index ASC LIMIT 1").fetchone()
        if row:
            return list(json.loads(row["raw_row_json"]).keys())
        return []

    def import_csv(self, csv_path: str | Path, config: AppConfig) -> dict[str, int]:
        """Importe le CSV en `utf-8-sig` (toutes les colonnes en `str`, zéro BCE préservé).

        Idempotent par `row_index` : ne supprime jamais les résultats déjà collectés.
        """
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Fichier CSV introuvable : {path}")

        stats = {"total": 0, "inserted": 0, "updated": 0, "no_url": 0, "bce_anomalies": 0}
        now = utc_now_iso()

        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise ValueError(f"Le fichier CSV {path} ne contient aucun en-tête.")

            fieldnames = list(reader.fieldnames)
            for required_col in (config.csv_col_nom, config.csv_col_bce, config.csv_col_url):
                if required_col not in fieldnames:
                    raise ValueError(
                        f"Colonne requise '{required_col}' absente du CSV {path}. "
                        f"Colonnes disponibles : {fieldnames}"
                    )

            self.set_meta("csv_columns", json.dumps(fieldnames, ensure_ascii=False))
            self.set_meta("csv_input_path", str(path.resolve()))

            for idx, row in enumerate(reader):
                stats["total"] += 1
                # Conserver TOUTES les colonnes strictement en str dans leur ordre exact
                ordered_row = {col: ("" if row.get(col) is None else str(row.get(col))) for col in fieldnames}
                nom = ordered_row[config.csv_col_nom].strip()
                bce_raw = ordered_row[config.csv_col_bce].strip()
                url_raw = ordered_row[config.csv_col_url].strip()

                bce_clean, is_anomaly = normalize_bce(bce_raw)
                if is_anomaly:
                    stats["bce_anomalies"] += 1
                    logger.warning(
                        "Anomalie BCE ligne %d (%s) : valeur brute %r (longueur != 10 après normalisation)",
                        idx + 2,
                        nom,
                        bce_raw,
                    )

                domain_clean = normalize_domain(url_raw)
                initial_status = "pending" if domain_clean else "no_url"
                if not domain_clean:
                    stats["no_url"] += 1

                existing = self.conn.execute(
                    "SELECT id, global_status, domain_clean FROM companies WHERE row_index = ?",
                    (idx,),
                ).fetchone()

                raw_json = json.dumps(ordered_row, ensure_ascii=False)
                if existing is None:
                    self.conn.execute(
                        """
                        INSERT INTO companies (
                            row_index, raw_row_json, nom, bce_raw, bce_clean, bce_anomaly,
                            url_raw, domain_clean, global_status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            idx,
                            raw_json,
                            nom,
                            bce_raw,
                            bce_clean,
                            1 if is_anomaly else 0,
                            url_raw,
                            domain_clean,
                            initial_status,
                            now,
                            now,
                        ),
                    )
                    stats["inserted"] += 1
                else:
                    old_domain = existing["domain_clean"]
                    domain_changed = (old_domain or "") != (domain_clean or "")
                    if domain_changed:
                        # L'URL/domaine a changé dans le CSV : invalider les anciens résultats obsolètes
                        self.conn.execute("DELETE FROM results WHERE company_id = ?", (existing["id"],))
                        new_status = "pending" if domain_clean else "no_url"
                        logger.info(
                            "Domaine modifié pour '%s' (%r -> %r) : anciens résultats invalidés.",
                            nom,
                            old_domain,
                            domain_clean,
                        )
                    else:
                        new_status = existing["global_status"]
                        if new_status == "no_url" and domain_clean:
                            new_status = "pending"
                        elif not domain_clean and new_status == "pending":
                            new_status = "no_url"

                    self.conn.execute(
                        """
                        UPDATE companies
                        SET raw_row_json = ?, nom = ?, bce_raw = ?, bce_clean = ?,
                            bce_anomaly = ?, url_raw = ?, domain_clean = ?,
                            global_status = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            raw_json,
                            nom,
                            bce_raw,
                            bce_clean,
                            1 if is_anomaly else 0,
                            url_raw,
                            domain_clean,
                            new_status,
                            now,
                            existing["id"],
                        ),
                    )
                    stats["updated"] += 1

        self.conn.commit()
        return stats

    # ------------------------------------------------------------------
    # Lecture / écriture résultats & entreprises
    # ------------------------------------------------------------------

    def get_all_companies(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM companies ORDER BY row_index ASC").fetchall()
        return [dict(r) for r in rows]

    def get_company_by_id(self, company_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM companies WHERE id = ?", (company_id,)).fetchone()
        return dict(row) if row else None

    def get_companies_by_bce_set(self, bce_set: set[str]) -> list[dict[str, Any]]:
        if not bce_set:
            return []
        placeholders = ",".join("?" for _ in bce_set)
        rows = self.conn.execute(
            f"SELECT * FROM companies WHERE bce_clean IN ({placeholders}) ORDER BY row_index ASC",
            tuple(bce_set),
        ).fetchall()
        return [dict(r) for r in rows]

    def has_result(self, company_id: int, source: str, llm_provider: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM results WHERE company_id = ? AND source = ? AND llm_provider = ?",
            (company_id, source, llm_provider),
        ).fetchone()
        return row is not None

    def get_result(self, company_id: int, source: str, llm_provider: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM results WHERE company_id = ? AND source = ? AND llm_provider = ?",
            (company_id, source, llm_provider),
        ).fetchone()
        return dict(row) if row else None

    def get_results_for_company(self, company_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM results WHERE company_id = ? ORDER BY id ASC",
            (company_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def set_url_candidate(self, company_id: int, url_candidate: str) -> None:
        """Enregistre une URL candidate proposée par `--discover-urls` sans jamais modifier `url_raw`/`domain_clean`."""
        self.conn.execute(
            "UPDATE companies SET url_candidate = ?, updated_at = ? WHERE id = ?",
            (url_candidate, utc_now_iso(), company_id),
        )
        self.conn.commit()

    def update_company_status(self, company_id: int, global_status: str) -> None:
        self.conn.execute(
            "UPDATE companies SET global_status = ?, updated_at = ? WHERE id = ?",
            (global_status, utc_now_iso(), company_id),
        )
        self.conn.commit()

    def upsert_result(
        self,
        *,
        company_id: int,
        source: str,
        llm_provider: str,
        statut: str,
        verdict: str | None = None,
        categorie: str | None = None,
        justification: str | None = None,
        indices: list[str] | None = None,
        langue_site: str | None = None,
        duration_ms: int | None = None,
        raison_erreur: str | None = None,
        model_name: str | None = None,
        query_mode: str | None = None,
        raw_hits_count: int | None = None,
        domain_hits_count: int | None = None,
        max_rerank_score: float | None = None,
        text_len: int = 0,
        billable: bool = False,
        prompt_cache_hit_tokens: int = 0,
        prompt_cache_miss_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_search_cost_usd: float = 0.0,
        estimated_llm_cost_usd: float = 0.0,
        is_peak_hour: bool | None = None,
        a_verifier: bool = False,
        source_text: str | None = None,
        global_status: str | None = None,
    ) -> None:
        """Insère ou met à jour un résultat unique pour `(company_id, source, llm_provider)`."""
        if source not in VALID_SOURCES:
            raise ValueError(f"Source invalide : {source}")
        if llm_provider not in VALID_LLM_PROVIDERS:
            raise ValueError(f"llm_provider invalide : {llm_provider}")

        # Option STORE_SOURCE_TEXT : si false, ne pas stocker source_text pour brave et deepseek_search
        stored_text: str | None
        if not self.store_source_text and source in {"brave", "deepseek_search"}:
            stored_text = None
        elif source_text is not None:
            stored_text = clean_and_truncate_text(source_text, max_chars=MAX_TEXT_CHARS)
        else:
            stored_text = None

        indices_json = json.dumps(indices or [], ensure_ascii=False) if indices is not None else None
        now = utc_now_iso()
        peak_val = None if is_peak_hour is None else (1 if is_peak_hour else 0)

        self.conn.execute(
            """
            INSERT INTO results (
                company_id, source, llm_provider, verdict, categorie, justification,
                indices, langue_site, duration_ms, statut, raison_erreur, model_name,
                query_mode, raw_hits_count, domain_hits_count, max_rerank_score,
                text_len, billable, prompt_cache_hit_tokens, prompt_cache_miss_tokens,
                completion_tokens, estimated_search_cost_usd, estimated_llm_cost_usd,
                is_peak_hour, a_verifier, created_at, source_text
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(company_id, source, llm_provider) DO UPDATE SET
                verdict = excluded.verdict,
                categorie = excluded.categorie,
                justification = excluded.justification,
                indices = excluded.indices,
                langue_site = excluded.langue_site,
                duration_ms = excluded.duration_ms,
                statut = excluded.statut,
                raison_erreur = excluded.raison_erreur,
                model_name = excluded.model_name,
                query_mode = excluded.query_mode,
                raw_hits_count = excluded.raw_hits_count,
                domain_hits_count = excluded.domain_hits_count,
                max_rerank_score = excluded.max_rerank_score,
                text_len = excluded.text_len,
                billable = excluded.billable,
                prompt_cache_hit_tokens = excluded.prompt_cache_hit_tokens,
                prompt_cache_miss_tokens = excluded.prompt_cache_miss_tokens,
                completion_tokens = excluded.completion_tokens,
                estimated_search_cost_usd = excluded.estimated_search_cost_usd,
                estimated_llm_cost_usd = excluded.estimated_llm_cost_usd,
                is_peak_hour = excluded.is_peak_hour,
                a_verifier = excluded.a_verifier,
                created_at = excluded.created_at,
                source_text = excluded.source_text
            """,
            (
                company_id,
                source,
                llm_provider,
                verdict,
                categorie,
                justification,
                indices_json,
                langue_site,
                duration_ms,
                statut,
                raison_erreur,
                model_name,
                query_mode,
                raw_hits_count,
                domain_hits_count,
                max_rerank_score,
                text_len,
                1 if billable else 0,
                prompt_cache_hit_tokens,
                prompt_cache_miss_tokens,
                completion_tokens,
                estimated_search_cost_usd,
                estimated_llm_cost_usd,
                peak_val,
                1 if a_verifier else 0,
                now,
                stored_text,
            ),
        )
        if global_status is not None:
            self.conn.execute(
                "UPDATE companies SET global_status = ?, updated_at = ? WHERE id = ?",
                (global_status, now, company_id),
            )
        self.conn.commit()

    def get_pass2_candidates(self, llm_provider: str, fetch_mode: str, force: bool = False) -> list[dict[str, Any]]:
        """Retourne les entreprises `escalate` ou en erreur récupérable éligibles à la Passe 2."""
        rows = self.conn.execute(
            """
            SELECT * FROM companies c
            WHERE c.domain_clean IS NOT NULL AND c.domain_clean != ''
              AND (
                  c.global_status IN ('escalate', 'error')
                  OR (
                      c.global_status != 'validated'
                      AND EXISTS (
                          SELECT 1 FROM results r
                          WHERE r.company_id = c.id
                            AND r.source IN ('brave', 'deepseek_search')
                            AND r.statut IN ('escalate', 'error')
                      )
                  )
              )
            ORDER BY c.row_index ASC
            """
        ).fetchall()
        companies = [dict(r) for r in rows]
        if force:
            return companies

        pass2_sources = {
            "local": ("httpx", "patchright"),
            "deepseek": ("deepseek_fetch",),
            "hybrid": ("httpx", "deepseek_fetch", "patchright"),
        }[fetch_mode]
        placeholders = ",".join("?" for _ in pass2_sources)

        filtered: list[dict[str, Any]] = []
        for comp in companies:
            existing = self.conn.execute(
                f"""
                SELECT 1 FROM results
                WHERE company_id = ?
                  AND source IN ({placeholders})
                  AND llm_provider IN (?, 'none')
                  AND statut IN ('ok', 'blocked_robots')
                LIMIT 1
                """,
                (comp["id"], *pass2_sources, llm_provider),
            ).fetchone()
            if existing is None:
                filtered.append(comp)
        return filtered

    # ------------------------------------------------------------------
    # Statistiques & Export CSV
    # ------------------------------------------------------------------

    def get_stats_summary(self) -> dict[str, Any]:
        by_pair = [
            dict(r)
            for r in self.conn.execute(
                """
                SELECT
                    source,
                    llm_provider,
                    COUNT(*) AS total_rows,
                    SUM(CASE WHEN statut = 'ok' THEN 1 ELSE 0 END) AS ok_count,
                    SUM(CASE WHEN statut = 'escalate' THEN 1 ELSE 0 END) AS escalate_count,
                    SUM(CASE WHEN statut = 'blocked_robots' THEN 1 ELSE 0 END) AS blocked_robots_count,
                    SUM(CASE WHEN statut = 'error' THEN 1 ELSE 0 END) AS error_count,
                    SUM(CASE WHEN a_verifier = 1 THEN 1 ELSE 0 END) AS a_verifier_count,
                    SUM(CASE WHEN billable = 1 THEN 1 ELSE 0 END) AS billable_calls,
                    SUM(prompt_cache_hit_tokens) AS cache_hit_tokens,
                    SUM(prompt_cache_miss_tokens) AS cache_miss_tokens,
                    SUM(completion_tokens) AS completion_tokens,
                    SUM(estimated_search_cost_usd) AS search_cost_usd,
                    SUM(estimated_llm_cost_usd) AS llm_cost_usd
                FROM results
                GROUP BY source, llm_provider
                ORDER BY source, llm_provider
                """
            ).fetchall()
        ]

        company_counts = dict(
            self.conn.execute(
                """
                SELECT
                    COUNT(*) AS total_companies,
                    SUM(CASE WHEN global_status = 'no_url' THEN 1 ELSE 0 END) AS no_url,
                    SUM(CASE WHEN global_status = 'validated' THEN 1 ELSE 0 END) AS validated,
                    SUM(CASE WHEN global_status = 'escalate' THEN 1 ELSE 0 END) AS escalate,
                    SUM(CASE WHEN global_status = 'blocked_robots' THEN 1 ELSE 0 END) AS blocked_robots,
                    SUM(CASE WHEN global_status = 'error' THEN 1 ELSE 0 END) AS error,
                    SUM(CASE WHEN bce_anomaly = 1 THEN 1 ELSE 0 END) AS bce_anomalies
                FROM companies
                """
            ).fetchone()
        )

        a_verifier_companies = self.conn.execute(
            "SELECT COUNT(DISTINCT company_id) AS n FROM results WHERE a_verifier = 1"
        ).fetchone()["n"]
        company_counts["a_verifier_companies"] = a_verifier_companies

        return {"companies": company_counts, "by_pair": by_pair}

    def export_csv(
        self,
        output_path: str | Path,
        prefer_search_provider: str = "brave",
        prefer_llm_provider: str = "deepseek",
    ) -> int:
        """Exporte `output_classified.csv` en UTF-8 avec BOM (`utf-8-sig`), colonnes d'origine intactes."""
        orig_cols = self.get_csv_columns()
        extra_cols = [
            "bce_clean",
            "est_entreprise_ia",
            "verdict",
            "categorie",
            "justification",
            "indices",
            "langue_site",
            "source",
            "llm_provider",
            "model_name",
            "a_verifier",
            "statut",
            "raison_erreur",
            "url_candidate",
        ]
        # Évite d'éventuels doublons si le CSV d'entrée contenait déjà un de ces noms
        final_extra = [c for c in extra_cols if c not in orig_cols]
        fieldnames = [*orig_cols, *final_extra]

        companies = self.get_all_companies()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=",", extrasaction="ignore")
            writer.writeheader()

            for comp in companies:
                raw_row = json.loads(comp["raw_row_json"])
                results = self.get_results_for_company(comp["id"])
                best = select_best_result(
                    results,
                    prefer_search_provider=prefer_search_provider,
                    prefer_llm_provider=prefer_llm_provider,
                )

                indices_str = ""
                if best and best.get("indices"):
                    try:
                        parsed_idx = json.loads(best["indices"])
                        indices_str = " | ".join(str(x) for x in parsed_idx)
                    except Exception:
                        indices_str = str(best["indices"])

                row_out = dict(raw_row)
                row_out.update(
                    {
                        "bce_clean": comp.get("bce_clean") or "",
                        "est_entreprise_ia": verdict_to_est_ia(best.get("verdict") if best else None),
                        "verdict": (best.get("verdict") or "") if best else "",
                        "categorie": (best.get("categorie") or "") if best else "",
                        "justification": (best.get("justification") or "") if best else "",
                        "indices": indices_str,
                        "langue_site": (best.get("langue_site") or "") if best else "",
                        "source": (best.get("source") or "") if best else "",
                        "llm_provider": (best.get("llm_provider") or "") if best else "",
                        "model_name": (best.get("model_name") or "") if best else "",
                        "a_verifier": "true" if (best and best.get("a_verifier")) else "false",
                        "statut": (best.get("statut") if best else comp.get("global_status")) or "",
                        "raison_erreur": (best.get("raison_erreur") or "") if best else "",
                        "url_candidate": comp.get("url_candidate") or "",
                    }
                )
                writer.writerow(row_out)

        return len(companies)

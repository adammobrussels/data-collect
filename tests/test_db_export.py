"""Tests SQLite (WAL, idempotence, STORE_SOURCE_TEXT, import BOM, export priorisé) et robots.txt."""

import csv
from pathlib import Path

import httpx
import pytest

from config import AppConfig
from db import StateDB, select_best_result
from fetch import RobotsCache


def test_import_csv_preserves_leading_zero_and_column_order(tmp_path: Path):
    csv_in = tmp_path / "input.csv"
    with csv_in.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["extra_col", "bce", "nom", "url", "notes_privees"])
        writer.writeheader()
        writer.writerow(
            {
                "extra_col": "X1",
                "bce": "0456789012",
                "nom": "AI Alpha",
                "url": "https://www.aialpha.be/fr",
                "notes_privees": "Confidentiel",
            }
        )
        writer.writerow(
            {
                "extra_col": "X2",
                "bce": "123456789",  # 9 chiffres -> zfill(10)
                "nom": "Sans URL SA",
                "url": "",
                "notes_privees": "Ne pas envoyer au LLM",
            }
        )
        writer.writerow(
            {
                "extra_col": "X3",
                "bce": "999",  # anomalie BCE
                "nom": "Anomalie SRL",
                "url": "anomalie.be",
                "notes_privees": "",
            }
        )

    cfg = AppConfig()
    db_path = tmp_path / "state.db"
    with StateDB(db_path, store_source_text=False) as db:
        stats = db.import_csv(csv_in, cfg)
        assert stats["total"] == 3
        assert stats["inserted"] == 3
        assert stats["no_url"] == 1
        assert stats["bce_anomalies"] == 1

        companies = db.get_all_companies()
        assert companies[0]["bce_raw"] == "0456789012"
        assert companies[0]["bce_clean"] == "0456789012"
        assert companies[0]["domain_clean"] == "aialpha.be"

        assert companies[1]["bce_clean"] == "0123456789"
        assert companies[1]["global_status"] == "no_url"

        assert companies[2]["bce_clean"] is None
        assert companies[2]["bce_anomaly"] == 1

        # STORE_SOURCE_TEXT=False : ne stocke pas source_text pour brave/deepseek_search
        db.upsert_result(
            company_id=companies[0]["id"],
            source="brave",
            llm_provider="deepseek",
            verdict="certain_oui",
            categorie="Editeur SaaS IA",
            justification="Vend une plateforme IA.",
            indices=["plateforme IA"],
            langue_site="fr",
            statut="ok",
            model_name="deepseek-flash",
            source_text="Texte Brave qui ne doit pas être stocké",
            global_status="validated",
        )
        # Même entreprise, autre provider -> pas d'écrasement
        db.upsert_result(
            company_id=companies[0]["id"],
            source="deepseek_search",
            llm_provider="ollama",
            verdict="probable_oui",
            categorie="Editeur SaaS IA",
            justification="Semble IA.",
            indices=["IA"],
            langue_site="fr",
            statut="escalate",
            model_name="qwen3.5:9b-q4_K_M",
            source_text="Texte DeepSeek qui ne doit pas être stocké",
        )
        r_brave = db.get_result(companies[0]["id"], "brave", "deepseek")
        r_ds = db.get_result(companies[0]["id"], "deepseek_search", "ollama")
        assert r_brave is not None and r_brave["source_text"] is None
        assert r_ds is not None and r_ds["source_text"] is None

        # Export CSV : préserve les colonnes d'origine dans l'ordre exact + priorité brave/deepseek
        csv_out = tmp_path / "output_classified.csv"
        db.export_csv(csv_out, prefer_search_provider="brave", prefer_llm_provider="deepseek")

    with csv_out.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames[:5] == ["extra_col", "bce", "nom", "url", "notes_privees"]
        rows = list(reader)
        assert rows[0]["bce"] == "0456789012"
        assert rows[0]["bce_clean"] == "0456789012"
        assert rows[0]["est_entreprise_ia"] == "true"
        assert rows[0]["source"] == "brave"
        assert rows[0]["llm_provider"] == "deepseek"
        assert rows[1]["bce_clean"] == "0123456789"
        assert rows[1]["statut"] == "no_url"


def test_export_priority_order():
    rows = [
        {"source": "brave", "llm_provider": "deepseek", "verdict": "certain_non", "created_at": "2026-01-01T00:00:00"},
        {"source": "deepseek_search", "llm_provider": "ollama", "verdict": "certain_oui", "created_at": "2026-01-01T00:01:00"},
        {"source": "httpx", "llm_provider": "ollama", "verdict": "probable_oui", "created_at": "2026-01-01T00:02:00"},
        {"source": "httpx", "llm_provider": "deepseek", "verdict": "certain_oui", "created_at": "2026-01-01T00:03:00"},
        {"source": "patchright", "llm_provider": "none", "verdict": None, "created_at": "2026-01-01T00:04:00"},
    ]
    # patchright avec llm_provider='none' est ignoré car des lignes avec LLM existent -> httpx + deepseek gagne
    best = select_best_result(rows, prefer_search_provider="brave", prefer_llm_provider="deepseek")
    assert best is not None
    assert best["source"] == "httpx"
    assert best["llm_provider"] == "deepseek"

    # Si patchright a un LLM, il prime sur tout
    rows.append(
        {"source": "patchright", "llm_provider": "ollama", "verdict": "certain_oui", "created_at": "2026-01-01T00:05:00"}
    )
    best2 = select_best_result(rows, prefer_search_provider="brave", prefer_llm_provider="deepseek")
    assert best2 is not None
    assert best2["source"] == "patchright"
    assert best2["llm_provider"] == "ollama"


@pytest.mark.asyncio
async def test_robots_cache_disallow_and_missing():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "blocked.be":
            return httpx.Response(200, text="User-agent: *\nDisallow: /\n")
        return httpx.Response(404, text="Not Found")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        rc = RobotsCache(http_client, allow_on_missing_or_timeout=True)
        assert await rc.can_fetch("https://blocked.be/about") is False
        assert await rc.can_fetch("https://allowed.be/about") is True


def test_reimport_with_changed_domain_invalidates_stale_results(tmp_path: Path):
    csv_in = tmp_path / "c.csv"
    cfg = AppConfig()
    db_path = tmp_path / "state.db"

    csv_in.write_text('"bce","nom","url"\n"0745.987.654","leexi","https://www.leexia.ai"\n', encoding="utf-8")
    with StateDB(db_path) as db:
        db.import_csv(csv_in, cfg)
        comp = db.get_all_companies()[0]
        db.upsert_result(
            company_id=comp["id"],
            source="brave",
            llm_provider="none",
            statut="escalate",
            raison_erreur="no_domain_hits",
            global_status="escalate",
        )
        assert len(db.get_results_for_company(comp["id"])) == 1

        # Correction de la faute de frappe leexia.ai -> leexi.ai et ré-import
        csv_in.write_text('"bce","nom","url"\n"0745.987.654","leexi","https://www.leexi.ai"\n', encoding="utf-8")
        db.import_csv(csv_in, cfg)
        comp2 = db.get_all_companies()[0]
        assert comp2["domain_clean"] == "leexi.ai"
        assert comp2["global_status"] == "pending"
        assert db.get_results_for_company(comp2["id"]) == []


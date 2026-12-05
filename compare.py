"""Commande `compare-search` : benchmark reproductible Brave vs DeepSeek Search (+ Fetch optionnel)."""

from __future__ import annotations

import asyncio
import csv
import random
import statistics
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.table import Table

from brave import BraveSearchClient
from config import AppConfig
from db import StateDB
from deepseek_tools import DeepSeekFetchClient, DeepSeekSearchClient
from fetch import LOCAL_HTTP_USER_AGENT, LocalHttpFetcher, RobotsCache
from llm import LLMClient, create_llm_client
from utils import (
    AuthOrQuotaError,
    BudgetExceededError,
    BudgetTracker,
    OffPeakViolationError,
    is_deepseek_peak_hour,
    matches_tld,
    normalize_http_url,
    should_escalate_pass1,
    verdict_to_est_ia,
)


def select_reproducible_sample(
    companies: list[dict[str, Any]],
    limit: int = 20,
    tld: str = "all",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sélectionne un échantillon reproductible d'entreprises avec URL valide et TLD filtré."""
    eligible = [
        c
        for c in companies
        if c.get("domain_clean") and matches_tld(c.get("domain_clean"), tld)
    ]
    if len(eligible) <= limit:
        return eligible
    rng = random.Random(seed)
    chosen = rng.sample(eligible, limit)
    chosen.sort(key=lambda c: c["row_index"])
    return chosen


def compute_provider_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les statistiques agrégées pour un fournisseur sur l'échantillon."""
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "covered": 0,
            "coverage_pct": 0.0,
            "avg_domain_hits": 0.0,
            "avg_text_len": 0.0,
            "avg_max_rerank": None,
            "median_duration_ms": 0.0,
            "escalate_count": 0,
            "escalate_pct": 0.0,
            "billable_calls": 0,
            "search_cost_usd": 0.0,
            "llm_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "cache_hit_tokens": 0,
            "cache_miss_tokens": 0,
            "cache_hit_rate_pct": None,
        }

    covered = sum(1 for r in rows if (r.get("domain_hits_count") or 0) >= 1)
    avg_hits = sum((r.get("domain_hits_count") or 0) for r in rows) / n
    avg_text = sum((r.get("text_len") or 0) for r in rows) / n

    reranks = [float(r["max_rerank_score"]) for r in rows if r.get("max_rerank_score") is not None]
    avg_rerank = (sum(reranks) / len(reranks)) if reranks else None

    durations = [int(r["duration_ms"]) for r in rows if r.get("duration_ms") is not None]
    median_dur = float(statistics.median(durations)) if durations else 0.0

    escalates = sum(
        1
        for r in rows
        if r.get("statut") == "escalate"
        or (r.get("verdict") is not None and should_escalate_pass1(r.get("verdict")))
    )
    billable = sum(1 for r in rows if r.get("billable"))
    search_cost = sum(float(r.get("estimated_search_cost_usd") or 0.0) for r in rows)
    llm_cost = sum(float(r.get("estimated_llm_cost_usd") or 0.0) for r in rows)

    hit_tok = sum(int(r.get("prompt_cache_hit_tokens") or 0) for r in rows)
    miss_tok = sum(int(r.get("prompt_cache_miss_tokens") or 0) for r in rows)
    total_prompt_tok = hit_tok + miss_tok
    cache_rate = (hit_tok / total_prompt_tok * 100.0) if total_prompt_tok > 0 else None

    return {
        "n": n,
        "covered": covered,
        "coverage_pct": (covered / n) * 100.0,
        "avg_domain_hits": avg_hits,
        "avg_text_len": avg_text,
        "avg_max_rerank": avg_rerank,
        "median_duration_ms": median_dur,
        "escalate_count": escalates,
        "escalate_pct": (escalates / n) * 100.0,
        "billable_calls": billable,
        "search_cost_usd": round(search_cost, 6),
        "llm_cost_usd": round(llm_cost, 6),
        "total_cost_usd": round(search_cost + llm_cost, 6),
        "cache_hit_tokens": hit_tok,
        "cache_miss_tokens": miss_tok,
        "cache_hit_rate_pct": cache_rate,
    }


def compute_agreement_metrics(
    brave_rows: dict[int, dict[str, Any]],
    deepseek_rows: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Calcule le taux d'accord (`est_entreprise_ia` et `verdict` exact) et le nombre de désaccords."""
    common_ids = sorted(set(brave_rows.keys()) & set(deepseek_rows.keys()))
    both_classified = [
        cid
        for cid in common_ids
        if brave_rows[cid].get("verdict") and deepseek_rows[cid].get("verdict")
    ]
    n = len(both_classified)
    if n == 0:
        return {
            "compared_n": 0,
            "est_ia_agree": 0,
            "est_ia_agree_pct": None,
            "exact_verdict_agree": 0,
            "exact_verdict_agree_pct": None,
            "disagreements": 0,
        }

    est_agree = 0
    exact_agree = 0
    for cid in both_classified:
        bv = brave_rows[cid].get("verdict")
        dv = deepseek_rows[cid].get("verdict")
        if bv == dv:
            exact_agree += 1
        if verdict_to_est_ia(bv) == verdict_to_est_ia(dv):
            est_agree += 1

    return {
        "compared_n": n,
        "est_ia_agree": est_agree,
        "est_ia_agree_pct": (est_agree / n) * 100.0,
        "exact_verdict_agree": exact_agree,
        "exact_verdict_agree_pct": (exact_agree / n) * 100.0,
        "disagreements": n - est_agree,
    }


async def _process_one_search(
    company: dict[str, Any],
    provider_client: BraveSearchClient | DeepSeekSearchClient,
    llm_client: LLMClient | None,
    llm_sem: asyncio.Semaphore,
    query_mode: str,
    db: StateDB,
    db_lock: asyncio.Lock,
    force: bool = False,
) -> dict[str, Any]:
    source = provider_client.source_name
    llm_prov = llm_client.provider_name if llm_client is not None else "none"

    if not force:
        async with db_lock:
            existing = db.get_result(company["id"], source, llm_prov)
            if existing is None and llm_prov != "none":
                fallback_none = db.get_result(company["id"], source, "none")
                if fallback_none is not None and fallback_none.get("statut") in {"escalate", "error"}:
                    existing = fallback_none
        if existing is not None:
            return existing

    sres = await provider_client.search_domain(company["domain_clean"], query_mode=query_mode)

    if sres.statut == "error":
        async with db_lock:
            db.upsert_result(
                company_id=company["id"],
                source=source,
                llm_provider="none",
                statut="error",
                raison_erreur=sres.raison_erreur,
                duration_ms=sres.duration_ms,
                query_mode=query_mode,
                raw_hits_count=sres.raw_hits_count,
                domain_hits_count=sres.domain_hits_count,
                max_rerank_score=sres.max_rerank_score,
                text_len=sres.text_len,
                billable=sres.billable,
                estimated_search_cost_usd=sres.estimated_search_cost_usd,
                source_text=sres.text,
                global_status="error" if company.get("global_status") == "pending" else None,
            )
            row = db.get_result(company["id"], source, "none")
            assert row is not None
            return row

    if sres.statut == "no_hits" or not sres.text.strip():
        async with db_lock:
            db.upsert_result(
                company_id=company["id"],
                source=source,
                llm_provider="none",
                statut="escalate",
                raison_erreur="no_domain_hits",
                duration_ms=sres.duration_ms,
                query_mode=query_mode,
                raw_hits_count=sres.raw_hits_count,
                domain_hits_count=sres.domain_hits_count,
                max_rerank_score=sres.max_rerank_score,
                text_len=0,
                billable=sres.billable,
                estimated_search_cost_usd=sres.estimated_search_cost_usd,
                source_text="",
                global_status="escalate" if company.get("global_status") in {"pending", "error"} else None,
            )
            row = db.get_result(company["id"], source, "none")
            assert row is not None
            return row

    if llm_client is None:
        async with db_lock:
            db.upsert_result(
                company_id=company["id"],
                source=source,
                llm_provider="none",
                statut="ok",
                duration_ms=sres.duration_ms,
                query_mode=query_mode,
                raw_hits_count=sres.raw_hits_count,
                domain_hits_count=sres.domain_hits_count,
                max_rerank_score=sres.max_rerank_score,
                text_len=sres.text_len,
                billable=sres.billable,
                estimated_search_cost_usd=sres.estimated_search_cost_usd,
                source_text=sres.text,
            )
            row = db.get_result(company["id"], source, "none")
            assert row is not None
            return row

    async with llm_sem:
        lres = await llm_client.classify(company["nom"], company["domain_clean"], sres.text)

    total_duration = sres.duration_ms + lres.duration_ms
    if lres.output is None:
        async with db_lock:
            db.upsert_result(
                company_id=company["id"],
                source=source,
                llm_provider=llm_prov,
                statut="error",
                raison_erreur=lres.raison_erreur,
                model_name=lres.model_name,
                duration_ms=total_duration,
                query_mode=query_mode,
                raw_hits_count=sres.raw_hits_count,
                domain_hits_count=sres.domain_hits_count,
                max_rerank_score=sres.max_rerank_score,
                text_len=sres.text_len,
                billable=sres.billable,
                prompt_cache_hit_tokens=lres.prompt_cache_hit_tokens,
                prompt_cache_miss_tokens=lres.prompt_cache_miss_tokens,
                completion_tokens=lres.completion_tokens,
                estimated_search_cost_usd=sres.estimated_search_cost_usd,
                estimated_llm_cost_usd=lres.estimated_llm_cost_usd,
                is_peak_hour=lres.is_peak_hour,
                source_text=sres.text,
            )
            row = db.get_result(company["id"], source, llm_prov)
            assert row is not None
            return row

    escalate = should_escalate_pass1(lres.output.verdict)
    statut = "escalate" if escalate else "ok"
    async with db_lock:
        cur = db.get_company_by_id(company["id"])
        cur_status = cur["global_status"] if cur else "pending"
        new_global = "validated" if not escalate else ("escalate" if cur_status != "validated" else None)
        db.upsert_result(
            company_id=company["id"],
            source=source,
            llm_provider=llm_prov,
            verdict=lres.output.verdict,
            categorie=lres.output.categorie,
            justification=lres.output.justification,
            indices=lres.output.indices,
            langue_site=lres.output.langue_site,
            duration_ms=total_duration,
            statut=statut,
            model_name=lres.model_name,
            query_mode=query_mode,
            raw_hits_count=sres.raw_hits_count,
            domain_hits_count=sres.domain_hits_count,
            max_rerank_score=sres.max_rerank_score,
            text_len=sres.text_len,
            billable=sres.billable,
            prompt_cache_hit_tokens=lres.prompt_cache_hit_tokens,
            prompt_cache_miss_tokens=lres.prompt_cache_miss_tokens,
            completion_tokens=lres.completion_tokens,
            estimated_search_cost_usd=sres.estimated_search_cost_usd,
            estimated_llm_cost_usd=lres.estimated_llm_cost_usd,
            is_peak_hour=lres.is_peak_hour,
            source_text=sres.text,
            global_status=new_global,
        )
        row = db.get_result(company["id"], source, llm_prov)
        assert row is not None
        return row


async def run_compare_search(
    *,
    config: AppConfig,
    db: StateDB,
    console: Console,
    limit: int = 20,
    tld: str = "all",
    query_mode: str = "neutral",
    seed: int = 42,
    with_fetch: bool = False,
    no_llm: bool = False,
    output_csv: str | Path = "compare_search_report.csv",
    llm_provider: str | None = None,
    llm_model: str | None = None,
    reasoning_effort: str | None = None,
    off_peak_only: bool = False,
    max_cost_usd: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Exécute la comparaison complète Brave vs DeepSeek Search (et optionnellement Fetch)."""
    if not config.brave_api_key:
        raise AuthOrQuotaError("BRAVE_API_KEY requise pour `compare-search`.")
    if not config.deepseek_api_key:
        raise AuthOrQuotaError("DEEPSEEK_API_KEY requise pour `compare-search`.")

    active_llm_provider = (llm_provider or config.llm_provider).lower()
    if not no_llm and active_llm_provider == "deepseek":
        peak = is_deepseek_peak_hour()
        if peak:
            if off_peak_only:
                raise OffPeakViolationError(
                    "Refus de démarrer `compare-search` : heure UTC en heures pleines (tarif x2) avec --off-peak-only."
                )
            console.print(
                "[bold yellow]AVERTISSEMENT :[/bold yellow] DeepSeek LLM démarre en heures pleines UTC (tarif x2)."
            )

    all_companies = db.get_all_companies()
    sample = select_reproducible_sample(all_companies, limit=limit, tld=tld, seed=seed)
    if not sample:
        console.print(f"[red]Aucune entreprise éligible trouvée pour TLD={tld!r}.[/red]")
        return {"sample_size": 0}

    console.print(
        f"[bold cyan]compare-search[/bold cyan] : {len(sample)} entreprises "
        f"(TLD={tld}, query_mode={query_mode}, seed={seed}, llm={'none' if no_llm else active_llm_provider})"
    )

    budget = BudgetTracker(max_cost_usd=max_cost_usd if max_cost_usd is not None else config.max_session_cost_usd)
    brave_client = BraveSearchClient(config=config)
    ds_search_client = DeepSeekSearchClient(config=config, budget_tracker=budget)
    llm_client: LLMClient | None = (
        None
        if no_llm
        else create_llm_client(
            config=config,
            provider=active_llm_provider,
            model=llm_model,
            reasoning_effort=reasoning_effort,
            budget_tracker=budget,
        )
    )
    llm_concurrency = 1 if active_llm_provider == "ollama" else config.deepseek_llm_concurrency
    llm_sem = asyncio.Semaphore(llm_concurrency)
    db_lock = asyncio.Lock()

    brave_map: dict[int, dict[str, Any]] = {}
    ds_map: dict[int, dict[str, Any]] = {}
    fetch_comparison: dict[int, dict[str, Any]] = {}

    try:
        async def _run_company(comp: dict[str, Any]) -> None:
            b_res, d_res = await asyncio.gather(
                _process_one_search(comp, brave_client, llm_client, llm_sem, query_mode, db, db_lock, force=force),
                _process_one_search(comp, ds_search_client, llm_client, llm_sem, query_mode, db, db_lock, force=force),
            )
            brave_map[comp["id"]] = b_res
            ds_map[comp["id"]] = d_res

        await asyncio.gather(*(_run_company(c) for c in sample))

        # Option --with-fetch : comparer deepseek_fetch vs httpx sur les URLs sans résultat ou escaladées
        if with_fetch:
            to_fetch = [
                c
                for c in sample
                if brave_map[c["id"]].get("statut") in {"escalate", "error"}
                or ds_map[c["id"]].get("statut") in {"escalate", "error"}
            ]
            if to_fetch:
                robots_http = httpx.AsyncClient(
                    timeout=httpx.Timeout(5.0),
                    follow_redirects=True,
                    headers={"User-Agent": LOCAL_HTTP_USER_AGENT},
                )
                robots_cache = RobotsCache(
                    robots_http,
                    allow_on_missing_or_timeout=config.robots_allow_on_missing_or_timeout,
                )
                local_http = LocalHttpFetcher(config=config, robots_cache=robots_cache)
                ds_fetch = DeepSeekFetchClient(config=config, budget_tracker=budget)
                try:
                    async def _test_fetch(comp: dict[str, Any]) -> None:
                        url = normalize_http_url(comp["url_raw"]) or f"https://{comp['domain_clean']}"
                        h_res, f_res = await asyncio.gather(
                            local_http.fetch(url),
                            ds_fetch.fetch(url),
                        )
                        fetch_comparison[comp["id"]] = {
                            "httpx_ok": h_res.statut == "ok",
                            "httpx_statut": h_res.statut,
                            "httpx_len": h_res.text_len,
                            "httpx_ms": h_res.duration_ms,
                            "ds_fetch_ok": f_res.ok,
                            "ds_fetch_len": f_res.text_len,
                            "ds_fetch_ms": f_res.duration_ms,
                            "ds_fetch_billable": f_res.billable,
                            "ds_fetch_cost_usd": f_res.estimated_cost_usd,
                            "ds_fetch_err": f_res.raison_erreur or "",
                        }
                        # Persister aussi en base avec llm_provider='none' pour traçabilité
                        async with db_lock:
                            db.upsert_result(
                                company_id=comp["id"],
                                source="httpx",
                                llm_provider="none",
                                statut=h_res.statut,
                                raison_erreur=h_res.raison_erreur,
                                duration_ms=h_res.duration_ms,
                                text_len=h_res.text_len,
                                source_text=h_res.text,
                            )
                            db.upsert_result(
                                company_id=comp["id"],
                                source="deepseek_fetch",
                                llm_provider="none",
                                statut="ok" if f_res.ok else "error",
                                raison_erreur=f_res.raison_erreur,
                                duration_ms=f_res.duration_ms,
                                text_len=f_res.text_len,
                                billable=f_res.billable,
                                estimated_search_cost_usd=f_res.estimated_cost_usd,
                                source_text=f_res.text,
                            )

                    await asyncio.gather(*(_test_fetch(c) for c in to_fetch))
                finally:
                    await local_http.close()
                    await ds_fetch.close()
                    await robots_http.aclose()
    except (AuthOrQuotaError, BudgetExceededError) as exc:
        console.print(f"[bold red]Arrêt propre (progression sauvegardée) :[/bold red] {exc}")
    finally:
        await brave_client.close()
        await ds_search_client.close()
        if llm_client is not None:
            await llm_client.close()

    brave_metrics = compute_provider_metrics([brave_map[c["id"]] for c in sample if c["id"] in brave_map])
    ds_metrics = compute_provider_metrics([ds_map[c["id"]] for c in sample if c["id"] in ds_map])
    agreement = compute_agreement_metrics(brave_map, ds_map)

    fetch_cost_total = sum(v["ds_fetch_cost_usd"] for v in fetch_comparison.values())

    # Affichage du tableau comparatif rich côte à côte
    table = Table(title=f"Comparaison Brave vs DeepSeek Search ({len(sample)} entreprises, TLD={tld}, mode={query_mode})")
    table.add_column("Métrique", style="bold")
    table.add_column("Brave Search", justify="right")
    table.add_column("DeepSeek Search", justify="right")

    table.add_row(
        "Couverture (>= 1 hit domaine)",
        f"{brave_metrics['coverage_pct']:.1f}% ({brave_metrics['covered']}/{brave_metrics['n']})",
        f"{ds_metrics['coverage_pct']:.1f}% ({ds_metrics['covered']}/{ds_metrics['n']})",
    )
    table.add_row(
        "Hits domaine moyens",
        f"{brave_metrics['avg_domain_hits']:.2f}",
        f"{ds_metrics['avg_domain_hits']:.2f}",
    )
    table.add_row(
        "Longueur texte moyenne (car.)",
        f"{brave_metrics['avg_text_len']:.0f}",
        f"{ds_metrics['avg_text_len']:.0f}",
    )
    table.add_row(
        "max_rerank_score moyen",
        "N/A",
        f"{ds_metrics['avg_max_rerank']:.3f}" if ds_metrics["avg_max_rerank"] is not None else "N/A",
    )
    table.add_row(
        "Latence médiane (ms)",
        f"{brave_metrics['median_duration_ms']:.0f}",
        f"{ds_metrics['median_duration_ms']:.0f}",
    )
    table.add_row(
        "Taux d'escalade",
        f"{brave_metrics['escalate_pct']:.1f}% ({brave_metrics['escalate_count']}/{brave_metrics['n']})",
        f"{ds_metrics['escalate_pct']:.1f}% ({ds_metrics['escalate_count']}/{ds_metrics['n']})",
    )
    if not no_llm and active_llm_provider == "deepseek":
        table.add_row(
            "Taux cache hit DeepSeek LLM",
            f"{brave_metrics['cache_hit_rate_pct']:.1f}%" if brave_metrics["cache_hit_rate_pct"] is not None else "N/A",
            f"{ds_metrics['cache_hit_rate_pct']:.1f}%" if ds_metrics["cache_hit_rate_pct"] is not None else "N/A",
        )
    table.add_row(
        "Appels Search facturables",
        str(brave_metrics["billable_calls"]),
        str(ds_metrics["billable_calls"]),
    )
    table.add_row(
        "Coût Search estimé (USD)",
        f"${brave_metrics['search_cost_usd']:.5f}",
        f"${ds_metrics['search_cost_usd']:.5f}",
    )
    table.add_row(
        "Coût LLM estimé (USD)",
        f"${brave_metrics['llm_cost_usd']:.5f}",
        f"${ds_metrics['llm_cost_usd']:.5f}",
    )
    table.add_row(
        "Coût total estimé (USD)",
        f"${brave_metrics['total_cost_usd']:.5f}",
        f"${ds_metrics['total_cost_usd'] + fetch_cost_total:.5f}",
    )
    console.print(table)

    if agreement["compared_n"] > 0:
        agree_table = Table(title="Accord entre Brave et DeepSeek Search (cas classifiés des deux côtés)")
        agree_table.add_column("Indicateur", style="bold")
        agree_table.add_column("Valeur", justify="right")
        agree_table.add_row("Entreprises comparées", str(agreement["compared_n"]))
        agree_table.add_row(
            "Accord est_entreprise_ia",
            f"{agreement['est_ia_agree_pct']:.1f}% ({agreement['est_ia_agree']}/{agreement['compared_n']})",
        )
        agree_table.add_row(
            "Accord verdict exact",
            f"{agreement['exact_verdict_agree_pct']:.1f}% ({agreement['exact_verdict_agree']}/{agreement['compared_n']})",
        )
        agree_table.add_row("Désaccords (est_entreprise_ia)", str(agreement["disagreements"]))
        console.print(agree_table)

    if with_fetch and fetch_comparison:
        n_f = len(fetch_comparison)
        h_ok = sum(1 for v in fetch_comparison.values() if v["httpx_ok"])
        d_ok = sum(1 for v in fetch_comparison.values() if v["ds_fetch_ok"])
        f_table = Table(title=f"Comparaison Fetch sur cas sans résultat/escaladés (n={n_f})")
        f_table.add_column("Méthode", style="bold")
        f_table.add_column("Succès", justify="right")
        f_table.add_column("Coût estimé (USD)", justify="right")
        f_table.add_row("httpx local", f"{h_ok / n_f * 100:.1f}% ({h_ok}/{n_f})", "$0.00000")
        f_table.add_row("deepseek_fetch", f"{d_ok / n_f * 100:.1f}% ({d_ok}/{n_f})", f"${fetch_cost_total:.5f}")
        console.print(f_table)

    # Export CSV détaillé ligne par ligne (UTF-8 avec BOM)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "nom",
        "bce_clean",
        "domain_clean",
        "brave_statut",
        "brave_domain_hits",
        "brave_text_len",
        "brave_duration_ms",
        "brave_verdict",
        "brave_est_ia",
        "ds_statut",
        "ds_domain_hits",
        "ds_text_len",
        "ds_max_rerank_score",
        "ds_duration_ms",
        "ds_billable",
        "ds_verdict",
        "ds_est_ia",
        "accord_est_ia",
        "accord_verdict_exact",
        "httpx_ok",
        "ds_fetch_ok",
    ]
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in sample:
            b = brave_map.get(c["id"], {})
            d = ds_map.get(c["id"], {})
            fc = fetch_comparison.get(c["id"], {})
            b_ia = verdict_to_est_ia(b.get("verdict"))
            d_ia = verdict_to_est_ia(d.get("verdict"))
            writer.writerow(
                {
                    "nom": c["nom"],
                    "bce_clean": c.get("bce_clean") or "",
                    "domain_clean": c.get("domain_clean") or "",
                    "brave_statut": b.get("statut") or "",
                    "brave_domain_hits": b.get("domain_hits_count") or 0,
                    "brave_text_len": b.get("text_len") or 0,
                    "brave_duration_ms": b.get("duration_ms") or 0,
                    "brave_verdict": b.get("verdict") or "",
                    "brave_est_ia": b_ia,
                    "ds_statut": d.get("statut") or "",
                    "ds_domain_hits": d.get("domain_hits_count") or 0,
                    "ds_text_len": d.get("text_len") or 0,
                    "ds_max_rerank_score": d.get("max_rerank_score") if d.get("max_rerank_score") is not None else "",
                    "ds_duration_ms": d.get("duration_ms") or 0,
                    "ds_billable": bool(d.get("billable")),
                    "ds_verdict": d.get("verdict") or "",
                    "ds_est_ia": d_ia,
                    "accord_est_ia": (b_ia == d_ia) if (b.get("verdict") and d.get("verdict")) else "",
                    "accord_verdict_exact": (
                        (b.get("verdict") == d.get("verdict")) if (b.get("verdict") and d.get("verdict")) else ""
                    ),
                    "httpx_ok": fc.get("httpx_ok", ""),
                    "ds_fetch_ok": fc.get("ds_fetch_ok", ""),
                }
            )

    console.print(f"[green]Rapport détaillé exporté :[/green] {out_path}")
    return {
        "sample_size": len(sample),
        "brave": brave_metrics,
        "deepseek": ds_metrics,
        "agreement": agreement,
        "fetch_comparison": fetch_comparison,
        "output_csv": str(out_path),
    }

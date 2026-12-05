#!/usr/bin/env python3
"""Application CLI locale pour identifier les véritables entreprises d'IA belges."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import random
import signal
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from brave import BraveSearchClient
from compare import run_compare_search
from config import AppConfig, load_config
from db import StateDB
from deepseek_tools import DeepSeekSearchClient
from eval import evaluate_from_db, load_labels_csv
from fetch import FetchOutcome, Pass2Fetcher
from llm import DeepSeekClient, OllamaClient, create_llm_client
from search_base import SearchProvider, SearchResult
from utils import (
    AuthOrQuotaError,
    BudgetExceededError,
    BudgetTracker,
    FatalStopError,
    ModelNotFoundError,
    OffPeakViolationError,
    StopController,
    is_a_verifier_pass2,
    is_deepseek_peak_hour,
    should_escalate_pass1,
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("be_ai")
console = Console()


# ---------------------------------------------------------------------------
# Utilitaires d'initialisation et garde-fous de session
# ---------------------------------------------------------------------------


def _apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> AppConfig:
    if getattr(args, "db", None):
        config.state_db_path = args.db
    if getattr(args, "llm_provider", None) and args.llm_provider != "all":
        config.llm_provider = args.llm_provider
    if getattr(args, "llm_model", None):
        if config.llm_provider == "ollama":
            config.ollama_model = args.llm_model
        else:
            config.deepseek_model = args.llm_model
    if getattr(args, "reasoning_effort", None):
        config.reasoning_effort = args.reasoning_effort
    if getattr(args, "off_peak_only", False):
        config.off_peak_only = True
    if getattr(args, "max_cost_usd", None) is not None:
        config.max_session_cost_usd = args.max_cost_usd
    if getattr(args, "search_provider", None):
        config.search_provider = args.search_provider
    if getattr(args, "query_mode", None):
        config.search_query_mode = args.query_mode
    if getattr(args, "fetch_mode", None):
        config.fetch_mode = args.fetch_mode
    return config


def _check_deepseek_peak_guard(config: AppConfig, llm_provider: str) -> None:
    if llm_provider != "deepseek":
        return
    config.validate_deepseek_model()
    if is_deepseek_peak_hour():
        if config.off_peak_only:
            raise OffPeakViolationError(
                "Heures pleines DeepSeek UTC en cours (tarif x2) et `--off-peak-only` est actif. "
                "Relancez hors plages 01:00–04:00 UTC et 06:00–10:00 UTC (lun–ven)."
            )
        console.print(
            "[bold yellow]AVERTISSEMENT :[/bold yellow] L'heure UTC courante est en "
            "[bold]heures pleines DeepSeek (tarif x2)[/bold] "
            "(lun–ven 01:00–04:00 et 06:00–10:00 UTC). Utilisez `--off-peak-only` pour bloquer le démarrage."
        )


def _create_search_provider(
    config: AppConfig,
    provider: str,
    budget: BudgetTracker,
) -> SearchProvider:
    if provider == "brave":
        return BraveSearchClient(config=config)
    if provider == "deepseek":
        return DeepSeekSearchClient(config=config, budget_tracker=budget)
    raise ValueError(f"Fournisseur de recherche inconnu : {provider!r}")


def _install_sigint_handler(stop_ctrl: StopController) -> None:
    try:
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(
            signal.SIGINT,
            lambda: stop_ctrl.trigger("Interruption utilisateur (SIGINT) — arrêt propre en cours..."),
        )
    except (NotImplementedError, RuntimeError):
        pass


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


async def cmd_preflight(config: AppConfig, args: argparse.Namespace) -> int:
    requested = (args.llm_provider or config.llm_provider).strip().lower()
    check_ollama = requested in {"ollama", "all"}
    check_deepseek_llm = requested in {"deepseek", "all"}
    check_deepseek_balance = check_deepseek_llm or bool(config.deepseek_api_key)

    overall_ok = True

    if check_ollama:
        model = args.llm_model if (args.llm_model and requested == "ollama") else config.ollama_model
        console.print(f"\n[bold cyan]=== Preflight Ollama ({config.ollama_url}, modèle={model}) ===[/bold cyan]")
        client = OllamaClient(config=config, model=model)
        try:
            info = await client.preflight()
            console.print(f"  [green]OK[/green] Version Ollama : {info['version']}")
            console.print(f"  [green]OK[/green] Modèle présent localement : {info['model']}")
            console.print(
                f"  [green]OK[/green] Test Structured Outputs (think:false + Pydantic) : "
                f"verdict={info['sample_verdict']}, categorie={info['sample_categorie']}"
            )
            if "size_bytes" in info:
                sv = info["size_vram_bytes"] / 1e9
                st = info["size_bytes"] / 1e9
                console.print(f"  VRAM modèle (/api/ps) : {sv:.2f} Go / {st:.2f} Go")
            for warn in info.get("warnings", []):
                console.print(f"  [bold yellow]AVERTISSEMENT :[/bold yellow] {warn}")
            if info.get("nvidia_smi"):
                console.print(f"  GPU (nvidia-smi memory.used, memory.total) : {info['nvidia_smi']}")
        except Exception as exc:
            overall_ok = False
            console.print(f"  [bold red]ÉCHEC Ollama :[/bold red] {exc}")
        finally:
            await client.close()

    if check_deepseek_balance:
        model = args.llm_model if (args.llm_model and requested == "deepseek") else config.deepseek_model
        label = "DeepSeek API (solde + test LLM)" if check_deepseek_llm else "DeepSeek API (solde)"
        console.print(f"\n[bold cyan]=== Preflight {label} ===[/bold cyan]")
        if not config.deepseek_api_key:
            overall_ok = False
            console.print("  [bold red]ÉCHEC DeepSeek :[/bold red] DEEPSEEK_API_KEY absente.")
        else:
            try:
                client_ds = DeepSeekClient(config=config, model=model)
            except ValueError as exc:
                overall_ok = False
                console.print(f"  [bold red]ÉCHEC DeepSeek :[/bold red] {exc}")
                client_ds = None

            if client_ds is not None:
                try:
                    info_ds = await client_ds.preflight(test_chat=check_deepseek_llm)
                    bal = info_ds.get("balance") or {}
                    infos = bal.get("balance_infos") or []
                    if infos:
                        bal_str = ", ".join(
                            f"{b.get('total_balance', '?')} {b.get('currency', '')}".strip() for b in infos
                        )
                    else:
                        bal_str = str(bal)
                    console.print(f"  [green]OK[/green] Solde disponible : {bal_str}")
                    period_style = "bold yellow" if info_ds["is_peak_hour"] else "green"
                    console.print(f"  Tarification UTC courante : [{period_style}]{info_ds['tariff_period']}[/{period_style}]")
                    if check_deepseek_llm:
                        console.print(
                            f"  [green]OK[/green] Test JSON non-thinking ({client_ds.model_name}) : "
                            f"verdict={info_ds['sample_verdict']}, categorie={info_ds['sample_categorie']}"
                        )
                except Exception as exc:
                    if check_deepseek_llm:
                        overall_ok = False
                    console.print(f"  [bold red]ÉCHEC DeepSeek :[/bold red] {exc}")
                finally:
                    await client_ds.close()

    # Résumé des clés présentes
    console.print("\n[bold cyan]=== Résumé des clés API ===[/bold cyan]")
    console.print(
        f"  BRAVE_API_KEY    : {'[green]présente[/green]' if config.brave_api_key else '[yellow]absente[/yellow]'}"
    )
    console.print(
        f"  DEEPSEEK_API_KEY : {'[green]présente[/green]' if config.deepseek_api_key else '[yellow]absente[/yellow]'}"
    )
    return 0 if overall_ok else 1


# ---------------------------------------------------------------------------
# Passe 1 : Recherche (producteur / consommateur borné)
# ---------------------------------------------------------------------------


async def run_pass1_pipeline(
    *,
    config: AppConfig,
    db: StateDB,
    search_provider: str,
    query_mode: str,
    llm_provider: str,
    llm_model: str | None = None,
    limit: int | None = None,
    sample: bool = False,
    seed: int = 42,
    force: bool = False,
    discover_urls: bool = False,
    company_ids_filter: set[int] | None = None,
    budget: BudgetTracker | None = None,
) -> dict[str, int]:
    _check_deepseek_peak_guard(config, llm_provider)
    budget = budget or BudgetTracker(max_cost_usd=config.max_session_cost_usd)
    stop_ctrl = StopController()
    _install_sigint_handler(stop_ctrl)

    search_source = "brave" if search_provider == "brave" else "deepseek_search"
    all_companies = db.get_all_companies()
    if company_ids_filter is not None:
        all_companies = [c for c in all_companies if c["id"] in company_ids_filter]

    # Option --discover-urls sur les entreprises sans URL (jamais écrit comme URL valide)
    no_url_companies = [c for c in all_companies if not c.get("domain_clean")]
    eligible = [c for c in all_companies if c.get("domain_clean")]

    if not force:
        eligible = [
            c
            for c in eligible
            if not db.has_result(c["id"], search_source, llm_provider)
            and not db.has_result(c["id"], search_source, "none")
        ]

    if sample and limit is not None and len(eligible) > limit:
        rng = random.Random(seed)
        eligible = rng.sample(eligible, limit)
        eligible.sort(key=lambda c: c["row_index"])
    elif limit is not None:
        eligible = eligible[:limit]

    search_client = _create_search_provider(config, search_provider, budget)
    llm_client = create_llm_client(
        config=config,
        provider=llm_provider,
        model=llm_model,
        reasoning_effort=config.reasoning_effort,
        budget_tracker=budget,
    )

    # Si Ollama : vérifier présence du modèle avant de lancer des recherches payantes
    if isinstance(llm_client, OllamaClient) and eligible:
        await llm_client.check_model_installed()

    stats = {"processed": 0, "validated": 0, "escalated": 0, "errors": 0, "discovered": 0}
    db_lock = asyncio.Lock()

    try:
        # Découverte optionnelle d'URL candidates
        if discover_urls and no_url_companies:
            for comp in no_url_companies:
                if stop_ctrl.stopped:
                    break
                if comp.get("url_candidate") and not force:
                    continue
                try:
                    cand = await search_client.discover_url(comp["nom"])
                    if cand:
                        async with db_lock:
                            db.set_url_candidate(comp["id"], cand)
                        stats["discovered"] += 1
                except FatalStopError as exc:
                    stop_ctrl.trigger(str(exc), exc)
                    break

        if not eligible or stop_ctrl.stopped:
            if stop_ctrl.stopped:
                console.print(f"[bold red]Arrêt propre :[/bold red] {stop_ctrl.reason}")
            return stats

        llm_workers_n = 1 if llm_provider == "ollama" else config.deepseek_llm_concurrency
        qps = config.brave_qps if search_provider == "brave" else config.deepseek_search_qps
        search_workers_n = max(1, min(8, int(math.ceil(qps)) * 2))

        search_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=max(8, search_workers_n * 2))
        llm_q: asyncio.Queue[tuple[dict[str, Any], SearchResult] | None] = asyncio.Queue(
            maxsize=max(8, llm_workers_n * 2)
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]Passe 1[/bold blue] ({task.fields[info]})"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task(
                "pass1",
                total=len(eligible),
                info=f"{search_provider}/{query_mode} -> {llm_provider}",
            )

            async def producer() -> None:
                for comp in eligible:
                    if stop_ctrl.stopped:
                        break
                    await search_q.put(comp)
                for _ in range(search_workers_n):
                    await search_q.put(None)

            async def search_worker() -> None:
                while True:
                    comp = await search_q.get()
                    if comp is None:
                        search_q.task_done()
                        return
                    try:
                        if stop_ctrl.stopped:
                            continue
                        sres = await search_client.search_domain(comp["domain_clean"], query_mode=query_mode)
                        if sres.statut == "error":
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=search_source,
                                    llm_provider="none",
                                    statut="error",
                                    raison_erreur=sres.raison_erreur,
                                    duration_ms=sres.duration_ms,
                                    query_mode=query_mode,
                                    raw_hits_count=sres.raw_hits_count,
                                    domain_hits_count=sres.domain_hits_count,
                                    max_rerank_score=sres.max_rerank_score,
                                    text_len=0,
                                    billable=sres.billable,
                                    estimated_search_cost_usd=sres.estimated_search_cost_usd,
                                    source_text="",
                                    global_status="error",
                                )
                            stats["errors"] += 1
                            stats["processed"] += 1
                            progress.advance(task_id)
                        elif sres.statut == "no_hits" or not sres.text.strip():
                            # Aucun résultat exploitable -> escalade sans appeler le LLM
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=search_source,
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
                                    global_status="escalate",
                                )
                            stats["escalated"] += 1
                            stats["processed"] += 1
                            progress.advance(task_id)
                        else:
                            await llm_q.put((comp, sres))
                    except FatalStopError as exc:
                        stop_ctrl.trigger(str(exc), exc)
                    except Exception as exc:
                        logger.exception("Erreur inattendue search_worker pour %s", comp.get("domain_clean"))
                        async with db_lock:
                            db.upsert_result(
                                company_id=comp["id"],
                                source=search_source,
                                llm_provider="none",
                                statut="error",
                                raison_erreur=f"unexpected_search_error: {exc}",
                                query_mode=query_mode,
                                global_status="error",
                            )
                        stats["errors"] += 1
                        stats["processed"] += 1
                        progress.advance(task_id)
                    finally:
                        search_q.task_done()

            async def llm_worker() -> None:
                while True:
                    item = await llm_q.get()
                    if item is None:
                        llm_q.task_done()
                        return
                    comp, sres = item
                    try:
                        if stop_ctrl.stopped:
                            continue
                        lres = await llm_client.classify(comp["nom"], comp["domain_clean"], sres.text)
                        total_dur = sres.duration_ms + lres.duration_ms
                        if lres.output is None:
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=search_source,
                                    llm_provider=llm_provider,
                                    statut="error",
                                    raison_erreur=lres.raison_erreur,
                                    model_name=lres.model_name,
                                    duration_ms=total_dur,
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
                                    global_status="error",
                                )
                            stats["errors"] += 1
                        else:
                            escalate = should_escalate_pass1(lres.output.verdict)
                            statut = "escalate" if escalate else "ok"
                            gstatus = "escalate" if escalate else "validated"
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=search_source,
                                    llm_provider=llm_provider,
                                    verdict=lres.output.verdict,
                                    categorie=lres.output.categorie,
                                    justification=lres.output.justification,
                                    indices=lres.output.indices,
                                    langue_site=lres.output.langue_site,
                                    duration_ms=total_dur,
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
                                    global_status=gstatus,
                                )
                            if escalate:
                                stats["escalated"] += 1
                            else:
                                stats["validated"] += 1
                        stats["processed"] += 1
                        progress.advance(task_id)
                    except FatalStopError as exc:
                        stop_ctrl.trigger(str(exc), exc)
                    except Exception as exc:
                        logger.exception("Erreur inattendue llm_worker Passe 1 pour %s", comp.get("domain_clean"))
                        stats["errors"] += 1
                        progress.advance(task_id)
                    finally:
                        llm_q.task_done()

            prod_task = asyncio.create_task(producer())
            s_tasks = [asyncio.create_task(search_worker()) for _ in range(search_workers_n)]
            l_tasks = [asyncio.create_task(llm_worker()) for _ in range(llm_workers_n)]

            await prod_task
            await asyncio.gather(*s_tasks)
            for _ in range(llm_workers_n):
                await llm_q.put(None)
            await asyncio.gather(*l_tasks)

        if stop_ctrl.stopped:
            console.print(f"[bold red]Arrêt propre Passe 1 (progression sauvegardée) :[/bold red] {stop_ctrl.reason}")
        else:
            console.print(
                f"[green]Passe 1 terminée :[/green] {stats['processed']} traitées "
                f"(validées={stats['validated']}, escaladées={stats['escalated']}, erreurs={stats['errors']}, "
                f"coût session DeepSeek=${budget.total_cost_usd:.4f})"
            )
        return stats
    finally:
        await search_client.close()
        await llm_client.close()


# ---------------------------------------------------------------------------
# Passe 2 : Contenu direct (producteur / consommateur borné)
# ---------------------------------------------------------------------------


async def run_pass2_pipeline(
    *,
    config: AppConfig,
    db: StateDB,
    fetch_mode: str,
    llm_provider: str,
    llm_model: str | None = None,
    limit: int | None = None,
    force: bool = False,
    company_ids_filter: set[int] | None = None,
    budget: BudgetTracker | None = None,
) -> dict[str, int]:
    _check_deepseek_peak_guard(config, llm_provider)
    budget = budget or BudgetTracker(max_cost_usd=config.max_session_cost_usd)
    stop_ctrl = StopController()
    _install_sigint_handler(stop_ctrl)

    candidates = db.get_pass2_candidates(llm_provider=llm_provider, fetch_mode=fetch_mode, force=force)
    if company_ids_filter is not None:
        candidates = [c for c in candidates if c["id"] in company_ids_filter]
    if limit is not None:
        candidates = candidates[:limit]

    stats = {"processed": 0, "ok": 0, "a_verifier": 0, "blocked_robots": 0, "errors": 0}
    if not candidates:
        console.print("[yellow]Passe 2 : aucune entreprise éligible à traiter.[/yellow]")
        return stats

    fetcher = Pass2Fetcher(config=config, fetch_mode=fetch_mode, budget_tracker=budget)
    llm_client = create_llm_client(
        config=config,
        provider=llm_provider,
        model=llm_model,
        reasoning_effort=config.reasoning_effort,
        budget_tracker=budget,
    )

    if isinstance(llm_client, OllamaClient):
        await llm_client.check_model_installed()

    db_lock = asyncio.Lock()
    llm_workers_n = 1 if llm_provider == "ollama" else config.deepseek_llm_concurrency
    fetch_workers_n = max(
        1,
        config.local_http_concurrency if fetch_mode in {"local", "hybrid"} else int(math.ceil(config.deepseek_fetch_qps)),
    )

    fetch_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=max(8, fetch_workers_n * 2))
    llm_q: asyncio.Queue[tuple[dict[str, Any], FetchOutcome] | None] = asyncio.Queue(
        maxsize=max(8, llm_workers_n * 2)
    )

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold magenta]Passe 2[/bold magenta] ({task.fields[info]})"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("pass2", total=len(candidates), info=f"{fetch_mode} -> {llm_provider}")

            async def producer() -> None:
                for comp in candidates:
                    if stop_ctrl.stopped:
                        break
                    await fetch_q.put(comp)
                for _ in range(fetch_workers_n):
                    await fetch_q.put(None)

            async def fetch_worker() -> None:
                while True:
                    comp = await fetch_q.get()
                    if comp is None:
                        fetch_q.task_done()
                        return
                    try:
                        if stop_ctrl.stopped:
                            continue
                        fres = await fetcher.fetch_company_url(comp.get("url_raw"), comp.get("domain_clean"))
                        if fres.statut == "blocked_robots":
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=fres.source,
                                    llm_provider="none",
                                    statut="blocked_robots",
                                    raison_erreur=fres.raison_erreur,
                                    duration_ms=fres.duration_ms,
                                    text_len=0,
                                    global_status="blocked_robots",
                                )
                            stats["blocked_robots"] += 1
                            stats["processed"] += 1
                            progress.advance(task_id)
                        elif fres.statut != "ok" or not fres.text.strip():
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=fres.source,
                                    llm_provider="none",
                                    statut="error",
                                    raison_erreur=fres.raison_erreur or "fetch_failed",
                                    duration_ms=fres.duration_ms,
                                    text_len=fres.text_len,
                                    billable=fres.billable,
                                    estimated_search_cost_usd=fres.estimated_cost_usd,
                                    source_text=fres.text,
                                    global_status="error",
                                )
                            stats["errors"] += 1
                            stats["processed"] += 1
                            progress.advance(task_id)
                        else:
                            await llm_q.put((comp, fres))
                    except FatalStopError as exc:
                        stop_ctrl.trigger(str(exc), exc)
                    except Exception as exc:
                        logger.exception("Erreur inattendue fetch_worker pour %s", comp.get("domain_clean"))
                        stats["errors"] += 1
                        stats["processed"] += 1
                        progress.advance(task_id)
                    finally:
                        fetch_q.task_done()

            async def llm_worker() -> None:
                while True:
                    item = await llm_q.get()
                    if item is None:
                        llm_q.task_done()
                        return
                    comp, fres = item
                    try:
                        if stop_ctrl.stopped:
                            continue
                        lres = await llm_client.classify(comp["nom"], comp["domain_clean"], fres.text)
                        total_dur = fres.duration_ms + lres.duration_ms
                        if lres.output is None:
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=fres.source,
                                    llm_provider=llm_provider,
                                    statut="error",
                                    raison_erreur=lres.raison_erreur,
                                    model_name=lres.model_name,
                                    duration_ms=total_dur,
                                    text_len=fres.text_len,
                                    billable=fres.billable,
                                    prompt_cache_hit_tokens=lres.prompt_cache_hit_tokens,
                                    prompt_cache_miss_tokens=lres.prompt_cache_miss_tokens,
                                    completion_tokens=lres.completion_tokens,
                                    estimated_search_cost_usd=fres.estimated_cost_usd,
                                    estimated_llm_cost_usd=lres.estimated_llm_cost_usd,
                                    is_peak_hour=lres.is_peak_hour,
                                    source_text=fres.text,
                                    global_status="error",
                                )
                            stats["errors"] += 1
                        else:
                            flag_verif = is_a_verifier_pass2(lres.output.verdict)
                            async with db_lock:
                                db.upsert_result(
                                    company_id=comp["id"],
                                    source=fres.source,
                                    llm_provider=llm_provider,
                                    verdict=lres.output.verdict,
                                    categorie=lres.output.categorie,
                                    justification=lres.output.justification,
                                    indices=lres.output.indices,
                                    langue_site=lres.output.langue_site,
                                    duration_ms=total_dur,
                                    statut="ok",
                                    model_name=lres.model_name,
                                    text_len=fres.text_len,
                                    billable=fres.billable,
                                    prompt_cache_hit_tokens=lres.prompt_cache_hit_tokens,
                                    prompt_cache_miss_tokens=lres.prompt_cache_miss_tokens,
                                    completion_tokens=lres.completion_tokens,
                                    estimated_search_cost_usd=fres.estimated_cost_usd,
                                    estimated_llm_cost_usd=lres.estimated_llm_cost_usd,
                                    is_peak_hour=lres.is_peak_hour,
                                    a_verifier=flag_verif,
                                    source_text=fres.text,
                                    global_status="validated",
                                )
                            stats["ok"] += 1
                            if flag_verif:
                                stats["a_verifier"] += 1
                        stats["processed"] += 1
                        progress.advance(task_id)
                    except FatalStopError as exc:
                        stop_ctrl.trigger(str(exc), exc)
                    except Exception as exc:
                        logger.exception("Erreur inattendue llm_worker Passe 2 pour %s", comp.get("domain_clean"))
                        stats["errors"] += 1
                        progress.advance(task_id)
                    finally:
                        llm_q.task_done()

            prod_task = asyncio.create_task(producer())
            f_tasks = [asyncio.create_task(fetch_worker()) for _ in range(fetch_workers_n)]
            l_tasks = [asyncio.create_task(llm_worker()) for _ in range(llm_workers_n)]

            await prod_task
            await asyncio.gather(*f_tasks)
            for _ in range(llm_workers_n):
                await llm_q.put(None)
            await asyncio.gather(*l_tasks)

        if stop_ctrl.stopped:
            console.print(f"[bold red]Arrêt propre Passe 2 (progression sauvegardée) :[/bold red] {stop_ctrl.reason}")
        else:
            console.print(
                f"[green]Passe 2 terminée :[/green] {stats['processed']} traitées "
                f"(ok={stats['ok']}, a_verifier={stats['a_verifier']}, "
                f"blocked_robots={stats['blocked_robots']}, erreurs={stats['errors']}, "
                f"coût session DeepSeek=${budget.total_cost_usd:.4f})"
            )
        return stats
    finally:
        await fetcher.close()
        await llm_client.close()


# ---------------------------------------------------------------------------
# Stats & Export
# ---------------------------------------------------------------------------


def cmd_stats(db: StateDB) -> int:
    summary = db.get_stats_summary()
    c = summary["companies"]

    comp_table = Table(title="État global des entreprises (state.db)")
    comp_table.add_column("Total", justify="right")
    comp_table.add_column("Validées", justify="right")
    comp_table.add_column("Escalate", justify="right")
    comp_table.add_column("no_url", justify="right")
    comp_table.add_column("blocked_robots", justify="right")
    comp_table.add_column("error", justify="right")
    comp_table.add_column("a_verifier", justify="right")
    comp_table.add_column("Anomalies BCE", justify="right")
    comp_table.add_row(
        str(c["total_companies"] or 0),
        str(c["validated"] or 0),
        str(c["escalate"] or 0),
        str(c["no_url"] or 0),
        str(c["blocked_robots"] or 0),
        str(c["error"] or 0),
        str(c["a_verifier_companies"] or 0),
        str(c["bce_anomalies"] or 0),
    )
    console.print(comp_table)

    pair_table = Table(title="Récapitulatif par (source, llm_provider)")
    pair_table.add_column("Source", style="bold")
    pair_table.add_column("LLM")
    pair_table.add_column("Lignes", justify="right")
    pair_table.add_column("OK", justify="right")
    pair_table.add_column("Escalate", justify="right")
    pair_table.add_column("Robots", justify="right")
    pair_table.add_column("Error", justify="right")
    pair_table.add_column("À vérif.", justify="right")
    pair_table.add_column("Billable", justify="right")
    pair_table.add_column("Cache Hit / Miss / Out", justify="right")
    pair_table.add_column("% Cache", justify="right")
    pair_table.add_column("Coût USD", justify="right")

    grand_total_cost = 0.0
    for r in summary["by_pair"]:
        hit = int(r["cache_hit_tokens"] or 0)
        miss = int(r["cache_miss_tokens"] or 0)
        comp = int(r["completion_tokens"] or 0)
        pct_cache = f"{(hit / (hit + miss) * 100.0):.1f}%" if (hit + miss) > 0 else "-"
        cost = float(r["search_cost_usd"] or 0.0) + float(r["llm_cost_usd"] or 0.0)
        grand_total_cost += cost
        pair_table.add_row(
            str(r["source"]),
            str(r["llm_provider"]),
            str(r["total_rows"]),
            str(r["ok_count"]),
            str(r["escalate_count"]),
            str(r["blocked_robots_count"]),
            str(r["error_count"]),
            str(r["a_verifier_count"]),
            str(r["billable_calls"]),
            f"{hit:,} / {miss:,} / {comp:,}",
            pct_cache,
            f"${cost:.5f}",
        )

    console.print(pair_table)
    console.print(f"[bold]Coût total estimé cumulé :[/bold] [green]${grand_total_cost:.5f} USD[/green]")
    return 0


# ---------------------------------------------------------------------------
# Construction CLI argparse
# ---------------------------------------------------------------------------


def _add_shared_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-provider", choices=["ollama", "deepseek"], default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--reasoning-effort", choices=["none", "low"], default=None)
    parser.add_argument("--off-peak-only", action="store_true", default=False)
    parser.add_argument("--max-cost-usd", type=float, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Classifieur CLI d'entreprises d'Intelligence Artificielle belges (Ollama / DeepSeek / Brave).",
    )
    parser.add_argument("--db", default=None, help="Chemin vers la base SQLite (défaut: state.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    # preflight
    p_pre = sub.add_parser("preflight", help="Vérifie les fournisseurs LLM et les clés API disponibles.")
    p_pre.add_argument("--llm-provider", choices=["ollama", "deepseek", "all"], default=None)
    p_pre.add_argument("--llm-model", default=None)

    # pass1
    p_p1 = sub.add_parser("pass1", help="Passe 1 : recherche Brave ou DeepSeek Search + classification LLM.")
    p_p1.add_argument("--input", default=None, help="CSV d'entrée à importer avant exécution")
    p_p1.add_argument("--search-provider", choices=["brave", "deepseek"], default=None)
    p_p1.add_argument("--query-mode", choices=["neutral", "keywords"], default=None)
    p_p1.add_argument("--limit", type=int, default=None)
    p_p1.add_argument("--sample", action="store_true", default=False)
    p_p1.add_argument("--seed", type=int, default=42)
    p_p1.add_argument("--force", action="store_true", default=False)
    p_p1.add_argument("--discover-urls", action="store_true", default=False)
    _add_shared_llm_args(p_p1)

    # pass2
    p_p2 = sub.add_parser("pass2", help="Passe 2 : collecte directe (local / deepseek / hybrid) sur cas escaladés.")
    p_p2.add_argument("--input", default=None)
    p_p2.add_argument("--fetch-mode", choices=["local", "deepseek", "hybrid"], default=None)
    p_p2.add_argument("--limit", type=int, default=None)
    p_p2.add_argument("--force", action="store_true", default=False)
    _add_shared_llm_args(p_p2)

    # run
    p_run = sub.add_parser("run", help="Exécute Passe 1 puis Passe 2 en chaîne.")
    p_run.add_argument("--input", default=None)
    p_run.add_argument("--search-provider", choices=["brave", "deepseek"], default=None)
    p_run.add_argument("--fetch-mode", choices=["local", "deepseek", "hybrid"], default=None)
    p_run.add_argument("--query-mode", choices=["neutral", "keywords"], default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--sample", action="store_true", default=False)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--force", action="store_true", default=False)
    p_run.add_argument("--discover-urls", action="store_true", default=False)
    _add_shared_llm_args(p_run)

    # compare-search
    p_cmp = sub.add_parser("compare-search", help="Compare Brave vs DeepSeek Search sur un échantillon reproductible.")
    p_cmp.add_argument("--input", default=None)
    p_cmp.add_argument("--limit", type=int, default=20)
    p_cmp.add_argument("--tld", default="all", help="Filtre TLD optionnel (défaut: all ; ex: .be)")
    p_cmp.add_argument("--query-mode", choices=["neutral", "keywords"], default=None)
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--with-fetch", action="store_true", default=False)
    p_cmp.add_argument("--no-llm", action="store_true", default=False)
    p_cmp.add_argument("--force", action="store_true", default=False)
    p_cmp.add_argument("--output", default="compare_search_report.csv")
    _add_shared_llm_args(p_cmp)

    # eval
    p_ev = sub.add_parser("eval", help="Évalue les prédictions face à un CSV labellisé (`bce,label`).")
    p_ev.add_argument("--labels", required=True, help="Fichier CSV labellisé (colonnes bce,label)")
    p_ev.add_argument("--input", default=None)
    p_ev.add_argument("--search-provider", choices=["brave", "deepseek"], default=None)
    p_ev.add_argument("--fetch-mode", choices=["local", "deepseek", "hybrid"], default=None)
    p_ev.add_argument("--query-mode", choices=["neutral", "keywords"], default=None)
    p_ev.add_argument("--force", action="store_true", default=False)
    p_ev.add_argument("--output", default="eval_errors.csv")
    _add_shared_llm_args(p_ev)

    # stats
    sub.add_parser("stats", help="Affiche les statistiques, tokens, appels facturables et coûts cumulés.")

    # export
    p_exp = sub.add_parser("export", help="Exporte le CSV final avec colonnes d'origine intactes et règles de priorité.")
    p_exp.add_argument("--output", default="output_classified.csv")
    p_exp.add_argument("--prefer-search-provider", choices=["brave", "deepseek"], default=None)
    p_exp.add_argument("--prefer-llm-provider", choices=["ollama", "deepseek"], default=None)

    return parser


def _maybe_import_csv(db: StateDB, config: AppConfig, input_path: str | None) -> None:
    if not input_path:
        return
    stats = db.import_csv(input_path, config)
    console.print(
        f"[cyan]Import CSV ({Path(input_path).name}) :[/cyan] {stats['total']} lignes "
        f"(insérées={stats['inserted']}, maj={stats['updated']}, "
        f"no_url={stats['no_url']}, anomalies_bce={stats['bce_anomalies']})"
    )


async def _async_main(args: argparse.Namespace) -> int:
    config = _apply_cli_overrides(load_config(), args)

    if args.command == "preflight":
        return await cmd_preflight(config, args)

    with StateDB(config.state_db_path, store_source_text=config.store_source_text) as db:
        if args.command == "stats":
            return cmd_stats(db)

        if args.command == "export":
            pref_search = args.prefer_search_provider or config.search_provider
            pref_llm = args.prefer_llm_provider or config.llm_provider
            count = db.export_csv(
                args.output,
                prefer_search_provider=pref_search,
                prefer_llm_provider=pref_llm,
            )
            console.print(
                f"[green]Export terminé ({count} entreprises) :[/green] {args.output} "
                f"(priorité search={pref_search}, llm={pref_llm})"
            )
            return 0

        _maybe_import_csv(db, config, getattr(args, "input", None))

        if args.command == "pass1":
            await run_pass1_pipeline(
                config=config,
                db=db,
                search_provider=config.search_provider,
                query_mode=config.search_query_mode,
                llm_provider=config.llm_provider,
                llm_model=args.llm_model,
                limit=args.limit,
                sample=args.sample,
                seed=args.seed,
                force=args.force,
                discover_urls=args.discover_urls,
            )
            return 0

        if args.command == "pass2":
            await run_pass2_pipeline(
                config=config,
                db=db,
                fetch_mode=config.fetch_mode,
                llm_provider=config.llm_provider,
                llm_model=args.llm_model,
                limit=args.limit,
                force=args.force,
            )
            return 0

        if args.command == "run":
            budget = BudgetTracker(max_cost_usd=config.max_session_cost_usd)
            await run_pass1_pipeline(
                config=config,
                db=db,
                search_provider=config.search_provider,
                query_mode=config.search_query_mode,
                llm_provider=config.llm_provider,
                llm_model=args.llm_model,
                limit=args.limit,
                sample=args.sample,
                seed=args.seed,
                force=args.force,
                discover_urls=args.discover_urls,
                budget=budget,
            )
            await run_pass2_pipeline(
                config=config,
                db=db,
                fetch_mode=config.fetch_mode,
                llm_provider=config.llm_provider,
                llm_model=args.llm_model,
                limit=args.limit,
                force=args.force,
                budget=budget,
            )
            return 0

        if args.command == "compare-search":
            await run_compare_search(
                config=config,
                db=db,
                console=console,
                limit=args.limit,
                tld=args.tld,
                query_mode=args.query_mode or config.search_query_mode,
                seed=args.seed,
                with_fetch=args.with_fetch,
                no_llm=args.no_llm,
                output_csv=args.output,
                llm_provider=config.llm_provider,
                llm_model=args.llm_model,
                reasoning_effort=config.reasoning_effort,
                off_peak_only=config.off_peak_only,
                max_cost_usd=config.max_session_cost_usd,
                force=args.force,
            )
            return 0

        if args.command == "eval":
            labels = load_labels_csv(args.labels)
            labeled_companies = db.get_companies_by_bce_set(set(labels.keys()))
            target_ids = {c["id"] for c in labeled_companies}
            if target_ids:
                budget = BudgetTracker(max_cost_usd=config.max_session_cost_usd)
                await run_pass1_pipeline(
                    config=config,
                    db=db,
                    search_provider=config.search_provider,
                    query_mode=config.search_query_mode,
                    llm_provider=config.llm_provider,
                    llm_model=args.llm_model,
                    force=args.force,
                    company_ids_filter=target_ids,
                    budget=budget,
                )
                await run_pass2_pipeline(
                    config=config,
                    db=db,
                    fetch_mode=config.fetch_mode,
                    llm_provider=config.llm_provider,
                    llm_model=args.llm_model,
                    force=args.force,
                    company_ids_filter=target_ids,
                    budget=budget,
                )
            evaluate_from_db(
                db=db,
                labels_path=args.labels,
                console=console,
                prefer_search_provider=config.search_provider,
                prefer_llm_provider=config.llm_provider,
                errors_output_path=args.output,
            )
            return 0

    return 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_async_main(args))
    except (AuthOrQuotaError, BudgetExceededError, OffPeakViolationError, ModelNotFoundError) as exc:
        console.print(f"[bold red]Erreur fatale :[/bold red] {exc}")
        return 2
    except KeyboardInterrupt:
        console.print("\n[yellow]Interruption clavier reçue.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())

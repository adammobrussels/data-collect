"""Commande `eval` : évaluation contre un jeu labellisé (vue tranchée + couverture & vue conservatrice)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from db import StateDB, select_best_result
from utils import normalize_bce, verdict_to_est_ia


def load_labels_csv(labels_path: str | Path) -> dict[str, int]:
    """Lit `labeled.csv` (`bce,label` avec `1`=IA, `0`=non-IA) et normalise `bce` comme `bce_clean`."""
    path = Path(labels_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier de labels introuvable : {path}")

    labels: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "bce" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise ValueError("`labeled.csv` doit contenir les colonnes `bce` et `label`.")
        for row in reader:
            bce_clean, anomaly = normalize_bce(row.get("bce"))
            if anomaly or not bce_clean:
                continue
            raw_label = str(row.get("label") or "").strip()
            if raw_label not in {"0", "1"}:
                raise ValueError(f"Label invalide {raw_label!r} pour BCE {bce_clean} (attendu: 0 ou 1).")
            labels[bce_clean] = int(raw_label)
    return labels


def _prf1(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total": tp + fp + tn + fn,
    }


def compute_eval_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule les deux vues demandées à partir d'une liste `{bce_clean, label, verdict, ...}`.

    1. **Vue sur cas tranchés** (`verdict != 'incertain'` et non vide) + taux de couverture (`%` non-`incertain`).
    2. **Vue conservatrice** (`incertain` ou manquant compté comme `0`).
    """
    total = len(records)
    decided_tp = decided_fp = decided_tn = decided_fn = 0
    cons_tp = cons_fp = cons_tn = cons_fn = 0

    verdict_dist: Counter[str] = Counter()
    source_dist: Counter[str] = Counter()
    provider_dist: Counter[str] = Counter()
    errors_and_uncertain: list[dict[str, Any]] = []

    decided_count = 0
    total_cost = 0.0
    total_hit = 0
    total_miss = 0

    for rec in records:
        true_y = int(rec["label"])
        verdict = rec.get("verdict") or ""
        source = rec.get("source") or "none"
        llm_prov = rec.get("llm_provider") or "none"

        verdict_dist[verdict or "non_classifie"] += 1
        source_dist[source] += 1
        provider_dist[llm_prov] += 1

        total_cost += float(rec.get("estimated_search_cost_usd") or 0.0) + float(
            rec.get("estimated_llm_cost_usd") or 0.0
        )
        total_hit += int(rec.get("prompt_cache_hit_tokens") or 0)
        total_miss += int(rec.get("prompt_cache_miss_tokens") or 0)

        est = verdict_to_est_ia(verdict)
        is_decided = verdict in {"certain_oui", "probable_oui", "probable_non", "certain_non"}

        if is_decided:
            decided_count += 1
            pred_y = 1 if est == "true" else 0
            if pred_y == 1 and true_y == 1:
                decided_tp += 1
            elif pred_y == 1 and true_y == 0:
                decided_fp += 1
            elif pred_y == 0 and true_y == 0:
                decided_tn += 1
            else:
                decided_fn += 1

            # Vue conservatrice : identique sur les cas tranchés
            if pred_y == 1 and true_y == 1:
                cons_tp += 1
            elif pred_y == 1 and true_y == 0:
                cons_fp += 1
            elif pred_y == 0 and true_y == 0:
                cons_tn += 1
            else:
                cons_fn += 1

            if pred_y != true_y:
                errors_and_uncertain.append({**rec, "error_type": "FP" if pred_y == 1 else "FN"})
        else:
            # Vue conservatrice : incertain / non classifié compté comme 0
            if true_y == 0:
                cons_tn += 1
            else:
                cons_fn += 1
            errors_and_uncertain.append(
                {**rec, "error_type": "incertain" if verdict == "incertain" else "non_classifie"}
            )

    coverage_pct = (decided_count / total * 100.0) if total > 0 else 0.0
    total_prompt = total_hit + total_miss
    cache_hit_pct = (total_hit / total_prompt * 100.0) if total_prompt > 0 else None

    decided_stats = _prf1(decided_tp, decided_fp, decided_tn, decided_fn)
    decided_stats["coverage_pct"] = coverage_pct
    decided_stats["decided_count"] = decided_count
    decided_stats["total_labeled"] = total

    conservative_stats = _prf1(cons_tp, cons_fp, cons_tn, cons_fn)

    return {
        "total_labeled": total,
        "decided_view": decided_stats,
        "conservative_view": conservative_stats,
        "verdict_distribution": dict(verdict_dist),
        "source_distribution": dict(source_dist),
        "llm_provider_distribution": dict(provider_dist),
        "estimated_cost_usd": round(total_cost, 6),
        "cache_hit_rate_pct": cache_hit_pct,
        "errors_and_uncertain": errors_and_uncertain,
    }


def evaluate_from_db(
    *,
    db: StateDB,
    labels_path: str | Path,
    console: Console,
    prefer_search_provider: str = "brave",
    prefer_llm_provider: str = "deepseek",
    errors_output_path: str | Path = "eval_errors.csv",
) -> dict[str, Any]:
    """Évalue les résultats en base face à `labeled.csv`, affiche les tableaux `rich` et exporte `eval_errors.csv`."""
    labels = load_labels_csv(labels_path)
    companies = db.get_companies_by_bce_set(set(labels.keys()))
    by_bce = {c["bce_clean"]: c for c in companies if c.get("bce_clean")}

    records: list[dict[str, Any]] = []
    for bce_clean, label in labels.items():
        comp = by_bce.get(bce_clean)
        if comp is None:
            records.append(
                {
                    "bce_clean": bce_clean,
                    "nom": "",
                    "domain_clean": "",
                    "label": label,
                    "verdict": "",
                    "categorie": "",
                    "justification": "",
                    "source": "absent_db",
                    "llm_provider": "none",
                    "statut": "missing",
                    "raison_erreur": "company_not_in_db",
                    "estimated_search_cost_usd": 0.0,
                    "estimated_llm_cost_usd": 0.0,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 0,
                }
            )
            continue

        all_res = db.get_results_for_company(comp["id"])
        best = select_best_result(
            all_res,
            prefer_search_provider=prefer_search_provider,
            prefer_llm_provider=prefer_llm_provider,
        )
        # Somme des coûts sur tous les résultats de cette entreprise pour le coût estimé du run
        sum_search_cost = sum(float(r.get("estimated_search_cost_usd") or 0.0) for r in all_res)
        sum_llm_cost = sum(float(r.get("estimated_llm_cost_usd") or 0.0) for r in all_res)
        sum_hit = sum(int(r.get("prompt_cache_hit_tokens") or 0) for r in all_res)
        sum_miss = sum(int(r.get("prompt_cache_miss_tokens") or 0) for r in all_res)

        records.append(
            {
                "bce_clean": bce_clean,
                "nom": comp["nom"],
                "domain_clean": comp.get("domain_clean") or "",
                "label": label,
                "verdict": (best.get("verdict") or "") if best else "",
                "categorie": (best.get("categorie") or "") if best else "",
                "justification": (best.get("justification") or "") if best else "",
                "source": (best.get("source") or "none") if best else "none",
                "llm_provider": (best.get("llm_provider") or "none") if best else "none",
                "statut": (best.get("statut") or comp["global_status"]) if best else comp["global_status"],
                "raison_erreur": (best.get("raison_erreur") or "") if best else "",
                "estimated_search_cost_usd": sum_search_cost,
                "estimated_llm_cost_usd": sum_llm_cost,
                "prompt_cache_hit_tokens": sum_hit,
                "prompt_cache_miss_tokens": sum_miss,
            }
        )

    metrics = compute_eval_metrics(records)

    # 1 & 2. Tableau comparatif Vue tranchée vs Vue conservatrice
    dv = metrics["decided_view"]
    cv = metrics["conservative_view"]
    table = Table(title=f"Évaluation sur {metrics['total_labeled']} entreprises labellisées")
    table.add_column("Métrique", style="bold")
    table.add_column("Vue tranchée (verdict != incertain)", justify="right")
    table.add_column("Vue conservatrice (incertain -> 0)", justify="right")

    table.add_row(
        "Couverture",
        f"{dv['coverage_pct']:.1f}% ({dv['decided_count']}/{dv['total_labeled']})",
        f"100.0% ({cv['total']}/{metrics['total_labeled']})",
    )
    table.add_row("Précision", f"{dv['precision']:.3f}", f"{cv['precision']:.3f}")
    table.add_row("Rappel", f"{dv['recall']:.3f}", f"{cv['recall']:.3f}")
    table.add_row("F1-score", f"{dv['f1']:.3f}", f"{cv['f1']:.3f}")
    table.add_row(
        "Matrice (TP / FP / TN / FN)",
        f"{dv['tp']} / {dv['fp']} / {dv['tn']} / {dv['fn']}",
        f"{cv['tp']} / {cv['fp']} / {cv['tn']} / {cv['fn']}",
    )
    console.print(table)

    # 3. Répartitions
    dist_table = Table(title="Répartitions (verdict, source, llm_provider) & coût")
    dist_table.add_column("Axe", style="bold")
    dist_table.add_column("Détail")
    dist_table.add_row("Par verdict", ", ".join(f"{k}: {v}" for k, v in sorted(metrics["verdict_distribution"].items())))
    dist_table.add_row("Par source", ", ".join(f"{k}: {v}" for k, v in sorted(metrics["source_distribution"].items())))
    dist_table.add_row(
        "Par llm_provider",
        ", ".join(f"{k}: {v}" for k, v in sorted(metrics["llm_provider_distribution"].items())),
    )
    dist_table.add_row("Coût total estimé (USD)", f"${metrics['estimated_cost_usd']:.5f}")
    if metrics["cache_hit_rate_pct"] is not None:
        dist_table.add_row("Taux cache hit DeepSeek", f"{metrics['cache_hit_rate_pct']:.1f}%")
    console.print(dist_table)

    # 4. Export eval_errors.csv
    err_path = Path(errors_output_path)
    err_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "bce_clean",
        "nom",
        "domain_clean",
        "label",
        "error_type",
        "verdict",
        "categorie",
        "source",
        "llm_provider",
        "statut",
        "raison_erreur",
        "justification",
    ]
    with err_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for err_row in metrics["errors_and_uncertain"]:
            writer.writerow(err_row)

    console.print(
        f"[green]Erreurs et cas incertains exportés ({len(metrics['errors_and_uncertain'])} lignes) :[/green] {err_path}"
    )
    return metrics

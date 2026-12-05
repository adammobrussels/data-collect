"""Clients LLM interchangeables (Ollama local & DeepSeek API via httpx) et schéma Pydantic strict."""

from __future__ import annotations

import abc
import asyncio
import json
import logging
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential_jitter

from config import (
    DEEPSEEK_BALANCE_ENDPOINT,
    DEEPSEEK_CHAT_ENDPOINT,
    DEPRECATED_DEEPSEEK_MODELS,
    AppConfig,
)
from prompts import build_classification_messages
from utils import (
    AuthOrQuotaError,
    BudgetTracker,
    ModelNotFoundError,
    RecoverableLLMError,
    compute_deepseek_llm_cost,
    is_deepseek_peak_hour,
)

logger = logging.getLogger(__name__)

VerdictLiteral = Literal[
    "certain_oui",
    "probable_oui",
    "incertain",
    "probable_non",
    "certain_non",
]
CategorieLiteral = Literal[
    "Editeur SaaS IA",
    "Conseil/Integration IA",
    "DeepTech/R&D",
    "Infrastructure/MLOps",
    "Non-IA",
]
LangueSiteLiteral = Literal["fr", "nl", "en", "autre"]


class ClassificationOutput(BaseModel):
    """Schéma JSON strict retourné par le LLM."""

    model_config = ConfigDict(extra="forbid")

    verdict: VerdictLiteral
    categorie: CategorieLiteral
    langue_site: LangueSiteLiteral
    indices: list[str] = Field(default_factory=list, max_length=3)
    justification: str = Field(min_length=1)


@dataclass
class LLMCallResult:
    """Résultat complet d'un appel de classification LLM (succès ou erreur)."""

    output: ClassificationOutput | None
    duration_ms: int
    model_name: str
    llm_provider: str
    statut: str  # "ok" | "error"
    raison_erreur: str | None = None
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    estimated_llm_cost_usd: float = 0.0
    is_peak_hour: bool | None = None


class _TransientHTTPError(RuntimeError):
    """Erreur HTTP transitoire éligible aux retries tenacity."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class LLMClient(abc.ABC):
    """Interface commune des fournisseurs LLM."""

    provider_name: str
    model_name: str

    @abc.abstractmethod
    async def classify(self, company_name: str, domain: str, site_text: str) -> LLMCallResult:
        """Classifie une entreprise à partir de son nom, domaine et texte public."""

    @abc.abstractmethod
    async def close(self) -> None:
        """Libère les ressources HTTP."""


# ---------------------------------------------------------------------------
# Option A : Ollama local
# ---------------------------------------------------------------------------


class OllamaClient(LLMClient):
    """Client Ollama asynchrone via `httpx` avec Structured Outputs Pydantic."""

    provider_name = "ollama"

    def __init__(
        self,
        config: AppConfig,
        model: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.ollama_url.rstrip("/")
        self.model_name = (model or config.ollama_model).strip()
        self.num_ctx = config.ollama_num_ctx
        self.keep_alive = config.ollama_keep_alive
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))
        self._schema = ClassificationOutput.model_json_schema()

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "messages": messages,
            "format": self._schema,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_ctx": self.num_ctx,
                "presence_penalty": 0,
            },
            "keep_alive": self.keep_alive,
        }

    async def check_model_installed(self) -> list[str]:
        resp = await self._client.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]
        if self.model_name not in models:
            raise ModelNotFoundError(
                f"Modèle Ollama '{self.model_name}' introuvable localement. "
                f"Modèles disponibles : {models or 'aucun'}. "
                f"Exécutez `ollama pull {self.model_name}` ou utilisez `--llm-model`."
            )
        return models

    async def classify(self, company_name: str, domain: str, site_text: str) -> LLMCallResult:
        messages = build_classification_messages(company_name, domain, site_text)
        payload = self.build_payload(messages)
        start = time.perf_counter()
        last_error = "unknown_error"

        # 1 tentative initiale + 1 retry en cas de JSON invalide ou schéma non conforme
        for attempt in range(2):
            try:
                resp = await self._client.post(f"{self.base_url}/api/chat", json=payload)
                if resp.status_code == 404:
                    raise ModelNotFoundError(
                        f"Modèle Ollama '{self.model_name}' inexistant (HTTP 404). "
                        "Vérifiez le tag exact dans `ollama list`."
                    )
                resp.raise_for_status()
                body = resp.json()
                raw_content = (body.get("message") or {}).get("content")
                if not isinstance(raw_content, str) or not raw_content.strip():
                    last_error = "empty_response"
                    if attempt == 0:
                        await asyncio.sleep(0.5)
                        continue
                    break

                parsed = ClassificationOutput.model_validate_json(raw_content)
                duration_ms = int((time.perf_counter() - start) * 1000)
                return LLMCallResult(
                    output=parsed,
                    duration_ms=duration_ms,
                    model_name=self.model_name,
                    llm_provider=self.provider_name,
                    statut="ok",
                )
            except ModelNotFoundError:
                raise
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = f"schema_validation_error: {exc}"
                logger.warning(
                    "Ollama JSON/schéma invalide (tentative %d/2) pour %s : %s",
                    attempt + 1,
                    domain,
                    exc,
                )
                if attempt == 0:
                    await asyncio.sleep(0.5)
                    continue
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                last_error = f"ollama_http_error: {exc}"
                logger.warning(
                    "Erreur HTTP Ollama (tentative %d/2) pour %s : %s",
                    attempt + 1,
                    domain,
                    exc,
                )
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue

        duration_ms = int((time.perf_counter() - start) * 1000)
        return LLMCallResult(
            output=None,
            duration_ms=duration_ms,
            model_name=self.model_name,
            llm_provider=self.provider_name,
            statut="error",
            raison_erreur=last_error,
        )

    async def preflight(self) -> dict[str, Any]:
        """Exécute la batterie de vérifications Ollama au démarrage."""
        info: dict[str, Any] = {
            "provider": "ollama",
            "url": self.base_url,
            "model": self.model_name,
            "ok": False,
            "warnings": [],
        }

        # 1. /api/version
        ver_resp = await self._client.get(f"{self.base_url}/api/version")
        ver_resp.raise_for_status()
        info["version"] = ver_resp.json().get("version", "inconnue")

        # 2. /api/tags
        models = await self.check_model_installed()
        info["installed_models_count"] = len(models)

        # 3. Test réel de sortie structurée avec think: false + format Pydantic complet
        sample_messages = build_classification_messages(
            "DataVision SRL",
            "datavision.be",
            "DataVision SRL développe des modèles de machine learning et de vision par ordinateur "
            "vendus en SaaS pour l'inspection industrielle en Belgique.",
        )
        test_payload = self.build_payload(sample_messages)
        chat_resp = await self._client.post(f"{self.base_url}/api/chat", json=test_payload)
        chat_resp.raise_for_status()
        chat_data = chat_resp.json()
        raw_content = (chat_data.get("message") or {}).get("content", "")
        try:
            validated = ClassificationOutput.model_validate_json(raw_content)
        except Exception as exc:
            raise RuntimeError(
                f"Échec du test de sortie structurée Ollama (think:false + format) pour '{self.model_name}'. "
                f"Régression probable sur ce tag/version Ollama. Réponse brute={raw_content!r} | Erreur={exc}"
            ) from exc

        info["sample_verdict"] = validated.verdict
        info["sample_categorie"] = validated.categorie

        # 4. /api/ps : vérification VRAM (size_vram vs size)
        ps_resp = await self._client.get(f"{self.base_url}/api/ps")
        ps_resp.raise_for_status()
        ps_models = ps_resp.json().get("models", [])
        loaded = next(
            (m for m in ps_models if m.get("name") == self.model_name or m.get("model") == self.model_name),
            ps_models[0] if ps_models else None,
        )
        if loaded:
            size_total = int(loaded.get("size") or 0)
            size_vram = int(loaded.get("size_vram") or 0)
            info["size_bytes"] = size_total
            info["size_vram_bytes"] = size_vram
            if size_total > 0 and size_vram < size_total:
                pct = (size_vram / size_total) * 100.0
                info["warnings"].append(
                    f"Débordement VRAM détecté ({size_vram / 1e9:.2f} Go VRAM / {size_total / 1e9:.2f} Go total, "
                    f"{pct:.1f}% sur GPU). Réduisez `OLLAMA_NUM_CTX` ou passez sur `{self.config.ollama_fallback_model}`."
                )

        # 5. nvidia-smi si disponible
        info["nvidia_smi"] = query_nvidia_smi()
        info["ok"] = True
        return info


def query_nvidia_smi() -> str | None:
    """Interroge `nvidia-smi` pour afficher la VRAM utilisée / totale si disponible."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return None


# ---------------------------------------------------------------------------
# Option B : DeepSeek Chat Completions API
# ---------------------------------------------------------------------------

_DEEPSEEK_RETRYABLE_STATUS = frozenset({408, 429, 500, 503, 504})
_DEEPSEEK_FATAL_STATUS = frozenset({401, 402})
_DEEPSEEK_NON_RETRYABLE_STATUS = frozenset({400, 413, 422})


class DeepSeekClient(LLMClient):
    """Client DeepSeek Chat Completions asynchrone via `httpx` (sans SDK openai)."""

    provider_name = "deepseek"

    def __init__(
        self,
        config: AppConfig,
        model: str | None = None,
        reasoning_effort: str | None = None,
        budget_tracker: BudgetTracker | None = None,
        client: httpx.AsyncClient | None = None,
        endpoint: str = DEEPSEEK_CHAT_ENDPOINT,
        retry_delay_seconds: float = 0.5,
    ) -> None:
        self.config = config
        self.api_key = config.deepseek_api_key
        chosen_model = (model or config.deepseek_model).strip()
        if chosen_model in DEPRECATED_DEEPSEEK_MODELS:
            raise ValueError(
                f"Modèle DeepSeek interdit (ancien alias retiré) : '{chosen_model}'. "
                "Utilisez 'deepseek-flash' ou 'deepseek-v4-pro'."
            )
        self.model_name = chosen_model
        self.reasoning_effort = (reasoning_effort or config.reasoning_effort or "none").strip().lower()
        if self.reasoning_effort not in {"none", "low"}:
            raise ValueError(f"reasoning_effort invalide : {self.reasoning_effort!r} (attendu: none|low)")
        self.budget_tracker = budget_tracker
        self.endpoint = endpoint
        self.retry_delay_seconds = retry_delay_seconds
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_payload(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        """Construit le payload DeepSeek selon le mode (non-thinking par défaut vs reasoning_effort=low)."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "stream": False,
        }
        if self.reasoning_effort == "low":
            # En mode thinking low : omettre "thinking" (qui serait prioritaire) et omettre "temperature"
            payload["reasoning_effort"] = "low"
            payload["max_tokens"] = 2048
        else:
            # Mode non-thinking par défaut
            payload["thinking"] = {"type": "disabled"}
            payload["temperature"] = 0
            payload["max_tokens"] = 1024
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _post_with_http_retries(self, payload: dict[str, Any]) -> httpx.Response:
        """Exécute le POST HTTP avec retries tenacity uniquement sur 408/429/500/503/504 et erreurs réseau."""
        if not self.api_key:
            raise AuthOrQuotaError("DEEPSEEK_API_KEY manquante.")

        async for attempt in AsyncRetrying(
            reraise=True,
            stop=stop_after_attempt(4),
            wait=wait_exponential_jitter(initial=1.0, max=20.0, jitter=1.0),
            retry=retry_if_exception_type((_TransientHTTPError, httpx.TimeoutException, httpx.TransportError)),
        ):
            with attempt:
                resp = await self._client.post(self.endpoint, headers=self._headers(), json=payload)
                status = resp.status_code

                if status in _DEEPSEEK_FATAL_STATUS:
                    msg = _extract_api_error_message(resp)
                    label = "Clé API DeepSeek invalide (401)" if status == 401 else "Solde DeepSeek insuffisant (402)"
                    raise AuthOrQuotaError(f"{label} : {msg}")

                if status in _DEEPSEEK_RETRYABLE_STATUS:
                    msg = _extract_api_error_message(resp)
                    raise _TransientHTTPError(status, msg)

                return resp

        raise RuntimeError("Unreachable retry loop end")

    async def classify(self, company_name: str, domain: str, site_text: str) -> LLMCallResult:
        if self.budget_tracker is not None:
            self.budget_tracker.check_before_call()

        messages = build_classification_messages(company_name, domain, site_text)
        payload = self.build_payload(messages)
        start = time.perf_counter()

        total_hit = 0
        total_miss = 0
        total_comp = 0
        total_cost = 0.0
        last_peak: bool | None = None
        last_error = "unknown_error"

        # 1 tentative initiale + jusqu'à 2 retries sur réponse vide/U+0020, troncature ou échec JSON/Pydantic
        max_content_attempts = 3
        for attempt in range(max_content_attempts):
            if self.budget_tracker is not None:
                self.budget_tracker.check_before_call()

            try:
                resp = await self._post_with_http_retries(payload)
            except AuthOrQuotaError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, _TransientHTTPError) as exc:
                duration_ms = int((time.perf_counter() - start) * 1000)
                return LLMCallResult(
                    output=None,
                    duration_ms=duration_ms,
                    model_name=self.model_name,
                    llm_provider=self.provider_name,
                    statut="error",
                    raison_erreur=f"transient_http_exhausted: {exc}",
                    prompt_cache_hit_tokens=total_hit,
                    prompt_cache_miss_tokens=total_miss,
                    completion_tokens=total_comp,
                    estimated_llm_cost_usd=round(total_cost, 8),
                    is_peak_hour=last_peak,
                )

            if resp.status_code in _DEEPSEEK_NON_RETRYABLE_STATUS or resp.status_code >= 400:
                msg = _extract_api_error_message(resp)
                duration_ms = int((time.perf_counter() - start) * 1000)
                return LLMCallResult(
                    output=None,
                    duration_ms=duration_ms,
                    model_name=self.model_name,
                    llm_provider=self.provider_name,
                    statut="error",
                    raison_erreur=f"http_{resp.status_code}: {msg}",
                    prompt_cache_hit_tokens=total_hit,
                    prompt_cache_miss_tokens=total_miss,
                    completion_tokens=total_comp,
                    estimated_llm_cost_usd=round(total_cost, 8),
                    is_peak_hour=last_peak,
                )

            body = resp.json()
            usage = body.get("usage") or {}
            hit_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
            miss_tokens = int(usage.get("prompt_cache_miss_tokens") or 0)
            comp_tokens = int(usage.get("completion_tokens") or 0)

            is_peak = is_deepseek_peak_hour()
            last_peak = is_peak
            call_cost = compute_deepseek_llm_cost(
                model=self.model_name,
                cache_hit_tokens=hit_tokens,
                cache_miss_tokens=miss_tokens,
                completion_tokens=comp_tokens,
                is_peak=is_peak,
                pricing_table=self.config.deepseek_pricing,
            )
            total_hit += hit_tokens
            total_miss += miss_tokens
            total_comp += comp_tokens
            total_cost += call_cost

            if self.budget_tracker is not None:
                await self.budget_tracker.add(llm=call_cost)

            try:
                parsed = self._parse_and_validate_response(body)
                duration_ms = int((time.perf_counter() - start) * 1000)
                return LLMCallResult(
                    output=parsed,
                    duration_ms=duration_ms,
                    model_name=self.model_name,
                    llm_provider=self.provider_name,
                    statut="ok",
                    prompt_cache_hit_tokens=total_hit,
                    prompt_cache_miss_tokens=total_miss,
                    completion_tokens=total_comp,
                    estimated_llm_cost_usd=round(total_cost, 8),
                    is_peak_hour=last_peak,
                )
            except RecoverableLLMError as exc:
                last_error = str(exc)
                logger.warning(
                    "DeepSeek réponse récupérable (tentative %d/%d) pour %s : %s",
                    attempt + 1,
                    max_content_attempts,
                    domain,
                    exc,
                )
                if attempt + 1 < max_content_attempts and self.retry_delay_seconds > 0:
                    await asyncio.sleep(self.retry_delay_seconds)

        duration_ms = int((time.perf_counter() - start) * 1000)
        return LLMCallResult(
            output=None,
            duration_ms=duration_ms,
            model_name=self.model_name,
            llm_provider=self.provider_name,
            statut="error",
            raison_erreur=last_error,
            prompt_cache_hit_tokens=total_hit,
            prompt_cache_miss_tokens=total_miss,
            completion_tokens=total_comp,
            estimated_llm_cost_usd=round(total_cost, 8),
            is_peak_hour=last_peak,
        )

    @staticmethod
    def _parse_and_validate_response(body: dict[str, Any]) -> ClassificationOutput:
        choices = body.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RecoverableLLMError("empty_whitespace_response", "choices vide")

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        content = message.get("content")

        if finish_reason == "length":
            raise RecoverableLLMError("truncated_json", "finish_reason == 'length'")

        if content is None or not isinstance(content, str) or not content.strip():
            raise RecoverableLLMError(
                "empty_whitespace_response",
                f"content vide ou espaces U+0020 (finish_reason={finish_reason!r})",
            )

        try:
            raw_obj = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RecoverableLLMError("schema_validation_error", f"json.loads: {exc}") from exc

        try:
            return ClassificationOutput.model_validate(raw_obj)
        except ValidationError as exc:
            raise RecoverableLLMError("schema_validation_error", str(exc)) from exc

    async def get_balance(self) -> dict[str, Any]:
        """Interroge `GET /user/balance` (appel gratuit)."""
        if not self.api_key:
            raise AuthOrQuotaError("DEEPSEEK_API_KEY manquante.")
        resp = await self._client.get(
            DEEPSEEK_BALANCE_ENDPOINT,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        if resp.status_code in {401, 402}:
            raise AuthOrQuotaError(f"Erreur balance DeepSeek HTTP {resp.status_code}: {_extract_api_error_message(resp)}")
        resp.raise_for_status()
        return resp.json()

    async def preflight(self, test_chat: bool = True) -> dict[str, Any]:
        """Vérifie le solde, la plage horaire UTC et (si demandé) un court appel JSON non-thinking."""
        is_peak = is_deepseek_peak_hour()
        info: dict[str, Any] = {
            "provider": "deepseek",
            "model": self.model_name,
            "is_peak_hour": is_peak,
            "tariff_period": "heures pleines (x2)" if is_peak else "heures creuses (-50 %)",
            "ok": False,
        }

        balance_data = await self.get_balance()
        info["balance"] = balance_data

        if test_chat:
            sample_messages = build_classification_messages(
                "DataVision SRL",
                "datavision.be",
                "DataVision SRL commercialise une plateforme SaaS de machine learning pour l'industrie belge.",
            )
            # Toujours tester en mode non-thinking strict pour le preflight
            test_payload = {
                "model": self.model_name,
                "messages": sample_messages,
                "thinking": {"type": "disabled"},
                "temperature": 0,
                "max_tokens": 1024,
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            resp = await self._post_with_http_retries(test_payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Preflight DeepSeek HTTP {resp.status_code}: {_extract_api_error_message(resp)}")
            body = resp.json()
            choice0 = (body.get("choices") or [{}])[0]
            msg0 = choice0.get("message") or {}
            if msg0.get("reasoning_content"):
                raise RuntimeError(
                    "Preflight DeepSeek : `reasoning_content` non vide malgré `thinking: {type: disabled}` !"
                )
            parsed = self._parse_and_validate_response(body)
            info["sample_verdict"] = parsed.verdict
            info["sample_categorie"] = parsed.categorie
            info["usage"] = body.get("usage") or {}

        info["ok"] = True
        return info


def _extract_api_error_message(resp: httpx.Response) -> str:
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


def create_llm_client(
    config: AppConfig,
    provider: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    budget_tracker: BudgetTracker | None = None,
) -> LLMClient:
    """Fabrique le client LLM demandé (`ollama` ou `deepseek`)."""
    chosen = (provider or config.llm_provider).strip().lower()
    if chosen == "ollama":
        return OllamaClient(config=config, model=model)
    if chosen == "deepseek":
        return DeepSeekClient(
            config=config,
            model=model,
            reasoning_effort=reasoning_effort,
            budget_tracker=budget_tracker,
        )
    raise ValueError(f"Fournisseur LLM non supporté : {chosen!r}")

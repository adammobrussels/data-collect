# Classifieur CLI d'entreprises d'Intelligence Artificielle belges

Application CLI Python asynchrone, robuste et reprenable (SQLite WAL) permettant d'identifier les **véritables entreprises d'Intelligence Artificielle belges** (où l'IA, le machine learning ou la data science est au cœur du produit ou du service commercialisé) à partir d'un fichier CSV contenant au minimum : nom, numéro BCE et URL du site web.

---

## 1. Installation (Ubuntu / Python 3.11+ / 3.14)

### Environnement virtuel Python (`uv` ou `venv`)
```bash
# Avec uv (recommandé)
uv venv --python 3.14 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Ou avec venv standard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Dépendances système (Ollama + Chromium Patchright)
- **Avec Ollama local + DeepSeek API :**
  ```bash
  chmod +x setup_ubuntu.sh
  ./setup_ubuntu.sh
  ```
- **Usage 100 % DeepSeek API (sans Ollama) :**
  ```bash
  ./setup_ubuntu.sh --skip-ollama
  ```

### Configuration `.env`
```bash
cp .env.example .env
# Renseigner BRAVE_API_KEY et/ou DEEPSEEK_API_KEY dans .env
```

---

## 2. Configuration des fournisseurs LLM

### Option A : Ollama (GPU local NVIDIA RTX 4060 — 8 Go VRAM)
- Budget cible : **≤ 7 Go de VRAM**.
- Modèle par défaut : `qwen3.5:9b-q4_K_M` (~6,6 Go incluant le projecteur vision BF16).
- Modèle de repli en cas de débordement VRAM : `qwen3.5:4b-q4_K_M` (~3,3 Go), utilisable via `--llm-model qwen3.5:4b-q4_K_M`.
- `setup_ubuntu.sh` configure automatiquement `/etc/systemd/system/ollama.service.d/override.conf` avec :
  - `OLLAMA_FLASH_ATTENTION=1`
  - `OLLAMA_KV_CACHE_TYPE=q8_0`
  - `OLLAMA_KEEP_ALIVE=30m`
  - `OLLAMA_MAX_LOADED_MODELS=1`
  - `OLLAMA_NUM_PARALLEL=1`
- L'application force `think: false`, `temperature: 0`, `num_ctx: 4096`, `presence_penalty: 0` et `format` (Structured Outputs Pydantic). Concurrence LLM : **1 appel simultané**.

### Option B : DeepSeek API (`deepseek-flash` / `deepseek-v4-pro`)
- Utilise `POST https://api.deepseek.com/chat/completions` directement via `httpx` (sans SDK `openai`).
- **Modèles supportés :** `deepseek-flash` (défaut) et `deepseek-v4-pro` (arbitrage manuel). Les anciens alias retirés (`deepseek-chat`, `deepseek-reasoner`) sont bloqués.
- **Mode non-thinking par défaut :** envoie `"thinking": {"type": "disabled"}`, `"temperature": 0`, `"max_tokens": 1024`, `"response_format": {"type": "json_object"}`.
- **Mode raisonnement léger :** `--reasoning-effort low` omet `"thinking"` et `"temperature"` et passe `max_tokens` à `2048`.
- **Cache KV sur disque :** le prompt système et les 3 exemples few-shot dans `prompts.py` sont strictement identiques octet par octet à chaque appel (aucun texte variable en préfixe), ce qui maximise `prompt_cache_hit_tokens`.
- **Heures pleines vs heures creuses (tarif ×2 en heures pleines) :**
  - **Heures pleines UTC :** lundi au vendredi, `01:00–04:00 UTC` et `06:00–10:00 UTC`.
  - **Équivalent Belgique (hiver, CET = UTC+1) :** `02:00–05:00 CET` et `07:00–11:00 CET` (en été CEST = UTC+2 : `03:00–06:00` et `08:00–12:00`).
  - L'application affiche un avertissement visible au démarrage en heures pleines. Passez `--off-peak-only` pour refuser de démarrer un batch durant ces plages.
- **Garde-fou budgétaire :** `--max-cost-usd 5.0` (ou `MAX_SESSION_COST_USD` dans `.env`) cumule les coûts estimés DeepSeek (LLM + Search + Fetch) et déclenche un arrêt propre avec sauvegarde dès que le plafond est atteint.
- **Tarifs de référence (`config.py`, USD / 1M tokens) :**
  - `deepseek-flash` : off-peak `$0.003` hit / `$0.15` miss / `$0.60` out — peak `$0.006` / `$0.30` / `$1.20`.
  - `deepseek-v4-pro` : off-peak `$0.022` hit / `$0.66` miss / `$1.98` out — peak `$0.044` / `$1.32` / `$3.96`.
  - DeepSeek Search & Fetch : `$0.75 / 1 000` requêtes réussies facturables (tarif fixe, résultats vides non facturés).

---

## 3. Sous-commandes CLI

Options LLM partagées : `[--llm-provider ollama|deepseek] [--llm-model NAME] [--reasoning-effort none|low] [--off-peak-only] [--max-cost-usd FLOAT]`

### Contrôle au démarrage (`preflight`)
```bash
python main.py preflight --llm-provider all
python main.py preflight --llm-provider ollama --llm-model qwen3.5:9b-q4_K_M
python main.py preflight --llm-provider deepseek
```

### Protocole `compare-search` (échantillon reproductible)
Compare **Brave Search** et **DeepSeek Search** sur exactement les mêmes 20 entreprises (tous domaines par défaut `--tld all`, ou filtrage optionnel ex. `--tld .be`, échantillon reproductible via `--seed`) :
```bash
# Couverture brute sans coût LLM (tous les TLD : .be, .com, .ai, etc.)
python main.py compare-search --input entreprises.csv --limit 20 --no-llm

# Comparaison complète avec classification LLM + test Fetch sur les cas escaladés
python main.py compare-search --input entreprises.csv --limit 20 --with-fetch --llm-provider deepseek

# Optionnel : restreindre uniquement aux domaines .be
python main.py compare-search --input entreprises.csv --limit 20 --tld .be
```
Le rapport ligne par ligne est exporté dans `compare_search_report.csv` (UTF-8 avec BOM).

### Passe 1, Passe 2 et exécution complète (`run`)
```bash
# Passe 1 sur un échantillon de 20 entreprises
python main.py pass1 --input entreprises.csv --search-provider brave --query-mode neutral --limit 20 --sample

# Passe 2 sur les entreprises escaladées (mode local : httpx -> patchright, ou deepseek, ou hybrid)
python main.py pass2 --fetch-mode hybrid --llm-provider deepseek

# Pipeline complet reprenable (Passe 1 + Passe 2)
python main.py run --input entreprises.csv --search-provider deepseek --fetch-mode hybrid --llm-provider deepseek --off-peak-only --max-cost-usd 5.0
```

### Évaluation sur un jeu labellisé (`eval`)
`labeled.csv` doit contenir les colonnes `bce,label` (`1` = IA, `0` = non-IA) :
```bash
python main.py eval --labels labeled.csv --input entreprises.csv --search-provider brave --fetch-mode local
```
Affiche la vue sur cas tranchés (`verdict != incertain`, avec taux de couverture), la vue conservatrice (`incertain` = `0`), les répartitions et les coûts, puis exporte les erreurs et cas `incertain` dans `eval_errors.csv`.

### Statistiques et Export
```bash
python main.py stats
python main.py export --output output_classified.csv --prefer-search-provider brave --prefer-llm-provider deepseek
```

---

## 4. Interprétation des verdicts & règles de priorité à l'export

| Verdict LLM | `est_entreprise_ia` | Passe 1 | Passe 2 |
| --- | --- | --- | --- |
| `certain_oui` | `true` | Validé | Validé (`a_verifier = false`) |
| `probable_oui` | `true` | Escaladé vers Passe 2 | Validé (`a_verifier = true`) |
| `incertain` | *(vide)* | Escaladé vers Passe 2 | Validé (`a_verifier = true`) |
| `probable_non` | `false` | Escaladé vers Passe 2 | Validé (`a_verifier = true`) |
| `certain_non` | `false` | Validé | Validé (`a_verifier = false`) |

### Règles de priorité à l'export (`output_classified.csv`, UTF-8 BOM `,`)
1. Toutes les colonnes d'origine du CSV sont préservées intactes dans leur ordre exact (le numéro BCE reste en texte pour ne jamais perdre le zéro initial).
2. Si plusieurs lignes existent dans SQLite (`results`) pour une même entreprise :
   - Les lignes `llm_provider = none` sont ignorées sauf si elles sont seules.
   - Priorité des sources : `patchright` > `deepseek_fetch` > `httpx` > `--prefer-search-provider` > autre moteur de recherche.
   - À source égale : priorité à `--prefer-llm-provider`.

Migration vers autres plateforme
Deux petits rappels utiles pour votre reprise sous WSL
Avant le premier git push : vérifiez avec git status --ignored que .env est bien ignoré.
Dans WSL (Ubuntu) :
Pensez à exécuter patchright install --with-deps chromium dans votre .venv WSL pour que la Passe 2 Chromium fonctionne.
Si vous utilisez Ollama installé côté Windows plutôt que dans WSL, réglez simplement OLLAMA_URL dans .env sur l'IP hôte Windows (ou utilisez --llm-provider deepseek directement depuis WSL).
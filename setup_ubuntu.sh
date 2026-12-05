#!/usr/bin/env bash
set -euo pipefail

SKIP_OLLAMA=false
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen3.5:9b-q4_K_M}"

for arg in "$@"; do
    case "$arg" in
        --skip-ollama)
            SKIP_OLLAMA=true
            ;;
        -h|--help)
            echo "Usage: $0 [--skip-ollama]"
            echo "  --skip-ollama   Ignore l'installation/configuration d'Ollama (usage 100 % DeepSeek API)"
            exit 0
            ;;
        *)
            echo "Option inconnue : $arg" >&2
            exit 1
            ;;
    esac
done

if [ "$SKIP_OLLAMA" = false ]; then
    if ! command -v ollama >/dev/null 2>&1; then
        echo "[setup] Installation d'Ollama..."
        curl -fsSL https://ollama.com/install.sh | sh
    else
        echo "[setup] Ollama déjà installé : $(ollama --version)"
    fi

    echo "[setup] Configuration non-interactive de /etc/systemd/system/ollama.service.d/override.conf..."
    sudo mkdir -p /etc/systemd/system/ollama.service.d
    sudo tee /etc/systemd/system/ollama.service.d/override.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_KEEP_ALIVE=30m"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
EOF

    echo "[setup] Rechargement et redémarrage du service Ollama..."
    sudo systemctl daemon-reload
    sudo systemctl restart ollama

    echo "[setup] Téléchargement du modèle Ollama : ${OLLAMA_MODEL}"
    ollama pull "${OLLAMA_MODEL}"
else
    echo "[setup] --skip-ollama actif : installation et configuration Ollama ignorées."
fi

echo "[setup] Installation de Chromium pour Patchright..."
if [ -x ".venv/bin/patchright" ]; then
    .venv/bin/patchright install --with-deps chromium
elif command -v patchright >/dev/null 2>&1; then
    patchright install --with-deps chromium
else
    echo "[setup] patchright introuvable dans le PATH ou .venv/bin — installez d'abord requirements.txt." >&2
    exit 1
fi

echo "[setup] Terminé avec succès."

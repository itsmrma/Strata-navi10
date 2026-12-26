#!/usr/bin/env bash
# Launch Strata serving Mistral 5 Nano (256K Q8_0 KV, RX 5600 XT 6 GB Linux headless).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${1:-${STRATA_CONFIG:-$SCRIPT_DIR/data/strata-mistral-5-nano.json}}"
HOST="${STRATA_HOST:-127.0.0.1}"
PORT="${STRATA_PORT:-8080}"

if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "[mistral-5-nano/start] Config not found: $CONFIG_FILE" >&2
    echo "[mistral-5-nano/start] Run ./mistral-5-nano/setup.sh /path/to/mistral-5-nano.gguf first." >&2
    exit 1
fi

# Delegate to repo start-lan.sh so headless RAM/VRAM tuning, updated binary preference,
# and latest NCX_* prefill/decode defaults are always applied consistently.
export STRATA_CONFIG="$CONFIG_FILE"
export STRATA_HOST="$HOST"
export STRATA_PORT="$PORT"
exec "$REPO_ROOT/start-lan.sh" "$CONFIG_FILE"

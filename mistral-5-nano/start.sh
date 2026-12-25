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

VENV_DIR="${STRATA_VENV:-}"
if [[ -z "$VENV_DIR" ]]; then
    for cand in "$REPO_ROOT/terminal/.venv" "$HOME/Strata/terminal/.venv"; do
        if [[ -x "$cand/bin/python" ]]; then
            VENV_DIR="$cand"
            break
        fi
    done
fi

if [[ -n "$VENV_DIR" && -d "$VENV_DIR/lib" ]]; then
    ROCM_DEVEL="$(find "$VENV_DIR/lib" -maxdepth 3 -type d -name "_rocm_sdk_devel" 2>/dev/null | head -n 1 || true)"
    if [[ -n "$ROCM_DEVEL" ]]; then
        export ROCM_PATH="$ROCM_DEVEL"
        SITE_PKGS="$(dirname "$ROCM_DEVEL")"
        for d in "$ROCM_DEVEL/lib" "$SITE_PKGS/_rocm_sdk_libraries_gfx101X_dgpu/lib" "$SITE_PKGS/_rocm_sdk_core/lib"; do
            [[ -d "$d" ]] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
        done
    fi
    PYTHON_BIN="$VENV_DIR/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

API_ARGS=()
if [[ -n "${STRATA_API_KEY:-}" ]]; then
    API_ARGS+=(--api-key "$STRATA_API_KEY")
elif [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" ]]; then
    echo "[mistral-5-nano/start] Warning: binding to $HOST without STRATA_API_KEY; set STRATA_API_KEY to require auth." >&2
fi

cd "$REPO_ROOT/terminal"
exec "$PYTHON_BIN" -m serve.server \
    --engine nemochonk \
    --config "$CONFIG_FILE" \
    --host "$HOST" \
    --port "$PORT" \
    --api-monitor \
    "${API_ARGS[@]}"

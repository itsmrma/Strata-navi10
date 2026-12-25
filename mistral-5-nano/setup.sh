#!/usr/bin/env bash
# Prepare tokenizer and Strata server config for Mistral 5 Nano (256K Q8_0 KV, RX 5600 XT 6 GB Linux headless).
# Usage: ./mistral-5-nano/setup.sh /path/to/Mistral-5-Nano.gguf
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 /path/to/mistral-5-nano.gguf" >&2
    exit 1
fi

MODEL_PATH="$(realpath "$1")"
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "[mistral-5-nano/setup] GGUF file not found: $MODEL_PATH" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$SCRIPT_DIR/data"
TOK_DIR="$DATA_DIR/tokenizer"
CFG_OUT="$DATA_DIR/strata-mistral-5-nano.json"

PYTHON_BIN="${STRATA_PYTHON:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    for cand in "$REPO_ROOT/terminal/.venv/bin/python" "$HOME/Strata/terminal/.venv/bin/python" "$(command -v python3)"; do
        if [[ -n "$cand" && -x "$cand" ]]; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi

ENGINE_BIN="${STRATA_NEMOCHONK_BIN:-$SCRIPT_DIR/bin/strata-nemochonk}"
if [[ ! -x "$ENGINE_BIN" ]]; then
    echo "[mistral-5-nano/setup] Engine binary not found at $ENGINE_BIN — building now..."
    "$SCRIPT_DIR/build.sh"
fi

mkdir -p "$DATA_DIR"
if [[ -f "$TOK_DIR/vocab.json" && -f "$TOK_DIR/chat_template.jinja" && "${FORCE_TOKENIZER:-0}" != "1" ]]; then
    echo "[mistral-5-nano/setup] Tokenizer already present in $TOK_DIR (set FORCE_TOKENIZER=1 to regenerate)."
else
    echo "[mistral-5-nano/setup] Extracting Tekken v15 tokenizer from GGUF..."
    rm -rf "$TOK_DIR"
    "$PYTHON_BIN" -X utf8 -I -B "$SCRIPT_DIR/tokenizer_from_gguf.py" "$MODEL_PATH" "$TOK_DIR"
fi

echo "[mistral-5-nano/setup] Writing $CFG_OUT ..."
"$PYTHON_BIN" - "$SCRIPT_DIR/config.json" "$CFG_OUT" "$ENGINE_BIN" "$MODEL_PATH" "$TOK_DIR" "$SCRIPT_DIR/experts.profile" <<'PYEOF'
import json
import pathlib
import sys

base_cfg_p, out_p, exe, model, tok_dir, profile = sys.argv[1:7]
base = json.loads(pathlib.Path(base_cfg_p).read_text(encoding="utf-8"))
srv = base.get("server", {})
env = dict(base.get("engine_env", {}))
env["NCX_PROFILE"] = profile

args = [
    "--model", model,
    "--ctx", str(base.get("context", 262144)),
    *base.get("engine_args", []),
]

out = {
    "arch": "nemochonk",
    "backend": "hip",
    "exe": exe,
    "cwd": str(pathlib.Path(exe).parent),
    "tokenizer": tok_dir,
    "model_name": srv.get("model_name", "mistral-5-nano"),
    "context": base.get("context", 262144),
    "max_tokens": base.get("max_tokens", 64000),
    "reasoning_effort": base.get("reasoning_effort", ""),
    "mtp": srv.get("mtp", True),
    "answer_room": srv.get("answer_room", True),
    "reasoning_soft_landing": srv.get("reasoning_soft_landing", True),
    "keep_past_reasoning": srv.get("keep_past_reasoning", False),
    "engine_silence_s": srv.get("engine_silence_s", 900),
    "env": env,
    "args": args,
}

pathlib.Path(out_p).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
PYEOF

echo "[mistral-5-nano/setup] Done! Start serving with:"
echo "  $SCRIPT_DIR/start.sh"
echo "Or via LAN:"
echo "  STRATA_CONFIG=$CFG_OUT $REPO_ROOT/start-lan.sh"

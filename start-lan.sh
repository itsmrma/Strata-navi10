#!/usr/bin/env bash
set -euo pipefail

STRATA_DIR="/home/itsmrma/Strata"
TERM_DIR="$STRATA_DIR/terminal"
VENV_DIR="$TERM_DIR/.venv"
SITE_PKGS="$VENV_DIR/lib/python3.15/site-packages"

export ROCM_PATH="$SITE_PKGS/_rocm_sdk_devel"
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$SITE_PKGS/_rocm_sdk_libraries_gfx101X_dgpu/lib:$SITE_PKGS/_rocm_sdk_core/lib:${LD_LIBRARY_PATH:-}"
export PATH="$TERM_DIR/build-hip:$ROCM_PATH/bin:$PATH"
export STRATA_API_KEY="${STRATA_API_KEY:-strata-local}"

# Activate virtual environment
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

# Locate model config (explicit arg/env -> ~/Strata/strata-lan.json -> ~/.local/share/strata or ~/.strata)
CONFIG_FILE="${1:-${STRATA_CONFIG:-}}"
if [[ -z "$CONFIG_FILE" ]]; then
    if [[ -f "$STRATA_DIR/strata-lan.json" ]]; then
        CONFIG_FILE="$STRATA_DIR/strata-lan.json"
    elif [[ -f "$TERM_DIR/strata.json" ]]; then
        CONFIG_FILE="$TERM_DIR/strata.json"
    else
        CONFIG_FILE="$(find "$HOME/.local/share/strata" "$HOME/.strata" -maxdepth 3 -name "strata.json" 2>/dev/null | head -n 1 || true)"
    fi
fi

if [[ -z "$CONFIG_FILE" || ! -f "$CONFIG_FILE" ]]; then
    echo "[strata-lan] Nessun file di configurazione modello (strata.json) trovato." >&2
    echo "[strata-lan] Scarica/prepara un modello prima di avviare il servizio, oppure imposta STRATA_CONFIG=/percorso/strata.json." >&2
    exit 1
fi

# Generate a runtime profile with 128K context, int8 KV cache, 256 MiB VRAM reserve, and Vision (if mmproj exists)
RUNTIME_CFG="/tmp/strata-lan-runtime.json"
python - "$CONFIG_FILE" "$RUNTIME_CFG" "$TERM_DIR/build-hip/strata" "$TERM_DIR/build-hip/strata-vision" <<'PYEOF'
import json
import pathlib
import sys

src, dst, strata_exe, vision_exe = sys.argv[1:5]
cfg = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))

if not cfg.get("exe") or not pathlib.Path(cfg["exe"]).exists():
    cfg["exe"] = strata_exe
cfg.setdefault("backend", "hip")
cfg["host"] = "0.0.0.0"
cfg["port"] = 8080

args = list(cfg.get("args", []))

def set_flag(flag, value=None):
    out = []
    skip = False
    for i, item in enumerate(args):
        if skip:
            skip = False
            continue
        if item == flag:
            if value is not None and i + 1 < len(args) and not args[i + 1].startswith("-"):
                skip = True
            continue
        out.append(item)
    out.append(flag)
    if value is not None:
        out.append(str(value))
    return out

args = set_flag("--max-context", "524288")
args = set_flag("--kv", "int8")
args = set_flag("--kv-resident", "20480")
args = set_flag("--vram-reserve-mib", "256")

# Enable Vision if mmproj is configured or present next to the model/pack
vision_cfg = cfg.get("vision")
if isinstance(vision_cfg, dict) and vision_cfg.get("mmproj"):
    vision_cfg["exe"] = vision_exe
    cfg["vision"] = vision_cfg
    if "--vision" not in args:
        args.append("--vision")
else:
    # Auto-detect mmproj*.gguf near pack or model directory if present
    search_dirs = []
    if "--pack" in args:
        idx = args.index("--pack")
        if idx + 1 < len(args):
            p = pathlib.Path(args[idx + 1])
            search_dirs.extend([p, p.parent])
    if cfg.get("cwd"):
        search_dirs.append(pathlib.Path(cfg["cwd"]))
    mmproj_path = None
    for d in search_dirs:
        if d.is_dir():
            hits = sorted(d.glob("*mmproj*.gguf"))
            if hits:
                mmproj_path = str(hits[0])
                break
    if mmproj_path:
        cfg["vision"] = {"exe": vision_exe, "mmproj": mmproj_path}
        if "--vision" not in args:
            args.append("--vision")

cfg["args"] = args
pathlib.Path(dst).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
PYEOF

cd "$TERM_DIR"
exec python -m serve.server \
    --engine strata \
    --config "$RUNTIME_CFG" \
    --host 0.0.0.0 \
    --port 8080 \
    --api-monitor \
    --api-key "$STRATA_API_KEY"

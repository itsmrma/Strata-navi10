#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_DIR="${STRATA_DIR:-$HOME/Strata}"
TERM_DIR="${STRATA_TERM_DIR:-$SCRIPT_DIR/terminal}"
if [[ ! -d "$TERM_DIR/serve" ]]; then
    TERM_DIR="$STRATA_DIR/terminal"
fi

VENV_DIR="${STRATA_VENV:-}"
if [[ -z "$VENV_DIR" ]]; then
    for cand in "$SCRIPT_DIR/terminal/.venv" "$STRATA_DIR/terminal/.venv"; do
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
        export LD_LIBRARY_PATH="$ROCM_PATH/lib:$SITE_PKGS/_rocm_sdk_libraries_gfx101X_dgpu/lib:$SITE_PKGS/_rocm_sdk_core/lib:${LD_LIBRARY_PATH:-}"
        export PATH="$ROCM_PATH/bin:$PATH"
    fi
    # shellcheck source=/dev/null
    source "$VENV_DIR/bin/activate"
fi

export PATH="$SCRIPT_DIR/mistral-5-nano/bin:$STRATA_DIR/terminal/build-hip:$PATH"
export STRATA_API_KEY="${STRATA_API_KEY:-strata-local}"
HOST="${STRATA_HOST:-0.0.0.0}"
PORT="${STRATA_PORT:-8080}"

# Locate model config (explicit arg/env -> mistral-5-nano config -> ~/Strata/strata-lan.json -> ~/.local/share/strata)
CONFIG_FILE="${1:-${STRATA_CONFIG:-}}"
if [[ -z "$CONFIG_FILE" ]]; then
    if [[ -f "$SCRIPT_DIR/mistral-5-nano/data/strata-mistral-5-nano.json" ]]; then
        CONFIG_FILE="$SCRIPT_DIR/mistral-5-nano/data/strata-mistral-5-nano.json"
    elif [[ -f "$STRATA_DIR/strata-lan.json" ]]; then
        CONFIG_FILE="$STRATA_DIR/strata-lan.json"
    elif [[ -f "$TERM_DIR/strata.json" ]]; then
        CONFIG_FILE="$TERM_DIR/strata.json"
    else
        CONFIG_FILE="$(find "$HOME/.local/share/strata" "$HOME/.strata" -maxdepth 3 -name "strata.json" 2>/dev/null | head -n 1 || true)"
    fi
fi

if [[ -z "$CONFIG_FILE" || ! -f "$CONFIG_FILE" ]]; then
    echo "[strata-lan] No model config found." >&2
    echo "[strata-lan] For Mistral 5 Nano, run ./mistral-5-nano/setup.sh /path/to/mistral-5-nano.gguf or set STRATA_CONFIG=/path/to/config.json." >&2
    exit 1
fi

RUNTIME_CFG="/tmp/strata-lan-runtime.json"
ENGINE_MODE="$(python3 - "$CONFIG_FILE" "$RUNTIME_CFG" "$STRATA_DIR/terminal/build-hip/strata" "$STRATA_DIR/terminal/build-hip/strata-vision" "$SCRIPT_DIR/mistral-5-nano/bin/strata-nemochonk" "$HOST" "$PORT" <<'PYEOF'
import json
import pathlib
import sys

src, dst, strata_exe, vision_exe, nc_exe, host, port = sys.argv[1:8]
cfg = json.loads(pathlib.Path(src).read_text(encoding="utf-8"))

is_nc = (
    cfg.get("arch") == "nemochonk"
    or cfg.get("model_name") == "mistral-5-nano"
    or str(cfg.get("exe", "")).endswith("strata-nemochonk")
)

cfg.setdefault("backend", "hip")
cfg["host"] = host
cfg["port"] = int(port)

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

if is_nc:
    if not cfg.get("exe") or not pathlib.Path(cfg["exe"]).exists():
        cfg["exe"] = nc_exe
    cfg.setdefault("model_name", "mistral-5-nano")
    cfg.setdefault("context", 262144)
    cfg.setdefault("max_tokens", 64000)
    args = set_flag("--ctx", str(cfg.get("context", 262144)))
    args = set_flag("--kv", "q8_0")
    if "--tmax" not in args:
        args = set_flag("--tmax", "512")
    if "--vram-reserve-mib" not in args:
        args = set_flag("--vram-reserve-mib", "192")
    env = dict(cfg.get("env", {}))
    env.setdefault("NCX_CPU_ISA", "avx2")
    env.setdefault("NCX_CPU_PIN", "1")
    env.setdefault("NCX_CPU_REST", "1")
    env.setdefault("NCX_EARLY", "1")
    env.setdefault("NCX_ELASTIC_KV", "1")
    env.setdefault("NCX_KV_MARGIN_MIB", "128")
    env.setdefault("NCX_RAM_KEEP_GIB", "1.5")
    env.setdefault("NCX_PP_CHUNK", "2048")
    env.setdefault("NCX_PP_DEFER", "1")
    env.setdefault("NCX_PP_STAGE", "32,128")
    env.setdefault("NCX_HIP_RDNA1_FP16", "1")
    env.setdefault("NCX_C2_ASSIST_R", "0.50")
    cfg["env"] = env
    engine_mode = "strata"
else:
    if not cfg.get("exe") or not pathlib.Path(cfg["exe"]).exists():
        cfg["exe"] = strata_exe
    import os
    qwen_ctx = os.environ.get("STRATA_QWEN_MAX_CTX", "262144")
    qwen_kv = os.environ.get("STRATA_QWEN_KV", "k8v4")
    qwen_kv_res = os.environ.get("STRATA_QWEN_KV_RESIDENT", "8192")
    qwen_vram_res = os.environ.get("STRATA_QWEN_VRAM_RESERVE", "192")
    args = set_flag("--max-context", qwen_ctx)
    args = set_flag("--kv", qwen_kv)
    args = set_flag("--kv-resident", qwen_kv_res)
    args = set_flag("--vram-reserve-mib", qwen_vram_res)

    if os.environ.get("STRATA_QWEN_MTP"):
        args = set_flag("--mtp", os.environ["STRATA_QWEN_MTP"])
    if os.environ.get("STRATA_QWEN_SPEC"):
        args = set_flag("--spec", os.environ["STRATA_QWEN_SPEC"])
    if "--mtp" in args:
        if "--spec" not in args:
            args = set_flag("--spec", "4")
        if "--spec-min-p" not in args:
            args = set_flag("--spec-min-p", "0.5")
        if "--mtp-q4" not in args:
            args = set_flag("--mtp-q4", "proj")

    # Vision is OFF by default on 6 GB RX 5600 XT to free VRAM/RAM for expert cache slots.
    # Set STRATA_QWEN_VISION=1 to re-enable vision.
    if os.environ.get("STRATA_QWEN_VISION", "0") == "1":
        vision_cfg = cfg.get("vision")
        if isinstance(vision_cfg, dict) and vision_cfg.get("mmproj"):
            vision_cfg["exe"] = vision_exe
            cfg["vision"] = vision_cfg
            if "--vision" not in args:
                args.append("--vision")
        else:
            search_dirs = []
            for flag_name in ("--pack", "--native"):
                if flag_name in args:
                    idx = args.index(flag_name)
                    if idx + 1 < len(args):
                        p = pathlib.Path(args[idx + 1])
                        search_dirs.extend([p, p.parent])
            if cfg.get("cwd"):
                search_dirs.append(pathlib.Path(cfg["cwd"]))
            for d in search_dirs:
                if d.is_dir():
                    hits = sorted(d.glob("*mmproj*.gguf"))
                    if hits:
                        cfg["vision"] = {"exe": vision_exe, "mmproj": str(hits[0])}
                        if "--vision" not in args:
                            args.append("--vision")
                        break
    else:
        cfg.pop("vision", None)
        cleaned = []
        skip_next = False
        for i, item in enumerate(args):
            if skip_next:
                skip_next = False
                continue
            if item == "--vision":
                if i + 1 < len(args) and args[i + 1] in ("on", "off", "gpu", "cpu", "yes", "no"):
                    skip_next = True
                continue
            cleaned.append(item)
        args = cleaned

    # RDNA1 (RX 5600 XT gfx1010) + Zen 3 (Ryzen 7 5700X) Wave32 non-WMMA tuning.
    # Explicit settings in config.json or environment always win.
    env = dict(cfg.get("env", {}))
    qwen_defaults = {
        # Prompt (exact + FP16 GEMMs + tiled int8 experts)
        "STRATA_GDN_HEAD": "1",
        "STRATA_GDN_PP": "2",
        "STRATA_GDN_CONVL2": "1",
        "STRATA_GDN_NOY": "1",
        "STRATA_CVEC_FUSE": "1",
        "STRATA_PF_PAD": "1",
        "STRATA_TOPK_REG_MIN_BLOCKS": "4096",
        "STRATA_EXPERT_I8": "1",
        "STRATA_HIP_PROMPT_F16": "1",
        # Decode (Wave32 non-WMMA exact + fast kernels)
        "STRATA_MMVF_ROWS": "1",
        "STRATA_ATTN_MERGE_V2": "1",
        "STRATA_ATTN_V3": "1",
        "STRATA_SELECT_LONG": "1",
        "STRATA_EXPERT_V2": "1",
        "STRATA_EXPERT_V2K": "1",
        "STRATA_EXPDEC": "1",
        "STRATA_TSUM": "1",
        "STRATA_LFUSE": "1",
        "STRATA_GDN_SPLIT": "1",
        "STRATA_QFUSE": "1",
        "STRATA_PLE_BATCH": "1",
        "STRATA_HEAD_MIX_MULTI": "1",
        "STRATA_SMALL_UNR": "3",
        "STRATA_GR_Q32_G": "2",
        "STRATA_GR_Q8_PFS": "1",
        "STRATA_ADAPT_OVERLAP": "1",
        "STRATA_SH_STREAM": "1",
        "STRATA_SIDE_MIXER": "2",
        "STRATA_ROUTE_WIN": "1",
        "STRATA_B6_MMVQ_ROWS": "1",
        "STRATA_Q80_ROWS1": "1",
        "STRATA_FUSE_WAIT": "1",
        "STRATA_FUSE_HITS": "1",
        "STRATA_SPEC_COST": "1",
        "STRATA_HC_UPMIX": "1",
        "STRATA_RDNA_Q6K": "1",
        "STRATA_RDNA_KQ_ALL": "1",
        "STRATA_GR_RDNA": "1",
        # Partial-VRAM 6 GB + Ryzen 7 5700X CPU/PCIe tuning
        "STRATA_PCIE_FRAC_DEFAULT": "auto",
        "STRATA_ADAPT_FETCH": "2",
        "STRATA_L3_PF": "1",
        "STRATA_KV_HOST_LAZY": "1",
        "STRATA_Q4_ARCH": "1",
        "STRATA_POOL_MWAITX": "1",
        "STRATA_MTP_BPE_PREFIX": "32768",
    }
    for k, v in qwen_defaults.items():
        if k in os.environ:
            env[k] = os.environ[k]
        else:
            env.setdefault(k, v)
    cfg["env"] = env
    engine_mode = "strata"

cfg["args"] = args
pathlib.Path(dst).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(engine_mode)
PYEOF
)"

cd "$TERM_DIR"
exec python3 -m serve.server \
    --engine "$ENGINE_MODE" \
    --config "$RUNTIME_CFG" \
    --host "$HOST" \
    --port "$PORT" \
    --api-monitor \
    --api-key "$STRATA_API_KEY"

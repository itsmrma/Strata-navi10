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

export PATH="$SCRIPT_DIR/mistral-5-nano/bin:$SCRIPT_DIR/terminal/build-hip:$STRATA_DIR/terminal/build-hip:$PATH"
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
STRATA_BIN_CAND="$SCRIPT_DIR/terminal/build-hip/strata"
if [[ ! -x "$STRATA_BIN_CAND" ]]; then
    STRATA_BIN_CAND="$STRATA_DIR/terminal/build-hip/strata"
fi
ENGINE_MODE="$(python3 - "$CONFIG_FILE" "$RUNTIME_CFG" "$STRATA_BIN_CAND" "$STRATA_DIR/terminal/build-hip/strata-vision" "$SCRIPT_DIR/mistral-5-nano/bin/strata-nemochonk" "$HOST" "$PORT" <<'PYEOF'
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
    import glob
    import os
    explicit_nc = os.environ.get("STRATA_NEMOCHONK_EXE")
    if explicit_nc and pathlib.Path(explicit_nc).exists():
        cfg["exe"] = explicit_nc
    elif pathlib.Path(nc_exe).exists():
        cfg["exe"] = nc_exe
    elif not cfg.get("exe") or not pathlib.Path(cfg["exe"]).exists():
        cfg["exe"] = nc_exe

    free_mib = None
    for tot_p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        used_p = pathlib.Path(tot_p).parent / "mem_info_vram_used"
        if used_p.is_file():
            try:
                tot = int(pathlib.Path(tot_p).read_text().strip())
                used = int(used_p.read_text().strip())
                if tot > 0:
                    free_mib = (tot - used) // (1024 * 1024)
                    break
            except OSError:
                pass
    hl_env = os.environ.get("STRATA_HEADLESS", "").strip().lower()
    if hl_env in ("1", "true", "yes", "on"):
        is_headless = True
    elif hl_env in ("0", "false", "no", "off"):
        is_headless = False
    else:
        has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        is_headless = (not has_gui) and (free_mib is None or free_mib >= 5750)

    cfg.setdefault("model_name", "mistral-5-nano")
    cfg.setdefault("context", 262144)
    cfg.setdefault("max_tokens", 64000)
    args = set_flag("--ctx", str(os.environ.get("STRATA_M5_CTX", cfg.get("context", 262144))))
    args = set_flag("--kv", os.environ.get("STRATA_M5_KV", "q8_0"))
    args = set_flag("--tmax", os.environ.get("STRATA_M5_TMAX", "512"))
    default_vram_res = "128" if is_headless else "192"
    args = set_flag("--vram-reserve-mib", os.environ.get("STRATA_M5_VRAM_RESERVE", default_vram_res))

    env = dict(cfg.get("env", {}))
    nc_defaults = {
        "NCX_CPU_ISA": "avx2",
        "NCX_CPU_PIN": "1",
        "NCX_CPU_REST": "1",
        "NCX_EARLY": "1",
        "NCX_ELASTIC_KV": "1",
        "NCX_KV_MARGIN_MIB": "96" if is_headless else "128",
        "NCX_RAM_KEEP_GIB": "1.0" if is_headless else "1.5",
        "NCX_SCRATCH_MAX": "16",
        "NCX_PP_CHUNK": "2048",
        "NCX_PP_DEFER": "1",
        "NCX_PP_STAGE": "32,128",
        "NCX_PP_LM_MAX": "32768",
        "NCX_PP_FRAC": "0.92",
        "NCX_PP_LM_FRAC": "0.92",
        "NCX_SPEC_SAMPLED": "1",
        "NCX_HIP_RDNA1_FP16": "1",
        "NCX_C2_ASSIST_R": "0.50",
    }
    # Apply updated RX 5600 XT defaults; explicit shell NCX_* overrides always win.
    for k, v in nc_defaults.items():
        env[k] = os.environ.get(k, v)
    for k, v in os.environ.items():
        if k.startswith("NCX_"):
            env[k] = v
    cfg["env"] = env
    engine_mode = "strata"
else:
    import glob
    import os
    explicit_exe = os.environ.get("STRATA_EXE")
    if explicit_exe and pathlib.Path(explicit_exe).exists():
        cfg["exe"] = explicit_exe
    elif pathlib.Path(strata_exe).exists():
        cfg["exe"] = strata_exe
    elif not cfg.get("exe") or not pathlib.Path(cfg["exe"]).exists():
        cfg["exe"] = strata_exe

    free_mib = None
    for tot_p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total")):
        used_p = pathlib.Path(tot_p).parent / "mem_info_vram_used"
        if used_p.is_file():
            try:
                tot = int(pathlib.Path(tot_p).read_text().strip())
                used = int(used_p.read_text().strip())
                if tot > 0:
                    free_mib = (tot - used) // (1024 * 1024)
                    break
            except OSError:
                pass
    hl_env = os.environ.get("STRATA_HEADLESS", "").strip().lower()
    if hl_env in ("1", "true", "yes", "on"):
        is_headless = True
    elif hl_env in ("0", "false", "no", "off"):
        is_headless = False
    else:
        has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        is_headless = (not has_gui) and (free_mib is None or free_mib >= 5750)

    # Default reasoning effort for Qwen4-35B-A3B (clients/skills can still override per request to low/high/xhigh/off).
    qwen_effort = os.environ.get("STRATA_QWEN_REASONING_EFFORT", "low").strip()
    if qwen_effort and qwen_effort.lower() != "default":
        cfg["reasoning_effort"] = qwen_effort

    # Measured RX 5600 XT 6 GB optimal KV defaults:
    # --kv int8 --kv-resident 4096 --max-context 262144 beats k8v4/8192 on prefill, decode, slots, and KL.
    qwen_ctx = os.environ.get("STRATA_QWEN_MAX_CTX", "262144")
    qwen_kv = os.environ.get("STRATA_QWEN_KV", "int8")
    qwen_kv_res = os.environ.get("STRATA_QWEN_KV_RESIDENT", "4096")
    default_vram_res = "128" if is_headless else "192"
    qwen_vram_res = os.environ.get("STRATA_QWEN_VRAM_RESERVE", default_vram_res)
    args = set_flag("--max-context", qwen_ctx)
    args = set_flag("--kv", qwen_kv)
    args = set_flag("--kv-resident", qwen_kv_res)
    args = set_flag("--vram-reserve-mib", qwen_vram_res)

    # MTP draft layer auto-detection (set STRATA_QWEN_MTP=off|0 to disable, or a path to override).
    mtp_env = os.environ.get("STRATA_QWEN_MTP", "").strip()
    if mtp_env.lower() in ("0", "off", "false", "no"):
        cleaned = []
        skip_next = False
        for i, item in enumerate(args):
            if skip_next:
                skip_next = False
                continue
            if item in ("--mtp", "--mtp-q4", "--spec-min-p"):
                if i + 1 < len(args) and not args[i + 1].startswith("-"):
                    skip_next = True
                continue
            cleaned.append(item)
        args = cleaned
    else:
        if mtp_env:
            args = set_flag("--mtp", mtp_env)
        elif "--mtp" not in args:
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
                if not d.is_dir():
                    continue
                for cand_name in ("mtp-rt-iq4nl", "mtp-rt-blk40"):
                    cand = d / cand_name
                    if (cand / "dense.bin").is_file() and (cand / "experts.bin").is_file():
                        args = set_flag("--mtp", str(cand))
                        break
                if "--mtp" in args:
                    break

    if os.environ.get("STRATA_QWEN_SPEC"):
        args = set_flag("--spec", os.environ["STRATA_QWEN_SPEC"])
    if "--mtp" in args:
        if not os.environ.get("STRATA_QWEN_SPEC"):
            args = set_flag("--spec", "4")
        if "--spec-min-p" not in args:
            args = set_flag("--spec-min-p", os.environ.get("STRATA_QWEN_SPEC_MIN_P", "0.35"))
        if "--mtp-q4" not in args:
            args = set_flag("--mtp-q4", os.environ.get("STRATA_QWEN_MTP_Q4", "head"))
        dvocab_env = os.environ.get("STRATA_QWEN_MTP_DRAFT_VOCAB", "").strip()
        if dvocab_env.lower() not in ("0", "off", "false", "no") and "--mtp-draft-vocab" not in args:
            if dvocab_env and pathlib.Path(dvocab_env).is_file():
                args = set_flag("--mtp-draft-vocab", dvocab_env)
            else:
                for cand_dv in (
                    pathlib.Path(strata_exe).parent.parent / "data" / "draft_vocab_latin.bin",
                    pathlib.Path(os.environ.get("STRATA_TERM_DIR", "")) / "data" / "draft_vocab_latin.bin",
                ):
                    if cand_dv.is_file():
                        args = set_flag("--mtp-draft-vocab", str(cand_dv))
                        break

    # Prefill chunk: auto borrows VRAM cache slots cleanly (avoids --prefill 4096 OOM with MTP on 6 GB RX 5600 XT
    # and still picks full 4095-4096 token chunks across 4K..200K with ~1800+ slots).
    qwen_prefill = os.environ.get("STRATA_QWEN_PREFILL", "").strip()
    if qwen_prefill:
        args = set_flag("--prefill", qwen_prefill)
    else:
        args = set_flag("--prefill", "auto")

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

    # RDNA1 (RX 5600 XT gfx1010) Wave32 exact + fast switches and RDNA1 perf preset are built into
    # `strata` (gfx101_extra.hpp / generate.cpp). Here we set the Ryzen 7 5700X host/CPU switches
    # not covered by GPU arch defaults and forward any explicit STRATA_* overrides from the shell.
    env = dict(cfg.get("env", {}))
    host_defaults = {
        "STRATA_L3_PF": "1",
        "STRATA_KV_HOST_LAZY": "1",
        "STRATA_POOL_MWAITX": "1",
    }
    for k, v in host_defaults.items():
        if k in os.environ:
            env[k] = os.environ[k]
        else:
            env.setdefault(k, v)
    for k, v in os.environ.items():
        if k.startswith("STRATA_") and k not in (
            "STRATA_API_KEY", "STRATA_HOST", "STRATA_PORT", "STRATA_CONFIG",
            "STRATA_DIR", "STRATA_TERM_DIR", "STRATA_VENV", "STRATA_EXE",
            "STRATA_NEMOCHONK_EXE", "STRATA_HEADLESS", "STRATA_DRY_RUN",
            "STRATA_M5_CTX", "STRATA_M5_KV", "STRATA_M5_TMAX", "STRATA_M5_VRAM_RESERVE",
            "STRATA_QWEN_MAX_CTX", "STRATA_QWEN_KV", "STRATA_QWEN_KV_RESIDENT",
            "STRATA_QWEN_VRAM_RESERVE", "STRATA_QWEN_VISION", "STRATA_QWEN_MTP",
            "STRATA_QWEN_SPEC", "STRATA_QWEN_SPEC_MIN_P", "STRATA_QWEN_MTP_Q4",
            "STRATA_QWEN_MTP_DRAFT_VOCAB", "STRATA_QWEN_REASONING_EFFORT",
            "STRATA_QWEN_PREFILL",
        ):
            env[k] = v
    cfg["env"] = env
    engine_mode = "strata"

cfg["args"] = args
pathlib.Path(dst).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(engine_mode)
PYEOF
)"

if [[ "${STRATA_DRY_RUN:-0}" == "1" ]]; then
    cat "$RUNTIME_CFG"
    exit 0
fi

cd "$TERM_DIR"
exec python3 -m serve.server \
    --engine "$ENGINE_MODE" \
    --config "$RUNTIME_CFG" \
    --host "$HOST" \
    --port "$PORT" \
    --api-monitor \
    --api-key "$STRATA_API_KEY"

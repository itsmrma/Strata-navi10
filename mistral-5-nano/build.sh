#!/usr/bin/env bash
# Build the AMD HIP Mistral 5 Nano engine (strata-nemochonk / ncx) for Navi 10 (gfx1010) on Linux.
# Auto-detects ROCm from $ROCM_PATH, /opt/rocm, or a Strata TheRock Python venv.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-hip-nemochonk}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/bin}"
NC_HIP_ARCH="${NC_HIP_ARCH:-gfx1010}"

find_rocm() {
    if [[ -n "${ROCM_PATH:-}" && -x "$ROCM_PATH/bin/hipcc" ]]; then
        echo "$ROCM_PATH"
        return 0
    fi
    for venv in "${STRATA_VENV:-}" "$REPO_ROOT/terminal/.venv" "$HOME/Strata/terminal/.venv"; do
        [[ -n "$venv" && -d "$venv/lib" ]] || continue
        local cand
        cand="$(find "$venv/lib" -maxdepth 3 -type d -name "_rocm_sdk_devel" 2>/dev/null | head -n 1 || true)"
        if [[ -n "$cand" && -x "$cand/bin/hipcc" ]]; then
            echo "$cand"
            return 0
        fi
    done
    if [[ -x "/opt/rocm/bin/hipcc" ]]; then
        echo "/opt/rocm"
        return 0
    fi
    return 1
}

ROCM_PATH="$(find_rocm)" || {
    echo "[mistral-5-nano/build] ROCm SDK not found. Set ROCM_PATH or STRATA_VENV." >&2
    exit 1
}
export ROCM_PATH
SITE_PKGS="$(dirname "$ROCM_PATH")"
export PATH="$ROCM_PATH/bin:$PATH"
for libdir in "$ROCM_PATH/lib" "$SITE_PKGS/_rocm_sdk_libraries_gfx101X_dgpu/lib" "$SITE_PKGS/_rocm_sdk_core/lib"; do
    [[ -d "$libdir" ]] && export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
done

NC_CPU_OPT_ZNVER3="${NC_CPU_OPT_ZNVER3:-auto}"
if [[ "$NC_CPU_OPT_ZNVER3" == "auto" ]]; then
    if grep -qE '^vendor_id[[:space:]]*:[[:space:]]*AuthenticAMD' /proc/cpuinfo 2>/dev/null && \
       grep -qE '^cpu family[[:space:]]*:[[:space:]]*25$' /proc/cpuinfo 2>/dev/null; then
        NC_CPU_OPT_ZNVER3="ON"
    else
        NC_CPU_OPT_ZNVER3="OFF"
    fi
fi

echo "[mistral-5-nano/build] ROCM_PATH=$ROCM_PATH"
echo "[mistral-5-nano/build] NC_HIP_ARCH=$NC_HIP_ARCH"
echo "[mistral-5-nano/build] NC_CPU_OPT_ZNVER3=$NC_CPU_OPT_ZNVER3"
echo "[mistral-5-nano/build] BUILD_DIR=$BUILD_DIR"

cmake -G Ninja \
    -S "$REPO_ROOT/engine/src/nemochonk/hip" \
    -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
    -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
    -DNC_HIP_ARCH="$NC_HIP_ARCH" \
    -DNC_CPU_OPT_ZNVER3="$NC_CPU_OPT_ZNVER3"

ninja -C "$BUILD_DIR" ncx nc_vmm_probe nc_unit_test ncx_cpu_expert_test

mkdir -p "$OUT_DIR"
cp -f "$BUILD_DIR/strata-nemochonk" "$OUT_DIR/strata-nemochonk"
cp -f "$BUILD_DIR/nc_vmm_probe" "$OUT_DIR/nc_vmm_probe"
cp -f "$BUILD_DIR/nc_unit_test" "$OUT_DIR/nc_unit_test"
cp -f "$BUILD_DIR/ncx_cpu_expert_test" "$OUT_DIR/ncx_cpu_expert_test"
chmod +x "$OUT_DIR"/*

echo "[mistral-5-nano/build] Installed binaries into $OUT_DIR"
ls -lh "$OUT_DIR/strata-nemochonk"

// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx101_extra.hpp - Dedicated defaults for discrete RDNA1
// (gfx1010 RX 5600 XT / 5700 / 5700 XT, gfx1011, gfx1012 RX 5500),
// kept strictly separate from RDNA2 (gfx103), RDNA3 (gfx11), RDNA3.5 (gfx1151), and RDNA4 (gfx12).
//
// RDNA1 is Wave32 with no WMMA and typically 6-8 GB VRAM, so:
//   - All Wave32 non-WMMA exact decode/prompt optimizations are enabled.
//   - Q8/Q6 packed dense copies (~1.7 GiB VRAM) stay OFF to maximize VRAM expert cache slots.
//   - PcieAuto online CPU/PCIe miss calibration and ADAPT_FETCH=2 are enabled for 6-8 GB partial-VRAM MoE.
//
// Off switches:
//   - STRATA_GFX101_DEFAULTS=0       turns off all discrete RDNA1 defaults
//   - STRATA_GFX101_FAST_DEFAULTS=0  turns off only the fast decode/prompt switches while keeping exact switches
//   - STRATA_DEFAULTS=026            restores v0.2.6 behaviour
//   - Any explicit NAME=0 / NAME=val set by the user always wins and is never overridden.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline bool gfx_arch_is_discrete_rdna1(const char* gcn_arch) noexcept {
    return strata::kernels::gfx_arch_is_gfx101x(gcn_arch);
}

inline bool gfx101_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX101_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

inline bool gfx101_fast_defaults_disabled(bool defaults026) noexcept {
    if (gfx101_defaults_disabled(defaults026)) return true;
    const char* foff = std::getenv("STRATA_GFX101_FAST_DEFAULTS");
    return foff != nullptr && foff[0] == '0';
}

/// Bitwise-exact prompt and decode switches for discrete RDNA1 (gfx1010 / gfx1011 / gfx1012).
inline std::vector<std::pair<std::string, std::string>> gfx101_discrete_exact_env(
    const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!gfx_arch_is_discrete_rdna1(gcn_arch)) return t;
    if (gfx101_defaults_disabled(defaults026)) return t;
    t = {
        // Prompt (exact, Wave32, non-WMMA)
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        {"STRATA_EXPERT_I8", "1"},
        {"STRATA_PLE_COMPACT", "1"},
        {"STRATA_PLE_COPY_STREAM", "1"},
        // Decode (exact, Wave32, non-WMMA; keep Q8/Q6_PACKED off on 6-8 GB cards to preserve expert slots)
        {"STRATA_MMVF_ROWS", "1"},
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_ATTN_V3", "1"},
        {"STRATA_SELECT_LONG", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_LFUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
        {"STRATA_GR_Q8_PFS", "1"},
        // VRAM packing & zero-ULP RDNA1 decode/prompt optimizations (RX 5600 XT 6 GB)
        {"STRATA_NATIVE_DENSE_ARENA", "1"},
        {"STRATA_ROPE_TABLE_SKIP", "1"},
        {"STRATA_MTP_SLIM", "1"},
        {"STRATA_PLE_DEDUP", "1"},
        {"STRATA_GU_NT512", "1"},
        {"STRATA_ZERO_COPY_COMBINE", "1"},
        {"STRATA_FUSE_CONVAB", "1"},
        {"STRATA_ONE_TOKEN_COMMIT", "1"},
        {"STRATA_FUSE_HEAD_GR", "1"},
        {"STRATA_QSA_SPLIT_ATTN", "1"},
        {"STRATA_MTP_CATCHUP_ALL", "1"},
        {"STRATA_GR_FUSED", "1"},
        // Online CPU/PCIe miss-share calibration (PcieAuto) for partial-VRAM MoE decode
        {"STRATA_PCIE_FRAC_DEFAULT", "auto"},
    };
    (void) windows;
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx101_discrete_exact_env(const char* gcn_arch, bool windows) {
    return gfx101_discrete_exact_env(gcn_arch, strata::qwen_defaults_026(), windows);
}

/// Fast Wave32 decode / prompt / MTP switches for discrete RDNA1 (non-WMMA).
/// Note: STRATA_HIP_PROMPT_F16 is intentionally omitted on gfx1010: rocBLAS FP16 GEMM is only tuned for
/// gfx103x and regresses Qwen4 prefill by ~21% on RX 5600 XT; instead, native v_pk_fma_f16 GEMM
/// (STRATA_RDNA1_PKF16_GEMM=1 in gemm.cu) + online CPU/GPU prefill sharing (STRATA_PREFILL_CPU_SHARE=auto)
/// deliver ~3.8x faster 4K prefill with 96/96 greedy parity on RX 5600 XT + Ryzen 7 5700X.
inline std::vector<std::pair<std::string, std::string>> gfx101_discrete_fast_env(
    const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!gfx_arch_is_discrete_rdna1(gcn_arch)) return t;
    if (gfx101_fast_defaults_disabled(defaults026)) return t;
    t = {
        {"STRATA_HC_Q8", "1"},
        {"STRATA_HC_UPMIX", "1"},
        {"STRATA_RDNA_Q6K", "1"},
        {"STRATA_RDNA_KQ_ALL", "1"},
        {"STRATA_GR_RDNA", "1"},
        {"STRATA_ADAPT_FETCH", "2"},
        {"STRATA_Q4_ARCH", "1"},
        // Keep 3-pass non-WMMA LSA scan off on gfx101x: STRATA_Q4_ARCH=1 otherwise turns it on at >=64K,
        // regressing 160K qsa select 4.8x (57.6s -> 12.0s) and 160K prefill 548.7 -> 654.6 tok/s on RX 5600 XT.
        {"STRATA_QSA_LSA_SCAN", "0"},
        {"STRATA_MTP_BPE_PREFIX", "32768"},
        {"STRATA_MTP_2TIER_VOCAB", "1"},
        // Lossless speculative rejection sampling for sampled requests (temp >= 0.6; argmax below 0.6 / greedy).
        {"STRATA_SPEC_PROB", "1"},
        {"STRATA_SPEC_MIN_TEMP", "0.6"},
        {"STRATA_PREFILL_CPU_SHARE", "auto"},
        {"STRATA_PREFILL_CPU_SHARE_NT", "32"},
        {"STRATA_PREFILL_CPU_SHARE_MAX", "4096"},
        {"STRATA_SELECT_SIMT", "2"},
        {"STRATA_SELECT_ALT_MIN_TOKENS", "28672"},
    };
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx101_discrete_fast_env(const char* gcn_arch) {
    return gfx101_discrete_fast_env(gcn_arch, strata::qwen_defaults_026());
}

}  // namespace strata::core

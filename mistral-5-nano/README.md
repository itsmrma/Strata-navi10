# Mistral 5 Nano on Linux + AMD Navi 10 (RX 5600 XT 6 GB)

This directory contains the Linux + AMD HIP build, setup, launch, and benchmark tooling for running **Mistral 5 Nano** (95B-A7B MoE GGUF with MTP) at **256K context in Q8_0 KV** (`--ctx 262144 --kv q8_0`) on a headless Linux machine with an **AMD Radeon RX 5600 XT 6 GB (`gfx1010`)**, **AMD Ryzen 7 5700X (8C/16T Zen 3)**, and **32 GiB DDR4**.

## What was ported & optimized

1. **Upstream Strata `v0.2.42` + C2 runtime port to Linux / AMD HIP (`gfx1010`)**:
   - Full `ArchClass::RDNA1` profile (`engine/src/nemochonk/ncx/ncx_arch.hpp`), HIP build in `engine/src/nemochonk/hip/CMakeLists.txt` with `gfx1010` and `ncx_cpu_expert_c2.cpp`.
   - **Elastic 256K Q8_0 KV + Elastic Expert Pool on HIP VMM** (`ncx_kvarena.hpp`): uses `hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` with 4 KiB granularity on Linux KFD so VRAM stays dedicated to the expert pool at short context and smoothly grows KV up to 256K (~1.05 GiB for Q8_0 KV vs ~1.98 GiB for BF16).
   - **Q8_0 KV inside the 29 decode `hipGraph`s** (`ncx_c2_step.cu` / `ncx_c2_step.inc`): `k_dsa_append_q8_0` and `k_dsa_attn_q8_0` run natively inside captured `hipGraph`s with coherent `hipHostMallocCoherent` GPU->CPU doorbell polling.
   - **HIP DSA threshold filter** (`ncx_c2_dsa_pp.cu`): Wave32 LDS-tiled top-2048 selector works at up to 262,144 tokens with `--kv q8_0`, eliminating the large score matrix allocation.
   - **RDNA1 packed FP16 grouped MoE prefill** (`ncx_hip_iq.cuh`, `NCX_HIP_RDNA1_FP16=1`): uses native RDNA1 2x FP16 (`__hfma2` / `v_pk_fma_f16`) over 8-token expert groups with per-block normalized activations instead of emulated `sdot4`.
   - **RDNA1 FP16 GEMM trunk prefill** (`f16tc` via `hipblasGemmEx` FP16->FP32) + `IQ1_S`, `Q2_K`, `Q5_K`, `Q6_K` HIP codec support.
   - **Linux memory & CPU tuning**: AMDGPU sysfs VRAM accounting (`/sys/bus/pci/devices/<bus>/mem_info_vram_*`), Linux `madvise(MADV_DONTNEED)` RAM guard (`NCX_RAM_KEEP_GIB=1.5`), sysfs physical-core pinning (`NCX_CPU_PIN=1`), and AMD Zen user-space `monitorx`/`mwaitx` rest (`NCX_CPU_REST=1`).
   - **Server & dialect fixes** (`terminal/serve/`): full Tekken v15 tool-call repair, thinking budget handling, and OpenAI/Anthropic compatibility.

## Hardware measurements (RX 5600 XT `gfx1010` + Ryzen 7 5700X, Fedora Linux, ROCm 7.14)

The following measurements were executed directly on the target RX 5600 XT 6 GB + Ryzen 7 5700X machine:

| Check / Benchmark | Result |
|---|---|
| `nc_vmm_probe` (HIP VMM on `gfx1010` KFD) | **PASS** — VMM supported (`1`), granularity `4096 B`, remap & aliasing bit-exact (`0` diffs) |
| `nc_unit_test` (full GPU/CPU kernel suite) | **PASS** — all tests green (Q2_K..Q8_0, MXFP4, GDP, DSA 64K top-2048, MQA Q8_0 `q8_byte_diff=0`, MTP) |
| PCIe pinned H2D bandwidth | **13.99 GB/s** (64 MiB) / **13.72 GB/s** (4 MiB) — calibrates `NCX_C2_ASSIST_R=0.50` |
| `hipGraph` + coherent GPU->CPU doorbell (`launch_begin` + `launch_publish`) | **PASS** — `18.6 us/replay` across 50 replays, zero `hipStreamSynchronize` |
| C2 Q8_0 KV inside `hipGraph` vs `nc_kv_cache_append` + `nc_mqa_attention` | **PASS** — `k_byte_diff=0`, `v_byte_diff=0`, `attn_cos=1.0000000`, `max_abs=0.000000` |
| HIP DSA threshold filter (`launch_dsa_select`, `T=64`, `H=4`, `topk=2048`) | **PASS** — 64K: `2048/2048` exact recall in `6.02 ms`; 256K: `oob=0, dup=0` in `21.99 ms` |
| RDNA1 Decode A/B (`Q8_0`, `3072x3072`, `dp4a` vs packed FP16) | `M=1`: `0.044 ms` (`226.5 GB/s`) vs `0.043 ms` (`233.3 GB/s`, 1.03x); `M=6`: `0.058 ms` vs `0.100 ms` (`dp4a` **1.72x faster** -> kept `dp4a` for decode) |
| RDNA1 Grouped IQ4_XS MoE prefill (`T=64`, `E=8`, `K=10`) | `NCX_HIP_RDNA1_FP16=1`: **3.89 ms** vs `NCX_HIP_RDNA1_FP16=0`: **8.60 ms** (**2.21x faster**) |
| Ryzen 7 5700X `NcxCpuExpertPool` (`8T`, `avx2`, `PIN=1`, `REST=1` `monitorx`/`mwaitx`) | **PASS** — `0.14 ms` (`0.04 ms/expert`, 4x grouped IQ4_XS), zero faults |
| `terminal/serve/` NemoChonk test suite | **PASS** — `136/136` tests green (`dialect`, `kind`, `hold`, `serve_e2e`) |

> **Real end-to-end Mistral 5 Nano 95B-A7B GGUF (29.4 GB, `--ctx 262144 --kv q8_0 --spec 1 --dmtp5 gguf`) measured on RX 5600 XT 6 GB + Ryzen 7 5700X (Fedora desktop GUI, ~4.85 GiB free VRAM before load):**
>
> | Workload | Prefill | Decode | Notes |
> |---|---:|---:|---|
> | Direct engine (`34 -> 300` tokens, `DMTP-5`, `NCX_EARLY=0`) | `54 tok/s` | **53.9 tok/s** | `DMTP-5` accept `113/166` (`68.1%`), lookup `54/65` |
> | HTTP chat (`34 -> 274` tokens, `NCX_EARLY=1`, 29 `hipGraph`s) | — | **50.8 tok/s** | Reasoning + code, `DMTP-5` accept `78.6%` |
> | HTTP tool call (`get_weather`, `NCX_EARLY=1`) | — | **52.4 tok/s** | Valid OpenAI `tool_calls` JSON |
> | HTTP sustained (`1,200` tokens, `NCX_EARLY=1`) | — | **47.6 tok/s** | `reasoning_soft_landing` active, `45.1%` VRAM expert hit rate |
> | HTTP 18K prompt (`18,267` tokens + `295` decode, `prefill_super`) | **142 tok/s** (`9,216`/pass) | **42.4 tok/s** | Elastic Q8_0 KV + sparse DSA top-2048 inside 29 `hipGraph`s |
>
> *(Headless mode via `strata-mistral5.target` frees ~1.1 GiB extra VRAM for ~600+ additional hot experts in the VRAM pool.)*

## Quick start

1. **Build the HIP engine** (auto-detects system ROCm or Strata's TheRock `.venv`):

   ```bash
   ./mistral-5-nano/build.sh
   ```

2. **Extract the tokenizer and generate the headless 256K Q8_0 config** from your Mistral 5 Nano GGUF:

   ```bash
   ./mistral-5-nano/setup.sh /path/to/Mistral-5-Nano.gguf
   ```

3. **Serve locally or on LAN**:

   ```bash
   # Localhost (127.0.0.1:8080)
   ./mistral-5-nano/start.sh

   # LAN (0.0.0.0:8080 with API key)
   STRATA_API_KEY="change-me" STRATA_CONFIG="$PWD/mistral-5-nano/data/strata-mistral-5-nano.json" ./start-lan.sh
   ```

4. **Benchmark through the HTTP server**:

   ```bash
   python3 mistral-5-nano/bench.py --url http://127.0.0.1:8080 --model mistral-5-nano --sizes 18000,58000,235000
   ```

5. **Optional — Fedora GRUB headless boot entries (Qwen4 + Mistral 5 Nano)**:

   ```bash
   sudo bash fix-grub-strata.sh
   ```

   This creates/updates two Fedora BLS GRUB entries (keeping Windows as default if present) and enables `amd-fan-control-strata.service` for both:
   - `Fedora (Strata AI Headless - Qwen4)` → `systemd.unit=strata.target`
   - `Fedora (Strata AI Headless - Mistral 5 Nano)` → `systemd.unit=strata-mistral5.target`

## Coding agent client setup (privacy-first)

- **Qwen Code**: [docs/QWEN_CODE_CONFIG.md](../docs/QWEN_CODE_CONFIG.md)
- **OpenCode**: [docs/OPENCODE_CONFIG.md](../docs/OPENCODE_CONFIG.md)

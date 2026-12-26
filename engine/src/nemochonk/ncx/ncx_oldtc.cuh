// ncx_oldtc.cuh - prefill on tensor cores for Volta (sm_70) and Turing (sm_75), where TF32 and BF16 tensor cores do not exist (sp-pp-old lane).
// Included by ncx_kernels.cu (NVIDIA only).
//
// Trunk (M > 8 rows): the S8_K weights used to be dequantised to BF16 and handed to nc_bf16_linear, which on sm_70/75 without a scratch pointer fell back
// to a loop of 4-row GEMVs (one pass over the whole weight matrix per 4 tokens). Here the weights are dequantised to FP16 (the inverse FWHT128 is applied
// to the weights exactly as before), the activation is converted bf16 -> fp16, and cuBLAS runs an FP16 tensor-core GEMM with FP32 accumulation
// (ncx_main.cu qlin / qlin_f32). Weights keep 11 significant bits (q * scale rounded once), activations 11 bits (bf16 values are exact in FP16 unless
// their magnitude leaves [6e-5, 65504]; values above the range saturate).
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cuda_fp16.h>

// q8 -> FP16 [N,K] (with the inverse FWHT128 over the columns), block per row (same arithmetic as k_dequant_q8, rounded to FP16 instead of BF16)
__global__ void k_dequant_q8_h(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __half* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f));
        __syncthreads();
    }
}
void launch_dequant_q8_h(const int8_t* q, const float* sc, int N, int K, bool fwht, __half* out, cudaStream_t st) {
    k_dequant_q8_h<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

__global__ void k_bf16_to_h(const __nv_bfloat16* __restrict__ x, __half* __restrict__ out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}
__global__ void k_bf16_to_h_vec4(const uint2* __restrict__ x, uint2* __restrict__ out, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 v = x[i];
    const float a0 = fminf(fmaxf(__uint_as_float(v.x << 16), -65504.f), 65504.f);
    const float a1 = fminf(fmaxf(__uint_as_float(v.x & 0xFFFF0000u), -65504.f), 65504.f);
    const float a2 = fminf(fmaxf(__uint_as_float(v.y << 16), -65504.f), 65504.f);
    const float a3 = fminf(fmaxf(__uint_as_float(v.y & 0xFFFF0000u), -65504.f), 65504.f);
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 pk;
    memcpy(&pk.x, &h01, 4);
    memcpy(&pk.y, &h23, 4);
    out[i] = pk;
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (!n) return;
    if ((n & 3u) == 0u && (((uintptr_t)x | (uintptr_t)out) & 7u) == 0u) {
        const size_t n4 = n >> 2;
        k_bf16_to_h_vec4<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<const uint2*>(x), reinterpret_cast<uint2*>(out), n4);
    } else {
        k_bf16_to_h<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
    }
}

// c[M][nn] (float, the GEMM tile of the output columns n0 .. n0+nn) -> y[M][N]
template <typename OutT>
__global__ void k_slice_out(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const int j = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int m = (int)blockIdx.y;
    if (j >= nn || m >= M) return;
    y[(size_t)m * N + n0 + j] = cvt_out<OutT>(c[(size_t)m * nn + j]);
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    if (M <= 0 || nn <= 0) return;
    k_slice_out<__nv_bfloat16><<<dim3((unsigned)((nn + 255) / 256), (unsigned)M), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    if (M <= 0 || nn <= 0) return;
    k_slice_out<float><<<dim3((unsigned)((nn + 255) / 256), (unsigned)M), 256, 0, st>>>(c, M, nn, N, n0, y);
}

#if defined(STRATA_USE_HIP)
// Native RDNA1 (gfx1010/1011/1012) double-buffered LDS 64x64x32 GEMM using 2x-rate packed FP16 (v_pk_fma_f16)
// with 16-element FP16->FP32 chunked accumulation and fused BF16/FP32 output write.
// Replaces slow generic rocBLAS HS_fallback_gfx1010 + c32 VRAM round-trip + k_slice_out on Navi 10.
// Computes Y[M, out_ld] at column offset y_col0 = A[M, K] * W[N, K]^T (both row-major __half, K % 8 == 0).
template <typename OutT>
__global__ void __launch_bounds__(256, 2) k_gemm_f16_r1(
    const __half* __restrict__ w16, const __half* __restrict__ a16,
    int M, int N, int K, int out_ld, int y_col0, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;        // 0..15 -> rows 4*tm .. 4*tm+3
    const int tn = tid & 15;        // 0..15 -> cols 4*tn .. 4*tn+3
    const int m0 = (int)blockIdx.y * 64;
    const int n0 = (int)blockIdx.x * 64;

    // Transposed [2][16 k-pairs][68 padded rows/cols] -> conflict-free 128-bit ds_read_b128 (17.4 KiB total)
    alignas(16) __shared__ uint32_t sa[2][16][68];
    alignas(16) __shared__ uint32_t sw[2][16][68];

    const int lr = tid >> 2;        // 0..63
    const int lc = (tid & 3) * 8;   // 0, 8, 16, 24 halves
    const int kp0 = (tid & 3) * 4;  // 0, 4, 8, 12 half2 pairs
    const int gm = m0 + lr;
    const int gn = n0 + lr;

    auto load_a = [&](int k0) -> uint4 {
        return (gm < M && k0 + lc < K)
            ? *reinterpret_cast<const uint4*>(a16 + (size_t)gm * K + k0 + lc)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0) -> uint4 {
        return (gn < N && k0 + lc < K)
            ? *reinterpret_cast<const uint4*>(w16 + (size_t)gn * K + k0 + lc)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_s = [&](uint4 v, uint32_t (&s)[16][68]) {
        s[kp0 + 0][lr] = v.x;
        s[kp0 + 1][lr] = v.y;
        s[kp0 + 2][lr] = v.z;
        s[kp0 + 3][lr] = v.w;
    };

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (K > 0) {
        uint4 va_nxt = load_a(0);
        uint4 vw_nxt = load_w(0);
        store_s(va_nxt, sa[0]);
        store_s(vw_nxt, sw[0]);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va_nxt = load_a(k0 + 32);
                vw_nxt = load_w(k0 + 32);
            }
            // Two 16-element sub-chunks per 32-element K-tile: 8x v_pk_fma_f16 then fold to FP32
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                __half2 hacc[4][4];
                const int kb = sub * 8;
                {
                    const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][kb][tm * 4]);
                    const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][kb][tn * 4]);
                    __half2 va[4], vb[4];
                    __builtin_memcpy(va, &a4, 16);
                    __builtin_memcpy(vb, &b4, 16);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hmul2(va[i], vb[j]);
                }
                #pragma unroll
                for (int ks = 1; ks < 8; ++ks) {
                    const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][kb + ks][tm * 4]);
                    const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][kb + ks][tn * 4]);
                    __half2 va[4], vb[4];
                    __builtin_memcpy(va, &a4, 16);
                    __builtin_memcpy(vb, &b4, 16);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hfma2(va[i], vb[j], hacc[i][j]);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            }
            if (has_nxt) {
                store_s(va_nxt, sa[buf ^ 1]);
                store_s(vw_nxt, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = m0 + tm * 4 + i;
        if (t >= M) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = n0 + tn * 4 + j;
            if (r < N) y[(size_t)t * out_ld + y_col0 + r] = cvt_out<OutT>(acc[i][j]);
        }
    }
#else
    (void)w16; (void)a16; (void)M; (void)N; (void)K; (void)out_ld; (void)y_col0; (void)y;
#endif
}

// High-throughput 128x64x32 (8x4/thread, 256 threads, SUB=16 fold) RDNA1 v_pk_fma_f16 GEMM (~7.75 TF vs ~1.93 TF rocBLAS = 4.0x)
template <typename OutT>
__global__ void __launch_bounds__(256, 2) k_gemm_f16_r1_128x64(
    const __half* __restrict__ w16, const __half* __restrict__ a16,
    int M, int N, int K, int out_ld, int y_col0, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;        // 0..15
    const int tn = tid & 15;        // 0..15
    const int m0 = (int)blockIdx.y * 128;
    const int n0 = (int)blockIdx.x * 64;

    alignas(16) __shared__ uint32_t sa[2][16][132];
    alignas(16) __shared__ uint32_t sw[2][16][68];

    const int lr = tid >> 2;        // 0..63
    const int lc = (tid & 3) * 8;   // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;  // 0, 4, 8, 12
    const int gn = n0 + lr;

    auto load_a = [&](int k0, int p) -> uint4 {
        const int gm = m0 + lr + p * 64;
        return (gm < M && k0 + lc < K)
            ? *reinterpret_cast<const uint4*>(a16 + (size_t)gm * K + k0 + lc)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0) -> uint4 {
        return (gn < N && k0 + lc < K)
            ? *reinterpret_cast<const uint4*>(w16 + (size_t)gn * K + k0 + lc)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](uint4 v0, uint4 v1, uint32_t (&s)[16][132]) {
        s[kp0 + 0][lr] = v0.x;      s[kp0 + 1][lr] = v0.y;      s[kp0 + 2][lr] = v0.z;      s[kp0 + 3][lr] = v0.w;
        s[kp0 + 0][lr + 64] = v1.x; s[kp0 + 1][lr + 64] = v1.y; s[kp0 + 2][lr + 64] = v1.z; s[kp0 + 3][lr + 64] = v1.w;
    };
    auto store_w = [&](uint4 v, uint32_t (&s)[16][68]) {
        s[kp0 + 0][lr] = v.x; s[kp0 + 1][lr] = v.y; s[kp0 + 2][lr] = v.z; s[kp0 + 3][lr] = v.w;
    };

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (K > 0) {
        uint4 va0 = load_a(0, 0), va1 = load_a(0, 1), vw = load_w(0);
        store_a(va0, va1, sa[0]);
        store_w(vw, sw[0]);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va0 = load_a(k0 + 32, 0);
                va1 = load_a(k0 + 32, 1);
                vw = load_w(k0 + 32);
            }
            __half2 hacc[8][4];
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const uint4 a4_0 = *reinterpret_cast<const uint4*>(&sa[buf][ks][tm * 4]);
                const uint4 a4_1 = *reinterpret_cast<const uint4*>(&sa[buf][ks][64 + tm * 4]);
                const uint4 b4   = *reinterpret_cast<const uint4*>(&sw[buf][ks][tn * 4]);
                __half2 va[8], vb[4];
                __builtin_memcpy(&va[0], &a4_0, 16);
                __builtin_memcpy(&va[4], &a4_1, 16);
                __builtin_memcpy(vb, &b4, 16);
                if (ks == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hmul2(va[i], vb[j]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hfma2(va[i], vb[j], hacc[i][j]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            if (has_nxt) {
                store_a(va0, va1, sa[buf ^ 1]);
                store_w(vw, sw[buf ^ 1]);
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = m0 + p * 64 + tm * 4 + i;
            if (t >= M) continue;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n0 + tn * 4 + j;
                if (r < N) y[(size_t)t * out_ld + y_col0 + r] = cvt_out<OutT>(acc[p * 4 + i][j]);
            }
        }
#else
    (void)w16; (void)a16; (void)M; (void)N; (void)K; (void)out_ld; (void)y_col0; (void)y;
#endif
}

void launch_gemm_f16_r1_bf16(const __half* w16, const __half* a16, int M, int N, int K,
                             int out_ld, int y_col0, __nv_bfloat16* y, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M >= 96) {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 127) / 128));
        k_gemm_f16_r1_128x64<__nv_bfloat16><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    } else {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        k_gemm_f16_r1<__nv_bfloat16><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    }
}

void launch_gemm_f16_r1_f32(const __half* w16, const __half* a16, int M, int N, int K,
                            int out_ld, int y_col0, float* y, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M >= 96) {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 127) / 128));
        k_gemm_f16_r1_128x64<float><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    } else {
        dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64));
        k_gemm_f16_r1<float><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    }
}
#endif

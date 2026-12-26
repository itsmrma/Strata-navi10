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
// Native RDNA1 (gfx1010/1011/1012) double-buffered LDS tiled GEMMs using 2x-rate packed FP16 (v_pk_fma_f16)
// with zero-conflict XOR LDS swizzle, L2 M-strip tile swizzle, CU-aware tile dispatch (BM=16/32/64/128),
// native FP16 or on-the-fly BF16->FP16 loads, and fused BF16/FP32 output write.
// Replaces slow generic rocBLAS HS/BS/BB_fallback_gfx1010 on Navi 10.
// Computes Y[M, out_ld] at column offset y_col0 = A[M, K] * W[N, K]^T (row-major FP16 or BF16, K % 8 == 0).
__device__ __forceinline__ uint4 r1_bf16x8_to_f16x8(uint4 v) {
    auto cvt2 = [](uint32_t b2) -> uint32_t {
        const float f0 = fminf(fmaxf(__uint_as_float(b2 << 16), -65504.0f), 65504.0f);
        const float f1 = fminf(fmaxf(__uint_as_float(b2 & 0xFFFF0000u), -65504.0f), 65504.0f);
        const __half2 h = __floats2half2_rn(f0, f1);
        uint32_t out;
        __builtin_memcpy(&out, &h, 4);
        return out;
    };
    return make_uint4(cvt2(v.x), cvt2(v.y), cvt2(v.z), cvt2(v.w));
}

template <int BM, bool IS_BF16, typename OutT>
__global__ void __launch_bounds__((BM / 4) * 16, 2) k_gemm_f16_r1(
    const uint16_t* __restrict__ w16, const uint16_t* __restrict__ a16,
    int M, int N, int K, int out_ld, int y_col0, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    constexpr int BN = 64;
    constexpr int NTH = (BM / 4) * 16;          // 64 (BM=16), 128 (BM=32), 256 (BM=64)
    constexpr int SA_STRIDE = (BM < 32) ? 32 : BM;
    constexpr int SW_STRIDE = 64;
    constexpr int W_ITERS = (BN * 4) / NTH;     // 4 (BM=16), 2 (BM=32), 1 (BM=64)

    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;                    // 0 .. BM/4 - 1
    const int tn = tid & 15;                    // 0 .. 15

    // L2 M-strip tile swizzle (kGrpM=8 keeps A-strip hot in 3 MB L2 across N-tiles)
    constexpr int kGrpM = 8;
    const int n_grid = (int)gridDim.x;
    const int m_grid = (int)gridDim.y;
    const int lin = (int)blockIdx.y * n_grid + (int)blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin - grp_id * grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * BM;
    const int n0 = (in_grp / m_in_grp) * BN;

    alignas(16) __shared__ uint32_t sa[2][16][SA_STRIDE];
    alignas(16) __shared__ uint32_t sw[2][16][SW_STRIDE];

    const int lr_a = tid >> 2;                  // 0 .. BM-1
    const int lc = (tid & 3) * 8;               // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;              // 0, 4, 8, 12
    const int wswiz = (kp0 & 12) << 1;          // 0, 8, 16, 24 -> 0-conflict ds_write_b32 & 16B-aligned ds_read_b128
    const int gm = m0 + lr_a;

    auto load_a = [&](int k0) -> uint4 {
        if (gm < M && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(a16 + (size_t)gm * K + k0 + lc);
            if constexpr (IS_BF16) v = r1_bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0, uint4 (&vw)[W_ITERS]) {
        #pragma unroll
        for (int p = 0; p < W_ITERS; ++p) {
            const int gn = n0 + lr_a + p * BM;
            if (gn < N && k0 + lc < K) {
                uint4 v = *reinterpret_cast<const uint4*>(w16 + (size_t)gn * K + k0 + lc);
                if constexpr (IS_BF16) v = r1_bf16x8_to_f16x8(v);
                vw[p] = v;
            } else {
                vw[p] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_a = [&](uint4 v, uint32_t (&s)[16][SA_STRIDE]) {
        const int col = lr_a ^ wswiz;
        s[kp0 + 0][col] = v.x;
        s[kp0 + 1][col] = v.y;
        s[kp0 + 2][col] = v.z;
        s[kp0 + 3][col] = v.w;
    };
    auto store_w = [&](const uint4 (&vw)[W_ITERS], uint32_t (&s)[16][SW_STRIDE]) {
        #pragma unroll
        for (int p = 0; p < W_ITERS; ++p) {
            const int col = (lr_a + p * BM) ^ wswiz;
            s[kp0 + 0][col] = vw[p].x;
            s[kp0 + 1][col] = vw[p].y;
            s[kp0 + 2][col] = vw[p].z;
            s[kp0 + 3][col] = vw[p].w;
        }
    };

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    if (K > 0) {
        uint4 va_nxt = load_a(0);
        uint4 vw_nxt[W_ITERS];
        load_w(0, vw_nxt);
        store_a(va_nxt, sa[0]);
        store_w(vw_nxt, sw[0]);
        __syncthreads();

        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va_nxt = load_a(k0 + 32);
                load_w(k0 + 32, vw_nxt);
            }
            __half2 hacc[4][4];
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int rswiz = (ks & 12) << 1;
                const uint4 a4 = *reinterpret_cast<const uint4*>(&sa[buf][ks][(tm * 4) ^ rswiz]);
                const uint4 b4 = *reinterpret_cast<const uint4*>(&sw[buf][ks][(tn * 4) ^ rswiz]);
                __half2 va[4], vb[4];
                __builtin_memcpy(va, &a4, 16);
                __builtin_memcpy(vb, &b4, 16);
                if (ks == 0) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hmul2(va[i], vb[j]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) hacc[i][j] = __hfma2(va[i], vb[j], hacc[i][j]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            if (has_nxt) {
                store_a(va_nxt, sa[buf ^ 1]);
                store_w(vw_nxt, sw[buf ^ 1]);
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

// High-throughput 128x64x32 (8x4/thread, 256 threads) RDNA1 v_pk_fma_f16 GEMM (~7.75+ TF vs ~1.93 TF rocBLAS)
template <bool IS_BF16, typename OutT, bool SUB32 = false>
__global__ void __launch_bounds__(256, 2) k_gemm_f16_r1_128x64(
    const uint16_t* __restrict__ w16, const uint16_t* __restrict__ a16,
    int M, int N, int K, int out_ld, int y_col0, OutT* __restrict__ y) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__))
    const int tid = (int)threadIdx.x;
    const int tm = tid >> 4;        // 0..15
    const int tn = tid & 15;        // 0..15

    // L2 M-strip tile swizzle (kGrpM=4 -> 512 rows of A stay resident in 3 MB L2 on RX 5600 XT)
    constexpr int kGrpM = 4;
    const int n_grid = (int)gridDim.x;
    const int m_grid = (int)gridDim.y;
    const int lin = (int)blockIdx.y * n_grid + (int)blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin - grp_id * grp_sz;
    const int m0 = (first_m + (in_grp % m_in_grp)) * 128;
    const int n0 = (in_grp / m_in_grp) * 64;

    alignas(16) __shared__ uint32_t sa[2][16][128];
    alignas(16) __shared__ uint32_t sw[2][16][64];

    const int lr = tid >> 2;        // 0..63
    const int lc = (tid & 3) * 8;   // 0, 8, 16, 24
    const int kp0 = (tid & 3) * 4;  // 0, 4, 8, 12
    const int wswiz = (kp0 & 12) << 1;
    const int lr_sw = lr ^ wswiz;
    const int gn = n0 + lr;

    auto load_a = [&](int k0, int p) -> uint4 {
        const int gm = m0 + lr + p * 64;
        if (gm < M && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(a16 + (size_t)gm * K + k0 + lc);
            if constexpr (IS_BF16) v = r1_bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_w = [&](int k0) -> uint4 {
        if (gn < N && k0 + lc < K) {
            uint4 v = *reinterpret_cast<const uint4*>(w16 + (size_t)gn * K + k0 + lc);
            if constexpr (IS_BF16) v = r1_bf16x8_to_f16x8(v);
            return v;
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](uint4 v0, uint4 v1, uint32_t (&s)[16][128]) {
        s[kp0 + 0][lr_sw] = v0.x;      s[kp0 + 1][lr_sw] = v0.y;      s[kp0 + 2][lr_sw] = v0.z;      s[kp0 + 3][lr_sw] = v0.w;
        s[kp0 + 0][64 + lr_sw] = v1.x; s[kp0 + 1][64 + lr_sw] = v1.y; s[kp0 + 2][64 + lr_sw] = v1.z; s[kp0 + 3][64 + lr_sw] = v1.w;
    };
    auto store_w = [&](uint4 v, uint32_t (&s)[16][64]) {
        s[kp0 + 0][lr_sw] = v.x; s[kp0 + 1][lr_sw] = v.y; s[kp0 + 2][lr_sw] = v.z; s[kp0 + 3][lr_sw] = v.w;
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

        __half2 hacc[8][4];
        int buf = 0;
        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32, buf ^= 1) {
            const bool has_nxt = (k0 + 32 < K);
            if (has_nxt) {
                va0 = load_a(k0 + 32, 0);
                va1 = load_a(k0 + 32, 1);
                vw = load_w(k0 + 32);
            }
            const bool reset_hacc = !SUB32 || ((k0 & 32) == 0);
            const bool fold_hacc  = !SUB32 || ((k0 & 32) != 0) || !has_nxt;
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int rswiz = (ks & 12) << 1;
                const int a_col = (tm * 4) ^ rswiz;
                const int b_col = (tn * 4) ^ rswiz;
                const uint4 a4_0 = *reinterpret_cast<const uint4*>(&sa[buf][ks][a_col]);
                const uint4 a4_1 = *reinterpret_cast<const uint4*>(&sa[buf][ks][64 + a_col]);
                const uint4 b4   = *reinterpret_cast<const uint4*>(&sw[buf][ks][b_col]);
                __half2 va[8], vb[4];
                __builtin_memcpy(&va[0], &a4_0, 16);
                __builtin_memcpy(&va[4], &a4_1, 16);
                __builtin_memcpy(vb, &b4, 16);
                if (ks == 0 && reset_hacc) {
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
            if (fold_hacc) {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += __low2float(hacc[i][j]) + __high2float(hacc[i][j]);
            }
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

static inline int r1_device_cu_count() {
    static int s_cus = 0;
    if (s_cus <= 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.multiProcessorCount > 0) {
            // On RDNA1 (gfx101x), multiProcessorCount reports WGPs (18 WGPs = 36 CUs on RX 5600 XT).
            s_cus = prop.multiProcessorCount * 2;
        } else {
            s_cus = 36;
        }
    }
    return s_cus;
}

template <bool IS_BF16, typename OutT>
static inline void dispatch_gemm_r1(const uint16_t* w16, const uint16_t* a16, int M, int N, int K,
                                    int out_ld, int y_col0, OutT* y, cudaStream_t st) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    static const bool use_sub32 = [] {
        const char* v = std::getenv("NCX_RDNA1_PKF16_SUB32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const int num_cus = r1_device_cu_count();
    const int target = 2 * num_cus;
    const int bn = (N + 63) / 64;
    int bm;
    if (M >= 96 && bn * ((M + 127) / 128) >= target) bm = 128;
    else if (M > 32 && bn * ((M + 63) / 64) >= target) bm = 64;
    else if (M > 16 && bn * ((M + 31) / 32) >= target) bm = 32;
    else if (M > 32 && bn * ((M + 63) / 64) >= num_cus) bm = 64;
    else if (M > 16 && bn * ((M + 31) / 32) >= num_cus) bm = 32;
    else bm = 16;

    if (bm == 16) {
        dim3 grid((unsigned)bn, (unsigned)((M + 15) / 16));
        k_gemm_f16_r1<16, IS_BF16, OutT><<<grid, 64, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    } else if (bm == 32) {
        dim3 grid((unsigned)bn, (unsigned)((M + 31) / 32));
        k_gemm_f16_r1<32, IS_BF16, OutT><<<grid, 128, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    } else if (bm == 64) {
        dim3 grid((unsigned)bn, (unsigned)((M + 63) / 64));
        k_gemm_f16_r1<64, IS_BF16, OutT><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
    } else {
        dim3 grid((unsigned)bn, (unsigned)((M + 127) / 128));
        if (use_sub32) {
            k_gemm_f16_r1_128x64<IS_BF16, OutT, true><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
        } else {
            k_gemm_f16_r1_128x64<IS_BF16, OutT, false><<<grid, 256, 0, st>>>(w16, a16, M, N, K, out_ld, y_col0, y);
        }
    }
}

void launch_gemm_f16_r1_bf16(const __half* w16, const __half* a16, int M, int N, int K,
                             int out_ld, int y_col0, __nv_bfloat16* y, cudaStream_t st) {
    dispatch_gemm_r1<false, __nv_bfloat16>(reinterpret_cast<const uint16_t*>(w16), reinterpret_cast<const uint16_t*>(a16), M, N, K, out_ld, y_col0, y, st);
}

void launch_gemm_f16_r1_f32(const __half* w16, const __half* a16, int M, int N, int K,
                            int out_ld, int y_col0, float* y, cudaStream_t st) {
    dispatch_gemm_r1<false, float>(reinterpret_cast<const uint16_t*>(w16), reinterpret_cast<const uint16_t*>(a16), M, N, K, out_ld, y_col0, y, st);
}

void launch_gemm_bf16_r1_bf16(const __nv_bfloat16* w, const __nv_bfloat16* a, int M, int N, int K,
                              int out_ld, int y_col0, __nv_bfloat16* y, cudaStream_t st) {
    dispatch_gemm_r1<true, __nv_bfloat16>(reinterpret_cast<const uint16_t*>(w), reinterpret_cast<const uint16_t*>(a), M, N, K, out_ld, y_col0, y, st);
}

void launch_gemm_bf16_r1_f32(const __nv_bfloat16* w, const __nv_bfloat16* a, int M, int N, int K,
                             int out_ld, int y_col0, float* y, cudaStream_t st) {
    dispatch_gemm_r1<true, float>(reinterpret_cast<const uint16_t*>(w), reinterpret_cast<const uint16_t*>(a), M, N, K, out_ld, y_col0, y, st);
}
#endif

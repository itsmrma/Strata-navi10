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

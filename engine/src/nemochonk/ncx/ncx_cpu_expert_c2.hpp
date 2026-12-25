// ncx_cpu_expert_c2.hpp - AVX2 row kernels for the low-bit GGUF codes of the routed experts (IQ2_XXS, IQ2_XS, IQ3_XXS,
// IQ1_S, Q2_K), fed with activations that are already quantised: the caller quantises each vector once and shares it
// between all the rows, tasks and experts that read it. Results are those of ggml's vec_dot, bit for bit.
// Only called after cpu_has("avx2") (and BMI1) said yes. No CUDA, no pack headers.
// NCX_C2_CPU=0 gives the former kernels back (ncx_cpu_expert_iq_avx2.cpp). A processor with AVX-512 keeps its own path, unless
// NCX_CPU_ISA=avx2 is set.
#pragma once
#include "ncx_iq_codec.cuh"

#include <cstddef>
#include <cstdint>

namespace ncx::cpux {

// 256 activations as ggml's block_q8_K: x ~ d * qs. The kernels read nothing else.
struct alignas(64) C2Act {
    float d;               // 1 / inv with inv = 127 / amax (0 when the 256 values are 0)
    int16_t sum16[16];     // sums of 16 consecutive qs (Q2_K)
    int16_t sum32[8];      // sums of 32 (IQ1_S)
    alignas(64) int8_t qs[256];
};

// codes that have a kernel here
constexpr bool c2_code(int code) {
    return code == DC_IQ2_XXS || code == DC_IQ2_XS || code == DC_IQ3_XXS || code == DC_IQ1_S || code == DC_Q2_K;
}

constexpr int C2_MMAX = 4;     // activation sets decoded together

// x[256 * nb] -> q[nb]: same values as quantize_row_q8_K, except that d and qs may both have the opposite sign
void c2_quantize(const float* x, int nb, C2Act* q);

// outs[m][i] = row r0 + i of the [rows x K] matrix at base, times xs[m] (K / 256 blocks, 64 at most), for i < nrows,
// m < M <= C2_MMAX.
// next: where the calling thread will read after this range (prefetched near the end), or null.
void c2_rows_dot(int code, const uint8_t* base, int K, int r0, int nrows, const C2Act* const* xs, int M, float* const* outs,
                 const uint8_t* next = nullptr);

// brings the start of a range into the cache, up to where its c2_rows_dot starts to prefetch (when `next` did not announce it)
void c2_prefetch(const uint8_t* p);

}  // namespace ncx::cpux

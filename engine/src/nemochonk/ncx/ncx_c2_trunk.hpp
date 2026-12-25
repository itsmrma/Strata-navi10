// ncx_c2_trunk.hpp - trunk products of Contour C2-Lite while it writes (1 to 8 rows per pass), for the NVIDIA cards of
// compute capability 9.0 and later.  Same arithmetic as ncx_iq_trunk.cuh (activations rounded to int8 per 32 values), read
// with wide aligned loads, one or two launches per product.  Kernels in ncx_c2_trunk.cu, checks and timings in ncx_c2_trunk_test.cu.
// NCX_C2_TRUNK=0 gives the former path back: launch_gemv_iq_bf16 and launch_gemv_iq_f32, the kernels of ncx_iq_trunk.cuh.
//
// Every product goes through ncpdl::launch and waits for its predecessor before it reads activations or writes anything, so the
// calls mix with the other kernels of a stream and can be captured in a CUDA graph.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncx::c2 {

// Q6_K has a second, loss-free layout, made by launch_relayout: per row, the codes of all blocks (192 B each), then the scales
// (16 B each), then the halves d, padded to 16 B.  Its blocks of 210 B are only 2-byte aligned, which costs one lane 11 loads
// for 16 weights; laid out, 5 loads for 64 weights.  The products take both; the other formats are read in GGUF order.
enum : int { L_Q6_K = 60 };

// NCX_C2_TRUNK=0 gives the former path back (the caller tests it, once, when it loads the matrices)
bool trunk_on();
// true when the products below take a matrix [N, K] of this GGUF code: ncx::C_Q4_K, C_Q5_K, C_Q6_K, C_Q8_0 or C_IQ4_XS, N a
// multiple of 8, K a multiple of 256 from 256 to 12,288
bool trunk_supported(int code, int64_t N, int64_t K);

// ---- layouts ----
int layout_for(int code);                                    // L_Q6_K for Q6_K, else the code itself: GGUF order
size_t layout_bytes(int layout, int64_t N, int64_t K);       // bytes of [N, K] on the card
// GGUF bytes src -> layout_for(code) in dst (both on the card, not the same buffer); a copy when the layout is the GGUF order
void launch_relayout(int code, const uint8_t* src, uint8_t* dst, int64_t N, int64_t K, cudaStream_t st);
// L_Q6_K -> BF16 / FP16, the same bits as ncx::launch_decode_bf16 on the GGUF bytes (long passes decode the matrix)
void launch_layout_decode_bf16(const uint8_t* src, int64_t N, int64_t K, __nv_bfloat16* out, cudaStream_t st);
void launch_layout_decode_h(const uint8_t* src, int64_t N, int64_t K, __half* out, cudaStream_t st);

// ---- products, 1 <= M <= 8 rows ----
struct Mat {
    int layout = 0;                 // GGUF code, or L_Q6_K
    const uint8_t* raw = nullptr;
    int N = 0, K = 0;
};
// Activations rounded by launch_quant, for several products of the same ones: q [M][K], s [M][K / 32] = (d, d * sum of the codes)
struct Quant {
    int8_t* q = nullptr;            // 16-byte aligned, on the card
    float2* s = nullptr;
};
// The activations x [M][K], BF16 or F32; relu2: relu(clamp * tanh(x / clamp))^2 is applied first (act_relu2 of ncx_kernels.cu)
struct Act {
    const void* x = nullptr;
    bool f32 = false, relu2 = false;
    float clamp = 0.f;
    Quant rounded;
    Act() = default;
    explicit Act(const Quant& r) : rounded(r) {}
    Act(const __nv_bfloat16* p, bool r = false, float c = 0.f) : x(p), relu2(r), clamp(c) {}
    Act(const float* p, bool r = false, float c = 0.f) : x(p), f32(true), relu2(r), clamp(c) {}
};
// The rounding alone (int8 per 32 values, the numbers of iq_quant32_warp).  The products see to it themselves when they are given x
void launch_quant(const Act& x, int M, int K, const Quant& to, cudaStream_t st);
// y [M][N] = x W^T
void launch_lin(const Mat& w, const Act& x, int M, __nv_bfloat16* y, cudaStream_t st);
void launch_lin(const Mat& w, const Act& x, int M, float* y, cudaStream_t st);
// The product, then what nc_wide_write does with it (rounded to BF16, prebaked factors), in one launch:
//   streams [M][3][N]:  s[r] = s[r] * rp[r] + wp[r] * (y + extra)
struct Residual {
    float* streams = nullptr;
    const float* wp = nullptr;              // write factors [3], on the card
    const float* rp = nullptr;              // retention factors [3], on the card
    const __nv_bfloat16* extra = nullptr;   // second update [M][N], or null
};
void launch_lin_residual(const Mat& w, const Act& x, int M, const Residual& r, cudaStream_t st);
// Several matrices with the same K, the same activations: one launch.  y[i]: [M][ld[i]]
constexpr int MANY_MAX = 6;
void launch_lin_many(const Mat* w, __nv_bfloat16* const* y, const int* ld, int n, const Act& x, int M, cudaStream_t st);
// The six inputs of a GDP layer: q, k, v, gate, alpha, beta side by side in dst [M][sum of N]
void launch_gdp_inputs(const Mat w[6], const __nv_bfloat16* x, int M, __nv_bfloat16* dst, cudaStream_t st);

// Rounded activations of the products that round them with a kernel of their own (several rows, K > 4096, captured graphs): 120 KB per
// stream, 4 streams at most.  Made on first use, but not while a graph is captured: call it at load for each stream.
void trunk_scratch(cudaStream_t st);

}  // namespace ncx::c2

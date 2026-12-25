// ncx_c2_trunk_pp.hpp - trunk products of Contour C2-Lite while it reads (9 to 4,096 rows per pass and more), for the NVIDIA cards
// of compute capability 9.0 and later.  Companion of ncx_c2_trunk.hpp (1 to 8 rows): the same matrices (Mat), the same activations
// (Act).  Kernels in ncx_c2_trunk_pp.cu, checks and timings in ncx_c2_trunk_pp_test.cu.
//
// The former path decodes a matrix to BF16 and multiplies in BF16 (cuBLAS), 0.25% from the exact sums.  NCX_C2_TPP chooses:
//   0  the former path, the caller's
//   1  int8, the arithmetic of the writing products and of llama.cpp: activations rounded per 32 values (iq_quant32_warp), the codes of
//      the file unchanged, an integer sum per block of 32 weights, scaled and added in FP32.  1% from the exact sums, because of the
//      activations.  The matrices in Q6_K go in FP16
//   2  FP16: weights to 11 bits, BF16 activations as they are.  0.1% from the exact sums (0.2% once written in BF16).  The default: on a
//      text of 20,000 tokens it is closer to llama.cpp than int8 (mean KL 3.98e-3 against 4.41e-3 on the model's own turn), and a read
//      of 4,096 to 16,000 tokens takes 2 to 6% longer
//
// Every launch goes through ncpdl::launch and waits for its predecessor before it reads activations or writes anything.
#pragma once
#include "ncx_c2_trunk.hpp"

namespace ncx::c2 {

int tpp_mode();                 // NCX_C2_TPP, read once; 2 by default
void tpp_set_mode(int mode);    // for the test program
inline bool tpp_on() { return tpp_mode() != 0; }
// true when the products below take a matrix [N, K] of this layout: Q4_K, Q5_K, Q8_0, IQ4_XS in GGUF order, Q6_K in GGUF order or
// L_Q6_K; K a multiple of 256 from 256 to 12,288, any N
bool tpp_supported(int layout, int64_t N, int64_t K);

// Working memory of the products, on the card: rounded activations, then a slice of the matrix, unpacked.  Nothing in it survives a
// call.  A call splits its rows of activations when they do not fit; tpp_scratch_min is the least it can work with (18.1 MB at most).
struct Scratch {
    void* p = nullptr;      // 256-byte aligned
    size_t bytes = 0;
};
size_t tpp_scratch_min(int64_t K);

// y [M][ld] = x W^T, M >= 1, ld >= N; a row of y depends on the same row of x only, to the last bit, whatever M.  x is not modified
void launch_tpp(const Mat& w, const Act& x, int M, __nv_bfloat16* y, int ld, const Scratch& tmp, cudaStream_t st);
void launch_tpp(const Mat& w, const Act& x, int M, float* y, int ld, const Scratch& tmp, cudaStream_t st);
// Several matrices with the same K, the same activations, rounded once.  y[i]: [M][ld[i]]
void launch_tpp_many(const Mat* w, __nv_bfloat16* const* y, const int* ld, int n, const Act& x, int M, const Scratch& tmp, cudaStream_t st);
// The six inputs of a GDP layer: q, k, v, gate, alpha, beta side by side in dst [M][sum of N]
void launch_tpp_gdp_inputs(const Mat w[6], const __nv_bfloat16* x, int M, __nv_bfloat16* dst, const Scratch& tmp, cudaStream_t st);

}  // namespace ncx::c2

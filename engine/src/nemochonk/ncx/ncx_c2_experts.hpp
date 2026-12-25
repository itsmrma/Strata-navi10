// ncx_c2_experts.hpp - the routed experts held by the card while Contour C2-Lite writes (1 to 8 rows per pass), for the NVIDIA cards of
// compute capability 9.0 and later.  Same numbers, bit for bit, as launch_expert_pairs with the int8 GGUF kernels of ncx_iq_experts.cuh
// (k_iq_w1_single / k_iq_w2_single and their versions for several rows), whatever the number of rows; NCX_C2_XW=0 gives those back.
// Kernels in ncx_c2_experts.cu, checks and timings in ncx_c2_experts_test.cu.
//
// Every launch goes through ncpdl::launch, has a fixed grid and reads the table of the experts when it runs: it can be captured in a CUDA
// graph and replayed while experts come and go.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "ncx_kernels.hpp"

namespace ncx::c2 {

constexpr int XW_ROWS = 8, XW_TOPK = 10;  // at most 8 rows, ten experts each

// NCX_C2_XW=0 gives the former path back (the caller tests it, once)
bool experts_on();
// true when the kernels below take experts whose two matrices have these codes: C_IQ2_XXS, C_IQ2_XS, C_IQ3_XXS, C_IQ1_S or C_Q2_K, any pair
bool experts_supported(int c1, int c2);

// What the two products of a pass hand over, on the card.  One per stream that computes experts at the same time as another.
struct ExpertWork {
    uint8_t* a = nullptr;       // per pair: 4,096 activations (int8), then the scales of the 128 groups of 32 (float)
    void* plan = nullptr;       // several rows: the experts to read and the rows that ask for them
    int8_t* zq = nullptr;       // several rows: the rounded latents, and their scales
    float* zd = nullptr;
};
size_t experts_work_bytes();
// Allocates it: before any capture (a graph keeps the addresses)
bool experts_init(ExpertWork& w);
void experts_free(ExpertWork& w);

// y [rows * topk][768] = expert ids[p] on the latent z[p / topk], for the pairs p whose expert is on the card (tab[ids[p]].base not null, 64-byte
// aligned); the other rows of y are not touched.  All the experts of tab have the codes c1 and c2.  clamp: that of act_relu2.
// ready: the kernel launched just before on st has nothing to do with the experts (it does not write tab, ids or z, does not use w or y) and
// started after they were complete.  The first matrix then does not wait for its end.
void launch_experts(const ExpDesc* tab, const int32_t* ids, const __nv_bfloat16* z, int rows, int topk, int c1, int c2, float clamp, bool ready, const ExpertWork& w, float* y,
                    cudaStream_t st);

}  // namespace ncx::c2

// ncx_c2_experts_pp.hpp - routed experts of Contour C2-Lite while it reads (16 tokens per pass and more), for the NVIDIA cards of
// compute capability 9.0 and later.  Same arithmetic as the grouped kernels of ncx_iq_experts.cuh, to the bit; NCX_C2_XPP=0 gives
// those back.  Kernels in ncx_c2_experts_pp.cu, checks and timings in ncx_c2_experts_pp_test.cu.
#pragma once
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "ncx_kernels.hpp"

namespace ncx::c2 {

// NCX_C2_XPP=0 gives the former path back (the caller tests it)
bool xpp_on();
// true when both matrices of an expert are in a format the kernels below read: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S or Q2_K
bool xpp_supported(int c1, int c2);

// ---- in place of iqexp::launch_iq_experts, for 16 tokens and more ----
// Same arguments, same y to the bit: y [pair][768], rows of the experts that are not on the card (base == nullptr) untouched.
// Works inside sc.aq (6,656 bytes per pair of the pass are enough, that is T * K10 pairs with T >= 16); sc.as and sc.h
// are not used.  Every expert of tab must be in a supported format.
void launch_xpp_experts(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, ExpertScratch& sc, cudaStream_t st);

// ---- the same in two calls: one chunk of T tokens, K10 experts each ----
// Made once per layer and chunk by launch_xpp_prep, then used by launch_xpp_pairs for each group of experts that is on the card.
struct XppPrep {
    int np = 0, K10 = 0;
    int* order = nullptr;        // pairs by expert, then in the order of the caller
    int* start = nullptr;        // [513] where each expert starts in order
    uint8_t* lat = nullptr;      // latents rounded to int8, laid out for the first matrix, 1 KB per pair
    int* hist = nullptr;         // [512][blocks of the sort]
    int* tasks = nullptr;        // work list of launch_xpp_pairs
    int* cnt = nullptr;          // its length and its two counters
};
// bytes of card memory a chunk of np pairs needs, and the prep that uses them (mem: 256-byte aligned)
size_t xpp_prep_bytes(int np);
XppPrep xpp_prep_at(void* mem, int np, int K10);
// d_ids [T][K10]: experts of each token; d_pairs: the pairs to take (np of them), or null for all (np = T * K10); z [T][768]: latents
void launch_xpp_prep(const XppPrep& p, const int* d_ids, const int* d_pairs, const __nv_bfloat16* z, cudaStream_t st);
// The two halves of it, for several chunks that take turns: the sort is made once per chunk and kept, the latents (1 KB per pair) share one place and are laid out again at each turn.
// np: pairs of the largest chunk; k: number of the chunk.  All of it fits in `bytes` bytes of the expert scratch (ExpertScratch::aq) for up to xpp_turns(np, bytes) chunks.
XppPrep xpp_turn_at(int8_t* aq, int np, int K10, int k);
int xpp_turns(int np, size_t bytes);
void launch_xpp_sort(const XppPrep& p, const int* d_ids, const int* d_pairs, cudaStream_t st);
void launch_xpp_latents(const XppPrep& p, const int* d_ids, const __nv_bfloat16* z, cudaStream_t st);
// The experts of tab that are on the card (base != nullptr, 16-byte aligned): y [pair][768], rows of the other experts untouched.
// aq: 5,120 bytes per pair of the chunk.
void launch_xpp_pairs(const XppPrep& p, const ExpDesc* tab, float clamp_scale, int8_t* aq, float* y, cudaStream_t st);

// For the test program: the kernels replace the activation and the division of the rounding by shorter sequences.  Number of arguments, out
// of all the floats they can meet, for which the result is not the same to the bit: [0] activation, [1] 127 / x.
void xpp_check_arithmetic(float clamp_scale, unsigned long long bad[2]);

}  // namespace ncx::c2

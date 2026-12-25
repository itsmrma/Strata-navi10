// ncx_c2_dsa_pp.hpp - DSA attention and wide residual streams of the passes of more than 8 rows, for Contour C2-Lite (ncx_c2_dsa_pp.cu).
// The caches keep their place and their format (BF16 rows): the token-by-token path reads what these kernels leave and the other way round.
// NCX_C2_DPP=0 gives the former kernels back: launch_dsa_indexer_scores_fast, launch_topk_det_fast, launch_mqa_prefill_whole_row
// (ncx_dsa_prefill.cuh), nc_wide_write and nc_wide_read_rmsnorm (nc_kernels.cu).  Checks and timings in ncx_c2_dsa_pp_test.cu.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ncx {
namespace c2 {

bool dpp_on();  // NCX_C2_DPP=0 turns the kernels of this file off; they also need sm_80 or later

// ---- the 2,048 positions of each row (4 heads of 128, index keys BF16): the scores, the threshold and the choice, without writing the scores of
// every position.  Same positions, in the same order, as launch_dsa_indexer_scores_fast + launch_topk_det_fast: same bits of the scores for
// passes of 32 rows or more, ties to the lowest position, rows of 2,048 positions or fewer filled up with -1.
// a, b: work memory, free from here to the return of the card (run_dsa: d_dense_inter and d_idx_qin once the queries are made).
// Returns false, and launches nothing, when it cannot do the pass (context above 262,144, work memory too small): use the former kernels then.
bool launch_dsa_select(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, int pos_start, int T,
                       void* a, size_t a_bytes, void* b, size_t b_bytes, int32_t* topk_out, cudaStream_t st);

// ---- multi-query attention of the pass over those positions (16 heads of 256, one key and one value per position), or over every position up to
// the row itself when topk is null.  q [T, 16, 256], out the same.
bool launch_dsa_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* topk, int pos_start, int T,
                          __nv_bfloat16* out, cudaStream_t st);

// Loads the kernels of the choice and of the attention now: the driver would do it at their first launch, in the middle of the first long prompt
void dsa_preload();

// ---- the three FP32 streams [T, 3, H]: the bits of nc_wide_write and nc_wide_read_rmsnorm (parameters as in the GGUF file, "prebaked"), several
// of them in one launch, so that the streams are read once
struct WideWrite {
    const __nv_bfloat16* update = nullptr;
    const __nv_bfloat16* extra = nullptr;  // optional second update, added in float
    const float* wp = nullptr;             // write factors [3]
    const float* rp = nullptr;             // retention factors [3]
};
struct WideRead {
    const float* param = nullptr;            // read factors [3]
    const __nv_bfloat16* norm_w = nullptr;   // [H]
    __nv_bfloat16* out = nullptr;            // [T, H]
};
// w: null = only reads; n_reads 0 to 2.  The reads see the streams after the write.
void launch_wide(float* streams, const WideWrite* w, const WideRead* reads, int n_reads, int T, int H, float eps, cudaStream_t st);

}  // namespace c2
}  // namespace ncx

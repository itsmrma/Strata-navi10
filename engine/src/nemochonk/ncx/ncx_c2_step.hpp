// ncx_c2_step.hpp - the kernels that let ONE written token of a pooled model run as a fixed list of CUDA graphs.
//
// A pooled token needs the host once per MoE layer (which of the ten experts are absent from the card, and their CPU result).
// Without graphs every kernel is launched alone, and a lone launch costs 7 to 10 us of card time on Windows whatever the kernel does.
// Here the token is cut at the point where the card waits for the host, each piece is one graph replayed for every token, and
// everything that changes from token to token travels through memory instead of launch arguments:
//   host -> card   In      position, embedding row, changes of the expert table         read by the first kernel of the token
//                  Src     where each of the ten expert outputs of a layer is            read by the sum of that layer
//   card -> host   Pub     expert numbers and latent of a layer, then a flag
// A window of up to 8 tokens (the one to write and proposed ones to check) goes through the same kernels, one block or one set of blocks per row: same bits as the tokens one by one.
// The arithmetic is that of the kernels these ones replace (nc_kernels.cu, ncx_dsa_prefill.cuh, ncx_kernels.cu).
// NCX_C2_STEP=0 gives the former path back, one launch per kernel (see ncx_c2_step.inc, which makes the graphs).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../nc_kernels.cuh"
#include "ncx_kernels.hpp"

namespace ncx::c2 {

constexpr int LATENT = 768, PAIRS = 10, ROWS = 8, EMB_MAX = 26624, DELTAS = 1024;

struct Delta {              // the expert g (layer * 512 + number) is now at base (null: no longer on the card)
    int32_t g, pad;
    const uint8_t* base;
};
struct alignas(256) In {    // one, rewritten before each token or window
    int32_t pos;            // row of the (first) token in the caches
    uint32_t seq;           // number of the token: value of the flags of its Pub
    int32_t n_delta;        // each g at most once
    int32_t emb_bytes;      // all the rows; multiple of 16
    uint8_t fill[240];
    uint8_t emb[EMB_MAX];
    Delta delta[DELTAS];
};
struct alignas(256) Src {   // one per MoE layer, written before the graph that sums the layer
    int32_t row[ROWS * PAIRS];  // per pair: -1 = computed on the card, else row of the CPU results
};
struct alignas(256) Pub {   // one per MoE layer
    float z[ROWS * LATENT];
    int32_t ids[ROWS * PAIRS];
    alignas(128) volatile uint32_t flag;
};
struct Dev {                // on the card, one per row of the window, written by launch_begin
    int32_t pos;
    uint32_t seq;
    int32_t kv_len;         // pos + 1
    int32_t pad;
};

// first kernel of a token: Dev [rows], the embedding rows, the changes of the expert table
void launch_begin(const In* in, Dev* dev, uint8_t* emb, ExpDesc* tab, int rows, cudaStream_t st);
// expert numbers + latents (BF16 -> F32), then the flag
void launch_publish(const int32_t* ids, const __nv_bfloat16* z, const Dev* dev, Pub* out, int rows, cudaStream_t st);
// per row: out = sum over k of wts[k] * y_k, y_k from the card (y) or from the host (y_host): same order and rounding as launch_expert_combine
void launch_sum(const Src* src, const float* y, const float* y_host, const float* wts, __nv_bfloat16* out, int rows, cudaStream_t st);

// `bytes` from the card to pinned host memory, by a kernel.  On Windows a copy to the host of more than some tens of KB that waits its turn in a compute stream holds back every
// copy to the card given after it, whatever its stream: the experts of a long read would then only come up once the mixers in front of it are done
void launch_to_host(void* host, const void* dev, size_t bytes, cudaStream_t st);
void to_host_preload();  // the driver would load the kernel at its first launch, and hold the copies back for that time too

// ---- the rows of a DSA layer at the positions held by dev[row] ----
void launch_dsa_append(const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* ik, void* kc, void* vc, __nv_bfloat16* ikc, const Dev* dev, int rows,
                       strata::nemochonk::NcKvType kv_type, cudaStream_t st);
// scores: [rows][stride]
void launch_dsa_scores(const __nv_bfloat16* q, const __nv_bfloat16* w, const __nv_bfloat16* ikc, float* scores, size_t stride, const Dev* dev, int heads, int rows, cudaStream_t st);
void launch_dsa_topk(const float* scores, size_t stride, int32_t* out, const Dev* dev, int topk, int rows, cudaStream_t st);
// sel: the topk chosen rows, or null = every row up to the position. Scratch per row: [16 * 32 * 256] and [16 * 32 * 2] floats.
void launch_dsa_attention(const __nv_bfloat16* q, const void* kc, const void* vc, const int32_t* sel, int topk, __nv_bfloat16* out, float* part_o, float* part_ml,
                          const Dev* dev, int rows, strata::nemochonk::NcKvType kv_type, cudaStream_t st);

}  // namespace ncx::c2

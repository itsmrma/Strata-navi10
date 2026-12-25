// ncx_c2_step.cu - see ncx_c2_step.hpp.
// Compiled with --use_fast_math like nc_kernels.cu, whose attention kernels are repeated here with the position read from memory: same bits.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_c2_step.hpp"

#include <cfloat>
#include <cmath>

#include "nc_pdl.cuh"

namespace ncx::c2 {
namespace {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float2 up2(uint32_t bits) {
    __nv_bfloat162 b;
    memcpy(&b, &bits, 4);
    return __bfloat1622float2(b);
}
__device__ __forceinline__ uint32_t down2(float a, float b) {
    const __nv_bfloat16 x = __float2bfloat16(a), y = __float2bfloat16(b);
    return (uint32_t)__bfloat16_as_ushort(x) | ((uint32_t)__bfloat16_as_ushort(y) << 16);
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

// ---------------------------------------------------------------------------------------------- host <-> card
__global__ void k_to_host(uint2* __restrict__ to, const uint2* __restrict__ from, unsigned n) {
    ncpdl::wait();
    for (unsigned i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) to[i] = from[i];
}

__global__ void k_begin(const In* __restrict__ in, Dev* __restrict__ dev, uint8_t* __restrict__ emb, ExpDesc* __restrict__ tab, int rows) {
    ncpdl::wait();
    const int tid = threadIdx.x;
    const int eb = in->emb_bytes, nd = in->n_delta, pos = in->pos;
    const uint32_t seq = in->seq;
    for (int i = tid * 16; i < eb; i += 256 * 16) *reinterpret_cast<uint4*>(emb + i) = *reinterpret_cast<const uint4*>(in->emb + i);
    for (int i = tid; i < nd; i += 256) {
        const Delta d = in->delta[i];
        tab[d.g].base = d.base;
    }
    if (tid < rows) { dev[tid].pos = pos + tid; dev[tid].seq = seq; dev[tid].kv_len = pos + tid + 1; }
}

__global__ void k_publish(const int32_t* __restrict__ ids, const bf16* __restrict__ z, const Dev* __restrict__ dev, Pub* __restrict__ out, int rows) {
    ncpdl::wait();
    ncpdl::trigger();  // the experts need nothing from this kernel (ready of launch_experts)
    const int tid = threadIdx.x;  // 256
    for (int i = tid; i < rows * (LATENT / 4); i += 256) {
        const uint2 b = reinterpret_cast<const uint2*>(z)[i];
        const float2 lo = up2(b.x), hi = up2(b.y);
        reinterpret_cast<float4*>(out->z)[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    if (tid < rows * PAIRS) out->ids[tid] = ids[tid];
    __threadfence_system();  // the data before the flag
    __syncthreads();
    if (tid == 0) out->flag = dev->seq;
}

__global__ void k_sum(const Src* __restrict__ all, const float* __restrict__ y, const float* __restrict__ yh, const float* __restrict__ wts, bf16* __restrict__ out) {
    ncpdl::wait();
    const int tid = threadIdx.x, b0 = blockIdx.x;  // one block per row, 192 threads x 4 values
    const int32_t* row = all->row + b0 * PAIRS;
    y += (size_t)b0 * PAIRS * LATENT;
    wts += (size_t)b0 * PAIRS;
    out += (size_t)b0 * LATENT;
    float w[PAIRS];
    float4 v[PAIRS];
    #pragma unroll
    for (int k = 0; k < PAIRS; ++k) {
        const int r = row[k];
        const float4* p = reinterpret_cast<const float4*>(r < 0 ? y + (size_t)k * LATENT : yh + (size_t)r * LATENT);
        w[k] = wts[k];
        v[k] = p[tid];
    }
    float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
    #pragma unroll
    for (int k = 0; k < PAIRS; ++k) {
        if (w[k] == 0.f) continue;
        a = fmaf(v[k].x, w[k], a);
        b = fmaf(v[k].y, w[k], b);
        c = fmaf(v[k].z, w[k], c);
        d = fmaf(v[k].w, w[k], d);
    }
    reinterpret_cast<uint2*>(out)[tid] = make_uint2(down2(a, b), down2(c, d));
}

// ---------------------------------------------------------------------------------------------- DSA, one block or one set of blocks per row
__global__ void k_dsa_append(const bf16* __restrict__ k, const bf16* __restrict__ v, const bf16* __restrict__ ik, bf16* __restrict__ kc, bf16* __restrict__ vc, bf16* __restrict__ ikc,
                             const Dev* __restrict__ dev) {
    ncpdl::wait();
    const int tid = threadIdx.x, r = blockIdx.x;  // 256
    const int64_t pos = dev[r].pos;
    kc[pos * 256 + tid] = k[r * 256 + tid];
    vc[pos * 256 + tid] = v[r * 256 + tid];
    if (tid < 128) ikc[pos * 128 + tid] = ik[r * 128 + tid];
}

// Q8_0 KV append (34 B per 32 dims = 272 B per row, identical layout & rounding to nc_kernels.cu:k_kv_cache_append_q8_0)
__global__ void k_dsa_append_q8_0(const bf16* __restrict__ k, const bf16* __restrict__ v, const bf16* __restrict__ ik, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, bf16* __restrict__ ikc,
                                  const Dev* __restrict__ dev) {
    ncpdl::wait();
    const int tid = threadIdx.x, r = blockIdx.x;  // 256 = 8 warps x 32 lanes
    const int blk = tid >> 5, lane = tid & 31;
    const int64_t pos = dev[r].pos;
    const int64_t src_idx = (int64_t)r * 256 + tid;
    const int64_t dst_off = pos * 272 + blk * 34;

    auto quant_one = [&](const bf16* src, uint8_t* cache) {
        const float xf = __bfloat162float(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, kc);
    quant_one(v, vc);
    if (tid < 128) ikc[pos * 128 + tid] = ik[r * 128 + tid];
}

// k_dsa_indexer_scores_vec with a fixed number of blocks: each one goes through the keys by steps of gridDim.x * 8
__global__ void __launch_bounds__(128, 8) k_dsa_scores(const bf16* __restrict__ q, const bf16* __restrict__ w, const bf16* __restrict__ ikc, float* __restrict__ scores, size_t stride,
                                                       const Dev* __restrict__ dev, int heads, float w_scale) {
    ncpdl::wait();
    const int n = dev[blockIdx.y].kv_len;
    q += (size_t)blockIdx.y * heads * 128;
    w += (size_t)blockIdx.y * heads;
    scores += (size_t)blockIdx.y * stride;
    if (blockIdx.x * 8 >= n) return;
    const int tid = threadIdx.x, hw = tid >> 4, lane = tid & 15;
    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];
    if (tid < heads * 16) s_q[tid >> 4][tid & 15] = reinterpret_cast<const uint4*>(q + (int64_t)(tid >> 4) * 128)[tid & 15];
    if (tid < heads) s_w[tid] = __bfloat162float(w[tid]) * w_scale;
    __syncthreads();
    for (int j0 = blockIdx.x * 8; j0 < n; j0 += gridDim.x * 8) {
        const int j = j0 + hw;
        const bool valid = j < n;
        const uint4 kb = valid ? reinterpret_cast<const uint4*>(ikc + (int64_t)j * 128)[lane] : make_uint4(0u, 0u, 0u, 0u);
        const float2 k01 = up2(kb.x), k23 = up2(kb.y), k45 = up2(kb.z), k67 = up2(kb.w);
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const uint4 qb = s_q[h][lane];
            const float2 q01 = up2(qb.x), q23 = up2(qb.y), q45 = up2(qb.z), q67 = up2(qb.w);
            float dot = q01.x * k01.x + q01.y * k01.y
                      + q23.x * k23.x + q23.y * k23.y
                      + q45.x * k45.x + q45.y * k45.y
                      + q67.x * k67.x + q67.y * k67.y;
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (lane == 0) total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
        if (valid && lane == 0) scores[j] = total;
    }
}

__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ uint32_t warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}
template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in, uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in, chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

// The topk best rows in ascending order, lowest rows first among equals: same choice and same order as k_topk_det_fast.
// Three passes over the scores: 11 high bits, 11 middle bits, 10 low bits of the key, then the ordered output.
__global__ void __launch_bounds__(256, 4) k_dsa_topk(const float* __restrict__ s_row, size_t stride, int32_t* __restrict__ dst, const Dev* __restrict__ dev, int topk) {
    ncpdl::wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = dev[blockIdx.x].kv_len;
    s_row += (size_t)blockIdx.x * stride;
    dst += (size_t)blockIdx.x * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_ccnt, s_out, s_ties;
    const int n4 = kv_len >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(s_row);  // the score buffer is 16-byte aligned (checked by launch_dsa_topk)
    auto each = [&](auto&& f) {
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = r4[j4];
            f(ord_u32(v.x)); f(ord_u32(v.y)); f(ord_u32(v.z)); f(ord_u32(v.w));
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) f(ord_u32(s_row[j]));
    };

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();
    each([&](uint32_t k) { atomicAdd(&s_hist[k >> 21], 1u); });
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin, n1 = s_cnt, rem1 = s_rem;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    if (tid == 0) s_ccnt = 0;
    __syncthreads();
    const bool cached = n1 <= 1024u;  // the keys of the boundary bin fit in shared memory: no third pass over the scores
    each([&](uint32_t k) {
        if ((k >> 21) != b1) return;
        atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        if (cached) s_cand[atomicAdd(&s_ccnt, 1u)] = k;
    });
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
    const uint32_t pref2 = (b1 << 21) | (s_bin << 10), rem2 = s_rem;

    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
    __syncthreads();
    if (cached) {
        for (uint32_t ci = (uint32_t)tid; ci < n1; ci += 256u) {
            const uint32_t k = s_cand[ci];
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    } else {
        each([&](uint32_t k) { if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u); });
    }
    __syncthreads();
    find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
    const uint32_t thresh = pref2 | s_bin, need_ties = s_rem;
    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();

    for (int base = 0; base < kv_len; base += 1024) {
        const uint32_t cur_ties = s_ties, cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (j0 + 3 < kv_len) {
            const float4 v = *reinterpret_cast<const float4*>(s_row + j0);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = ord_u32(s_row[j0 + m]);
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();
        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];
        uint32_t sel_m = gt_m, e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();
        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

constexpr int SPLITS = 32;

// k_mqa_attn_mqa16<BF16>: 16 heads x 256, one block per split of the rows of the cache
__global__ void __launch_bounds__(512, 2) k_dsa_attn(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc, const int32_t* __restrict__ sel, int topk,
                                                     float* __restrict__ part_o, float* __restrict__ part_ml, const Dev* __restrict__ dev) {
    ncpdl::wait();
    const int sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, h = tid >> 5, lane = tid & 31;
    const int kv_len = sel ? topk : dev[row].kv_len;
    q += (size_t)row * 4096;
    if (sel) sel += (size_t)row * topk;
    part_o += (size_t)row * (16 * SPLITS * 256);
    part_ml += (size_t)row * (16 * SPLITS * 2);
    const int chunk = (kv_len + SPLITS - 1) / SPLITS;
    const int i0 = sp * chunk, i1 = min(i0 + chunk, kv_len);
    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    const uint4 qb = reinterpret_cast<const uint4*>(q + (int64_t)h * 256)[lane];
    const float2 q01 = up2(qb.x), q23 = up2(qb.y), q45 = up2(qb.z), q67 = up2(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale, q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale, q6 = q67.x * scale, q7 = q67.y * scale;
    float m_max = -FLT_MAX, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int is_v = tid >> 8, ld_tk = (tid >> 5) & 7;
    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        if (ld_tk < cnt) {
            const int p = sel ? sel[base + ld_tk] : base + ld_tk;
            if (p >= 0) {
                const uint4 r = reinterpret_cast<const uint4*>((is_v ? vc : kc) + (int64_t)p * 256)[lane];
                if (is_v) s_v[ld_tk][lane] = r; else s_k[ld_tk][lane] = r;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sel ? sel[base + tk] : base + tk;
            if (p < 0) continue;
            const uint4 kb = s_k[tk][lane];
            const float2 k01 = up2(kb.x), k23 = up2(kb.y), k45 = up2(kb.z), k67 = up2(kb.w);
            float dot = q0 * k01.x + q1 * k01.y
                      + q2 * k23.x + q3 * k23.y
                      + q4 * k45.x + q5 * k45.y
                      + q6 * k67.x + q7 * k67.y;
            const float qk = warp_sum(dot);
            const float new_max = fmaxf(m_max, qk);
            const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            const float pr = __expf(qk - new_max);
            const uint4 vb = s_v[tk][lane];
            const float2 v01 = up2(vb.x), v23 = up2(vb.y), v45 = up2(vb.z), v67 = up2(vb.w);
            a0 = fmaf(a0, alpha, pr * v01.x);
            a1 = fmaf(a1, alpha, pr * v01.y);
            a2 = fmaf(a2, alpha, pr * v23.x);
            a3 = fmaf(a3, alpha, pr * v23.y);
            a4 = fmaf(a4, alpha, pr * v45.x);
            a5 = fmaf(a5, alpha, pr * v45.y);
            a6 = fmaf(a6, alpha, pr * v67.x);
            a7 = fmaf(a7, alpha, pr * v67.y);
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = new_max;
        }
        __syncthreads();
    }
    float* po = part_o + ((int64_t)h * SPLITS + sp) * 256 + lane * 8;
    reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
    reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) reinterpret_cast<float2*>(part_ml)[(int64_t)h * SPLITS + sp] = make_float2(m_max, l_sum);
}

// k_mqa_attn_mqa16<Q8_0>: 16 heads x 256, 272 B/row (17 uint4), identical dequantization to nc_kernels.cu
__global__ void __launch_bounds__(512, 2) k_dsa_attn_q8_0(const bf16* __restrict__ q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, const int32_t* __restrict__ sel, int topk,
                                                          float* __restrict__ part_o, float* __restrict__ part_ml, const Dev* __restrict__ dev) {
    ncpdl::wait();
    const int sp = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, h = tid >> 5, lane = tid & 31;
    const int kv_len = sel ? topk : dev[row].kv_len;
    q += (size_t)row * 4096;
    if (sel) sel += (size_t)row * topk;
    part_o += (size_t)row * (16 * SPLITS * 256);
    part_ml += (size_t)row * (16 * SPLITS * 2);
    const int chunk = (kv_len + SPLITS - 1) / SPLITS;
    const int i0 = sp * chunk, i1 = min(i0 + chunk, kv_len);
    __shared__ uint4 s_k[8][18];
    __shared__ uint4 s_v[8][18];
    const float scale = 1.0f / 16.0f;  // 1 / sqrt(256)
    const uint4 qb = reinterpret_cast<const uint4*>(q + (int64_t)h * 256)[lane];
    const float2 q01 = up2(qb.x), q23 = up2(qb.y), q45 = up2(qb.z), q67 = up2(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale, q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale, q6 = q67.x * scale, q7 = q67.y * scale;
    float m_max = -FLT_MAX, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int is_v = tid >> 8, ld_tk = (tid >> 5) & 7;
    const int q8_blk = (lane >> 2) * 34;
    const int q8_sub = 2 + ((lane & 3) << 3);
    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        if (ld_tk < cnt && lane < 17) {
            const int p = sel ? sel[base + ld_tk] : base + ld_tk;
            if (p >= 0) {
                const uint4 r = reinterpret_cast<const uint4*>((is_v ? vc : kc) + (int64_t)p * 272)[lane];
                if (is_v) s_v[ld_tk][lane] = r; else s_k[ld_tk][lane] = r;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sel ? sel[base + tk] : base + tk;
            if (p < 0) continue;
            const uint8_t* kp = reinterpret_cast<const uint8_t*>(s_k[tk]) + q8_blk;
            const float kd = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(kp)));
            const int8_t* kq = reinterpret_cast<const int8_t*>(kp + q8_sub);
            float dot = (q0 * static_cast<float>(kq[0]) + q1 * static_cast<float>(kq[1])
                       + q2 * static_cast<float>(kq[2]) + q3 * static_cast<float>(kq[3])
                       + q4 * static_cast<float>(kq[4]) + q5 * static_cast<float>(kq[5])
                       + q6 * static_cast<float>(kq[6]) + q7 * static_cast<float>(kq[7])) * kd;
            const float qk = warp_sum(dot);
            const float new_max = fmaxf(m_max, qk);
            const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            const float pr = __expf(qk - new_max);
            const uint8_t* vp = reinterpret_cast<const uint8_t*>(s_v[tk]) + q8_blk;
            const float vd = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(vp)));
            const int8_t* vq = reinterpret_cast<const int8_t*>(vp + q8_sub);
            const float pv = pr * vd;
            a0 = fmaf(a0, alpha, pv * static_cast<float>(vq[0]));
            a1 = fmaf(a1, alpha, pv * static_cast<float>(vq[1]));
            a2 = fmaf(a2, alpha, pv * static_cast<float>(vq[2]));
            a3 = fmaf(a3, alpha, pv * static_cast<float>(vq[3]));
            a4 = fmaf(a4, alpha, pv * static_cast<float>(vq[4]));
            a5 = fmaf(a5, alpha, pv * static_cast<float>(vq[5]));
            a6 = fmaf(a6, alpha, pv * static_cast<float>(vq[6]));
            a7 = fmaf(a7, alpha, pv * static_cast<float>(vq[7]));
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = new_max;
        }
        __syncthreads();
    }
    float* po = part_o + ((int64_t)h * SPLITS + sp) * 256 + lane * 8;
    reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
    reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
    if (lane == 0) reinterpret_cast<float2*>(part_ml)[(int64_t)h * SPLITS + sp] = make_float2(m_max, l_sum);
}

// k_mqa_attn_merge, one block per head and row
__global__ void k_dsa_merge(const float* __restrict__ part_o, const float* __restrict__ part_ml, bf16* __restrict__ out) {
    ncpdl::wait();
    const int h = blockIdx.x, d = threadIdx.x;
    part_o += (size_t)blockIdx.y * (16 * SPLITS * 256);
    part_ml += (size_t)blockIdx.y * (16 * SPLITS * 2);
    out += (size_t)blockIdx.y * 4096;
    float ms[SPLITS], ls[SPLITS];
    float g_max = -FLT_MAX;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        const float2 ml = reinterpret_cast<const float2*>(part_ml)[(int64_t)h * SPLITS + sp];
        ms[sp] = ml.x;
        ls[sp] = ml.y;
        if (ml.x > g_max) g_max = ml.x;
    }
    float g_sum = 0.0f, g_acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        if (ls[sp] > 0.0f) {
            const float w = expf(ms[sp] - g_max);
            g_sum = fmaf(ls[sp], w, g_sum);
            g_acc = fmaf(part_o[((int64_t)h * SPLITS + sp) * 256 + d], w, g_acc);
        }
    }
    out[(int64_t)h * 256 + d] = __float2bfloat16(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
}

}  // namespace

void launch_to_host(void* host, const void* dev, size_t bytes, cudaStream_t st) {
    if (((uintptr_t)host | (uintptr_t)dev | bytes) & 7) { (void)cudaMemcpyAsync(host, dev, bytes, cudaMemcpyDeviceToHost, st); return; }  // right as well, only slower
    const unsigned n = (unsigned)(bytes / 8), blocks = (n + 255) / 256;
    if (n) ncpdl::launch(k_to_host, dim3(blocks < 64 ? blocks : 64), dim3(256), 0, st, static_cast<uint2*>(host), static_cast<const uint2*>(dev), n);
}
void to_host_preload() {
    cudaFuncAttributes f;
    (void)cudaFuncGetAttributes(&f, k_to_host);
}
void launch_begin(const In* in, Dev* dev, uint8_t* emb, ExpDesc* tab, int rows, cudaStream_t st) { ncpdl::launch(k_begin, dim3(1), dim3(256), 0, st, in, dev, emb, tab, rows); }
void launch_publish(const int32_t* ids, const bf16* z, const Dev* dev, Pub* out, int rows, cudaStream_t st) {
    ncpdl::launch(k_publish, dim3(1), dim3(256), 0, st, ids, z, dev, out, rows);
}
void launch_sum(const Src* src, const float* y, const float* y_host, const float* wts, bf16* out, int rows, cudaStream_t st) {
    ncpdl::launch(k_sum, dim3(rows), dim3(LATENT / 4), 0, st, src, y, y_host, wts, out);
}
void launch_dsa_append(const bf16* k, const bf16* v, const bf16* ik, void* kc, void* vc, bf16* ikc, const Dev* dev, int rows, strata::nemochonk::NcKvType kv_type, cudaStream_t st) {
    if (kv_type == strata::nemochonk::NcKvType::Q8_0) {
        ncpdl::launch(k_dsa_append_q8_0, dim3(rows), dim3(256), 0, st, k, v, ik, static_cast<uint8_t*>(kc), static_cast<uint8_t*>(vc), ikc, dev);
    } else {
        ncpdl::launch(k_dsa_append, dim3(rows), dim3(256), 0, st, k, v, ik, static_cast<bf16*>(kc), static_cast<bf16*>(vc), ikc, dev);
    }
}
void launch_dsa_scores(const bf16* q, const bf16* w, const bf16* ikc, float* scores, size_t stride, const Dev* dev, int heads, int rows, cudaStream_t st) {
    ncpdl::launch(k_dsa_scores, dim3(480, rows), dim3(128), 0, st, q, w, ikc, scores, stride, dev, heads, 1.0f / sqrtf((float)(128 * heads)));
}
void launch_dsa_topk(const float* scores, size_t stride, int32_t* out, const Dev* dev, int topk, int rows, cudaStream_t st) {
    ncpdl::launch(k_dsa_topk, dim3(rows), dim3(256), 0, st, scores, stride, out, dev, topk);
}
void launch_dsa_attention(const bf16* q, const void* kc, const void* vc, const int32_t* sel, int topk, bf16* out, float* part_o, float* part_ml, const Dev* dev, int rows, strata::nemochonk::NcKvType kv_type, cudaStream_t st) {
    if (kv_type == strata::nemochonk::NcKvType::Q8_0) {
        ncpdl::launch(k_dsa_attn_q8_0, dim3(SPLITS, rows), dim3(512), 0, st, q, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), sel, topk, part_o, part_ml, dev);
    } else {
        ncpdl::launch(k_dsa_attn, dim3(SPLITS, rows), dim3(512), 0, st, q, static_cast<const bf16*>(kc), static_cast<const bf16*>(vc), sel, topk, part_o, part_ml, dev);
    }
    ncpdl::launch(k_dsa_merge, dim3(16, rows), dim3(256), 0, st, part_o, part_ml, out);
}

}  // namespace ncx::c2

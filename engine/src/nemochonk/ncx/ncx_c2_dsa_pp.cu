// ncx_c2_dsa_pp.cu - DSA attention and wide residual streams of the passes of more than 8 rows, for Contour C2-Lite.  See ncx_c2_dsa_pp.hpp.
// Compiled with --use_fast_math like nc_kernels.cu: the kernels of the streams give the bits of nc_wide_write and nc_wide_read_rmsnorm.
//
// The choice of the 2,048 positions (launch_dsa_select).  The scores alone fill the tensor cores of the card for 14 us per token at 65,536 tokens
// of context, 8 layers; writing them (0.25 MB per row) and reading them back several times costs as much again.  So:
//   1. k_dsa_scores<true>  : the scores of one position in 16 to 128 (32 at 65,536 tokens), drawn at random inside each group
//   2. k_dsa_threshold     : from them, for each row, a threshold that about twice 2,048 positions should pass
//   3. k_dsa_scores<false> : the scores of every position; only the position and the score of those that pass are written
//   4. k_dsa_select        : the exact choice among them, bitmap of the positions, ascending list
//   5. k_dsa_redo          : the rows whose threshold let too few or too many positions pass, from scratch (almost none, in practice)
// Steps 4 and 5 exist for bitmaps of 2,048 words (65,536 positions) and of 4,096 (131,072 positions at a time: two turns up to 262,144).
// The result does not depend on the sample: a row with 2,048 candidates or more, and room for all of them, holds its 2,048 best.
#include "ncx_c2_dsa_pp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "nc_pdl.cuh"

namespace ncx {
namespace c2 {

using bf16 = __nv_bfloat16;

float g_dsa_margin = 5.0f;  // of the threshold, in standard deviations (the checks change it to reach k_dsa_redo)

namespace {

constexpr int QH = 4, KD = 128, TOPK = 2048;      // indexer: heads, dimensions, positions kept
constexpr int KROW = KD + 8;                      // BF16 per staged row: the lanes of a warp read from different banks
constexpr int DSA_NK = 8;                         // groups of 8 keys per tile
constexpr float LOWEST = -3.402823466e+38f, HIGHEST = 3.402823466e+38f;

// ------------------------------------------------------------------------------------------------ small things
__device__ __forceinline__ float bf2f(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float2 bf2f2(uint32_t b) { return make_float2(__uint_as_float(b << 16), __uint_as_float(b & 0xFFFF0000u)); }
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
    const bf16 p[2] = {__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
    uint32_t r;
    memcpy(&r, p, 4);
    return r;
}
// the order of the former selection: total order on the bits of the scores
__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float ord_inv(uint32_t o) { return __uint_as_float((o & 0x80000000u) ? (o ^ 0x80000000u) : ~o); }
#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float ieee_fma(float a, float b, float c) { return fmaf(a, b, c); }
__device__ __forceinline__ float ieee_mul(float a, float b) { return a * b; }
__device__ __forceinline__ uint32_t ieee_geu(float a, float b) { return (a >= b || isnan(a) || isnan(b)) ? 0xFFFFFFFFu : 0u; }
__device__ __forceinline__ float ieee_relu(float a) { return fmaxf(0.0f, a); }
__device__ __forceinline__ uint32_t word(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }
#else
// the arithmetic of the scores as ncx_kernels.cu compiles it (no flush of the subnormal numbers)
__device__ __forceinline__ float ieee_fma(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float ieee_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// a >= b, or one of them is not a number: all bits set.  The comparison of the compiler here would take the subnormal numbers for zeros, and the choice among the candidates does not
__device__ __forceinline__ uint32_t ieee_geu(float a, float b) { uint32_t r; asm("set.geu.u32.f32 %0, %1, %2;" : "=r"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float ieee_relu(float a) { float r; asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(0.0f), "f"(a)); return r; }

__device__ __forceinline__ void mma_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void copy16(void* shared, const void* global, bool some) {  // 16 bytes, or 16 zeros
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(global), "r"(some ? 16 : 0));
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void copy_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t word(const bf16* p) { return *reinterpret_cast<const uint32_t*>(p); }
// the compiler may not keep the loaded word from one use to the next: the tiles do not fit in the registers
__device__ __forceinline__ uint32_t fresh(const bf16* p) {
    uint32_t v;
    asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)));
    return v;
}
#endif

__device__ __forceinline__ uint32_t scan_warp(uint32_t v, int lane) {  // inclusive
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t o = __shfl_up_sync(0xFFFFFFFFu, v, d);
        if (lane >= d) v += o;
    }
    return v;
}

// position of sample i: one in each group of `step` (a power of two), at a place that follows no pattern of the text
__device__ __forceinline__ int sample_pos(int i, int step) { return i * step + (int)((((uint32_t)i * 2654435761u) >> 15) & (uint32_t)(step - 1)); }

// ------------------------------------------------------------------------------------------------ scores
struct ScoreArgs {
    const bf16 *q, *w, *kc;
    uint16_t* sample;    // [T, n] high halves of the keys (ord_u32) of the scores; 0: a position after the row
    const float* theta;  // [T] threshold
    uint2* entry;        // [rows, cap] candidates: score, position
    uint32_t* count;     // [T] candidates of each row
    int pos_start, row0, rows, seg, n, step, cap;
    float w_scale;
};

#if defined(STRATA_USE_HIP)
// AMD HIP Wave32 tiled DSA indexer scorer: 64 query rows per block (256 threads = 16 half-warps x 4 rows each),
// staging 32 keys x 128 BF16 (8 KiB LDS) per tile so each key is read from VRAM once per 64 queries.
// Uses LDS hit staging (zero local-array VRAM scratch spill), 4-head butterfly reduction (2x fewer shuffles, bit-exact FP32),
// and coalesced 16-lane candidate flush.
template <bool SAMPLE>
__global__ void __launch_bounds__(256, 2) k_dsa_scores(ScoreArgs a) {
    constexpr int TILE = 64;
    const int t0 = a.row0 + (int)blockIdx.x * 64, tc = min(64, a.row0 + a.rows - t0);
    const int last = a.pos_start + t0 + tc - 1;
    const int tiles = SAMPLE ? (a.n + TILE - 1) / TILE : last / TILE + 1;
    const int k_first = (int)blockIdx.y * a.seg, k_end = min(k_first + a.seg, tiles);
    if (k_first >= k_end) return;

    __shared__ uint4 sK[32][16];  // 32 keys x 16 uint4 (= 128 BF16) = 8 KiB
    __shared__ uint2 s_hit[SAMPLE ? 1 : 64][SAMPLE ? 1 : 32];  // 16 KiB when !SAMPLE, 8 B when SAMPLE
    const int tid = threadIdx.x, hw = tid >> 4, sl = tid & 15;  // 16 half-warps of 16 lanes (8 dims/lane)
    const int hw_lane0 = (tid & 31) & ~15;  // 0 or 16 inside the Wave32 warp

    // Each half-warp handles 4 query rows: r = hw * 4 + [0..3]
    uint4 qv[4][QH];
    float qw[4][QH];
    float th[4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = hw * 4 + ri;
        const bool ok = r < tc;
        th[ri] = (!SAMPLE && ok) ? a.theta[t0 + r] : HIGHEST;
        #pragma unroll
        for (int h = 0; h < QH; ++h) {
            qv[ri][h] = ok ? reinterpret_cast<const uint4*>(a.q + ((size_t)(t0 + r) * QH + h) * KD)[sl] : make_uint4(0u, 0u, 0u, 0u);
            qw[ri][h] = ok ? ieee_mul(bf2f(a.w[(size_t)(t0 + r) * QH + h]), a.w_scale) : 0.0f;
        }
    }

    for (int tile = k_first; tile < k_end; ++tile) {
        for (int half = 0; half < 2; ++half) {
            const int kbase = tile * TILE + half * 32;
            // 256 threads load 32 x 16 uint4 = 512 uint4 (2 loads/thread)
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 256;
                const int jr = idx >> 4, col = idx & 15;
                const int j = kbase + jr;
                const int p = SAMPLE ? sample_pos(j, a.step) : j;
                const bool ok = p <= last && (!SAMPLE || j < a.n);
                sK[jr][col] = ok ? reinterpret_cast<const uint4*>(a.kc + (size_t)p * KD)[col] : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            int pass_n[4] = {0, 0, 0, 0};

            for (int jr = 0; jr < 32; ++jr) {
                const int j = kbase + jr;
                const int p = SAMPLE ? sample_pos(j, a.step) : j;
                if (SAMPLE && j >= a.n) break;
                if (!SAMPLE && p > last) break;
                const uint4 kb = sK[jr][sl];
                const float2 k01 = bf2f2(kb.x), k23 = bf2f2(kb.y), k45 = bf2f2(kb.z), k67 = bf2f2(kb.w);
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = hw * 4 + ri;
                    if (r >= tc) continue;
                    const int lim = a.pos_start + t0 + r;
                    float d[4];
                    #pragma unroll
                    for (int h = 0; h < QH; ++h) {
                        const uint4 qb = qv[ri][h];
                        const float2 q01 = bf2f2(qb.x), q23 = bf2f2(qb.y), q45 = bf2f2(qb.z), q67 = bf2f2(qb.w);
                        d[h] = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, fmaf(q23.y, k23.y,
                               fmaf(q45.x, k45.x, fmaf(q45.y, k45.y, fmaf(q67.x, k67.x, q67.y * k67.y)))))));
                    }
                    // 4-head parallel butterfly reduction over 16 lanes (5 shuffles vs 16, identical summation tree)
                    const bool b8 = (sl & 8) != 0;
                    const float m0 = (b8 ? d[2] : d[0]) + __shfl_xor_sync(0xFFFFFFFFu, b8 ? d[0] : d[2], 8);
                    const float m1 = (b8 ? d[3] : d[1]) + __shfl_xor_sync(0xFFFFFFFFu, b8 ? d[1] : d[3], 8);
                    const bool b4 = (sl & 4) != 0;
                    float m = (b4 ? m1 : m0) + __shfl_xor_sync(0xFFFFFFFFu, b4 ? m0 : m1, 4);
                    m += __shfl_xor_sync(0xFFFFFFFFu, m, 2);
                    m += __shfl_xor_sync(0xFFFFFFFFu, m, 1);
                    const float h0 = m;
                    const float h1 = __shfl_sync(0xFFFFFFFFu, m, hw_lane0 + 4);
                    const float h2 = __shfl_sync(0xFFFFFFFFu, m, hw_lane0 + 8);
                    const float h3 = __shfl_sync(0xFFFFFFFFu, m, hw_lane0 + 12);
                    if (sl == 0) {
                        float tot = ieee_fma(qw[ri][0], ieee_relu(h0), 0.0f);
                        tot = ieee_fma(qw[ri][1], ieee_relu(h1), tot);
                        tot = ieee_fma(qw[ri][2], ieee_relu(h2), tot);
                        tot = ieee_fma(qw[ri][3], ieee_relu(h3), tot);
                        if constexpr (SAMPLE) {
                            a.sample[(size_t)(t0 + r) * a.n + j] = (p <= lim) ? (uint16_t)(ord_u32(tot) >> 16) : (uint16_t)0u;
                        } else {
                            if (p <= lim && ieee_geu(tot, th[ri])) {
                                const int idx = pass_n[ri]++;
                                s_hit[r][idx] = make_uint2(__float_as_uint(tot), (uint32_t)p);
                            }
                        }
                    }
                }
            }
            if constexpr (!SAMPLE) {
                __syncthreads();
                #pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int r = hw * 4 + ri;
                    const int cnt = __shfl_sync(0xFFFFFFFFu, pass_n[ri], hw_lane0);
                    if (r < tc && cnt > 0) {
                        uint32_t base_i = (sl == 0) ? atomicAdd(a.count + t0 + r, (uint32_t)cnt) : 0u;
                        base_i = __shfl_sync(0xFFFFFFFFu, base_i, hw_lane0);
                        uint2* er = a.entry + (size_t)(blockIdx.x * 64 + r) * a.cap;
                        for (int k = sl; k < cnt; k += 16) {
                            const uint32_t dst_i = base_i + (uint32_t)k;
                            if (dst_i < (uint32_t)a.cap) er[dst_i] = s_hit[r][k];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}
#else
// 64 rows x `seg` tiles of 64 keys: 4 warps of 16 rows, the queries in the registers.  Two blocks share an SM: one computes while the other waits
// for its keys or writes its candidates.  Same products in the same order as k_dsa_indexer_scores_fast.
template <bool SAMPLE>
__global__ void __launch_bounds__(128, 2) k_dsa_scores(ScoreArgs a) {
    constexpr int NK = DSA_NK, TILE = NK * 8;
    const int t0 = a.row0 + (int)blockIdx.x * 64, tc = min(64, a.row0 + a.rows - t0);
    const int last = a.pos_start + t0 + tc - 1;  // last position that a row of this block may see
    const int tiles = SAMPLE ? (a.n + TILE - 1) / TILE : last / TILE + 1;
    const int k_first = (int)blockIdx.y * a.seg, k_end = min(k_first + a.seg, tiles);
    if (k_first >= k_end) return;

    __shared__ __align__(16) bf16 sK[2][TILE][KROW];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    const int ra = warp * 16 + r, rb = ra + 8;  // the two rows of this lane
    const bool some = warp * 16 < tc;

    auto stage = [&](int buf, int tile) {
        #pragma unroll
        for (int it = 0; it < NK; ++it) {
            const int i = tid + it * 128, jr = i >> 4, col = (i & 15) * 8, j = tile * TILE + jr;
            const int p = SAMPLE ? sample_pos(j, a.step) : j;
            const bool ok = p <= last && (!SAMPLE || j < a.n);
            copy16(&sK[buf][jr][col], a.kc + (size_t)(ok ? p : 0) * KD + col, ok);
        }
        copy_commit();
    };
    stage(0, k_first);

    uint32_t qf[QH][KD / 16][4];
    float wa[QH], wb[QH];
    float tha = HIGHEST, thb = HIGHEST;
    {
        const bf16* qa = a.q + (size_t)(t0 + (ra < tc ? ra : 0)) * (QH * KD) + 2 * c;
        const bf16* qb = a.q + (size_t)(t0 + (rb < tc ? rb : 0)) * (QH * KD) + 2 * c;
        #pragma unroll
        for (int h = 0; h < QH; ++h) {
            #pragma unroll
            for (int k = 0; k < KD / 16; ++k) {
                const int o = h * KD + k * 16;
                qf[h][k][0] = word(qa + o); qf[h][k][1] = word(qb + o); qf[h][k][2] = word(qa + o + 8); qf[h][k][3] = word(qb + o + 8);
            }
            wa[h] = ra < tc ? ieee_mul(bf2f(a.w[(size_t)(t0 + ra) * QH + h]), a.w_scale) : 0.0f;
            wb[h] = rb < tc ? ieee_mul(bf2f(a.w[(size_t)(t0 + rb) * QH + h]), a.w_scale) : 0.0f;
        }
        if (!SAMPLE) {
            if (ra < tc) tha = a.theta[t0 + ra];
            if (rb < tc) thb = a.theta[t0 + rb];
        }
    }

    for (int tile = k_first; tile < k_end; ++tile) {
        const int buf = (tile - k_first) & 1;
        if (tile + 1 < k_end) { stage(buf ^ 1, tile + 1); copy_wait<1>(); }
        else copy_wait<0>();
        __syncthreads();

        float tot[NK][4] = {};
        if (some) {
            const bf16* kp = &sK[buf][r][2 * c];
            #pragma unroll
            for (int h = 0; h < QH; ++h) {
                float dot[NK][4] = {};
                #pragma unroll
                for (int k = 0; k < KD / 16; ++k)
                    #pragma unroll
                    for (int n = 0; n < NK; ++n) mma_bf16(dot[n], qf[h][k], fresh(kp + n * 8 * KROW + k * 16), fresh(kp + n * 8 * KROW + k * 16 + 8));
                #pragma unroll
                for (int n = 0; n < NK; ++n) {
                    tot[n][0] = ieee_fma(wa[h], ieee_relu(dot[n][0]), tot[n][0]);
                    tot[n][1] = ieee_fma(wa[h], ieee_relu(dot[n][1]), tot[n][1]);
                    tot[n][2] = ieee_fma(wb[h], ieee_relu(dot[n][2]), tot[n][2]);
                    tot[n][3] = ieee_fma(wb[h], ieee_relu(dot[n][3]), tot[n][3]);
                }
            }
        }
        __syncthreads();  // the keys of this tile may be replaced
        const int la = a.pos_start + t0 + ra, lb = la + 8;  // the rows see themselves and what is before them
        if (SAMPLE) {
            #pragma unroll
            for (int n = 0; n < NK; ++n) {
                const int j = tile * TILE + n * 8 + 2 * c, p0 = sample_pos(j, a.step), p1 = sample_pos(j + 1, a.step);
                if (j < a.n) {  // n is even
                    const uint32_t k0 = ord_u32(tot[n][0]) >> 16, k1 = ord_u32(tot[n][1]) & 0xFFFF0000u, k2 = ord_u32(tot[n][2]) >> 16, k3 = ord_u32(tot[n][3]) & 0xFFFF0000u;
                    if (ra < tc) *reinterpret_cast<uint32_t*>(a.sample + (size_t)(t0 + ra) * a.n + j) = (p0 <= la ? k0 : 0u) | (p1 <= la ? k1 : 0u);
                    if (rb < tc) *reinterpret_cast<uint32_t*>(a.sample + (size_t)(t0 + rb) * a.n + j) = (p0 <= lb ? k2 : 0u) | (p1 <= lb ? k3 : 0u);
                }
            }
        } else if (some) {
            uint32_t ma = 0, mb = 0;
            #pragma unroll
            for (int n = 0; n < NK; ++n)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    ma |= ieee_geu(tot[n][s], tha) & (1u << (2 * n + s));
                    mb |= ieee_geu(tot[n][2 + s], thb) & (1u << (2 * n + s));
                }
            if (ra >= tc) ma = 0;
            if (rb >= tc) mb = 0;
            if (tile * TILE + TILE - 1 > a.pos_start + t0) {
                #pragma unroll
                for (int n = 0; n < NK; ++n)
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int p = tile * TILE + n * 8 + 2 * c + s;
                        if (p > la) ma &= ~(1u << (2 * n + s));
                        if (p > lb) mb &= ~(1u << (2 * n + s));
                    }
            }
            // room in the lists of the two rows: the four lanes of a row share one atomic
            const uint32_t m = (uint32_t)__popc(ma) | ((uint32_t)__popc(mb) << 16);
            const uint32_t m1 = __shfl_xor_sync(0xFFFFFFFFu, m, 1), m2 = __shfl_xor_sync(0xFFFFFFFFu, m, 2), m3 = __shfl_xor_sync(0xFFFFFFFFu, m, 3);
            const uint32_t all = m + m1 + m2 + m3;
            const uint32_t before = c == 0 ? 0u : c == 1 ? m1 : c == 2 ? m2 + m3 : m1 + m2 + m3;
            uint32_t got = 0;
            if (c == 0 && (all & 0xFFFFu)) got = atomicAdd(a.count + t0 + ra, all & 0xFFFFu);
            if (c == 1 && (all >> 16)) got = atomicAdd(a.count + t0 + rb, all >> 16);
            uint32_t ia = __shfl_sync(0xFFFFFFFFu, got, lane & ~3) + (before & 0xFFFFu);
            uint32_t ib = __shfl_sync(0xFFFFFFFFu, got, (lane & ~3) | 1) + (before >> 16);
            uint2* ea = a.entry + (size_t)(blockIdx.x * 64 + ra) * a.cap;
            uint2* eb = ea + (size_t)8 * a.cap;
            #pragma unroll
            for (int n = 0; n < NK; ++n)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const uint32_t bit = 1u << (2 * n + s), p = (uint32_t)(tile * TILE + n * 8 + 2 * c + s);
                    if (ma & bit) {
                        if (ia < (uint32_t)a.cap) ea[ia] = make_uint2(__float_as_uint(tot[n][s]), p);
                        ++ia;
                    }
                    if (mb & bit) {
                        if (ib < (uint32_t)a.cap) eb[ib] = make_uint2(__float_as_uint(tot[n][2 + s]), p);
                        ++ib;
                    }
                }
        }
    }
}
#endif  // STRATA_USE_HIP

// ------------------------------------------------------------------------------------------------ choice
struct Bin { uint32_t bin, need, in; };  // bin where the key of rank `need` from the top falls, its rank in the bin, keys in the bin
struct Found { uint32_t w[8]; Bin b; };

// 256 threads; the histogram has 2,048 bins. Fewer than `need` keys: {0, 0, 0}, which ends the search with every key from the lower limit up (finite scores never lead there)
__device__ __forceinline__ Bin find_bin(const uint32_t* hist, Found& s, int tid, uint32_t need) {
    const int lane = tid & 31, warp = tid >> 5;
    if (tid == 0) s.b = {0u, 0u, 0u};
    uint32_t c[8], sum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) { c[j] = hist[2047 - tid * 8 - j]; sum += c[j]; }
    const uint32_t run = scan_warp(sum, lane);
    if (lane == 31) s.w[warp] = run;
    __syncthreads();
    uint32_t before = run - sum;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) before += s.w[w];
    if (before < need && need <= before + sum) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (before < need && need <= before + c[j]) s.b = {(uint32_t)(2047 - tid * 8 - j), need - before, c[j]};
            before += c[j];
        }
    }
    __syncthreads();
    return s.b;
}
__device__ __forceinline__ int bin_shift(uint32_t range) { return max(0, 21 - __clz(range | 1u)); }  // range >> shift < 2,048

// Of m samples among len positions, m x 2,048 / len should belong to the 2,048 best, give or take a standard deviation.  The threshold is the
// sample `margin` deviations further down, so that a row falls short of candidates once in millions of rows (once in thousands beyond 131,072
// positions, where the sample is one position in 128).
__global__ void __launch_bounds__(256, 4) k_dsa_threshold(const uint16_t* __restrict__ sample, float* __restrict__ theta, uint32_t* __restrict__ count, int pos_start, int n, int step, float margin) {
    const int t = blockIdx.x, tid = threadIdx.x, len = pos_start + t + 1;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_n[8], s_hi[8], s_lo[8];
    __shared__ Found s_f;
    if (tid == 0) { count[t] = 0; if (n == 0) theta[t] = LOWEST; }
    if (n == 0) return;
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t key[8], cnt = 0, hi = 0, lo = 0xFFFFFFFFu;  // 2,048 samples at most
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 256 + tid;
        const uint32_t v = 2 * i < n ? reinterpret_cast<const uint32_t*>(sample + (size_t)t * n)[i] : 0u;
        key[2 * j] = v & 0xFFFFu;
        key[2 * j + 1] = v >> 16;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) if (key[j]) { ++cnt; hi = max(hi, key[j]); lo = min(lo, key[j]); }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, d);
        hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, d));
        lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, d));
    }
    if (lane == 0) { s_n[warp] = cnt; s_hi[warp] = hi; s_lo[warp] = lo; }
    __syncthreads();
    cnt = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { cnt += s_n[w]; hi = max(hi, s_hi[w]); lo = min(lo, s_lo[w]); }
    const float part = min(1.0f, (float)TOPK / (float)len), mean = (float)cnt * part;
    const float want = mean + margin * sqrtf(mean * (1.0f - part) * (1.0f - 1.0f / (float)step)) + 1.0f;
    if (want >= (float)cnt) {  // every position
        if (tid == 0) theta[t] = LOWEST;
        return;
    }
    uint32_t need = (uint32_t)want + 1u;
    #pragma unroll 1
    for (int pass = 0; pass < 2 && hi > lo; ++pass) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_hist[tid * 8 + j] = 0;
        __syncthreads();
        const int sh = bin_shift(hi - lo);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (key[j] >= lo && key[j] <= hi && key[j]) atomicAdd(&s_hist[(key[j] - lo) >> sh], 1u);
        __syncthreads();
        const Bin b = find_bin(s_hist, s_f, tid, need);
        lo += b.bin << sh;
        hi = lo + ((1u << sh) - 1u);
        need = b.need;
    }
    if (tid == 0) theta[t] = ord_inv(lo << 16);
}

// A bitmap of WORDS words, and what holds one of its positions
template <int WORDS> struct Place { using type = uint32_t; };
template <> struct Place<2048> { using type = uint16_t; };

// a place that stays empty is position 0: the attention never reads outside the cache
template <typename P>
__device__ __forceinline__ void clear_list(P* list, int tid) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) list[tid * 8 + j] = 0;
}
template <typename P>
__device__ __forceinline__ void write_list(const P* list, int tid, int32_t* __restrict__ dst) {
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const P* l = list + k * 1024 + tid * 4;
        reinterpret_cast<int4*>(dst)[k * 256 + tid] = make_int4(l[0], l[1], l[2], l[3]);
    }
}
// From the bitmap of the chosen positions to their ascending list, after the `first` places that are taken already.  Bit 0 is position `base`.
// sums: WORDS / 32 + 1.  Returns the places taken so far (bitmaps of 4,096 words only: the others make one turn)
template <int WORDS>
__device__ __forceinline__ uint32_t place_list(const uint32_t* bits, typename Place<WORDS>::type* list, uint32_t* sums, int tid, uint32_t base, uint32_t first) {
    constexpr int R = WORDS / 256, PER = R / 4;  // rounds of 256 words, sums per lane of a warp
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t b[R], run[R / 2];
    #pragma unroll
    for (int k = 0; k < R; ++k) b[k] = bits[k * 256 + tid];
    #pragma unroll
    for (int k = 0; k < R / 2; ++k) {  // two rounds of 256 words in one scan
        const uint32_t v = (uint32_t)__popc(b[2 * k]) | ((uint32_t)__popc(b[2 * k + 1]) << 16);
        run[k] = scan_warp(v, lane);
        if (lane == 31) { sums[(2 * k) * 8 + warp] = run[k] & 0xFFFFu; sums[(2 * k + 1) * 8 + warp] = run[k] >> 16; }
        run[k] -= v;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t x[PER], all = 0;
        #pragma unroll
        for (int i = 0; i < PER; ++i) { x[i] = sums[PER * lane + i]; all += x[i]; }
        uint32_t ex = first + scan_warp(all, lane) - all;
        #pragma unroll
        for (int i = 0; i < PER; ++i) { sums[PER * lane + i] = ex; ex += x[i]; }
        if (WORDS > 2048 && lane == 31) sums[WORDS / 32] = ex;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < R; ++k) {
        uint32_t o = sums[k * 8 + warp] + ((k & 1) ? run[k >> 1] >> 16 : run[k >> 1] & 0xFFFFu), v = b[k];
        while (v) {
            const int f = __ffs(v) - 1;
            v &= v - 1;
            if (o < (uint32_t)TOPK) list[o] = (typename Place<WORDS>::type)(base + (uint32_t)((k * 256 + tid) * 32 + f));
            ++o;
        }
    }
    __syncthreads();
    return WORDS > 2048 ? sums[WORDS / 32] : 0u;
}
// among equal scores the lowest positions win: the first `need` bits of `ties` go to `bits`. Returns how many are still to find, in the next turn
__device__ __forceinline__ uint32_t first_ties(const uint32_t* ties, uint32_t* bits, uint32_t need, int words) {
    for (int w = 0; w < words && need; ++w) {
        uint32_t v = ties[w];
        while (v && need) { bits[w] |= v & (0u - v); v &= v - 1; --need; }
    }
    return need;
}
__device__ __forceinline__ bool whole_row(int len, int32_t* __restrict__ dst, int tid, int threads) {  // 2,048 positions or fewer: all of them, then -1
    if (len > TOPK) return false;
    for (int i = tid; i < TOPK; i += threads) dst[i] = i < len ? i : -1;
    return true;
}

// CAP: room for the candidates of a row
template <int CAP, int WORDS>
__global__ void __launch_bounds__(256, WORDS > 2048 ? 2 : CAP > 4096 ? 3 : 4) k_dsa_select(const uint2* __restrict__ entry, const uint32_t* __restrict__ count, const float* __restrict__ theta,
                                                                       int32_t* __restrict__ out, int pos_start, int row0) {
    const int t = row0 + (int)blockIdx.x, tid = threadIdx.x;
    int32_t* dst = out + (size_t)t * TOPK;
    if (whole_row(pos_start + t + 1, dst, tid, 256)) return;
    const int m = (int)min(count[t], (uint32_t)CAP + 1u);
    if (m < TOPK || m > CAP) return;  // k_dsa_redo

    constexpr bool WIDE = WORDS > 2048;
    constexpr int SPAN = WORDS * 32;    // positions of a turn
    const int turns = WIDE ? (pos_start + t + SPAN) / SPAN : 1;
    __shared__ uint32_t s_hist[WORDS];  // 2,048 bins, then the bitmap of the equal keys
    __shared__ uint32_t s_bits[WORDS];
    __shared__ typename Place<WORDS>::type s_list[2048];
    __shared__ uint32_t s_sum[WORDS / 32 + 1];
    __shared__ Found s_f;
    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int j = 0; j < WORDS / 256; ++j) s_bits[tid * (WORDS / 256) + j] = 0;

    constexpr int G = CAP / 512;  // pairs of candidates per thread
    uint32_t key[G][2], at[G], at2[WIDE ? G : 1], hi = 0;  // their positions: 16 bits each in at, or at and at2
    const uint4* e = reinterpret_cast<const uint4*>(entry + (size_t)blockIdx.x * CAP);
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const int i = g * 256 + tid;
        key[g][0] = key[g][1] = at[g] = 0;
        if (WIDE) at2[g] = 0;
        if (i * 2 < m) {
            const uint4 v = e[i];
            key[g][0] = ord_u32(__uint_as_float(v.x));
            key[g][1] = i * 2 + 1 < m ? ord_u32(__uint_as_float(v.z)) : 0;
            if (WIDE) { at[g] = v.y; at2[g] = v.w; }
            else at[g] = v.y | (v.w << 16);
            hi = max(hi, max(key[g][0], key[g][1]));
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, d));
    if (lane == 0) s_sum[warp] = hi;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) hi = max(hi, s_sum[w]);

    // the key of rank 2,048 (0: no candidate, never reached: a score is a finite number)
    const float th = theta[t];
    uint32_t lo = th > LOWEST ? ord_u32(th) : 1u, need = TOPK;
    if ((__float_as_uint(th) & 0x7FFFFFFFu) == 0u) lo = 0x7FFFFFFFu;  // a limit of zero lets both zeros pass, and the negative one is the lower key
    bool tie = false;
    #pragma unroll 1
    for (;;) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_hist[tid * 8 + j] = 0;
        __syncthreads();
        const int sh = bin_shift(hi - lo);
        #pragma unroll
        for (int g = 0; g < G; ++g)
            if ((g * 256 + tid) * 2 < m) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) if (key[g][j] >= lo && key[g][j] <= hi) atomicAdd(&s_hist[(key[g][j] - lo) >> sh], 1u);
            }
        __syncthreads();
        const Bin b = find_bin(s_hist, s_f, tid, need);
        lo += b.bin << sh;
        hi = lo + min(hi - lo, (1u << sh) - 1u);
        need = b.need;
        if (b.in == need) break;           // every key from lo up
        if (sh == 0) { tie = true; break; }  // the keys above lo, and `need` of those equal to lo
    }
    clear_list(s_list, tid);
    uint32_t first = 0;
    #pragma unroll 1
    for (int turn = 0; turn < turns; ++turn) {
        if (WIDE && turn) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) s_bits[tid * (WORDS / 256) + j] = 0;
        }
        if (tie) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) s_hist[tid * (WORDS / 256) + j] = 0;
        }
        if (tie || turn) __syncthreads();
        #pragma unroll
        for (int g = 0; g < G; ++g)
            if ((g * 256 + tid) * 2 < m) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t p = WIDE ? (j ? at2[WIDE ? g : 0] : at[g]) : j ? at[g] >> 16 : at[g] & 0xFFFFu;
                    if (WIDE) {
                        if (p / (uint32_t)SPAN != (uint32_t)turn) continue;
                        p %= (uint32_t)SPAN;
                    }
                    if (key[g][j] > lo || (key[g][j] == lo && !tie)) atomicOr(&s_bits[p >> 5], 1u << (p & 31));
                    else if (key[g][j] == lo) atomicOr(&s_hist[p >> 5], 1u << (p & 31));
                }
            }
        __syncthreads();
        if (tie) {
            if (tid == 0) need = first_ties(s_hist, s_bits, need, WORDS);
            __syncthreads();
        }
        first = place_list<WORDS>(s_bits, s_list, s_sum, tid, (uint32_t)(turn * SPAN), first);
    }
    write_list(s_list, tid, dst);
}

// The rows that the threshold did not serve: their scores again, 8 positions per warp at a time, as many times as there are digits to find in the
// limit, then once more for the bitmap.  Nothing is fast here but the look at the counts: a row takes about 20 ms at 262,144 positions.  They are
// few, except where thousands of positions have nearly the same score (a very long run of one token): every row of the pass may then come here.
// So each launch looks at the rows of one turn only, 512 at most beyond 32,768 positions: one launch for 4,096 rows could last more than two
// seconds, and Windows resets the driver of a card that does not answer for that long.  Of n blocks, block b looks at rows b, b + n, ...
template <int WORDS> struct RedoShared { uint32_t hist[WORDS], bits[WORDS], sum[WORDS / 32 + 1]; typename Place<WORDS>::type list[2048]; Found f; };

template <int WORDS>
__device__ void redo_row(const ScoreArgs& a, int t, int len, RedoShared<WORDS>& S, int32_t* __restrict__ dst) {
#if defined(STRATA_USE_HIP)
    const int tid = threadIdx.x, hw = tid >> 4, sl = tid & 15;  // 16 half-warps x 16 lanes
    __shared__ uint4 sQ[QH][16];
    __shared__ float sW[QH];
    if (tid < QH * 16) sQ[tid >> 4][tid & 15] = reinterpret_cast<const uint4*>(a.q + ((size_t)t * QH + (tid >> 4)) * KD)[tid & 15];
    if (tid < QH) sW[tid] = ieee_mul(bf2f(a.w[(size_t)t * QH + tid]), a.w_scale);
    #pragma unroll
    for (int j = 0; j < WORDS / 256; ++j) S.bits[tid * (WORDS / 256) + j] = 0;
    clear_list(S.list, tid);
    constexpr int SPAN = WORDS * 32;
    uint32_t lo = 1u, hi = 0xFFFFFFFFu, need = TOPK, first = 0;
    int from = 0;
    bool tie = false, last = false;
    #pragma unroll 1
    for (;;) {
        if (!last || tie) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) S.hist[tid * (WORDS / 256) + j] = 0;
        }
        if (from) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) S.bits[tid * (WORDS / 256) + j] = 0;
        }
        __syncthreads();
        const int sh = bin_shift(hi - lo), to = last ? min(len, from + SPAN) : len;
        for (int p = from + hw; p < to; p += 16) {
            const uint4 kb = reinterpret_cast<const uint4*>(a.kc + (size_t)p * KD)[sl];
            const float2 k01 = bf2f2(kb.x), k23 = bf2f2(kb.y), k45 = bf2f2(kb.z), k67 = bf2f2(kb.w);
            float tot = 0.0f;
            #pragma unroll
            for (int h = 0; h < QH; ++h) {
                const uint4 qb = sQ[h][sl];
                const float2 q01 = bf2f2(qb.x), q23 = bf2f2(qb.y), q45 = bf2f2(qb.z), q67 = bf2f2(qb.w);
                float dot = q01.x * k01.x + q01.y * k01.y + q23.x * k23.x + q23.y * k23.y
                          + q45.x * k45.x + q45.y * k45.y + q67.x * k67.x + q67.y * k67.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (sl == 0) tot = ieee_fma(sW[h], ieee_relu(dot), tot);
            }
            if (sl == 0) {
                const uint32_t k = ord_u32(tot);
                if (!last) { if (k >= lo && k <= hi) atomicAdd(&S.hist[(k - lo) >> sh], 1u); }
                else if (k > lo || (k == lo && !tie)) atomicOr(&S.bits[(p - from) >> 5], 1u << (p & 31));
                else if (k == lo) atomicOr(&S.hist[(p - from) >> 5], 1u << (p & 31));
            }
        }
        __syncthreads();
        if (last) {
            if (tie) {
                if (tid == 0) need = first_ties(S.hist, S.bits, need, WORDS);
                __syncthreads();
            }
            first = place_list<WORDS>(S.bits, S.list, S.sum, tid, (uint32_t)from, first);
            from = to;
            if (from == len) break;
            continue;
        }
        const Bin b = find_bin(S.hist, S.f, tid, need);
        lo += b.bin << sh;
        hi = lo + min(hi - lo, (1u << sh) - 1u);
        need = b.need;
        if (b.in == need) last = true;
        else if (sh == 0) last = tie = true;
    }
    write_list(S.list, tid, dst);
    __syncthreads();
#else
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r = lane >> 2, c = lane & 3;
    uint32_t q[QH][KD / 16][2];  // the row alone in the 16 of a product
    float w[QH];
    #pragma unroll
    for (int h = 0; h < QH; ++h) {
        const bf16* q0 = a.q + ((size_t)t * QH + h) * KD + 2 * c;
        #pragma unroll
        for (int k = 0; k < KD / 16; ++k) { q[h][k][0] = r == 0 ? word(q0 + k * 16) : 0u; q[h][k][1] = r == 0 ? word(q0 + k * 16 + 8) : 0u; }
        w[h] = ieee_mul(bf2f(a.w[(size_t)t * QH + h]), a.w_scale);
    }
    #pragma unroll
    for (int j = 0; j < WORDS / 256; ++j) S.bits[tid * (WORDS / 256) + j] = 0;
    clear_list(S.list, tid);
    constexpr int SPAN = WORDS * 32;  // positions of a turn: the search looks at all of them, then the list is made turn by turn
    uint32_t lo = 1u, hi = 0xFFFFFFFFu, need = TOPK, first = 0;
    int from = 0;
    bool tie = false, last = false;
    #pragma unroll 1
    for (;;) {
        if (!last || tie) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) S.hist[tid * (WORDS / 256) + j] = 0;
        }
        if (from) {
            #pragma unroll
            for (int j = 0; j < WORDS / 256; ++j) S.bits[tid * (WORDS / 256) + j] = 0;
        }
        __syncthreads();
        const int sh = bin_shift(hi - lo), to = last ? min(len, from + SPAN) : len;
        for (int p8 = from + warp * 8; p8 < to; p8 += 64) {
            const bf16* k0 = a.kc + (size_t)min(p8 + r, len - 1) * KD + 2 * c;
            float tot[2] = {0.f, 0.f};
            #pragma unroll 1
            for (int h = 0; h < QH; ++h) {
                float dot[4] = {};
                #pragma unroll
                for (int k = 0; k < KD / 16; ++k) {
                    const uint32_t f[4] = {q[h][k][0], 0u, q[h][k][1], 0u};
                    mma_bf16(dot, f, word(k0 + k * 16), word(k0 + k * 16 + 8));
                }
                tot[0] = ieee_fma(w[h], ieee_relu(dot[0]), tot[0]);
                tot[1] = ieee_fma(w[h], ieee_relu(dot[1]), tot[1]);
            }
            if (r == 0) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int p = p8 + 2 * c + j;
                    const uint32_t k = ord_u32(tot[j]);
                    if (p < len) {
                        if (!last) { if (k >= lo && k <= hi) atomicAdd(&S.hist[(k - lo) >> sh], 1u); }
                        else if (k > lo || (k == lo && !tie)) atomicOr(&S.bits[(p - from) >> 5], 1u << (p & 31));
                        else if (k == lo) atomicOr(&S.hist[(p - from) >> 5], 1u << (p & 31));
                    }
                }
            }
        }
        __syncthreads();
        if (last) {
            if (tie) {
                if (tid == 0) need = first_ties(S.hist, S.bits, need, WORDS);
                __syncthreads();
            }
            first = place_list<WORDS>(S.bits, S.list, S.sum, tid, (uint32_t)from, first);
            from = to;
            if (from == len) break;
            continue;
        }
        const Bin b = find_bin(S.hist, S.f, tid, need);
        lo += b.bin << sh;
        hi = lo + min(hi - lo, (1u << sh) - 1u);
        need = b.need;
        if (b.in == need) last = true;
        else if (sh == 0) last = tie = true;
    }
    write_list(S.list, tid, dst);
    __syncthreads();
#endif  // STRATA_USE_HIP
}
template <int WORDS>
__global__ void __launch_bounds__(256, 2) k_dsa_redo(ScoreArgs a, int32_t* __restrict__ out) {
    __shared__ RedoShared<WORDS> S;
    for (int t = a.row0 + (int)blockIdx.x; t < a.row0 + a.rows; t += (int)gridDim.x) {
        const uint32_t n = a.count[t];
        const int len = a.pos_start + t + 1;
        if (len > TOPK && (n < (uint32_t)TOPK || n > (uint32_t)a.cap)) redo_row(a, t, len, S, out + (size_t)t * TOPK);
    }
}

// ------------------------------------------------------------------------------------------------ attention
#if !defined(STRATA_USE_HIP)
constexpr int AH = 16, AD = 256, AROW = AD + 8;  // heads, dimensions, BF16 per staged row

__device__ __forceinline__ void mma_f16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t f2h2(float a, float b) { const __half2 h = __floats2half2_rn(a, b); uint32_t r; memcpy(&r, &h, 4); return r; }
__device__ __forceinline__ float2 h2f2(uint32_t v) { __half2 h; memcpy(&h, &v, 4); return __half22float2(h); }
__device__ __forceinline__ uint32_t bf2h2(uint32_t v) { const float2 f = bf2f2(v); return f2h2(f.x, f.y); }

// one warp per row: 16 heads x 16 keys per step, the products of the 256 dimensions follow one another in the same registers, no exchange
// between warps.  Weights and values in FP16: one product
__global__ void __launch_bounds__(32, 8) k_dsa_attention(const bf16* __restrict__ q, const bf16* __restrict__ kc, const bf16* __restrict__ vc, const int32_t* __restrict__ top,
                                                         bf16* __restrict__ out, int pos_start) {
    const int t = blockIdx.x, lane = threadIdx.x, r = lane >> 2, c = lane & 3;
    const int len = top ? min(TOPK, pos_start + t + 1) : pos_start + t + 1;
    const int32_t* list = top ? top + (size_t)t * TOPK : nullptr;
    __shared__ __align__(16) bf16 sB[3][16][AROW];  // keys and values of 16 positions, in turn: K0 V0 K1 V1 ...
    __shared__ __align__(16) int32_t sP[64];        // the positions of the next steps

    const bf16* q0 = q + (size_t)t * AH * AD + r * AD + 2 * c;
    uint32_t qf[16][4];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        qf[k][0] = word(q0 + k * 16);
        qf[k][1] = word(q0 + 8 * AD + k * 16);
        qf[k][2] = word(q0 + k * 16 + 8);
        qf[k][3] = word(q0 + 8 * AD + k * 16 + 8);
    }
    const int steps = (len + 15) >> 4;
    auto positions = [&](int s) {
        if (list && s < steps && lane < 4) copy16(&sP[(s & 3) * 16 + lane * 4], list + s * 16 + lane * 4, true);
    };
    auto stage = [&](int load, const bf16* cache) {  // load 2 s: keys of step s, 2 s + 1: its values
        const int s = load >> 1;
        if (s < steps) {
            bf16* d = &sB[load % 3][0][lane * 8];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const bool ok = s * 16 + i < len;
                const int p = list ? sP[(s & 3) * 16 + i] : s * 16 + i;
                copy16(d + i * AROW, cache + (size_t)(ok ? p : 0) * AD + lane * 8, ok);
            }
        }
        copy_commit();
    };
    positions(0); positions(1); positions(2); positions(3);
    copy_commit();
    copy_wait<0>();
    __syncwarp();
    stage(0, kc); stage(1, vc); stage(2, kc);

    float acc[32][4] = {};
    float m[2] = {LOWEST, LOWEST}, sum[2] = {0.f, 0.f};
    for (int s = 0; s < steps; ++s) {
        copy_wait<2>();
        __syncwarp();
        float z[2][4] = {};
        {
            const bf16* kp = &sB[(2 * s) % 3][r][2 * c];
            #pragma unroll
            for (int k = 0; k < 16; ++k)
                #pragma unroll
                for (int n = 0; n < 2; ++n) mma_bf16(z[n], qf[k], word(kp + n * 8 * AROW + k * 16), word(kp + n * 8 * AROW + k * 16 + 8));
        }
        __syncwarp();
        stage(2 * s + 3, vc);
        uint32_t hi[4];
        float f[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            float v[4] = {z[0][2 * u] * 0.0625f, z[0][2 * u + 1] * 0.0625f, z[1][2 * u] * 0.0625f, z[1][2 * u + 1] * 0.0625f};
            if (s * 16 + 16 > len) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (s * 16 + (j >> 1) * 8 + 2 * c + (j & 1) >= len) v[j] = LOWEST;
            }
            float mx = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])), m[u]);
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            f[u] = __expf(m[u] - mx);
            m[u] = mx;
            float d = 0.f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float x = __expf(v[2 * j] - mx), y = __expf(v[2 * j + 1] - mx);
                hi[2 * j + u] = f2h2(x, y);
                const float2 b = h2f2(hi[2 * j + u]);  // the sum of the weights that are used
                d += b.x + b.y;
            }
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 1);
            d += __shfl_xor_sync(0xFFFFFFFFu, d, 2);
            sum[u] = fmaf(sum[u], f[u], d);
        }
        if (__any_sync(0xFFFFFFFFu, f[0] != 1.0f || f[1] != 1.0f)) {
            #pragma unroll
            for (int n = 0; n < 32; ++n)
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[n][i] *= f[i >> 1];
        }
        copy_wait<2>();
        __syncwarp();
        {
            const uint32_t base = (uint32_t)__cvta_generic_to_shared(&sB[(2 * s + 1) % 3][lane & 15][(lane >> 4) * 8]);
            #pragma unroll
            for (int n = 0; n < 32; n += 2) {
                uint32_t v[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(base + n * 16));
                mma_f16(acc[n], hi, bf2h2(v[0]), bf2h2(v[1]));
                mma_f16(acc[n + 1], hi, bf2h2(v[2]), bf2h2(v[3]));
            }
        }
        __syncwarp();
        positions(s + 4);
        stage(2 * s + 4, kc);
    }
    copy_wait<0>();
    bf16* o = out + (size_t)t * AH * AD + r * AD + 2 * c;
    const float ia = 1.0f / sum[0], ib = 1.0f / sum[1];
    #pragma unroll
    for (int n = 0; n < 32; ++n) {
        *reinterpret_cast<uint32_t*>(o + n * 8) = f2bf2(acc[n][0] * ia, acc[n][1] * ia);
        *reinterpret_cast<uint32_t*>(o + 8 * AD + n * 8) = f2bf2(acc[n][2] * ib, acc[n][3] * ib);
    }
}
#endif  // !STRATA_USE_HIP

// ------------------------------------------------------------------------------------------------ wide streams
__device__ __forceinline__ float bf_round(float x) { return bf2f(__float2bfloat16(x)); }

// one row per block of 256 threads, the sums of squares in the order of nc_wide_read_rmsnorm: K4 float4 per thread and stream
template <int K4, int NR, bool WR>
__global__ void k_wide(float* __restrict__ streams, WideWrite w, WideRead a, WideRead b, int H, float eps) {
    const int t = blockIdx.x, tid = threadIdx.x, H4 = H >> 2;
    const float w0 = WR ? w.wp[0] : 0.f, w1 = WR ? w.wp[1] : 0.f, w2 = WR ? w.wp[2] : 0.f;
    const float r0 = WR ? w.rp[0] : 0.f, r1 = WR ? w.rp[1] : 0.f, r2 = WR ? w.rp[2] : 0.f;
    const WideRead* const rd[2] = {&a, &b};
    float f[2][3] = {};
    uint2 nw[2][K4];
    #pragma unroll
    for (int n = 0; n < NR; ++n) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) f[n][j] = rd[n]->param[j];
        const uint2* p = reinterpret_cast<const uint2*>(rd[n]->norm_w);
        #pragma unroll
        for (int k = 0; k < K4; ++k) { const int i = tid + k * 256; nw[n][k] = i < H4 ? p[i] : make_uint2(0u, 0u); }
    }
    ncpdl::trigger();
    ncpdl::wait();

    float4* s0 = reinterpret_cast<float4*>(streams + (size_t)t * 3 * H);
    float4 x[3][K4];
    uint2 u[K4], e[K4];
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) x[j][k] = s0[i + j * H4];
            if (WR) {
                u[k] = reinterpret_cast<const uint2*>(w.update)[(size_t)t * H4 + i];
                if (w.extra) e[k] = reinterpret_cast<const uint2*>(w.extra)[(size_t)t * H4 + i];
            }
        }
    }
    float4 m[2][K4];
    float sq[2] = {0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i >= H4) continue;
        if (WR) {
            float2 p = bf2f2(u[k].x), q = bf2f2(u[k].y);
            if (w.extra) {
                const float2 g = bf2f2(e[k].x), h = bf2f2(e[k].y);
                p.x += g.x; p.y += g.y; q.x += h.x; q.y += h.y;
            }
            auto upd = [&](float4& s, float r, float v) {
                s.x = fmaf(s.x, r, v * p.x); s.y = fmaf(s.y, r, v * p.y);
                s.z = fmaf(s.z, r, v * q.x); s.w = fmaf(s.w, r, v * q.y);
            };
            upd(x[0][k], r0, w0); upd(x[1][k], r1, w1); upd(x[2][k], r2, w2);
            #pragma unroll
            for (int j = 0; j < 3; ++j) s0[i + j * H4] = x[j][k];
        }
        #pragma unroll
        for (int n = 0; n < NR; ++n) {
            const float4 A = x[0][k], B = x[1][k], C = x[2][k];
            float4 v;
            v.x = bf_round(fmaf(A.x, f[n][0], fmaf(B.x, f[n][1], C.x * f[n][2])));
            v.y = bf_round(fmaf(A.y, f[n][0], fmaf(B.y, f[n][1], C.y * f[n][2])));
            v.z = bf_round(fmaf(A.z, f[n][0], fmaf(B.z, f[n][1], C.z * f[n][2])));
            v.w = bf_round(fmaf(A.w, f[n][0], fmaf(B.w, f[n][1], C.w * f[n][2])));
            m[n][k] = v;
            sq[n] = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq[n]))));
        }
    }
    if (NR == 0) return;

    __shared__ float s_sq[2][8];
    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int n = 0; n < NR; ++n) {
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sq[n] += __shfl_xor_sync(0xFFFFFFFFu, sq[n], d);
        if (lane == 0) s_sq[n][warp] = sq[n];
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int n = 0; n < NR; ++n) {
            float v = tid < 8 ? s_sq[n][tid] : 0.0f;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (tid == 0) s_sq[n][0] = rsqrtf(v / (float)H + eps);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < NR; ++n) {
        const float inv = s_sq[n][0];
        uint2* o = reinterpret_cast<uint2*>(rd[n]->out + (size_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i >= H4) continue;
            const float2 p = bf2f2(nw[n][k].x), q = bf2f2(nw[n][k].y);
            const float4 v = m[n][k];
            o[i] = make_uint2(f2bf2(v.x * inv * p.x, v.y * inv * p.y), f2bf2(v.z * inv * q.x, v.w * inv * q.y));
        }
    }
}

template <int K4>
void wide_shape(float* s, const WideWrite* w, const WideRead* r, int n, int T, int H, float eps, cudaStream_t st) {
    const WideWrite ww = w ? *w : WideWrite();
    const WideRead a = n > 0 ? r[0] : WideRead(), b = n > 1 ? r[1] : WideRead();
    auto k = w ? (n == 0 ? k_wide<K4, 0, true> : n == 1 ? k_wide<K4, 1, true> : k_wide<K4, 2, true>) : (n == 1 ? k_wide<K4, 1, false> : k_wide<K4, 2, false>);
    ncpdl::launch(k, dim3(T), dim3(256), 0, st, s, ww, a, b, H, eps);
}

// A launch that is refused leaves the numbers of the pass before in place, and here nobody looks at them: stop at once instead
template <typename... KArgs, typename... Args>
void run(const char* name, void (*kern)(KArgs...), dim3 grid, int block, cudaStream_t st, Args... args) {
    kern<<<grid, block, 0, st>>>(static_cast<KArgs>(args)...);
    const cudaError_t e = cudaPeekAtLastError();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "[c2] attention, %s: %s\n", name, cudaGetErrorString(e));
    std::exit(1);
}

int card_sm() {
    static const int sm = [] {
        int dev = 0, maj = 0, min = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        return maj * 10 + min;
    }();
    return sm;
}

}  // namespace

bool dpp_on() {
#if defined(STRATA_USE_HIP)
    static const bool on = !std::getenv("NCX_C2_DPP") || std::atoi(std::getenv("NCX_C2_DPP")) != 0;
#else
    static const bool on = (!std::getenv("NCX_C2_DPP") || std::atoi(std::getenv("NCX_C2_DPP")) != 0) && card_sm() >= 80;  // cp.async and mma.sync
#endif
    return on;
}

void launch_wide(float* streams, const WideWrite* w, const WideRead* reads, int n_reads, int T, int H, float eps, cudaStream_t st) {
    if (T <= 0 || (!w && n_reads <= 0)) return;
    if (H <= 3072) wide_shape<3>(streams, w, reads, n_reads, T, H, eps, st);
    else wide_shape<6>(streams, w, reads, n_reads, T, H, eps, st);  // up to 6,144
}

// tiles per block of k_dsa_scores: enough to hide the start of a block (its queries), and blocks that fill the card up to the last turn
static int cut(int groups, int tiles, int slots) {
    int best = tiles;
    double least = 1e30;
    for (int k = 1; k <= tiles && groups * k <= 32 * slots; ++k) {
        const int seg = (tiles + k - 1) / k;
        const double c = ((groups * k + slots - 1) / slots) * (seg + 0.5);
        if (c < least) { least = c; best = seg; }
    }
    return best;
}

bool launch_dsa_select(const bf16* q_idx, const bf16* w_idx, const bf16* idx_k_cache, int pos_start, int T, void* a, size_t a_bytes, void* b, size_t b_bytes, int32_t* topk_out,
                       cudaStream_t st) {
    const int N = pos_start + T;
    if (T <= 0 || N > 262144 || !a || !b) return false;
    const bool wide = N > 65536;
    constexpr int TILE = DSA_NK * 8;
    static const int sms = [] { int dev = 0, n = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev); return n; }();
    // b: the counts, the thresholds and the sample; a: the candidates of `rows` rows, few enough for them to stay in the L2
    int step = 16;
    while ((N + step - 1) / step > 2048) step *= 2;
    const int n = N > 4096 ? ((N + step - 1) / step + 63) & ~63 : 0;
    const int cap = step > 16 ? 8192 : 4096;
    const size_t head = ((size_t)T * 8 + 255) & ~(size_t)255;
    if (b_bytes < head + (size_t)T * n * 2) return false;
    int rows = (int)std::min<size_t>(a_bytes / ((size_t)cap * 8), (4 << 20) / cap) & ~63;
    if (rows < 64) return false;
    rows = std::min(rows, (T + 63) & ~63);

    ScoreArgs s;
    s.q = q_idx; s.w = w_idx; s.kc = idx_k_cache;
    s.count = static_cast<uint32_t*>(b);
    float* theta = reinterpret_cast<float*>(s.count + T);
    s.theta = theta;
    s.sample = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(b) + head);
    s.entry = static_cast<uint2*>(a);
    s.pos_start = pos_start;
    s.n = n; s.step = step; s.cap = cap;
    s.w_scale = 1.0f / sqrtf((float)(KD * QH));
    if (n) {
        const int groups = (T + 63) / 64, tiles = (n + TILE - 1) / TILE;
        s.row0 = 0; s.rows = T; s.seg = cut(groups, tiles, 2 * sms);
#if defined(STRATA_USE_HIP)
        run("sample", k_dsa_scores<true>, dim3(groups, (tiles + s.seg - 1) / s.seg), 256, st, s);
#else
        run("sample", k_dsa_scores<true>, dim3(groups, (tiles + s.seg - 1) / s.seg), 128, st, s);
#endif
    }
    run("threshold", k_dsa_threshold, dim3(T), 256, st, s.sample, theta, s.count, pos_start, n, step, g_dsa_margin);
    for (int row = 0; row < T; row += rows) {
        s.row0 = row; s.rows = std::min(rows, T - row);
        const int groups = (s.rows + 63) / 64, tiles = (pos_start + row + s.rows + TILE - 1) / TILE;
        s.seg = cut(groups, tiles, 2 * sms);
#if defined(STRATA_USE_HIP)
        run("scores", k_dsa_scores<false>, dim3(groups, (tiles + s.seg - 1) / s.seg), 256, st, s);
#else
        run("scores", k_dsa_scores<false>, dim3(groups, (tiles + s.seg - 1) / s.seg), 128, st, s);
#endif
        run("select", wide ? k_dsa_select<8192, 4096> : cap > 4096 ? k_dsa_select<8192, 2048> : k_dsa_select<4096, 2048>, dim3(s.rows), 256, st, s.entry, s.count, theta, topk_out, pos_start, row);
        if (N > TOPK) run("redo", wide ? k_dsa_redo<4096> : k_dsa_redo<2048>, dim3(std::min(s.rows, 2 * sms)), 256, st, s, topk_out);
    }
    return true;
}

bool launch_dsa_attention(const bf16* q, const bf16* k_cache, const bf16* v_cache, const int32_t* topk, int pos_start, int T, bf16* out, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    (void)q; (void)k_cache; (void)v_cache; (void)topk; (void)pos_start; (void)T; (void)out; (void)st;
    return false;  // HIP uses nc_mqa_attention (k_mqa_attn_mqa16<BF16|Q8_0>)
#else
    if (T <= 0) return false;
    run("products", k_dsa_attention, dim3(T), 32, st, q, k_cache, v_cache, topk, out, pos_start);
    return true;
#endif
}

void dsa_preload() {
    cudaFuncAttributes f;
    (void)cudaFuncGetAttributes(&f, k_dsa_scores<true>);
    (void)cudaFuncGetAttributes(&f, k_dsa_scores<false>);
    (void)cudaFuncGetAttributes(&f, k_dsa_threshold);
    (void)cudaFuncGetAttributes(&f, k_dsa_select<4096, 2048>);
    (void)cudaFuncGetAttributes(&f, k_dsa_select<8192, 2048>);
    (void)cudaFuncGetAttributes(&f, k_dsa_select<8192, 4096>);
    (void)cudaFuncGetAttributes(&f, k_dsa_redo<2048>);
    (void)cudaFuncGetAttributes(&f, k_dsa_redo<4096>);
#if !defined(STRATA_USE_HIP)
    (void)cudaFuncGetAttributes(&f, k_dsa_attention);
#endif
}

}  // namespace c2
}  // namespace ncx

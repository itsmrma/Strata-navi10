// ncx_c2_experts.cu - the experts held by the card while Contour C2-Lite writes, 1 to 8 rows per pass (see ncx_c2_experts.hpp).
//
// In the former kernels a lane decodes 8 weights: the four lanes of a group of 32 read the same scale and signs, byte by byte, 13 loads per
// lane, and an absent expert still costs its 112 blocks.  Here
//   * a lane decodes a whole group of 32 weights and a warp takes 4 rows at a time;
//   * the grid is fixed, a few blocks per SM: the blocks share out the experts that are present, an absent one costs nothing;
//   * the codes become operands of dp4a through a table of selectors in shared memory and byte permutations;
//   * the weights of the next superblocks are requested before the current ones are summed, and the first ones of the second matrix before the
//     first matrix is done.
//
// Invariants (the same bits as k_iq_w1_single and k_iq_w2_single, for any number of rows):
//   * activations: iq_quant32_warp of ncx_iq_codec.cuh and act_relu2 of ncx_kernels.cu, unchanged;
//   * a row is 32 sums (8 groups of 32 weights x 4 parts of 8), each accumulated superblock after superblock with one fma, then added in the
//     order of warp_sum_f32: groups 4, 2, 1 apart, then parts 2, 1 apart.
#include "ncx_c2_experts.hpp"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "ncx_iq_codec.cuh"
#include "../nc_pdl.cuh"

namespace ncx::c2 {
namespace {

constexpr int COLS1 = 768, COLS2 = 4096, PAIRS_MAX = XW_ROWS * XW_TOPK, A_STRIDE = 8192;

// ------------------------------------------------------------------------------------------------ loads
#if defined(STRATA_USE_HIP)
__device__ __forceinline__ uint2 ldw8(const uint8_t* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }
__device__ __forceinline__ uint32_t ldw4(const uint8_t* p) {
    // p can be 2-byte aligned in superblocks (e.g. IQ2_XXS/IQ2_XS/IQ3_XXS): assemble safely from 2x16-bit loads
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
}
__device__ __forceinline__ uint32_t ldw2(const uint8_t* p) { return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p))); }
__device__ __forceinline__ uint32_t ldw1(const uint8_t* p) { return static_cast<uint32_t>(__ldg(p)); }
__device__ __forceinline__ uint4 ldv16(const void* p) {
    const volatile uint32_t* q = reinterpret_cast<const volatile uint32_t*>(p);
    return make_uint4(q[0], q[1], q[2], q[3]);
}
#else
__device__ __forceinline__ uint2 ldw8(const uint8_t* p) {
    uint2 z;
    asm("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(z.x), "=r"(z.y) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw4(const uint8_t* p) {
    uint32_t z;
    asm("ld.global.cs.u32 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw2(const uint8_t* p) {
    uint32_t z;
    asm("ld.global.cs.u16 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint32_t ldw1(const uint8_t* p) {
    uint32_t z;
    asm("ld.global.cs.u8 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
// not from the L1 cache: for what the kernel before the previous one wrote, read ahead of the PDL wait
__device__ __forceinline__ uint4 ldv16(const void* p) {
    uint4 z;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
}
#endif
__device__ __forceinline__ float half_f(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu))); }

// An int8 dot product accumulated on these bits is a float: exact below 2^22, no conversion instruction
constexpr int DOT0 = 0x4B400000;
__device__ __forceinline__ float dot_f(int s) { return __int_as_float(s) - 12582912.0f; }
// odd / 8 and odd / 4, exact, the same way: the scales of the formats are d (2 s + 1) / 8 or / 4
__device__ __forceinline__ float eighths(uint32_t odd) { return __uint_as_float(0x49800000u | odd) - 1048576.0f; }
__device__ __forceinline__ float quarters(uint32_t odd) { return __uint_as_float(0x4A000000u | odd) - 2097152.0f; }

// ------------------------------------------------------------------------------------------------ formats
// One 32-bit word per code: eight nibbles, the selectors of a byte permutation over the values of the format, weight 0 first.  Bits 0 and 1 of a
// nibble give the magnitude, bit 2 the sign.
__device__ __forceinline__ uint32_t join_nibbles(uint32_t lo, uint32_t hi) {  // the low nibbles of eight bytes
    lo = (lo | (lo >> 4)) & 0x00FF00FFu;
    hi = (hi | (hi >> 4)) & 0x00FF00FFu;
    return ((lo | (lo >> 8)) & 0xFFFFu) | ((hi | (hi >> 8)) << 16);
}
__device__ __forceinline__ uint32_t grid_nibbles(uint64_t g) {  // bytes 8, 25, 43 -> nibbles 0, 1, 2
    return join_nibbles(((uint32_t)g >> 4) & 0x03030303u, ((uint32_t)(g >> 32) >> 4) & 0x03030303u);
}
__device__ __forceinline__ uint32_t sign_nibbles(uint32_t s7) {  // seven signs, the eighth makes the count of minus signs even
    uint32_t v = s7 | ((uint32_t)(__popc(s7) & 1) << 7);
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    v = (v | (v << 3)) & 0x11111111u;
    return v << 2;
}
// Bit i of the result: parity of the bits i to i + 6 of v
__device__ __forceinline__ uint32_t parity7(uint32_t v) {
    const uint32_t z = v ^ (v >> 1) ^ (v >> 2);
    return z ^ (z >> 3) ^ (v >> 6);
}
// sign_nibbles(v & 127) | g without a table; bit 30 of par: the parity of the seven signs
__device__ __forceinline__ uint32_t or_signs(uint32_t g, uint32_t v, uint32_t par) {
    const uint32_t e = (v & 0x55u) * 0x00104104u, d = (v & 0x2Au) * 0x00020820u;
    g |= e & 0x04040404u;
    g |= d & 0x00404040u;
    return g | (par & 0x40000000u);
}

// A lane holds the group ib (32 weights) of a superblock.  Raw: what it loads; Dec: the weights as int8x4 words (w[2 k], w[2 k + 1]: part k),
// the scales of parts 0-1 and 2-3 (and the minima of Q2_K).  CALC: the signs are computed, otherwise read in a second table.
template <int CODE, bool CALC>
struct X {
    static constexpr bool XXS = CODE == DC_IQ2_XXS, XS = CODE == DC_IQ2_XS, X3 = CODE == DC_IQ3_XXS, S1 = CODE == DC_IQ1_S, K2 = CODE == DC_Q2_K;
    static_assert(XXS || XS || X3 || S1 || K2);
    static constexpr int SBB = iq_sbb(CODE);
    static constexpr int GRID = XS ? 512 : S1 ? 2048 : K2 ? 0 : 256, SIGNS = S1 || K2 || CALC ? 0 : 128, TAB = GRID + SIGNS > 0 ? GRID + SIGNS : 1;
    struct Raw { uint2 lo, hi; uint32_t e, f, d, q[K2 ? 8 : 1]; };
    struct Dec { uint32_t w[8]; float s0, s1, m0, m1; };

    static __device__ __forceinline__ void fill(uint32_t* tb, int tid) {  // 256 threads
        #pragma unroll 1
        for (int i = tid; i < GRID; i += 256) {
            if constexpr (XXS) tb[i] = grid_nibbles(iqtab::iq2xxs_grid[i]);
            else if constexpr (XS) tb[i] = grid_nibbles(iqtab::iq2xs_grid[i]);
            else if constexpr (X3) tb[i] = iqtab::iq3xxs_grid[i];  // four magnitudes: the bytes themselves
            else tb[i] = join_nibbles(iqtab::iq1s_grid_gpu[i] & 0x0F0F0F0Fu, (iqtab::iq1s_grid_gpu[i] >> 4) & 0x0F0F0F0Fu);
        }
        if (tid < SIGNS) tb[GRID + tid] = sign_nibbles(tid);
    }
    // p: the superblock; o: p + 2 modulo 8 (a superblock starts at any even address).  KNOWN: o is a constant once the loops are unrolled, only the
    // words that hold the codes are loaded
    template <bool KNOWN>
    static __device__ __forceinline__ void load(const uint8_t* p, int ib, int o, Raw& r) {
        if constexpr (K2) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) r.q[k] = ldw4(p + 16 + 32 * (ib >> 2) + 4 * k);
            r.e = ldw2(p + 2 * ib);
            r.d = ldw4(p + 80);
        } else {
            if constexpr (S1) {
                r.lo.x = ldw2(p + 2 + 4 * ib);
                r.lo.y = ldw2(p + 4 + 4 * ib);
                r.e = ldw2(p + 34 + 2 * ib);
            } else {
                const uint8_t* q = p + 2 + 8 * ib;
                if constexpr (KNOWN) {
                    if (o == 0) { r.lo = ldw8(q); }
                    else if (o == 4) { r.lo.x = ldw4(q); r.lo.y = ldw4(q + 4); }
                    else if (o == 2) { r.lo = ldw8(q - 2); r.hi.x = ldw4(q + 6); }
                    else { r.lo.y = ldw4(q - 2); r.hi = ldw8(q + 2); }
                } else {
                    r.lo = ldw8(q - o);
                    r.hi = ldw8(q - o + 8);
                }
                if constexpr (XS) r.e = ldw1(p + 66 + ib);
                if constexpr (X3) {
                    r.e = ldw2(p + 66 + 4 * ib);
                    r.f = ldw2(p + 68 + 4 * ib);
                }
            }
            r.d = ldw2(p);
        }
    }
    static __device__ __forceinline__ void select(uint32_t sel, uint32_t& w0, uint32_t& w1) {
        constexpr uint32_t A = S1 ? 0x110901F9u : 0x002B1908u, B = S1 ? 0x0F07FFF7u : 0x00D5E7F8u;  // 8 v - 7 | 8 v - 9 ; 8, 25, 43 | -8, -25, -43
        w0 = __byte_perm(A, B, sel);
        w1 = __byte_perm(A, B, sel >> 16);
    }
    template <bool KNOWN>
    static __device__ __forceinline__ void decode(const Raw& r, int ib, int o, const uint32_t* tb, Dec& v) {
        const float d = half_f(r.d);
        if constexpr (K2) {
            const float dm = half_f(r.d >> 16);
            v.s0 = d * (float)(r.e & 15u);
            v.s1 = d * (float)((r.e >> 8) & 15u);
            v.m0 = dm * (float)((r.e >> 4) & 15u);
            v.m1 = dm * (float)(r.e >> 12);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v.w[k] = (r.q[k] >> (2 * (ib & 3))) & 0x03030303u;
        } else if constexpr (S1) {
            const uint32_t q = r.lo.x | (r.lo.y << 16), h = r.e, neg = (h & 0x8000u) ? 0x44444444u : 0u;
            v.s0 = v.s1 = d * eighths(((h >> 11) & 0xEu) | 1u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) select(tb[((q >> (8 * k)) & 255u) | (((h >> (3 * k)) & 7u) << 8)] | neg, v.w[2 * k], v.w[2 * k + 1]);
        } else {
            uint32_t g0 = r.lo.x, g1 = r.lo.y;
            if (!KNOWN || (o & 2)) {
                const uint32_t a = (o & 4) ? r.lo.y : r.lo.x, b = (o & 4) ? r.hi.x : r.lo.y, c = (o & 4) ? r.hi.y : r.hi.x;
                const uint32_t at = 0x3210u + (uint32_t)(o & 2) * 0x1111u;
                g0 = __byte_perm(a, b, at);
                g1 = __byte_perm(b, c, at);
            }
            [[maybe_unused]] const uint32_t* sg = tb + GRID;
            if constexpr (XS) {
                v.s0 = d * eighths(((r.e << 1) & 0x1Eu) | 1u);
                v.s1 = d * eighths(((r.e >> 3) & 0x1Eu) | 1u);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t w = h ? g1 : g0;
                    [[maybe_unused]] const uint32_t par = CALC ? parity7(w) : 0u;
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        uint32_t g = tb[(w >> (16 * k)) & 511u];
                        if constexpr (CALC) g = or_signs(g, w >> (16 * k + 9), k ? par << 5 : par << 21);
                        else g |= sg[(w >> (16 * k + 9)) & 127u];
                        select(g, v.w[4 * h + 2 * k], v.w[4 * h + 2 * k + 1]);
                    }
                }
            } else {
                const uint32_t aux = XXS ? g1 : r.e | (r.f << 16), odd = ((aux >> 27) & 0x1Eu) | 1u;
                [[maybe_unused]] const uint32_t par = CALC ? parity7(aux) : 0u;
                v.s0 = v.s1 = d * (XXS ? eighths(odd) : quarters(odd));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t g = XXS ? tb[(g0 >> (8 * k)) & 255u] : 0u;
                    if constexpr (CALC) g = or_signs(g, aux >> (7 * k), par << (30 - 7 * k));
                    else g |= sg[(aux >> (7 * k)) & 127u];
                    if constexpr (XXS) {
                        select(g, v.w[2 * k], v.w[2 * k + 1]);
                    } else {
                        const uint32_t w = (k < 2 ? g0 : g1) >> (16 * (k & 1)), m0 = tb[w & 255u], m1 = tb[(w >> 8) & 255u];
                        const uint32_t n0 = __byte_perm(0u, 0xFFFFFFFFu, g), n1 = __byte_perm(0u, 0xFFFFFFFFu, g >> 16);  // 0xFF: minus
                        v.w[2 * k] = (m0 ^ n0) + (n0 & 0x01010101u);  // no magnitude is 0: nothing carries from a byte to the next
                        v.w[2 * k + 1] = (m1 ^ n1) + (n1 & 0x01010101u);
                    }
                }
            }
        }
    }
    // a[k] += part k of the group x its 8 activations, for the parts 2 H and 2 H + 1, with the roundings of iq_lane_dot_q8 and of the sum of its
    // callers.  By halves: with four columns, 16 activation words at a time instead of 32
    template <int H>
    static __device__ __forceinline__ void add(const Dec& v, const int4& x, float dx, float (&a)[4]) {
        const float p = __fmul_rn(H && (XS || K2) ? v.s1 : v.s0, dx);
        const int q[4] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = 2 * H + i;
            const float f = dot_f(__dp4a((int)v.w[2 * k + 1], q[2 * i + 1], __dp4a((int)v.w[2 * k], q[2 * i], DOT0)));
            if constexpr (K2) {
                const int sx = __dp4a(0x01010101, q[2 * i + 1], __dp4a(0x01010101, q[2 * i], 0));
                a[k] = __fadd_rn(a[k], fmaf(__fmul_rn(H ? -v.m1 : -v.m0, dx), (float)sx, __fmul_rn(p, f)));
            } else {
                a[k] = fmaf(p, f, a[k]);
            }
        }
    }
};

// ------------------------------------------------------------------------------------------------ sums of a row
template <int O>
__device__ __forceinline__ float shx_t(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__))
    if constexpr (O == 1) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    else if constexpr (O == 2) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    else if constexpr (O == 4) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    else if constexpr (O == 8) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    else if constexpr (O == 16) return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    else return __shfl_xor_sync(0xffffffffu, v, O);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
// 8 lanes (ib) x 4 values, the order of warp_sum_f32.  At the first levels half of the lanes keep some values and half the others
// (an addition does not depend on the order of its two terms).  Every lane of the row returns the sum.
__device__ __forceinline__ float row_sum(const float (&v)[4], int lane) {
    const bool b4 = lane & 4, b2 = lane & 2;
    const float k0 = (b4 ? v[2] : v[0]) + shx_t<4>(b4 ? v[0] : v[2]), k1 = (b4 ? v[3] : v[1]) + shx_t<4>(b4 ? v[1] : v[3]);
    float k = (b2 ? k1 : k0) + shx_t<2>(b2 ? k0 : k1);
    k += shx_t<1>(k);
    k += shx_t<4>(k);
    return k + shx_t<2>(k);
}

// The same formula as act_relu2 of ncx_kernels.cu
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

// ------------------------------------------------------------------------------------------------ what there is to compute
struct Item {               // an expert, and the pairs (row * topk + k) that ask for it
    const uint8_t* base;
    uint32_t w2off;
    int32_t nc;             // 1 to 4
    int32_t p[4];           // pair | row << 16
};
__device__ __forceinline__ size_t pair_of(int p) { return (uint32_t)p & 0xFFFFu; }
__device__ __forceinline__ int row_of(int p) { return p >> 16; }
struct Plan {
    Item it[PAIRS_MAX];
    int32_t n, pad[3];
};
static_assert(sizeof(Item) == 32);

// One row: the experts present, in the order of the pairs.  To be read after a barrier
__device__ __forceinline__ void list_one(const ExpDesc* tab, const int32_t* ids, int topk, Item* it, int* n) {
    const int tid = threadIdx.x;
    if (tid >= 32) return;
    uint4 d = {0, 0, 0, 0};
    if (tid < topk) d = ldv16(tab + *(const volatile int32_t*)(ids + tid));
    const uint64_t b = (uint64_t)d.y << 32 | d.x;
    const uint32_t m = __ballot_sync(0xffffffffu, b != 0);
    if (b) {
        Item& i = it[__popc(m & ((1u << tid) - 1u))];
        i.base = reinterpret_cast<const uint8_t*>(b);
        i.w2off = d.z;
        i.nc = 1;
        i.p[0] = tid;
    }
    if (tid == 0) *n = __popc(m);
}
// Several rows: the list of k_xprep
__device__ __forceinline__ void list_many(const Plan* plan, Item* it, int* n) {
    if (threadIdx.x < PAIRS_MAX * 2) reinterpret_cast<uint4*>(it)[threadIdx.x] = ldv16(reinterpret_cast<const uint4*>(plan) + threadIdx.x);
    if (threadIdx.x == 0) *n = *(const volatile int32_t*)&plan->n;
}

// 128 latents of one row -> int8 per 32 values
__device__ __forceinline__ void quant_latent(const __nv_bfloat16* z, int lane, uint32_t& qw, float2& ds) {
    const uint2 b = reinterpret_cast<const uint2*>(z)[lane];
    const float v[4] = {__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xFFFF0000u), __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xFFFF0000u)};
    iq_quant32_warp(v, lane, qw, ds);
}

// Several rows: rounds their latents (a block per row) and gathers the pairs by expert, at most four pairs per item
__global__ void __launch_bounds__(256) k_xprep(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ z, int rows, int topk, bool ready,
                                               Plan* __restrict__ plan, int8_t* __restrict__ zq, float* __restrict__ zd) {
    __shared__ int id[PAIRS_MAX], lead[PAIRS_MAX], pr[PAIRS_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x;
    if (!ready) ncpdl::wait();
    ncpdl::trigger();
    if (warp < COLS1 / 128) {
        uint32_t qw;
        float2 ds;
        quant_latent(z + t * COLS1 + warp * 128, lane, qw, ds);
        *reinterpret_cast<uint32_t*>(zq + t * COLS1 + warp * 128 + lane * 4) = qw;
        if ((lane & 7) == 0) zd[t * (COLS1 / 32) + warp * 4 + (lane >> 3)] = ds.x;
    }
    if (t == 0) {
        ExpDesc d = {};
        int e = -1;
        if (tid < rows * topk) {
            e = *(const volatile int32_t*)(ids + tid);
            const uint4 q = ldv16(tab + e);
            d.base = reinterpret_cast<const uint8_t*>((uint64_t)q.y << 32 | q.x);
            d.w2off = q.z;
        }
        const bool here = d.base != nullptr;
        if (tid < PAIRS_MAX) { id[tid] = here ? e : -1; pr[tid] = tid | (tid / topk) << 16; }
        __syncthreads();
        int k = 0, head = tid, pos = 0, n = 0;
        if (here) {
            #pragma unroll 8
            for (int q = PAIRS_MAX - 1; q >= 0; --q)
                if (q < tid && id[q] == e) { ++k; head = q; }  // pairs of the same expert before this one, and the first of them
        }
        // one pair out of four starts an item; the items of an expert follow each other, so that the second one finds the weights in the L2 cache
        const bool first = here && (k & 3) == 0;
        const int key = first ? head * PAIRS_MAX + k : INT_MAX;
        if (tid < PAIRS_MAX) lead[tid] = key;
        __syncthreads();
        #pragma unroll 8
        for (int q = 0; q < PAIRS_MAX; ++q) { pos += lead[q] < key; n += lead[q] != INT_MAX; }
        if (first) {
            Item* i = plan->it + pos;
            i->base = d.base;
            i->w2off = d.w2off;
            i->p[0] = pr[tid];
            int nc = 1;
            #pragma unroll 8
            for (int q = 0; q < PAIRS_MAX; ++q)
                if (q > tid && nc < 4 && id[q] == e) i->p[nc++] = pr[q];
            i->nc = nc;
        }
        if (tid == 0) plan->n = n;
    }
    if (ready) ncpdl::wait();
}

// f(number of columns as a constant)
template <bool MANY, class Fn>
__device__ __forceinline__ void with_columns(int nc, Fn&& f) {
    if (!MANY || nc == 1) {
        f(std::integral_constant<int, 1>());
    } else if constexpr (MANY) {
        if (nc == 2) f(std::integral_constant<int, 2>());
        else if (nc == 3) f(std::integral_constant<int, 3>());
        else f(std::integral_constant<int, 4>());
    }
}

// ------------------------------------------------------------------------------------------------ first matrix: 4,096 rows of 3 superblocks
// A unit of work is 32 rows of an item (one group of activations of the second matrix); each warp of the block takes 4 of them.  The blocks take
// the units in turn: the SMs get the same amount of work within one unit, also when some items cost more because more rows ask for them.
// PER: blocks per SM.  NB: superblocks held or on their way.  With one row the activations of a lane, the same for every unit, stay in registers.
template <int CODE, bool CALC, bool MANY, int PER, int NB>
__global__ void __launch_bounds__(256, PER) k_xw1(const ExpDesc* tab, const int32_t* ids, const __nv_bfloat16* z, const Plan* plan, const int8_t* zq, const float* zd, int rows, int topk, bool ready,
                                             float clamp, uint8_t* aq) {
    using F = X<CODE, CALC>;
    constexpr int SBB = F::SBB, RB = 3 * SBB, NC = MANY ? 4 : 1, CH = MANY ? 8 : 32, TURN = NB % 3 ? NB : NB / 3;  // TURN units: the buffers are back in place
    static_assert(CH % TURN == 0);
    __shared__ uint32_t tb[F::TAB];
    __shared__ __align__(16) Item it[MANY ? PAIRS_MAX : XW_TOPK];
    __shared__ int n_it;
    __shared__ __align__(16) int8_t xq[MANY ? XW_ROWS : 1][COLS1];
    __shared__ __align__(16) float xd[MANY ? XW_ROWS : 1][COLS1 / 32];
    __shared__ __align__(16) float hs[CH * NC * 32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ib = lane & 7, r = lane >> 3;
    F::fill(tb, tid);
    if (!ready) ncpdl::wait();
    ncpdl::trigger();
    if constexpr (MANY) {
        list_many(plan, it, &n_it);
        #pragma unroll 1
        for (int i = tid; i < rows * (COLS1 / 16); i += 256) reinterpret_cast<uint4*>(xq)[i] = reinterpret_cast<const uint4*>(zq)[i];
        if (tid < rows * (COLS1 / 32)) reinterpret_cast<float*>(xd)[tid] = zd[tid];
    } else {
        list_one(tab, ids, topk, it, &n_it);
        if (warp < COLS1 / 128) {
            uint32_t qw;
            float2 ds;
            quant_latent(z + warp * 128, lane, qw, ds);
            *reinterpret_cast<uint32_t*>(xq[0] + warp * 128 + lane * 4) = qw;
            if ((lane & 7) == 0) xd[0][warp * 4 + (lane >> 3)] = ds.x;
        }
    }
    __syncthreads();
    const int nb = gridDim.x, bk = blockIdx.x, nu = (n_it * 128 - bk + nb - 1) / nb;
    auto unit = [&](int j) { return bk + j * nb; };

    int o[3];
    #pragma unroll
    for (int s = 0; s < 3; ++s) o[s] = (r * RB + s * SBB + 2) & 7;  // the same for every unit: 4 rows are a multiple of 8 bytes
    [[maybe_unused]] int4 x1[3][2];
    [[maybe_unused]] float d1[3];
    if constexpr (!MANY) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            x1[s][0] = reinterpret_cast<const int4*>(xq[0])[s * 16 + ib * 2];
            x1[s][1] = reinterpret_cast<const int4*>(xq[0])[s * 16 + ib * 2 + 1];
            d1[s] = xd[0][s * 8 + ib];
        }
    }
    typename F::Raw raw[NB];
    const uint8_t* rq = nullptr;  // the row being requested
    auto request = [&](int j, int q) {  // superblock q, counted from the first one of unit j
        if (q % 3 == 0) {
            const int u = unit(j + q / 3);
            rq = j + q / 3 < nu ? it[u >> 7].base + (size_t)(uint32_t)((u & 127) * 32 + warp * 4 + r) * RB : nullptr;
        }
        if (rq) F::template load<false>(rq + (q % 3) * SBB, ib, o[q % 3], raw[q % NB]);
    };
    #pragma unroll
    for (int q = 0; q < NB; ++q) request(0, q);
    #pragma unroll 1
    for (int j0 = 0; j0 < nu; j0 += CH) {
        const int je = min(nu, j0 + CH);
        #pragma unroll 1
        for (int j = j0; j < je; j += TURN) {
            #pragma unroll
            for (int b = 0; b < TURN; ++b) {
                if (j + b >= je) break;
                float* h = hs + (j + b - j0) * NC * 32 + warp * 4 + r;
                const Item& i = it[unit(j + b) >> 7];
                with_columns<MANY>(i.nc, [&](auto nc) {
                    constexpr int N = decltype(nc)::value;
                    float a[N][4];
                    #pragma unroll
                    for (int c = 0; c < N; ++c)
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) a[c][k] = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) {
                        typename F::Dec v;
                        F::template decode<false>(raw[(3 * b + s) % NB], ib, o[s], tb, v);
                        if constexpr (!MANY) request(j, 3 * b + s + NB);
                        if constexpr (!MANY) {
                            F::template add<0>(v, x1[s][0], d1[s], a[0]);
                            F::template add<1>(v, x1[s][1], d1[s], a[0]);
                        } else {
                            auto half = [&](auto h) {
                                #pragma unroll
                                for (int c = 0; c < N; ++c) {
                                    const int t = row_of(i.p[c]);
                                    F::template add<decltype(h)::value>(v, reinterpret_cast<const int4*>(xq[t])[s * 16 + ib * 2 + decltype(h)::value], xd[t][s * 8 + ib], a[c]);
                                }
                            };
                            half(std::integral_constant<int, 0>());
                            half(std::integral_constant<int, 1>());
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < N; ++c) {
                        const float v = row_sum(a[c], lane);
                        if (ib == 0) h[c * 32] = v;
                    }
                });
                if constexpr (MANY) {
                    #pragma unroll
                    for (int s = 0; s < 3; ++s) request(j, 3 * b + s + NB);
                }
            }
        }
        __syncthreads();
        // the activation, then int8 per 32 values: four groups per warp
        #pragma unroll 1
        for (int g = warp * 4 + (lane >> 3); (g & ~3) < (je - j0) * NC; g += 32) {
            const int j = j0 + g / NC, c = g % NC, u = unit(min(j, je - 1));
            const bool on = j < je && c < it[u >> 7].nc;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (on) {
                const float4 h = reinterpret_cast<const float4*>(hs)[g * 8 + (lane & 7)];
                v[0] = act_relu2(h.x, clamp);
                v[1] = act_relu2(h.y, clamp);
                v[2] = act_relu2(h.z, clamp);
                v[3] = act_relu2(h.w, clamp);
            }
            uint32_t qw;
            float2 ds;
            iq_quant32_warp(v, lane, qw, ds);
            if (on) {
                uint8_t* q = aq + pair_of(it[u >> 7].p[c]) * A_STRIDE;
                *reinterpret_cast<uint32_t*>(q + (u & 127) * 32 + (lane & 7) * 4) = qw;
                if ((lane & 7) == 0) reinterpret_cast<float*>(q + COLS2)[u & 127] = ds.x;
            }
        }
        if (je < nu) __syncthreads();
    }
    if (ready) ncpdl::wait();  // so that the end of this kernel is also the end of the previous one
}

// ------------------------------------------------------------------------------------------------ second matrix: 768 rows of 16 superblocks
// A unit of work is 4 rows of an item, for one warp; taken in turn like those of the first matrix.  PER, NB (2 or 4): as above.
template <int CODE, bool CALC, bool MANY, int PER, int NB>
__global__ void __launch_bounds__(256, PER) k_xw2(const ExpDesc* tab, const int32_t* ids, const Plan* plan, int topk, const uint8_t* aq, float* y) {
    using F = X<CODE, CALC>;
    constexpr int SBB = F::SBB, RB = 16 * SBB, UPE = COLS1 / 4;
    __shared__ uint32_t tb[F::TAB];
    __shared__ __align__(16) Item it[MANY ? PAIRS_MAX : XW_TOPK];
    __shared__ int n_it;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ib = lane & 7, r = lane >> 3;
    // Before the wait: the experts of the pass and the first weights.  The first matrix lets this kernel start after its own wait, so what it was
    // given (tab, ids, plan) is complete.
    if constexpr (MANY) list_many(plan, it, &n_it);
    else list_one(tab, ids, topk, it, &n_it);
    __syncthreads();
    const int nb = gridDim.x, nv = n_it * UPE, hop = 8 * nb;
    int v = blockIdx.x + warp * nb;
    if (blockIdx.x >= nv) return;
    auto row = [&](int v) {
        const Item& i = it[v / UPE];
        return i.base + i.w2off + (size_t)(uint32_t)((v % UPE) * 4 + r) * RB;
    };
    typename F::Raw raw[NB];
    const uint8_t* rp = nullptr;
    if (v < nv) {
        rp = row(v);
        #pragma unroll
        for (int g = 0; g < NB; ++g) F::template load<true>(rp + g * SBB, ib, (g * SBB + 2) & 7, raw[g]);
    }
    F::fill(tb, tid);
    ncpdl::wait();
    ncpdl::trigger();
    __syncthreads();
    #pragma unroll 1
    while (v < nv) {
        const Item& i = it[v / UPE];
        with_columns<MANY>(i.nc, [&](auto nc) {
            constexpr int N = decltype(nc)::value;
            uint32_t at[N];  // where the activations of each column start: 32 bits, registers are short with four columns
            #pragma unroll
            for (int c = 0; c < N; ++c) at[c] = (uint32_t)pair_of(i.p[c]) * A_STRIDE;
            float a[N][4];
            #pragma unroll
            for (int c = 0; c < N; ++c)
                #pragma unroll
                for (int k = 0; k < 4; ++k) a[c][k] = 0.0f;
            #pragma unroll 1
            for (int s = 0; s < 16; s += 4) {
                const uint8_t* pn = s < 12 ? rp + 4 * SBB : v + hop < nv ? row(v + hop) : nullptr;  // the next superblocks: of these rows, then of the next unit
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    typename F::Dec w;
                    F::template decode<true>(raw[g % NB], ib, (g * SBB + 2) & 7, tb, w);
                    const int gn = g + NB;
                    if (gn < 4) F::template load<true>(rp + gn * SBB, ib, (gn * SBB + 2) & 7, raw[g % NB]);
                    else if (pn) F::template load<true>(pn + (gn - 4) * SBB, ib, (gn * SBB + 2) & 7, raw[g % NB]);
                    auto half = [&](auto h) {
                        constexpr int H = decltype(h)::value;
                        #pragma unroll
                        for (int c = 0; c < N; ++c) {
                            const uint8_t* q = aq + (size_t)(at[c] + (uint32_t)(ib * 32)) + (s + g) * 256;
                            const uint8_t* d = aq + (size_t)(at[c] + (uint32_t)(COLS2 + ib * 4)) + (s + g) * 32;
                            F::template add<H>(w, reinterpret_cast<const int4*>(q)[H], *reinterpret_cast<const float*>(d), a[c]);
                        }
                    };
                    half(std::integral_constant<int, 0>());
                    half(std::integral_constant<int, 1>());
                }
                rp = pn;
            }
            #pragma unroll
            for (int c = 0; c < N; ++c) {
                const float h = row_sum(a[c], lane);
                if (ib == 0) y[pair_of(i.p[c]) * COLS1 + (v % UPE) * 4 + r] = h;
            }
        });
        v += hop;
    }
}

int sm_count() {
    static const int n = [] {
        int dev = 0, c = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
        return c > 0 ? c : 1;
    }();
    return n;
}

struct Pass {  // the arguments of launch_experts
    const ExpDesc* tab;
    const int32_t* ids;
    const __nv_bfloat16* z;
    int rows, topk;
    float clamp;
    bool ready;
    const ExpertWork& w;
    float* y;
    cudaStream_t st;
    const Plan* plan() const { return static_cast<const Plan*>(w.plan); }
};
template <int CODE, bool CALC, bool MANY, int PER, int NB>
void launch1(const Pass& p) {
    ncpdl::launch(k_xw1<CODE, CALC, MANY, PER, NB>, dim3(PER * sm_count()), dim3(256), 0, p.st, p.tab, p.ids, p.z, p.plan(), p.w.zq, p.w.zd, p.rows, p.topk, p.ready && !MANY, p.clamp, p.w.a);
}
template <int CODE, bool CALC, bool MANY, int PER, int NB>
void launch2(const Pass& p) {
    ncpdl::launch(k_xw2<CODE, CALC, MANY, PER, NB>, dim3(PER * sm_count()), dim3(256), 0, p.st, p.tab, p.ids, p.plan(), p.topk, p.w.a, p.y);
}
void launch_prep(const Pass& p) {
    ncpdl::launch(k_xprep, dim3(p.rows), dim3(256), 0, p.st, p.tab, p.ids, p.z, p.rows, p.topk, p.ready, static_cast<Plan*>(p.w.plan), p.w.zq, p.w.zd);
}

template <int CODE>
void first(const Pass& p) {
    if (p.rows == 1) launch1<CODE, false, false, 2, CODE == DC_Q2_K ? 3 : 6>(p);
    else launch1<CODE, true, true, 2, CODE == DC_IQ3_XXS || CODE == DC_Q2_K ? 3 : 6>(p);
}
template <int CODE>
void second(const Pass& p) {
    if (p.rows == 1) launch2<CODE, true, false, CODE == DC_Q2_K ? 2 : 3, 4>(p);
    else launch2<CODE, true, true, CODE == DC_Q2_K ? 1 : 2, 2>(p);
}

}  // namespace

bool experts_on() {
    const char* e = std::getenv("NCX_C2_XW");
    return !e || std::atoi(e) != 0;
}
static bool format_on(int c) { return c == DC_IQ2_XXS || c == DC_IQ2_XS || c == DC_IQ3_XXS || c == DC_IQ1_S || c == DC_Q2_K; }
bool experts_supported(int c1, int c2) { return format_on(c1) && format_on(c2); }

static constexpr size_t WORK_A = (size_t)PAIRS_MAX * A_STRIDE, WORK_P = (sizeof(Plan) + 255) & ~(size_t)255, WORK_Q = XW_ROWS * COLS1, WORK_D = XW_ROWS * (COLS1 / 32) * sizeof(float);
size_t experts_work_bytes() { return WORK_A + WORK_P + WORK_Q + WORK_D; }
bool experts_init(ExpertWork& w) {
    if (w.a) return true;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, experts_work_bytes()) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    w.a = p;
    w.plan = p + WORK_A;
    w.zq = reinterpret_cast<int8_t*>(p + WORK_A + WORK_P);
    w.zd = reinterpret_cast<float*>(p + WORK_A + WORK_P + WORK_Q);
    return true;
}
void experts_free(ExpertWork& w) {
    if (w.a) cudaFree(w.a);
    w = ExpertWork{};
}

void launch_experts(const ExpDesc* tab, const int32_t* ids, const __nv_bfloat16* z, int rows, int topk, int c1, int c2, float clamp, bool ready, const ExpertWork& w, float* y, cudaStream_t st) {
    if (!experts_supported(c1, c2) || rows < 1 || rows > XW_ROWS || topk < 1 || topk > XW_TOPK || !w.a) {
        std::fprintf(stderr, "[c2] experts of codes %d and %d, %d rows of %d: not for launch_experts\n", c1, c2, rows, topk);
        std::abort();
    }
    const Pass p{tab, ids, z, rows, topk, clamp, ready, w, y, st};
    const bool clean = cudaPeekAtLastError() == cudaSuccess;
    if (rows > 1) launch_prep(p);
    switch (c1) {
        case DC_IQ2_XXS: first<DC_IQ2_XXS>(p); break;
        case DC_IQ2_XS:  first<DC_IQ2_XS>(p); break;
        case DC_IQ3_XXS: first<DC_IQ3_XXS>(p); break;
        case DC_IQ1_S:   first<DC_IQ1_S>(p); break;
        default:         first<DC_Q2_K>(p); break;
    }
    switch (c2) {
        case DC_IQ2_XXS: second<DC_IQ2_XXS>(p); break;
        case DC_IQ2_XS:  second<DC_IQ2_XS>(p); break;
        case DC_IQ3_XXS: second<DC_IQ3_XXS>(p); break;
        case DC_IQ1_S:   second<DC_IQ1_S>(p); break;
        default:         second<DC_Q2_K>(p); break;
    }
    const cudaError_t e = cudaPeekAtLastError();
    if (clean && e != cudaSuccess) {  // ncpdl::launch says nothing, and y would keep the numbers of the pass before
        std::fprintf(stderr, "[c2] experts not launched: %s\n", cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace ncx::c2

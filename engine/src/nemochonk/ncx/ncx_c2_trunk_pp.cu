// ncx_c2_trunk_pp.cu - trunk products of Contour C2-Lite for long passes (see ncx_c2_trunk_pp.hpp).
//
// A product is three kinds of launches, on operands laid out as the tensor cores take them (a lane loads its fragment with one
// instruction, no shuffle):
//   k_tokens   rounds the activations, once for all the matrices that share them
//   k_weights  unpacks a slice of rows of the matrix.  The next slice takes its place: it stays in the L2 while the activations pass
//   k_product  the sums
// and the same three in FP16: k_tokens_half, k_weights_half, k_product_half.
//
// On an RTX 5060 the tensor cores do 83e12 multiplications per second in int8, 42e12 in FP16 with FP16 sums and 21e12 in BF16 (the
// former path), but no other instruction is issued while they work: loads and scaling come on top.  So the inner loops are written for
// their number of instructions, with large tiles held in registers.
//
// Invariant: a value is summed in the same order whatever M and the shape of the blocks; no row depends on another.
// Every kernel lets the next one start once its own wait is over, not before: with three kernels of the chain at a time, one could write
// or cache a slice that another still reads or has not written yet.
#include "ncx_c2_trunk_pp.hpp"

#if defined(STRATA_USE_HIP)
namespace ncx::c2 {
int tpp_mode() { return 0; }
void tpp_set_mode(int) {}
bool tpp_supported(int, int64_t, int64_t) { return false; }
size_t tpp_scratch_min(int64_t) { return 0; }
void launch_tpp(const Mat&, const Act&, int, __nv_bfloat16*, int, const Scratch&, cudaStream_t) {}
void launch_tpp(const Mat&, const Act&, int, float*, int, const Scratch&, cudaStream_t) {}
void launch_tpp_many(const Mat*, __nv_bfloat16* const*, const int*, int, const Act&, int, const Scratch&, cudaStream_t) {}
void launch_tpp_gdp_inputs(const Mat[6], const __nv_bfloat16*, int, __nv_bfloat16*, const Scratch&, cudaStream_t) {}
}  // namespace ncx::c2
#else
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "ncx_iq_codec.cuh"
#include "../nc_pdl.cuh"

namespace ncx::c2 {
namespace {

constexpr int RT = 64, TT = 64;  // rows of the matrix and rows of activations of a tile
__host__ __device__ constexpr int chunks(int K) { return (K + 1023) >> 10; }

__device__ __forceinline__ uint32_t ldw4(const uint8_t* p) {
    uint32_t z;
    asm("ld.global.cs.u32 %0,[%1];" : "=r"(z) : "l"(p));
    return z;
}
__device__ __forceinline__ uint4 ldw16(const uint8_t* p) {
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
}
__device__ __forceinline__ uint16_t ldw2(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ uint32_t ldw4_a2(const uint8_t* p) { return (uint32_t)ldw2(p) | ((uint32_t)ldw2(p + 2) << 16); }
__device__ __forceinline__ uint4 ldv4(const uint4* p) { return __ldg(p); }
__device__ __forceinline__ float4 ldf4(const uint4* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu))); }
__device__ __forceinline__ float half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }
__device__ __forceinline__ float short22(float v) { return __uint_as_float(__float_as_uint(v) & ~3u); }  // DOTF * v is then exact

// ------------------------------------------------------------------------------------------------ the formats
// block(): the block sb of 256 weights of the row at rp, for the lanes (g, t) = (lane >> 2, lane & 3), all rows g at once.  c[ib][0 / 1]:
// the codes 4t .. 4t + 3 and 16 + 4t .. of the 32 weights ib; s[e]: the scale of the 32 weights 2t + e (Q6_K: s[2 e], s[2 e + 1], one
// per 16 weights); rest[e]: a constant to add to each of their weights
//
// Q4_K and Q5_K, w = s * q - m per block of 32.  The codes have room left in int8: c = f * q - z with f = 8 or 4 and z = round(f * m / s)
// is exact, and leaves w - (s / f) * c = z * s / f - m, below s / (2 f).
template <int CODE>
struct DecQ45 {
    static constexpr bool Q5 = CODE == DC_Q5_K;
    static constexpr int S = 1, SBB = iq_sbb(CODE), LO = Q5 ? 48 : 16;
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * SBB; }
    static __device__ __forceinline__ void block(const uint8_t* rp, int, int sb, int t, uint32_t (&c)[8][2], float (&s)[2], float (&rest)[2]) {
        constexpr float F = Q5 ? 4.0f : 8.0f;
        const uint8_t* p = rp + sb * SBB;
        const uint4 hd = ldw16(p);
        const int sh = (t & 1) * 16;
        const uint32_t a0 = hd.y >> sh, a1 = hd.z >> sh, a2 = hd.w >> sh;
        const uint32_t sc = t >= 2 ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mn = t >= 2 ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float ds = half_lo(hd.x), dm = half_hi(hd.x);
        uint32_t fz[4];  // for two steps: factor of the codes (bytes 0 and 2) and z (bytes 1 and 3)
        fz[0] = 0;
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float sw = ds * (float)((sc >> (8 * e)) & 0xFFu), mw = dm * (float)((mn >> (8 * e)) & 0xFFu);
            float f = F, z = 127.0f, u;
            if (sw > 0.0f) {
                z = rintf(F * mw / sw);
                if (z > 127.0f) { f = 1.0f; z = fminf(rintf(mw / sw), 127.0f); }  // every weight of the block is below zero: a dozen in the file
                u = sw / f;
            } else {
                f = 0.0f;  // every weight is -m
                u = short22(mw / 127.0f);
            }
            s[e] = u;
            rest[e] = fmaf(z, u, -mw);
            fz[0] |= ((uint32_t)f | ((uint32_t)z << 8)) << (16 * e);
        }
        #pragma unroll
        for (int i = 1; i < 4; ++i) fz[i] = __shfl_xor_sync(0xffffffffu, fz[0], i);  // of the lane t ^ i
        [[maybe_unused]] uint32_t h[2] = {0u, 0u};  // Q5_K: the fifth bits
        if constexpr (Q5) { h[0] = ldw4(p + 16 + 4 * t); h[1] = ldw4(p + 32 + 4 * t); }
        #pragma unroll
        for (int pr = 0; pr < 4; ++pr) {
            const int from = pr ^ t;
            const uint32_t v = from == 0 ? fz[0] : from == 1 ? fz[1] : from == 2 ? fz[2] : fz[3];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t w = ldw4(p + LO + 32 * pr + 16 * u + 4 * t);
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    uint32_t q = (w >> (4 * e)) & 0x0F0F0F0Fu;
                    if constexpr (Q5) q |= ((h[u] >> (2 * pr + e)) & 0x01010101u) << 4;
                    const uint32_t f = (v >> (16 * e)) & 0xFFu, z = (v >> (16 * e + 8)) & 0xFFu;
                    c[2 * pr + e][u] = (q * f + (0x80808080u - z * 0x01010101u)) ^ 0x80808080u;  // f * q and z are below 128: no carry between bytes
                }
            }
        }
    }
};

// Q6_K, in the layout L_Q6_K or in GGUF order (2-byte aligned)
template <bool GGUF>
struct DecQ6 {
    static constexpr int S = 2;
    static __host__ __device__ size_t row_bytes(int K) { return GGUF ? (size_t)(K >> 8) * 210 : ((size_t)(K >> 8) * 210 + 15) & ~(size_t)15; }
    static __device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
        if constexpr (GGUF) return ldw4_a2(p);
        else return ldw4(p);
    }
    static __device__ __forceinline__ void block(const uint8_t* rp, int K, int sb, int t, uint32_t (&c)[8][2], float (&s)[4], float (&)[2]) {
        const int nsb = K >> 8;
        const uint8_t* p = rp + sb * (GGUF ? 210 : 192);
        const uint8_t* sc = GGUF ? p + 192 : rp + nsb * 192 + sb * 16;
        const float d = half_lo(ldw2(GGUF ? p + 208 : rp + nsb * 208 + sb * 2));
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint32_t v = ldw2(sc + 2 * (2 * t + e));
            s[2 * e] = d * (float)(int)(int8_t)(v & 0xFFu);
            s[2 * e + 1] = d * (float)(int)(int8_t)(v >> 8);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t h = ld4(p + 128 + 32 * n + 16 * u + 4 * t);
                #pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const uint32_t w = ld4(p + 64 * n + 32 * o + 16 * u + 4 * t);
                    #pragma unroll
                    for (int b = 0; b < 2; ++b)
                        c[4 * n + 2 * b + o][u] = iq_sub_bytes(((w >> (4 * b)) & 0x0F0F0F0Fu) | (((h >> (2 * (2 * b + o))) & 0x03030303u) << 4), 0x20202020u);
                }
            }
    }
};

struct DecIQ4 {
    static constexpr int S = 1;
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * 136; }
    static __device__ __forceinline__ uint32_t nib(uint32_t t) {  // four bytes 0..15 -> their IQ4 values
        const uint32_t p = (t | (t >> 4)) & 0x00FF00FFu;
        return iq4nl_decode_nib4((p & 0xFFu) | (p >> 8));
    }
    static __device__ __forceinline__ void block(const uint8_t* rp, int, int sb, int t, uint32_t (&c)[8][2], float (&s)[2], float (&)[2]) {
        const uint8_t* p = rp + sb * 136;
        const uint32_t h0 = ldw4(p), h1 = ldw4(p + 4);
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int ib = 2 * t + e;
            const uint32_t ls = ((h1 >> (4 * ib)) & 15u) | (((h0 >> (16 + 2 * ib)) & 3u) << 4);
            s[e] = half_lo(h0) * (float)((int)ls - 32);
        }
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t w = ldw4(p + 8 + 16 * ib + 4 * t);
            c[ib][0] = nib(w & 0x0F0F0F0Fu);
            c[ib][1] = nib((w >> 4) & 0x0F0F0F0Fu);
        }
    }
};

struct DecQ80 {
    static constexpr int S = 1;
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 5) * 34; }
    static __device__ __forceinline__ void block(const uint8_t* rp, int, int sb, int t, uint32_t (&c)[8][2], float (&s)[2], float (&)[2]) {
        const uint8_t* p = rp + sb * 272;
        #pragma unroll
        for (int e = 0; e < 2; ++e) s[e] = half_lo(ldw2(p + 34 * (2 * t + e)));
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            c[ib][0] = ldw4_a2(p + 34 * ib + 2 + 4 * t);
            c[ib][1] = ldw4_a2(p + 34 * ib + 18 + 4 * t);
        }
    }
};

// ------------------------------------------------------------------------------------------------ activations
struct XArgs {
    const void* x = nullptr;    // [M][K], BF16 or F32
    int K = 0, M = 0;
    int f32 = 0, act = 0;       // act: relu(cs * tanh(x / cs))^2 first
    float cs = 0;
};

// The same formula as act_relu2 of ncx_kernels.cu
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

// 128 values, four per lane
__device__ __forceinline__ void values128(const XArgs& a, size_t i0, int lane, float (&v)[4]) {
    if (a.f32) {
        const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(a.x) + i0 + lane * 4);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        const uint2 b = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(a.x) + i0 + lane * 4);
        v[0] = __uint_as_float(b.x << 16);
        v[1] = __uint_as_float(b.x & 0xFFFF0000u);
        v[2] = __uint_as_float(b.y << 16);
        v[3] = __uint_as_float(b.y & 0xFFFF0000u);
    }
    if (a.act) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = act_relu2(v[i], a.cs);
    }
}

// ------------------------------------------------------------------------------------------------ results
struct Dest {
    void* y;               // [M][ld], at the column of the first row of the slice that belongs to this matrix
    int ld, rows, end;     // its rows in the slice, the first tile after them
};
constexpr int DEST_MAX = MANY_MAX;
struct Product {
    const uint4 *w, *t;    // weights and activations
    int steps, steps_t;    // steps of the slice, steps of the activations (at least as many)
    int M, tiles, n, f32;
    Dest d[DEST_MAX];
};

// The sums of a warp, to their places.  ra, rb: its first group of 16 rows of the slice, of 8 rows of activations
template <int RA, int RB>
__device__ __forceinline__ void store(const Product& p, const float (&acc)[RA][RB][4], int ra, int rb, int g, int t) {
    int d = 0, first = 0;
    while (d < p.n - 1 && (ra >> 2) >= p.d[d].end) first = p.d[d++].end;
    const int row = ra * 16 - first * RT + g, rows = p.d[d].rows, ld = p.d[d].ld;
    #pragma unroll
    for (int k = 0; k < RB; ++k)
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int m = (rb + k) * 8 + 2 * t + e;
            if (m >= p.M) continue;
            #pragma unroll
            for (int i = 0; i < 2 * RA; ++i) {
                const int n = row + 8 * i;
                if (n >= rows) continue;
                const float v = acc[i >> 1][k][(i & 1) * 2 + e];
                if (p.f32) static_cast<float*>(p.d[d].y)[(size_t)m * ld + n] = v;
                else static_cast<__nv_bfloat16*>(p.d[d].y)[(size_t)m * ld + n] = __float2bfloat16_rn(v);
            }
        }
}

// ------------------------------------------------------------------------------------------------ in int8
// mma.m16n8k32: the integer sum of each block of 32 weights is scaled and added in FP32, two multiply-adds per value.
//
// A step is 32 values of K.  Lane (g, t) holds the rows g and g + 8 and the values 4t .. 4t + 3 and 16 + 4t .. 16 + 4t + 3 of a step.
// weights, tiles of 64 rows, [tile][step] of WS uint4:
//   codes  [4 groups of 16 rows][32 lanes]
//   scales [4][8 g]      s(g), s(g + 8), k(g), k(g + 8) with k = -DOTF * s
// activations, tiles of 64 rows, [tile][step] of TS uint4:
//   codes  [4 pairs of 8 rows][32 lanes]
//   scales [4][4 t]      rows 2t, 2t + 1, 8 + 2t, 8 + 2t + 1
//
// What is left of the minimums of Q4_K and Q5_K (rest) times d * sum(q of the activations) is one more product, of inner size K / 32.
// It is about 1% of the result: it is rounded to int8 in its turn and takes its place as one more step per 1,024 weights, so that the
// loop does not know about minimums.
constexpr int DOT0 = 0x4B400000; // an int32 added to these bits is a float: 3 * 2^22 + the integer, exact below 2^22
constexpr float DOTF = 12582912.0f;
constexpr int WS = 4 * 32 + 4 * 8, TS = 4 * 32 + 4 * 4;

// The rests or sums of one row for the 32 blocks of a step -> int8 and their scale.  Four lanes hold a row: blocks 4t .. 4t + 3 and 16 + 4t ..
__device__ __forceinline__ float round_step(const float* v, int t, uint32_t& lo, uint32_t& hi) {
    float a[8], am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = v[(i & 4) * 4 + 4 * t + (i & 3)];
        am = fmaxf(am, fabsf(a[i]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    uint32_t w[2] = {0u, 0u};
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i >> 2] |= ((uint32_t)max(-127, min(127, __float2int_rn(a[i] * inv))) & 0xFFu) << (8 * (i & 3));
    lo = w[0];
    hi = w[1];
    return am * (1.0f / 127.0f);
}

// A warp unpacks a block of 256 weights of 16 rows, four warps 1,024 weights and what is left of their minimums.  rest: the slice
// has steps for these (zeros for a format without minimum).  Rows past the end repeat the last one: nothing reads their products.
template <class F>
__global__ void __launch_bounds__(256) k_weights(const uint8_t* raw, int N, int K, uint4* w, int tile0, int rest) {
    __shared__ float sr[2][16][32];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nsb = K >> 8, steps = K >> 5, nc = chunks(K);
    const int half = threadIdx.x >> 7, i = blockIdx.x * 2 + half, hf = i / nc, ck = i - hf * nc, q4 = (threadIdx.x >> 5) & 3, sb = ck * 4 + q4;
    const bool in = hf * 16 < N, some = in && sb < nsb;  // the last block may have work for its first half only: the other one goes to the barrier
    const size_t rb = F::row_bytes(K);
    uint32_t c[2][8][2];
    float s[2][2], r[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    if (some) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) F::block(raw + (size_t)min(hf * 16 + g + 8 * q, N - 1) * rb, K, sb, t, c[q], s[q], r[q]);
    }
    ncpdl::wait();  // the slice before this one may still be read
    ncpdl::trigger();
    uint4* const base = w + (size_t)(tile0 + (hf >> 2)) * (steps + (rest ? nc : 0)) * WS;
    if (some) {
        uint4* pa = base + sb * 8 * WS + (hf & 3) * 32 + lane;
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) pa[ib * WS] = make_uint4(c[0][ib][0], c[1][ib][0], c[0][ib][1], c[1][ib][1]);
        #pragma unroll
        for (int e = 0; e < 2; ++e)
            reinterpret_cast<float4*>(base + (sb * 8 + 2 * t + e) * WS + 128 + (hf & 3) * 8)[g] = make_float4(s[0][e], s[1][e], -DOTF * s[0][e], -DOTF * s[1][e]);
    }
    if (!rest) return;
    #pragma unroll
    for (int q = 0; q < 2; ++q)
        #pragma unroll
        for (int e = 0; e < 2; ++e) sr[half][g + 8 * q][q4 * 8 + 2 * t + e] = r[q][e];
    __syncthreads();
    if (q4 || !in) return;
    uint4 a;
    const float s0 = short22(round_step(sr[half][g], t, a.x, a.z)), s1 = short22(round_step(sr[half][g + 8], t, a.y, a.w));
    uint4* p = base + (steps + ck) * WS;
    p[(hf & 3) * 32 + lane] = a;
    if (t == 0) reinterpret_cast<float4*>(p + 128)[(hf & 3) * 8 + g] = make_float4(s0, s1, -DOTF * s0, -DOTF * s1);
}

// A block rounds 1,024 values of 16 rows, a warp per row, and stores them in the order of the products
__global__ void __launch_bounds__(512) k_tokens(const XArgs a, uint4* o) {
    ncpdl::wait();
    ncpdl::trigger();
    __shared__ uint4 sq[32][32];
    __shared__ float4 sx[32][4];
    __shared__ float ss[16][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, pair = blockIdx.y, ck = blockIdx.x, m = pair * 16 + w;
    const int g = w & 7, hf = w >> 3, steps = a.K >> 5, first = ck * 32, n = min(32, steps - first);
    #pragma unroll 1
    for (int c = 0; c < 8; ++c) {
        uint32_t qw = 0;
        float2 ds = make_float2(0.f, 0.f);
        if (m < a.M && c * 4 < n) {
            float v[4];
            values128(a, (size_t)m * a.K + first * 32 + c * 128, lane, v);
            iq_quant32_warp(v, lane, qw, ds);  // int8 and (d, d * sum q)
        }
        const int s = c * 4 + (lane >> 3), j = lane & 7;
        reinterpret_cast<uint32_t*>(&sq[s][g * 4 + (j & 3)])[hf * 2 + (j >> 2)] = qw;
        if (j == 0) {
            reinterpret_cast<float*>(&sx[s][g >> 1])[hf * 2 + (g & 1)] = ds.x;
            ss[w][s] = ds.y;
        }
    }
    __syncthreads();
    uint4* const base = o + (size_t)(pair >> 2) * (steps + chunks(a.K)) * TS;
    #pragma unroll 1
    for (int i = threadIdx.x; i < n * 32; i += 512) base[(first + (i >> 5)) * TS + (pair & 3) * 32 + lane] = sq[i >> 5][lane];
    if ((int)threadIdx.x < n * 4) base[(first + (threadIdx.x >> 2)) * TS + 128 + (pair & 3) * 4 + (threadIdx.x & 3)] = reinterpret_cast<const uint4*>(sx)[threadIdx.x];
    if (w == 0) {  // d * sum(q) of the 32 blocks, rounded in their turn
        uint4* p = base + (steps + ck) * TS;
        const int gg = lane >> 2, t = lane & 3;
        uint4 b;
        const float x0 = round_step(ss[gg], t, b.x, b.y), x1 = round_step(ss[gg + 8], t, b.z, b.w);
        p[(pair & 3) * 32 + lane] = b;
        if (t == 0) {
            float* q = reinterpret_cast<float*>(p + 128 + (pair & 3) * 4 + (gg >> 1)) + (gg & 1);
            q[0] = x0;
            q[2] = x1;
        }
    }
}

__device__ __forceinline__ void mma_int8(int (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(DOT0));
}
// acc += scale of the rows * scale of the tokens * integer sums; s = (s, s', k, k')
__device__ __forceinline__ void add4(float (&acc)[4], const int (&c)[4], const float4& s, float x0, float x1) {
    acc[0] = fmaf(fmaf(__int_as_float(c[0]), s.x, s.z), x0, acc[0]);
    acc[1] = fmaf(fmaf(__int_as_float(c[1]), s.x, s.z), x1, acc[1]);
    acc[2] = fmaf(fmaf(__int_as_float(c[2]), s.y, s.w), x0, acc[2]);
    acc[3] = fmaf(fmaf(__int_as_float(c[3]), s.y, s.w), x1, acc[3]);
}

template <int RA, int RB>
struct Step {
    uint4 a[RA], b[RB / 2];
    float4 s[RA], x[RB / 2];
};

// A warp owns RA groups of 16 rows of the matrix and RB groups of 8 rows of activations.  A block is RW such pieces of the matrix by TW
// pieces of the activations: its warps ask for the same bytes at about the same time, once from the L2 and then from the L1.  The
// fragments of the next step are asked for before the sums of this one.
template <int RA, int RB, int RW, int TW>
__global__ void __launch_bounds__(RW * TW * 32) k_product(const __grid_constant__ Product p) {
    ncpdl::wait();
    ncpdl::trigger();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, steps = p.steps;
    const int ra = (blockIdx.x * RW + warp % RW) * RA, rb = (blockIdx.y * TW + warp / RW) * RB, tile = ra >> 2;  // first groups of the warp
    if (tile >= p.tiles || rb * 8 >= p.M) return;
    const uint4* pa = p.w + (size_t)tile * steps * WS + (ra & 3) * 32 + lane;
    const uint4* ps = p.w + (size_t)tile * steps * WS + 128 + (ra & 3) * 8 + g;
    const uint4* pb = p.t + (size_t)(rb >> 3) * p.steps_t * TS + ((rb >> 1) & 3) * 32 + lane;
    const uint4* px = p.t + (size_t)(rb >> 3) * p.steps_t * TS + 128 + ((rb >> 1) & 3) * 4 + t;

    float acc[RA][RB][4];
    #pragma unroll
    for (int i = 0; i < RA; ++i)
        #pragma unroll
        for (int k = 0; k < RB; ++k)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][k][c] = 0.0f;

    auto load = [&](Step<RA, RB>& q, int u) {
        #pragma unroll
        for (int i = 0; i < RA; ++i) q.a[i] = ldv4(pa + u * WS + 32 * i);
        #pragma unroll
        for (int i = 0; i < RA; ++i) q.s[i] = ldf4(ps + u * WS + 8 * i);
        #pragma unroll
        for (int k = 0; k < RB / 2; ++k) q.b[k] = ldv4(pb + u * TS + 32 * k);
        #pragma unroll
        for (int k = 0; k < RB / 2; ++k) q.x[k] = ldf4(px + u * TS + 4 * k);
    };
    auto sums = [&](const Step<RA, RB>& q) {
        #pragma unroll
        for (int k = 0; k < RB; ++k) {
            const uint4& bb = q.b[k >> 1];
            const float4& xx = q.x[k >> 1];
            #pragma unroll
            for (int i = 0; i < RA; ++i) {
                int c[4];
                mma_int8(c, q.a[i], (k & 1) ? bb.z : bb.x, (k & 1) ? bb.w : bb.y);
                add4(acc[i][k], c, q.s[i], (k & 1) ? xx.z : xx.x, (k & 1) ? xx.w : xx.y);
            }
        }
    };
    Step<RA, RB> q0, q1;
    load(q0, 0);
    #pragma unroll 1
    for (int s = 0;; s += 2) {
        if (s + 1 >= steps) { sums(q0); break; }
        load(q1, 1);
        sums(q0);
        if (s + 2 >= steps) { sums(q1); break; }
        load(q0, 2);
        sums(q1);
        pa += 2 * WS;
        ps += 2 * WS;
        pb += 2 * TS;
        px += 2 * TS;
    }
    store(p, acc, ra, rb, g, t);
}

// ------------------------------------------------------------------------------------------------ in FP16
// mma.m16n8k16 with FP16 operands and FP16 sums: half as many multiplications per second as int8, but nothing to scale in the loop.
// Closer to the exact sums than the former path: a weight is the value of the file to 11 bits (8 in BF16), a BF16 activation is exact,
// 1,024 values are added in FP16, then these partial sums, again in FP16.
//
// A step is 16 values of K; lane (g, t) holds the values 4t .. 4t + 3 of the rows g and g + 8.
// weights, tiles of 64 rows, [tile][step][4 groups of 16 rows][32 lanes] uint4: WH times the weights
// activations, tiles of 64 rows, [tile]: [step][4 pairs of 8 rows][32 lanes] uint4, then for each 1,024 values [4][4 t] float4: what the
//   values of the rows 2t, 2t + 1, 8 + 2t, 8 + 2t + 1 were divided by, over WH: a power of two per row and per 1,024 values
// No sum can overflow: the activations are below 1, and WH times the sum of the |weights| of a row is 26% of 65,504 at most, measured
// over every trunk matrix of the file.
constexpr int HS = 128, HC = 64;  // uint4 of a step, steps of 1,024 values
constexpr float WH = 4.0f;
__host__ __device__ constexpr int half_tile(int K) { return (K >> 4) * HS + chunks(K) * 16; }

__device__ __forceinline__ uint32_t half2_bits(float a, float b) {
    return (uint32_t)__half_as_ushort(__float2half_rn(a)) | ((uint32_t)__half_as_ushort(__float2half_rn(b)) << 16);
}

// A warp unpacks a block of 256 weights of 16 rows
template <class F>
__global__ void __launch_bounds__(256) k_weights_half(const uint8_t* raw, int N, int K, uint4* w, int tile0) {
    constexpr int S = F::S;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nsb = K >> 8, i = blockIdx.x * 8 + (threadIdx.x >> 5), hf = i / nsb, sb = i - hf * nsb;
    if (hf * 16 >= N) return;
    const size_t rb = F::row_bytes(K);
    uint32_t h[8][2][2][2];  // 32 weights, half of them, values, row
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        uint32_t c[8][2];
        float s[2 * S], r[2] = {0.f, 0.f}, sl[4][2 * S], rl[4][2];
        F::block(raw + (size_t)min(hf * 16 + g + 8 * q, N - 1) * rb, K, sb, t, c, s, r);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {  // of the lane t ^ l, which holds the scales of the weights 32 * (2 (t ^ l)) .. + 63
            #pragma unroll
            for (int e = 0; e < 2 * S; ++e) sl[l][e] = l ? __shfl_xor_sync(0xffffffffu, s[e], l) : s[e];
            #pragma unroll
            for (int e = 0; e < 2; ++e) rl[l][e] = S == 2 ? 0.0f : l ? __shfl_xor_sync(0xffffffffu, r[e], l) : r[e];
        }
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int from = (ib >> 1) ^ t, e = ib & 1;
            const float rest = WH * (from == 0 ? rl[0][e] : from == 1 ? rl[1][e] : from == 2 ? rl[2][e] : rl[3][e]);
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int n = S == 2 ? 2 * e + u : e;
                const float sc = WH * (from == 0 ? sl[0][n] : from == 1 ? sl[1][n] : from == 2 ? sl[2][n] : sl[3][n]);
                float v[4];
                #pragma unroll
                for (int b = 0; b < 4; ++b) v[b] = fmaf((float)(int)(int8_t)(c[ib][u] >> (8 * b)), sc, rest);
                h[ib][u][0][q] = half2_bits(v[0], v[1]);
                h[ib][u][1][q] = half2_bits(v[2], v[3]);
            }
        }
    }
    ncpdl::wait();  // the slice before this one may still be read
    ncpdl::trigger();
    uint4* const pa = w + ((size_t)(tile0 + (hf >> 2)) * (K >> 4) + sb * 16) * HS + (hf & 3) * 32 + lane;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib)
        #pragma unroll
        for (int u = 0; u < 2; ++u) pa[(2 * ib + u) * HS] = make_uint4(h[ib][u][0][0], h[ib][u][0][1], h[ib][u][1][0], h[ib][u][1][1]);
}

// A block takes 1,024 values of 16 rows, a warp per row
__global__ void __launch_bounds__(512) k_tokens_half(const XArgs a, uint4* o) {
    ncpdl::wait();
    ncpdl::trigger();
    __shared__ uint4 sq[HC][32];
    __shared__ float4 sx[4];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, pair = blockIdx.y, ck = blockIdx.x, m = pair * 16 + w;
    const int g = w & 7, hf = w >> 3, all = a.K >> 4, first = ck * HC, n = min(HC, all - first);
    float v[8][4], am = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        v[c][0] = v[c][1] = v[c][2] = v[c][3] = 0.0f;
        if (m < a.M && c * 8 < n) values128(a, (size_t)m * a.K + first * 16 + c * 128, lane, v[c]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) am = fmaxf(am, fabsf(v[c][i]));
    }
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, i));
    const int e = min((int)(__float_as_uint(am) >> 23), 252);                             // am < 2^(e - 126)
    const float inv = e ? __uint_as_float((uint32_t)(253 - e) << 23) : 0.0f;              // 2^(126 - e)
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        reinterpret_cast<uint2*>(&sq[c * 8 + (lane >> 2)][g * 4 + (lane & 3)])[hf] = make_uint2(half2_bits(v[c][0] * inv, v[c][1] * inv), half2_bits(v[c][2] * inv, v[c][3] * inv));
    if (lane == 0) reinterpret_cast<float*>(&sx[g >> 1])[hf * 2 + (g & 1)] = e ? __uint_as_float((uint32_t)(e + 1) << 23) * (1.0f / WH) : 0.0f;
    __syncthreads();
    uint4* const base = o + (size_t)(pair >> 2) * half_tile(a.K);
    #pragma unroll 1
    for (int i = threadIdx.x; i < n * 32; i += 512) base[(first + (i >> 5)) * HS + (pair & 3) * 32 + lane] = sq[i >> 5][lane];
    if (threadIdx.x < 4) base[all * HS + ck * 16 + (pair & 3) * 4 + threadIdx.x] = reinterpret_cast<const uint4*>(sx)[threadIdx.x];
}

__device__ __forceinline__ void mma_half(uint32_t (&c)[2], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c[0]), "+r"(c[1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <int RA, int RB> struct StepHalf { uint4 a[RA], b[RB / 2]; };

// As k_product: a warp owns RA groups of 16 rows by RB groups of 8 rows of activations, a block RW by TW warps
template <int RA, int RB, int RW, int TW>
__global__ void __launch_bounds__(RW * TW * 32) k_product_half(const __grid_constant__ Product p) {
    ncpdl::wait();
    ncpdl::trigger();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, steps = p.steps;
    const int ra = (blockIdx.x * RW + warp % RW) * RA, rb = (blockIdx.y * TW + warp / RW) * RB, tile = ra >> 2;
    if (tile >= p.tiles || rb * 8 >= p.M) return;
    const uint4* pa = p.w + (size_t)tile * steps * HS + (ra & 3) * 32 + lane;
    const uint4* const tb = p.t + (size_t)(rb >> 3) * half_tile(steps << 4);
    const uint4* pb = tb + ((rb >> 1) & 3) * 32 + lane;
    const uint4* px = tb + steps * HS + ((rb >> 1) & 3) * 4 + t;

    uint32_t c[RA][RB][2];  // the sums of 1,024 values, over what their activations were divided by
    __half2 up[RA][RB][2];  // and the sums of these, over the largest of these divisors
    float4 inv[RB / 2];     // 1 / this largest divisor, for each row: powers of two, so nothing is rounded
    #pragma unroll
    for (int k = 0; k < RB; ++k)
        #pragma unroll
        for (int i = 0; i < RA; ++i) {
            c[i][k][0] = c[i][k][1] = 0u;
            up[i][k][0] = up[i][k][1] = __float2half2_rn(0.0f);
        }
    #pragma unroll
    for (int k = 0; k < RB / 2; ++k) {
        float4 m = make_float4(0x1p-100f, 0x1p-100f, 0x1p-100f, 0x1p-100f);
        #pragma unroll 1
        for (int h = 0; h * HC < steps; ++h) {
            const float4 x = ldf4(px + h * 16 + 4 * k);
            m = make_float4(fmaxf(m.x, x.x), fmaxf(m.y, x.y), fmaxf(m.z, x.z), fmaxf(m.w, x.w));
        }
        inv[k] = make_float4(1.0f / m.x, 1.0f / m.y, 1.0f / m.z, 1.0f / m.w);
    }
    auto load = [&](StepHalf<RA, RB>& q, int u) {
        #pragma unroll
        for (int i = 0; i < RA; ++i) q.a[i] = ldv4(pa + u * HS + 32 * i);
        #pragma unroll
        for (int k = 0; k < RB / 2; ++k) q.b[k] = ldv4(pb + u * HS + 32 * k);
    };
    auto sums = [&](const StepHalf<RA, RB>& q) {
        #pragma unroll
        for (int k = 0; k < RB; ++k)
            #pragma unroll
            for (int i = 0; i < RA; ++i) mma_half(c[i][k], q.a[i], (k & 1) ? q.b[k >> 1].z : q.b[k >> 1].x, (k & 1) ? q.b[k >> 1].w : q.b[k >> 1].y);
    };
    StepHalf<RA, RB> q0, q1;
    load(q0, 0);
    #pragma unroll 1
    for (int s = 0; s < steps; s += 2) {  // K is a multiple of 256
        load(q1, 1);
        sums(q0);
        if (s + 2 < steps) load(q0, 2);
        sums(q1);
        pa += 2 * HS;
        pb += 2 * HS;
        if ((s & (HC - 1)) != HC - 2 && s + 2 < steps) continue;
        #pragma unroll
        for (int k = 0; k < RB; ++k) {
            const float4 x = ldf4(px + 4 * (k >> 1)), &v = inv[k >> 1];
            const __half2 r = __floats2half2_rn((k & 1) ? x.z * v.z : x.x * v.x, (k & 1) ? x.w * v.w : x.y * v.y);
            #pragma unroll
            for (int i = 0; i < RA; ++i)
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    up[i][k][h] = __hfma2(*reinterpret_cast<__half2*>(&c[i][k][h]), r, up[i][k][h]);
                    c[i][k][h] = 0u;
                }
        }
        px += 16;
    }
    float acc[RA][RB][4];
    #pragma unroll
    for (int k = 0; k < RB; ++k) {
        const float4& v = inv[k >> 1];
        const float x0 = 1.0f / ((k & 1) ? v.z : v.x), x1 = 1.0f / ((k & 1) ? v.w : v.y);
        #pragma unroll
        for (int i = 0; i < RA; ++i)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                acc[i][k][2 * h] = __half2float(up[i][k][h].x) * x0;
                acc[i][k][2 * h + 1] = __half2float(up[i][k][h].y) * x1;
            }
    }
    store(p, acc, ra, rb, g, t);
}

// ------------------------------------------------------------------------------------------------ launches
[[noreturn]] void stop(const char* what, int a = 0, int b = 0, int c = 0) {
    std::fprintf(stderr, "[c2] long trunk product: %s (%d, %d, %d)\n", what, a, b, c);
    std::abort();
}
bool two_scales(int layout) { return layout == L_Q6_K || layout == DC_Q6_K; }
bool has_min(int layout) { return layout == DC_Q4_K || layout == DC_Q5_K; }
int tiles_of(int rows) { return (rows + RT - 1) / RT; }

// Bytes of a tile of activations and of a tile of weights (multiples of 256), tiles of a slice at most: 16.2 MB of weights in int8, 12.6 MB
// in FP16.  The L2 (24 MiB) must keep them while the activations pass, and take the next slice in the same place without writing it all to
// the VRAM; smaller slices leave more blocks without work
struct Sizes {
    size_t t, w;
    int most;
};
Sizes sizes(int K, bool half) {
    const size_t steps = (K >> 5) + chunks(K);
    if (half) return {(size_t)half_tile(K) * 16, (size_t)(K >> 4) * HS * 16, (32 * 3072 / K) & ~1};
    return {steps * TS * 16, steps * WS * 16, (64 * 3072 / K) & ~1};
}
// n tiles in equal parts of `most` tiles at most (even): the size of a part, even too, a block of the products takes two tiles
int part(int n, int most) {
    const int parts = (n + most - 1) / most;
    return ((n + parts - 1) / parts + 1) & ~1;
}

template <class F>
void unpack_f(const Mat& m, int row, int rows, uint4* w, int tile, bool half, bool rest, cudaStream_t st) {
    const uint8_t* raw = m.raw + (size_t)row * F::row_bytes(m.K);
    const int groups = (rows + 15) / 16;
    if (half) ncpdl::launch(k_weights_half<F>, dim3((groups * (m.K >> 8) + 7) / 8), dim3(256), 0, st, raw, rows, m.K, w, tile);
    else if constexpr (F::S == 1) ncpdl::launch(k_weights<F>, dim3((groups * chunks(m.K) + 1) / 2), dim3(256), 0, st, raw, rows, m.K, w, tile, (int)rest);
}
void unpack(const Mat& m, int row, int rows, uint4* w, int tile, bool half, bool rest, cudaStream_t st) {
    switch (m.layout) {
        case DC_Q5_K:   unpack_f<DecQ45<DC_Q5_K>>(m, row, rows, w, tile, half, rest, st); break;
        case DC_Q4_K:   unpack_f<DecQ45<DC_Q4_K>>(m, row, rows, w, tile, half, rest, st); break;
        case DC_IQ4_XS: unpack_f<DecIQ4>(m, row, rows, w, tile, half, rest, st); break;
        case DC_Q8_0:   unpack_f<DecQ80>(m, row, rows, w, tile, half, rest, st); break;
        case L_Q6_K:    unpack_f<DecQ6<false>>(m, row, rows, w, tile, half, rest, st); break;
        case DC_Q6_K:   unpack_f<DecQ6<true>>(m, row, rows, w, tile, half, rest, st); break;
        default: stop("layout", m.layout);
    }
}

template <bool HALF, int RA, int RB, int RW, int TW>
void multiply_f(const Product& p, cudaStream_t st) {
    const dim3 grid((p.tiles * 4 + RW * RA - 1) / (RW * RA), (p.M + TW * RB * 8 - 1) / (TW * RB * 8));
    if constexpr (HALF) ncpdl::launch(k_product_half<RA, RB, RW, TW>, grid, dim3(RW * TW * 32), 0, st, p);
    else ncpdl::launch(k_product<RA, RB, RW, TW>, grid, dim3(RW * TW * 32), 0, st, p);
}
// The largest tiles need the fewest loads; with fewer rows, smaller ones share the work better.  Measured, on every matrix of the trunk
void multiply(const Product& p, bool half, cudaStream_t st) {
    if (half) {
        if (p.M <= 16) multiply_f<true, 2, 2, 4, 1>(p, st);
        else if (p.M <= 32) multiply_f<true, 2, 4, 4, 1>(p, st);
        else if (p.M <= 256) multiply_f<true, 2, 4, 4, 4>(p, st);
        else multiply_f<true, 4, 8, 2, 2>(p, st);
    } else {
        if (p.M <= 16) multiply_f<false, 2, 2, 4, 1>(p, st);
        else if (p.M <= 32) multiply_f<false, 2, 4, 4, 1>(p, st);
        else if (p.M <= 1200) multiply_f<false, 2, 4, 2, 4>(p, st);
        else multiply_f<false, 4, 8, 2, 2>(p, st);
    }
}

// n matrices of the same K in the same arithmetic, the same activations
void products_in(bool half, const Mat* w, void* const* y, const int* ld, int n, const Act& x, int M, bool f32, const Scratch& tmp, cudaStream_t st) {
    const int K = w[0].K, elem = f32 ? 4 : 2;
    const Sizes z = sizes(K, half);
    int tiles = 0;
    bool rest = false;
    for (int i = 0; i < n; ++i) { tiles += tiles_of(w[i].N); rest |= has_min(w[i].layout); }
    // slices of the same size, then rounds of the same number of rows of activations in the memory that is left
    const int cap = part(tiles, z.most), round = part((M + TT - 1) / TT, (int)((tmp.bytes - cap * z.w) / z.t) & ~1);
    uint4* const tok = static_cast<uint4*>(tmp.p);
    uint4* const wb = tok + round * z.t / 16;
    for (int m0 = 0; m0 < M; m0 += round * TT) {
        XArgs a;
        a.x = static_cast<const uint8_t*>(x.x) + (size_t)m0 * K * (x.f32 ? 4 : 2);
        a.K = K;
        a.M = std::min(round * TT, M - m0);
        a.f32 = x.f32;
        a.act = x.relu2;
        a.cs = x.clamp;
        ncpdl::launch(half ? k_tokens_half : k_tokens, dim3(chunks(K), (a.M + 15) / 16), dim3(512), 0, st, a, tok);
        for (int t0 = 0; t0 < tiles; t0 += cap) {
            Product p;
            p.w = wb;
            p.t = tok;
            p.steps = half ? K >> 4 : (K >> 5) + (rest ? chunks(K) : 0);
            p.steps_t = (K >> 5) + chunks(K);
            p.M = a.M;
            p.tiles = std::min(cap, tiles - t0);
            p.n = 0;
            p.f32 = f32;
            for (int i = 0, first = 0; i < n; first += tiles_of(w[i++].N)) {  // first: the tile of its row 0
                const int from = std::max(t0, first), to = std::min(t0 + p.tiles, first + tiles_of(w[i].N));
                if (from >= to) continue;
                const int row = (from - first) * RT, rows = std::min(w[i].N - row, (to - from) * RT);
                unpack(w[i], row, rows, wb, from - t0, half, rest, st);
                p.d[p.n++] = Dest{static_cast<uint8_t*>(y[i]) + ((size_t)m0 * ld[i] + row) * elem, ld[i], rows, to - t0};
            }
            multiply(p, half, st);
        }
    }
}

int g_mode = -1;

void products(const Mat* w, void* const* y, const int* ld, int n, const Act& x, int M, bool f32, const Scratch& tmp, cudaStream_t st) {
    if (n < 1 || n > DEST_MAX || M < 1 || !x.x) stop("matrices, rows, activations", n, M, x.x != nullptr);
    for (int i = 0; i < n; ++i)
        if (w[i].K != w[0].K || !tpp_supported(w[i].layout, w[i].N, w[i].K) || ld[i] < w[i].N) stop("matrix", w[i].layout, w[i].N, w[i].K);
    if ((reinterpret_cast<uintptr_t>(tmp.p) & 255) || tmp.bytes < tpp_scratch_min(w[0].K)) stop("working memory, MiB", (int)(tmp.bytes >> 20), w[0].K);
    // Q6_K goes in FP16 in both modes: with a scale per 16 weights, its integer sums would be slower (29e12 multiplications per second
    // against 37e12) and less exact
    for (const bool half : {false, true}) {
        Mat m[DEST_MAX];
        void* o[DEST_MAX];
        int l[DEST_MAX], k = 0;
        for (int i = 0; i < n; ++i)
            if (half == (tpp_mode() == 2 || two_scales(w[i].layout))) { m[k] = w[i]; o[k] = y[i]; l[k++] = ld[i]; }
        if (k) products_in(half, m, o, l, k, x, M, f32, tmp, st);
    }
}

}  // namespace

int tpp_mode() {
    if (g_mode < 0) g_mode = std::getenv("NCX_C2_TPP") ? std::max(0, std::min(2, std::atoi(std::getenv("NCX_C2_TPP")))) : 2;
    return g_mode;
}
void tpp_set_mode(int mode) { g_mode = mode; }
bool tpp_supported(int layout, int64_t N, int64_t K) {
    return N > 0 && N < (1 << 24) && K >= 256 && K <= 12288 && (K & 255) == 0 &&
           (layout == DC_Q4_K || layout == DC_Q5_K || layout == DC_Q8_0 || layout == DC_IQ4_XS || layout == DC_Q6_K || layout == L_Q6_K);
}
size_t tpp_scratch_min(int64_t K) {  // a slice and two tiles of activations
    const Sizes a = sizes((int)K, false), b = sizes((int)K, true);
    return std::max(a.most * a.w + 2 * a.t, b.most * b.w + 2 * b.t);
}

void launch_tpp(const Mat& w, const Act& x, int M, __nv_bfloat16* y, int ld, const Scratch& tmp, cudaStream_t st) {
    void* const o = y;
    products(&w, &o, &ld, 1, x, M, false, tmp, st);
}
void launch_tpp(const Mat& w, const Act& x, int M, float* y, int ld, const Scratch& tmp, cudaStream_t st) {
    void* const o = y;
    products(&w, &o, &ld, 1, x, M, true, tmp, st);
}
void launch_tpp_many(const Mat* w, __nv_bfloat16* const* y, const int* ld, int n, const Act& x, int M, const Scratch& tmp, cudaStream_t st) {
    if (n < 1 || n > DEST_MAX) stop("matrices", n);
    void* o[DEST_MAX];
    for (int i = 0; i < n; ++i) o[i] = y[i];
    products(w, o, ld, n, x, M, false, tmp, st);
}
void launch_tpp_gdp_inputs(const Mat w[6], const __nv_bfloat16* x, int M, __nv_bfloat16* dst, const Scratch& tmp, cudaStream_t st) {
    int total = 0, ld[6];
    __nv_bfloat16* y[6];
    for (int i = 0; i < 6; ++i) { y[i] = dst + total; total += w[i].N; }
    for (int& v : ld) v = total;
    launch_tpp_many(w, y, ld, 6, Act(x), M, tmp, st);
}

}  // namespace ncx::c2
#endif  // !STRATA_USE_HIP

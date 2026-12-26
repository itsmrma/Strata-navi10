// ncx_c2_trunk.cu - trunk products of Contour C2-Lite for 1 to 8 rows per pass (see ncx_c2_trunk.hpp).
//
// The former kernel (k_gemv_iq_q8, ncx_iq_trunk.cuh) reads the codes byte by byte: 14 to 25 load instructions per block of
// 256 weights, which costs more than the memory itself.  Here a lane reads 16 bytes at a time, and a block asks for its first
// weights before the PDL wait and before it rounds the activations: the memory works meanwhile.
//
// Invariants:
//   * activations: iq_quant32_warp of ncx_iq_codec.cuh, unchanged (int8 per 32 values, (d, d * sum q));
//   * a row is summed in the same order whatever the number of rows of the pass, the shape of the blocks or the number of
//     matrices per launch: the verification of proposed tokens needs the same bits for 1 to 8 rows.
#include "ncx_c2_trunk.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "ncx_iq_codec.cuh"
#include "../nc_pdl.cuh"

namespace ncx::c2 {
namespace {

// ------------------------------------------------------------------------------------------------ loads of weights
// 16 bytes per lane, ld.global.cs: 430 GB/s on output.weight, 423 with ld.global.nc (RTX 5060)
#ifndef NCX_C2_LD
#if defined(STRATA_USE_HIP)
#define NCX_C2_LD 0  // HIP: portable __ldg (no PTX ld.global.cs)
#else
#define NCX_C2_LD 1  // 0: ld.global.nc, 1: ld.global.cs
#endif
#endif
__device__ __forceinline__ uint4 ldw16(const uint8_t* p) {
#if NCX_C2_LD
    uint4 z;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w) : "l"(p));
    return z;
#else
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}
__device__ __forceinline__ uint2 ldw8(const uint8_t* p) {
#if NCX_C2_LD
    uint2 z;
    asm("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(z.x), "=r"(z.y) : "l"(p));
    return z;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}
__device__ __forceinline__ uint16_t ldw2(const uint8_t* p) { return __ldg(reinterpret_cast<const uint16_t*>(p)); }
__device__ __forceinline__ float half_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xFFFFu))); }
__device__ __forceinline__ float half_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }

// An int8 dot product accumulated on these bits is a float: exact below 2^22, no conversion instruction
constexpr int DOT0 = 0x4B400000;
__device__ __forceinline__ float dot_f(int s) { return __int_as_float(s) - 12582912.0f; }

// Rounded activations, in global memory or in the shared memory of the block (the compiler sees which after inlining)
struct Xi {
    const int8_t* q;
    const float2* s;
    int K;
    __device__ __forceinline__ int4 q16(int m, int i) const { return *reinterpret_cast<const int4*>(q + (size_t)m * K + i); }
    __device__ __forceinline__ int2 q8(int m, int i) const { return *reinterpret_cast<const int2*>(q + (size_t)m * K + i); }
    __device__ __forceinline__ float4 s2(int m, int blk) const { return *reinterpret_cast<const float4*>(s + (size_t)m * (K >> 5) + blk); }
    __device__ __forceinline__ float d1(int m, int blk) const { return *reinterpret_cast<const float*>(s + (size_t)m * (K >> 5) + blk); }
};

// ------------------------------------------------------------------------------------------------ formats
// A format gives, for one lane and one step of CH weights: Raw (what it loads), Dec (codes as int8x4 words, scales),
// Xv (its activations) and the sum itself.
__device__ __forceinline__ float dot16(const uint4& q, const int4& x) {
    int i = __dp4a((int)q.x, x.x, DOT0);
    i = __dp4a((int)q.y, x.y, i);
    i = __dp4a((int)q.z, x.z, i);
    return dot_f(__dp4a((int)q.w, x.w, i));
}

// Q4_K (144 B per 256 weights) and Q5_K (176 B): a step is 4 blocks; the lane owns 16 weights of two neighbouring groups of 32
template <int CODE>
struct Q45K {
    static constexpr bool Q5 = CODE == DC_Q5_K;
    static constexpr int SBB = iq_sbb(CODE), CH = 1024;
    struct Raw { uint4 hd, hi, lo; };
    struct Dec { uint4 a, b; float s0, s1, m0, m1; };
    struct Xv { int4 a, b; float4 s; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * SBB; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 3) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 4 + (lane >> 3)) * SBB;
        const int g = lane & 3, hf = (lane >> 2) & 1;
        r.hd = ldw16(p);
        if constexpr (Q5) r.hi = ldw16(p + 16 + 16 * hf);
        r.lo = ldw16(p + (Q5 ? 48 : 16) + 32 * g + 16 * hf);
    }
    static __device__ __forceinline__ uint32_t code(uint32_t lo, uint32_t hi, int bit) {
        if constexpr (Q5) return (lo & 0x0F0F0F0Fu) | (((hi >> bit) & 0x01010101u) << 4);
        else return lo & 0x0F0F0F0Fu;
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int g = lane & 3, hf = (lane >> 2) & 1, sh = (g & 1) * 16;
        const uint32_t a0 = r.hd.y >> sh, a1 = r.hd.z >> sh, a2 = r.hd.w >> sh;
        const uint32_t sc = g >= 2 ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mn = g >= 2 ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float ds = half_lo(r.hd.x), dm = hf == 0 ? half_hi(r.hd.x) : 0.0f;  // the minimum term is counted once per group of 32
        d.s0 = ds * (float)(sc & 0xFFu);
        d.s1 = ds * (float)((sc >> 8) & 0xFFu);
        d.m0 = dm * (float)(mn & 0xFFu);
        d.m1 = dm * (float)((mn >> 8) & 0xFFu);
        d.a.x = code(r.lo.x, r.hi.x, 2 * g);
        d.a.y = code(r.lo.y, r.hi.y, 2 * g);
        d.a.z = code(r.lo.z, r.hi.z, 2 * g);
        d.a.w = code(r.lo.w, r.hi.w, 2 * g);
        d.b.x = code(r.lo.x >> 4, r.hi.x, 2 * g + 1);
        d.b.y = code(r.lo.y >> 4, r.hi.y, 2 * g + 1);
        d.b.z = code(r.lo.z >> 4, r.hi.z, 2 * g + 1);
        d.b.w = code(r.lo.w >> 4, r.hi.w, 2 * g + 1);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 32 + (lane >> 3) * 8 + 2 * (lane & 3), hf = (lane >> 2) & 1;
        v.s = x.s2(m, blk);
        v.a = x.q16(m, 32 * blk + 16 * hf);
        v.b = x.q16(m, 32 * blk + 32 + 16 * hf);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.a, v.a), d.s0 * v.s.x, acc);
        acc = fmaf(-d.m0, v.s.y, acc);
        acc = fmaf(dot16(d.b, v.b), d.s1 * v.s.z, acc);
        return fmaf(-d.m1, v.s.w, acc);
    }
};

__device__ __forceinline__ void q6_words(uint32_t a, uint32_t b, uint32_t h, uint32_t& q0, uint32_t& q1, uint32_t& q2, uint32_t& q3) {
    q0 = iq_sub_bytes((a & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4), 0x20202020u);
    q1 = iq_sub_bytes((b & 0x0F0F0F0Fu) | (((h >> 2) & 0x03030303u) << 4), 0x20202020u);
    q2 = iq_sub_bytes(((a >> 4) & 0x0F0F0F0Fu) | (((h >> 4) & 0x03030303u) << 4), 0x20202020u);
    q3 = iq_sub_bytes(((b >> 4) & 0x0F0F0F0Fu) | (((h >> 6) & 0x03030303u) << 4), 0x20202020u);
}

// Q6_K, layout L_Q6_K: a step is 8 blocks; the lane owns 16 weights in each of four groups of 32
struct Q6KL {
    static constexpr int CH = 2048;
    struct Raw { uint4 a, b, h; uint2 sc; uint32_t d; };
    struct Dec { uint4 q0, q1, q2, q3; float s0, s1, s2, s3; };
    struct Xv { int4 q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return ((size_t)(K >> 8) * 210 + 15) & ~(size_t)15; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 2) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int K, int c, int lane, Raw& r) {
        const int nsb = K >> 8, sb = c * 8 + (lane >> 2), n = (lane >> 1) & 1, hf = lane & 1;
        const uint8_t* p = rowp + sb * 192 + 16 * hf;
        r.a = ldw16(p + 64 * n);
        r.b = ldw16(p + 64 * n + 32);
        r.h = ldw16(p + 128 + 32 * n);
        r.sc = ldw8(rowp + 192 * nsb + 16 * sb + 8 * n);
        r.d = ldw2(rowp + 208 * nsb + 2 * sb);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * (lane & 1);
        const float ds = half_lo(r.d);
        d.s0 = ds * (float)(int)(int8_t)(r.sc.x >> sh);
        d.s1 = ds * (float)(int)(int8_t)(r.sc.x >> (sh + 16));
        d.s2 = ds * (float)(int)(int8_t)(r.sc.y >> sh);
        d.s3 = ds * (float)(int)(int8_t)(r.sc.y >> (sh + 16));
        q6_words(r.a.x, r.b.x, r.h.x, d.q0.x, d.q1.x, d.q2.x, d.q3.x);
        q6_words(r.a.y, r.b.y, r.h.y, d.q0.y, d.q1.y, d.q2.y, d.q3.y);
        q6_words(r.a.z, r.b.z, r.h.z, d.q0.z, d.q1.z, d.q2.z, d.q3.z);
        q6_words(r.a.w, r.b.w, r.h.w, d.q0.w, d.q1.w, d.q2.w, d.q3.w);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 64 + (lane >> 2) * 8 + 4 * ((lane >> 1) & 1), o = 32 * blk + 16 * (lane & 1);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = x.q16(m, o);
        v.q1 = x.q16(m, o + 32);
        v.q2 = x.q16(m, o + 64);
        v.q3 = x.q16(m, o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot16(d.q0, v.q0), d.s0 * v.s0.x, acc);
        acc = fmaf(dot16(d.q1, v.q1), d.s1 * v.s0.z, acc);
        acc = fmaf(dot16(d.q2, v.q2), d.s2 * v.s1.x, acc);
        return fmaf(dot16(d.q3, v.q3), d.s3 * v.s1.z, acc);
    }
};

// IQ4_XS (136 B per 256 weights, 8-byte aligned): a step is 2 blocks; the lane owns 16 weights of one group of 32
struct IQ4X {
    static constexpr int CH = 512;
    struct Raw { uint2 hd, q; };
    struct Dec { uint4 q; float s; };
    struct Xv { int2 a, b; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * 136; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 4) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 2 + (lane >> 4)) * 136;
        r.hd = ldw8(p);
        r.q = ldw8(p + 8 + 8 * (lane & 15));
    }
    static __device__ __forceinline__ uint32_t nib(uint32_t t) {  // four bytes 0..15 -> their IQ4 values
        const uint32_t p = (t | (t >> 4)) & 0x00FF00FFu;
        return iq4nl_decode_nib4((p & 0xFFu) | (p >> 8));
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int ib = (lane >> 1) & 7;
        const uint32_t ls = ((r.hd.y >> (4 * ib)) & 15u) | (((r.hd.x >> (16 + 2 * ib)) & 3u) << 4);
        d.s = half_lo(r.hd.x) * (float)((int)ls - 32);
        d.q.x = nib(r.q.x & 0x0F0F0F0Fu);
        d.q.y = nib(r.q.y & 0x0F0F0F0Fu);
        d.q.z = nib((r.q.x >> 4) & 0x0F0F0F0Fu);
        d.q.w = nib((r.q.y >> 4) & 0x0F0F0F0Fu);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1), o = 32 * blk + 8 * (lane & 1);
        v.d = x.d1(m, blk);
        v.a = x.q8(m, o);
        v.b = x.q8(m, o + 16);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        int i = __dp4a((int)d.q.x, v.a.x, DOT0);
        i = __dp4a((int)d.q.y, v.a.y, i);
        i = __dp4a((int)d.q.z, v.b.x, i);
        i = __dp4a((int)d.q.w, v.b.y, i);
        return fmaf(dot_f(i), d.s * v.d, acc);
    }
};

__device__ __forceinline__ uint32_t ldw4_a2(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    using u32_a2_t = uint32_t __attribute__((aligned(2), may_alias));
    return *reinterpret_cast<const u32_a2_t*>(p);
#else
    return (uint32_t)ldw2(p) | ((uint32_t)ldw2(p + 2) << 16);
#endif
}
// Q6_K in GGUF order (210 B, 2-byte aligned): a step is 2 blocks; the lane owns 4 weights in each of four groups of 32
struct Q6KG {
    static constexpr int CH = 512;
    struct Raw { uint32_t a, b, h; uint16_t s0, s1, s2, s3, d; };
    struct Dec { uint32_t q0, q1, q2, q3; float s0, s1, s2, s3; };
    struct Xv { int q0, q1, q2, q3; float4 s0, s1; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 8) * 210; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 4) * 256 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 2 + (lane >> 4)) * 210;
        const int n = (lane >> 3) & 1, u = lane & 7;
        r.a = ldw4_a2(p + 64 * n + 4 * u);
        r.b = ldw4_a2(p + 64 * n + 32 + 4 * u);
        r.h = ldw4_a2(p + 128 + 32 * n + 4 * u);
        r.s0 = ldw2(p + 192 + 8 * n);
        r.s1 = ldw2(p + 194 + 8 * n);
        r.s2 = ldw2(p + 196 + 8 * n);
        r.s3 = ldw2(p + 198 + 8 * n);
        r.d = ldw2(p + 208);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int lane, Dec& d) {
        const int sh = 8 * ((lane >> 2) & 1);
        const float ds = half_lo(r.d);
        d.s0 = ds * (float)(int)(int8_t)(r.s0 >> sh);
        d.s1 = ds * (float)(int)(int8_t)(r.s1 >> sh);
        d.s2 = ds * (float)(int)(int8_t)(r.s2 >> sh);
        d.s3 = ds * (float)(int)(int8_t)(r.s3 >> sh);
        q6_words(r.a, r.b, r.h, d.q0, d.q1, d.q2, d.q3);
    }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 4) * 8 + 4 * ((lane >> 3) & 1), o = 32 * blk + 4 * (lane & 7);
        v.s0 = x.s2(m, blk);
        v.s1 = x.s2(m, blk + 2);
        v.q0 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o);
        v.q1 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 32);
        v.q2 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 64);
        v.q3 = *reinterpret_cast<const int*>(x.q + (size_t)m * x.K + o + 96);
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) {
        acc = fmaf(dot_f(__dp4a((int)d.q0, v.q0, DOT0)), d.s0 * v.s0.x, acc);
        acc = fmaf(dot_f(__dp4a((int)d.q1, v.q1, DOT0)), d.s1 * v.s0.z, acc);
        acc = fmaf(dot_f(__dp4a((int)d.q2, v.q2, DOT0)), d.s2 * v.s1.x, acc);
        return fmaf(dot_f(__dp4a((int)d.q3, v.q3, DOT0)), d.s3 * v.s1.z, acc);
    }
};

// Q8_0 in GGUF order (34 B per group of 32, 2-byte aligned): a step is 16 groups; the lane owns 16 weights of one group
struct Q80G {
    static constexpr int CH = 512;
    struct Raw { uint4 a; uint16_t d; };
    struct Dec { uint4 a; float s; };
    struct Xv { int4 a; float d; };
    static __host__ __device__ size_t row_bytes(int K) { return (size_t)(K >> 5) * 34; }
    static __device__ __forceinline__ bool on(int c, int lane, int K) { return c * CH + (lane >> 1) * 32 < K; }
    static __device__ __forceinline__ void load(const uint8_t* rowp, int, int c, int lane, Raw& r) {
        const uint8_t* p = rowp + (c * 16 + (lane >> 1)) * 34;
        r.d = ldw2(p);
        const uint8_t* q = p + 2 + 16 * (lane & 1);
        r.a.x = ldw4_a2(q);
        r.a.y = ldw4_a2(q + 4);
        r.a.z = ldw4_a2(q + 8);
        r.a.w = ldw4_a2(q + 12);
    }
    static __device__ __forceinline__ void decode(const Raw& r, int, Dec& d) { d.a = r.a; d.s = half_lo(r.d); }
    static __device__ __forceinline__ void loadx(const Xi& x, int m, int c, int lane, Xv& v) {
        const int blk = c * 16 + (lane >> 1);
        v.d = x.d1(m, blk);
        v.a = x.q16(m, 32 * blk + 16 * (lane & 1));
    }
    static __device__ __forceinline__ float dot(const Dec& d, const Xv& v, float acc) { return fmaf(dot16(d.a, v.a), d.s * v.d, acc); }
};

// ------------------------------------------------------------------------------------------------ activations
struct XArgs {
    const void* x = nullptr;    // [M][K], BF16 or F32: read by k_quant, or by the block itself (OWN)
    int8_t* q = nullptr;        // rounded [M][K]
    float2* s = nullptr;        // their (d, d * sum q) [M][K / 32]
    int K = 0;
    int f32 = 0, act = 0;       // act: relu(cs * tanh(x / cs))^2 first
    float cs = 0;
};

// The same formula as act_relu2 of ncx_kernels.cu
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}

// 128 values held by one warp -> int8 + (d, d * sum q)
__device__ __forceinline__ void quant128(const XArgs& a, size_t i0, int lane, uint32_t& qw, float2& ds) {
    float v[4];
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
    iq_quant32_warp(v, lane, qw, ds);
}

__global__ void __launch_bounds__(256) k_quant(const XArgs a, int M) {
    ncpdl::trigger();
    ncpdl::wait();
    const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= M * (a.K >> 7)) return;
    uint32_t qw;
    float2 ds;
    quant128(a, (size_t)i * 128, lane, qw, ds);
    reinterpret_cast<uint32_t*>(a.q)[(size_t)i * 32 + lane] = qw;
    if ((lane & 7) == 0) a.s[(size_t)i * 4 + (lane >> 3)] = ds;
}

// ------------------------------------------------------------------------------------------------ products
enum : int { Y_BF16 = 0, Y_F32 = 1, Y_RESIDUAL = 2 };
struct YArgs {
    void* y = nullptr;                      // [M][ld] BF16 or F32; Y_RESIDUAL: the wide streams [M][3][ld]
    int ld = 0, kind = Y_BF16;
    const float *wp = nullptr, *rp = nullptr;
    const __nv_bfloat16* extra = nullptr;   // [M][ld]
};

// The sums over the warp of acc[0 .. NC-1], added as v += shuffle(v, 16), 8, 4, 2, 1 would (the same bits: an addition does not
// depend on the order of its two terms), several rows per shuffle: at each of the first levels half of the lanes keep one row
// and half another.  Lane l returns the sum of row l >> lane_shift<NC>().
template <int NC>
__device__ __forceinline__ constexpr int lane_shift() { return NC > 4 ? 2 : NC > 2 ? 3 : NC > 1 ? 4 : 5; }
__device__ __forceinline__ float shx_dpp(float v, int o) {
#if defined(__HIP_DEVICE_COMPILE__) && ( \
    defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__))
    if (o == 1) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    if (o == 2) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    if (o == 4) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    if (o == 8) return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    if (o == 16) return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#endif
    return __shfl_xor_sync(0xffffffffu, v, o);
}

template <int NC>
__device__ __forceinline__ float warp_sums(const float (&acc)[NC], int lane) {
    constexpr int NP = 32 >> lane_shift<NC>();
    float v[NP];
    #pragma unroll
    for (int m = 0; m < NP; ++m) v[m] = m < NC ? acc[m < NC ? m : 0] : 0.0f;
    int o = 16;
    #pragma unroll
    for (int n = NP / 2; n > 0; n >>= 1, o >>= 1) {
        const bool up = (lane & o) != 0;
        #pragma unroll
        for (int m = 0; m < n; ++m) {
            const float keep = up ? v[m + n] : v[m], send = up ? v[m] : v[m + n];
            v[m] = keep + shx_dpp(send, o);
        }
    }
    #pragma unroll
    for (int k = 32 / NP / 2; k > 0; k >>= 1) v[0] += shx_dpp(v[0], k);
    return v[0];
}

// Row n of the matrix, all rows of the pass at once: v is the return of warp_sums
template <int NC>
__device__ __forceinline__ void put(const YArgs& y, int n, float v, int lane) {
    constexpr int S = lane_shift<NC>();
    const int m = lane >> S, i = lane & ((1 << S) - 1);
    if (m >= NC) return;
    if (y.kind == Y_RESIDUAL) {  // the arithmetic of k_wide_write_v4 (nc_kernels.cu) with prebaked factors, a lane per stream
        if (i > 2) return;
        float u = __bfloat162float(__float2bfloat16_rn(v));
        if (y.extra) u += __bfloat162float(y.extra[(size_t)m * y.ld + n]);
        float* s = static_cast<float*>(y.y) + ((size_t)m * 3 + i) * y.ld + n;
        *s = fmaf(*s, y.rp[i], y.wp[i] * u);
    } else if (i == 0) {
        if (y.kind == Y_F32) static_cast<float*>(y.y)[(size_t)m * y.ld + n] = v;
        else static_cast<__nv_bfloat16*>(y.y)[(size_t)m * y.ld + n] = __float2bfloat16_rn(v);
    }
}

// The rows of one block: L groups of W * R rows, a warp takes R rows of each group (N is a multiple of R).  NC: rows of
// activations.  U: steps of weights held in registers.  With several rows of activations their loads cost more than the weights:
// R rows of the matrix share them.  OWN: the block rounds the activations in its own shared memory (s_dyn), once, while its first
// weights arrive; otherwise there is nothing else to do and they are decoded before the PDL wait.
template <class F, int NC, int R, int W, int U, bool OWN>
__device__ __forceinline__ void block_rows(const XArgs& a, const YArgs& y, const uint8_t* raw, int N, int L, int blk, uint4* s_dyn) {
    const int lane = threadIdx.x & 31, K = a.K;
    const int nst = (K + F::CH - 1) / F::CH;
    const size_t rb = F::row_bytes(K);
    const int end = min(N, (blk + 1) * L * W * R);
    int row = (blk * L * W + (threadIdx.x >> 5)) * R;
    const uint8_t* rowp = raw + (size_t)row * rb;
    typename F::Raw rw[U][R];
    typename F::Dec dec[U][R];
    auto request = [&](const uint8_t* p, int c0) {
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                #pragma unroll
                for (int r = 0; r < R; ++r) F::load(p + (size_t)r * rb, K, c0 + u, lane, rw[u][r]);
            }
    };
    auto decode = [&](int c0) {
        #pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                #pragma unroll
                for (int r = 0; r < R; ++r) F::decode(rw[u][r], lane, dec[u][r]);
            }
    };
    if (row < end) {
        request(rowp, 0);
        if constexpr (!OWN) decode(0);
    }
    ncpdl::wait();  // the activations come from an earlier kernel, the weights do not

    Xi xi;
    xi.K = K;
    if constexpr (OWN) {
        int8_t* sq = reinterpret_cast<int8_t*>(s_dyn);
        float2* ss = reinterpret_cast<float2*>(sq + NC * K);
        const int n = NC * (K >> 7);
        #pragma unroll 1
        for (int i = threadIdx.x >> 5; i < n; i += W) {
            uint32_t qw;
            float2 ds;
            quant128(a, (size_t)i * 128, lane, qw, ds);
            reinterpret_cast<uint32_t*>(sq)[i * 32 + lane] = qw;
            if ((lane & 7) == 0) ss[i * 4 + (lane >> 3)] = ds;
        }
        __syncthreads();
        xi.q = sq;
        xi.s = ss;
        if (row < end) decode(0);
    } else {
        xi.q = a.q;
        xi.s = a.s;
    }

    #pragma unroll 1
    while (row < end) {
        float acc[R][NC];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < NC; ++m) acc[r][m] = 0.0f;
        #pragma unroll 1
        for (int c0 = 0;;) {
            #pragma unroll
            for (int u = 0; u < U; ++u)
                if (c0 + u < nst && F::on(c0 + u, lane, K)) {
                    #pragma unroll
                    for (int m = 0; m < NC; ++m) {
                        typename F::Xv v;
                        F::loadx(xi, m, c0 + u, lane, v);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] = F::dot(dec[u][r], v, acc[r][m]);
                    }
                }
            c0 += U;
            if (c0 >= nst) break;
            request(rowp, c0);
            decode(c0);
        }
        const int done = row;
        row += W * R;
        rowp += (size_t)(W * R) * rb;
        if (row < end) request(rowp, 0);
        #pragma unroll
        for (int r = 0; r < R; ++r) put<NC>(y, done + r, warp_sums<NC>(acc[r], lane), lane);
        if (row < end) decode(0);
    }
}

template <class F, int NC, int R, int W, int U, bool OWN>
__global__ void __launch_bounds__(W * 32) k_lin(const XArgs a, const uint8_t* raw, int N, int L, const YArgs y) {
    ncpdl::trigger();
    extern __shared__ uint4 s_dyn[];
    block_rows<F, NC, R, W, U, OWN>(a, y, raw, N, L, blockIdx.x, s_dyn);
}

// Several matrices, the same activations: a block takes rows of one matrix
struct Part {
    const uint8_t* raw;
    __nv_bfloat16* y;       // [M][ld]
    int ld, N, layout, end; // end: the first block after this matrix
};
struct Parts { Part p[MANY_MAX]; int n, L; };

template <int NC, int R, int W, int UK, bool OWN>
__global__ void __launch_bounds__(W * 32) k_many(const XArgs a, const __grid_constant__ Parts g) {
    ncpdl::trigger();
    extern __shared__ uint4 s_dyn[];
    int i = 0, first = 0;
    while (i < g.n - 1 && (int)blockIdx.x >= g.p[i].end) first = g.p[i++].end;
    const uint8_t* raw = g.p[i].raw;
    YArgs y;
    y.y = g.p[i].y;
    y.ld = g.p[i].ld;
    const int N = g.p[i].N, L = g.L, code = g.p[i].layout, blk = (int)blockIdx.x - first;
    constexpr int KW = UK * 1024;
    if (code == DC_Q5_K) block_rows<Q45K<DC_Q5_K>, NC, R, W, UK, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == DC_Q4_K) block_rows<Q45K<DC_Q4_K>, NC, R, W, UK, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == L_Q6_K) block_rows<Q6KL, NC, R, W, (KW + Q6KL::CH - 1) / Q6KL::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
    else if (code == DC_Q6_K) block_rows<Q6KG, NC, R, W, KW / Q6KG::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
    else block_rows<Q80G, NC, R, W, KW / Q80G::CH, OWN>(a, y, raw, N, L, blk, s_dyn);
}

// ------------------------------------------------------------------------------------------------ the layout of Q6_K
__global__ void k_layout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int nsb) {
    const int row = blockIdx.x, rb = (int)Q6KL::row_bytes(nsb * 256);
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src + (size_t)row * nsb * 210);
    uint8_t* d = dst + (size_t)row * rb;
    for (int i = threadIdx.x; i < nsb * 105; i += blockDim.x) {
        const int sb = i / 105, h = i - sb * 105;
        const int o = h < 96 ? sb * 192 + h * 2 : h < 104 ? nsb * 192 + sb * 16 + (h - 96) * 2 : nsb * 208 + sb * 2;
        *reinterpret_cast<uint16_t*>(d + o) = s[i];
    }
    for (int i = nsb * 210 + threadIdx.x; i < rb; i += blockDim.x) d[i] = 0;
}

// One warp per block of 256 weights, 8 values per lane; the products are those of iq_sb_dec_dev
template <typename OutT>
__global__ void k_layout_decode(const uint8_t* __restrict__ src, int64_t n, int K, OutT* __restrict__ out) {
    ncpdl::trigger();
    ncpdl::wait();
    const int nsb = K >> 8, lane = threadIdx.x & 31;
    const int64_t i = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= n) return;
    const int sb = (int)(i % nsb), ib = lane >> 2, t0 = (lane & 3) * 8;
    OutT* dst = out + (size_t)i * 256 + lane * 8;
    const uint8_t* p = src + (size_t)(i / nsb) * Q6KL::row_bytes(K);
    const uint8_t* q = p + sb * 192;
    const float d = half_lo(ldw2(p + nsb * 208 + sb * 2));
    const uint2 b = ldw8(q + ((ib >> 2) << 6) + ((ib & 1) << 5) + t0), h = ldw8(q + 128 + ((ib >> 2) << 5) + t0);
    const float sc = (float)(int)__ldg(reinterpret_cast<const int8_t*>(p + nsb * 192 + sb * 16 + 2 * ib + (t0 >> 4)));
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t bk = (k < 4 ? b.x : b.y) >> (8 * (k & 3)), hk = (k < 4 ? h.x : h.y) >> (8 * (k & 3));
        const uint32_t v = ((ib & 2) ? (bk >> 4) & 15u : bk & 15u) | (((hk >> (2 * (ib & 3))) & 3u) << 4);
        const float val = d * sc * (float)((int)v - 32);
        if constexpr (std::is_same_v<OutT, __half>) dst[k] = __float2half_rn(fminf(fmaxf(val, -65504.f), 65504.f));
        else dst[k] = __float2bfloat16_rn(val);
    }
}

// ------------------------------------------------------------------------------------------------ launches
size_t own_bytes(int M, int K) { return (size_t)M * K * 5 / 4; }

template <class F, int R, int W, int U, bool OWN, int NC>
void go_nc(const XArgs& a, const uint8_t* raw, int N, int L, const YArgs& y, cudaStream_t st) {
    ncpdl::launch(k_lin<F, NC, R, W, U, OWN>, dim3((N + W * R * L - 1) / (W * R * L)), dim3(W * 32), OWN ? own_bytes(NC, a.K) : 0, st, a, raw, N, L, y);
}
template <int R, int W, int UK, bool OWN, int NC>
void go_many_nc(const XArgs& a, Parts& g, int L, cudaStream_t st) {
    int end = 0;
    for (int i = 0; i < g.n; ++i) end = g.p[i].end = end + (g.p[i].N + W * R * L - 1) / (W * R * L);
    g.L = L;
    ncpdl::launch(k_many<NC, R, W, UK, OWN>, dim3(end), dim3(W * 32), OWN ? own_bytes(NC, a.K) : 0, st, a, g);
}

void go_quant(const XArgs& a, int M, cudaStream_t st) {
    ncpdl::launch(k_quant, dim3((M * (a.K >> 7) + 7) / 8), dim3(256), 0, st, a, M);
}

// Scratch of the products whose activations are rounded by k_quant, one per stream
struct Slot { cudaStream_t st = nullptr; int8_t* q = nullptr; float2* s = nullptr; };
constexpr int SLOT_K = 12288;
Slot g_slot[4];
int g_slots = 0;
Slot& slot_for(cudaStream_t st) {
    for (int i = 0; i < g_slots; ++i)
        if (g_slot[i].st == st) return g_slot[i];
    if (g_slots == 4) { std::fprintf(stderr, "[c2] more than 4 streams use the wide trunk products\n"); std::abort(); }
    Slot& s = g_slot[g_slots];
    s.st = st;
    if (cudaMalloc(&s.q, (size_t)8 * SLOT_K) != cudaSuccess || cudaMalloc(&s.s, (size_t)8 * (SLOT_K / 32) * sizeof(float2)) != cudaSuccess) {
        std::fprintf(stderr, "[c2] no memory for the trunk scratch\n");
        std::abort();
    }
    ++g_slots;
    return s;
}

// K up to OWN_K: a block can round the activations itself.  Beyond, it would spend more time on them than on its weights.
constexpr int OWN_K = 4096;

XArgs xargs(const Act& x, int K) {
    XArgs a;
    a.x = x.x;
    a.q = x.rounded.q;
    a.s = x.rounded.s;
    a.K = K;
    a.f32 = x.f32;
    a.act = x.relu2;
    a.cs = x.clamp;
    return a;
}

#ifndef NCX_C2_SWEEP  // defined by a program that includes this file to time other shapes of blocks; never in the engine
// ---- the shape of the blocks: measured for 1, 2, 4 and 8 rows on an RTX 5060
// One row of activations: the weights are the work, two steps of them wait in registers.  Several rows: loading the activations
// is, and the rows of the matrix share them.  far: K above OWN_K, or the output matrix (N above TALL)
struct Shape { int R, W, U, L; };
constexpr int TALL = 65536;
template <class F>
constexpr Shape shape(int NC, bool OWN, bool far) {
    if constexpr (std::is_same_v<F, Q45K<DC_Q5_K>>) return NC == 1 ? Shape{1, 8, 2, 1} : NC > 4 && far ? Shape{4, 4, 1, 4} : Shape{2, 8, 1, 1};
    else if constexpr (std::is_same_v<F, Q45K<DC_Q4_K>>) return NC == 1 ? Shape{1, OWN ? 8 : 4, 2, 1} : NC > 4 && far ? Shape{2, 4, 2, 1} : Shape{4, 4, 1, 1};
    else if constexpr (std::is_same_v<F, IQ4X>) return NC == 1 ? Shape{1, 4, 3, 1} : NC <= 4 ? Shape{2, 4, 3, 1} : Shape{4, 4, far ? 2 : 1, 1};
    else if constexpr (std::is_same_v<F, Q6KL>) return NC == 1 ? Shape{1, 8, 1, 1} : NC > 4 && !OWN ? Shape{4, 4, 1, 1} : Shape{2, 8, 1, 1};
    else return Shape{NC == 1 ? 1 : 2, 8, 2, 1};
}

// Who rounds the activations: the blocks (one launch) or k_quant before them (two)?  In a captured graph a second kernel costs next to
// nothing and the products start on weights that are already there: k_quant (Q8_0 excepted, one row).  In a stream a launch costs 3
// to 8 us under Windows: the blocks, unless several rows make them repeat too much rounding for the size of the matrix.
bool capturing(cudaStream_t st) {
    cudaStreamCaptureStatus s = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(st, &s) == cudaSuccess && s == cudaStreamCaptureStatusActive;
}
template <class F> constexpr bool HAS_OWN = !std::is_same_v<F, IQ4X>;
template <class F> constexpr bool HAS_OWN_MANY = std::is_same_v<F, Q6KL> || std::is_same_v<F, Q6KG> || std::is_same_v<F, Q80G>;
template <class F>
bool own_rounding(const Mat& w, int M, cudaStream_t st) {
    if (!HAS_OWN<F> || w.K > OWN_K || (M > 1 && !HAS_OWN_MANY<F>)) return false;
    if (capturing(st)) return M == 1 && std::is_same_v<F, Q80G>;
    return M == 1 || (int64_t)w.N * w.K <= 3072 * 2048;
}

template <class F, int NC>
void lin_nc(const Mat& w, XArgs& a, bool rounded, const YArgs& y, cudaStream_t st) {
    if (!rounded && own_rounding<F>(w, NC, st)) {
        if constexpr (HAS_OWN<F> && (NC == 1 || HAS_OWN_MANY<F>)) {
            constexpr Shape s = shape<F>(NC, true, false);
            go_nc<F, s.R, s.W, s.U, true, NC>(a, w.raw, w.N, NC > 1 && w.N >= 2048 ? 2 : s.L, y, st);
        }
        return;
    }
    if (!rounded) {
        const Slot& s = slot_for(st);
        a.q = s.q;
        a.s = s.s;
        go_quant(a, NC, st);
    }
    constexpr Shape s = shape<F>(NC, false, false), f = shape<F>(NC, false, true);
    if (w.K > OWN_K || w.N > TALL) go_nc<F, f.R, f.W, f.U, false, NC>(a, w.raw, w.N, f.L, y, st);
    else go_nc<F, s.R, s.W, s.U, false, NC>(a, w.raw, w.N, s.L, y, st);
}
template <class F>
void lin_rows(const Mat& w, XArgs& a, bool rounded, int M, const YArgs& y, cudaStream_t st) {
    switch (M) {
        case 1: lin_nc<F, 1>(w, a, rounded, y, st); break;
        case 2: lin_nc<F, 2>(w, a, rounded, y, st); break;
        case 3: lin_nc<F, 3>(w, a, rounded, y, st); break;
        case 4: lin_nc<F, 4>(w, a, rounded, y, st); break;
        case 5: lin_nc<F, 5>(w, a, rounded, y, st); break;
        case 6: lin_nc<F, 6>(w, a, rounded, y, st); break;
        case 7: lin_nc<F, 7>(w, a, rounded, y, st); break;
        default: lin_nc<F, 8>(w, a, rounded, y, st); break;
    }
}
void lin(const Mat& w, const Act& x, int M, const YArgs& y, cudaStream_t st) {
    if (M < 1 || M > 8) { std::fprintf(stderr, "[c2] trunk product: %d rows\n", M); std::abort(); }
    XArgs a = xargs(x, w.K);
    const bool r = x.rounded.q != nullptr;
    switch (w.layout) {
        case DC_Q5_K:   lin_rows<Q45K<DC_Q5_K>>(w, a, r, M, y, st); break;
        case DC_Q4_K:   lin_rows<Q45K<DC_Q4_K>>(w, a, r, M, y, st); break;
        case DC_IQ4_XS: lin_rows<IQ4X>(w, a, r, M, y, st); break;
        case L_Q6_K:    lin_rows<Q6KL>(w, a, r, M, y, st); break;
        case DC_Q6_K:   lin_rows<Q6KG>(w, a, r, M, y, st); break;
        case DC_Q8_0:   lin_rows<Q80G>(w, a, r, M, y, st); break;
        default: std::fprintf(stderr, "[c2] trunk product: layout %d\n", w.layout); std::abort();
    }
}

template <int NC>
void many_nc(XArgs& a, Parts& g, bool rounded, cudaStream_t st) {
    if constexpr (NC == 1)
        if (!rounded && !capturing(st)) { go_many_nc<2, 8, 1, true, NC>(a, g, 1, st); return; }
    if (!rounded) {
        const Slot& s = slot_for(st);
        a.q = s.q;
        a.s = s.s;
        go_quant(a, NC, st);
    }
    if constexpr (NC <= 4) go_many_nc<2, 8, 1, false, NC>(a, g, 1, st);
    else go_many_nc<4, 4, 1, false, NC>(a, g, 1, st);
}
#endif  // NCX_C2_SWEEP

}  // namespace

#ifndef NCX_C2_SWEEP
bool trunk_on() {
    static const bool on = !std::getenv("NCX_C2_TRUNK") || std::atoi(std::getenv("NCX_C2_TRUNK")) != 0;
    return on;
}
bool trunk_supported(int code, int64_t N, int64_t K) {
    return N > 0 && (N & 7) == 0 && (code == DC_Q4_K || code == DC_Q5_K || code == DC_Q6_K || code == DC_Q8_0 || code == DC_IQ4_XS) && K >= 256 && K <= SLOT_K && (K & 255) == 0;
}
int layout_for(int code) { return code == DC_Q6_K ? (int)L_Q6_K : code; }
size_t layout_bytes(int layout, int64_t N, int64_t K) {
    if (layout == L_Q6_K) return (size_t)N * Q6KL::row_bytes((int)K);
    return (size_t)N * (size_t)(K >> 8) * iq_sbb(layout);
}
void launch_relayout(int code, const uint8_t* src, uint8_t* dst, int64_t N, int64_t K, cudaStream_t st) {
    if (code == DC_Q6_K) k_layout<<<(unsigned)N, 256, 0, st>>>(src, dst, (int)(K >> 8));
    else cudaMemcpyAsync(dst, src, layout_bytes(code, N, K), cudaMemcpyDeviceToDevice, st);
}
void launch_layout_decode_bf16(const uint8_t* src, int64_t N, int64_t K, __nv_bfloat16* out, cudaStream_t st) {
    const int64_t n = N * (K >> 8);
    ncpdl::launch(k_layout_decode<__nv_bfloat16>, dim3((unsigned)((n + 7) / 8)), dim3(256), 0, st, src, n, (int)K, out);
}
void launch_layout_decode_h(const uint8_t* src, int64_t N, int64_t K, __half* out, cudaStream_t st) {
    const int64_t n = N * (K >> 8);
    ncpdl::launch(k_layout_decode<__half>, dim3((unsigned)((n + 7) / 8)), dim3(256), 0, st, src, n, (int)K, out);
}

void launch_quant(const Act& x, int M, int K, const Quant& to, cudaStream_t st) {
    XArgs a = xargs(x, K);
    a.q = to.q;
    a.s = to.s;
    go_quant(a, M, st);
}
void launch_lin(const Mat& w, const Act& x, int M, __nv_bfloat16* y, cudaStream_t st) {
    YArgs o;
    o.y = y;
    o.ld = w.N;
    lin(w, x, M, o, st);
}
void launch_lin(const Mat& w, const Act& x, int M, float* y, cudaStream_t st) {
    YArgs o;
    o.y = y;
    o.ld = w.N;
    o.kind = Y_F32;
    lin(w, x, M, o, st);
}
void launch_lin_residual(const Mat& w, const Act& x, int M, const Residual& r, cudaStream_t st) {
    YArgs o;
    o.y = r.streams;
    o.ld = w.N;
    o.kind = Y_RESIDUAL;
    o.wp = r.wp;
    o.rp = r.rp;
    o.extra = r.extra;
    lin(w, x, M, o, st);
}
void launch_lin_many(const Mat* w, __nv_bfloat16* const* y, const int* ld, int n, const Act& x, int M, cudaStream_t st) {
    if (n < 1 || n > MANY_MAX || M < 1 || M > 8 || w[0].K > OWN_K) { std::fprintf(stderr, "[c2] trunk product of %d matrices, %d rows, K %d\n", n, M, w[0].K); std::abort(); }
    Parts g;
    g.n = n;
    for (int i = 0; i < n; ++i) {
        const int l = w[i].layout;
        if (w[i].K != w[0].K || (l != DC_Q5_K && l != DC_Q4_K && l != L_Q6_K && l != DC_Q6_K && l != DC_Q8_0)) { std::fprintf(stderr, "[c2] trunk product of several matrices: layout %d, K %d\n", l, w[i].K); std::abort(); }
        g.p[i] = Part{w[i].raw, y[i], ld[i], w[i].N, l, 0};
    }
    XArgs a = xargs(x, w[0].K);
    const bool r = x.rounded.q != nullptr;
    switch (M) {
        case 1: many_nc<1>(a, g, r, st); break;
        case 2: many_nc<2>(a, g, r, st); break;
        case 3: many_nc<3>(a, g, r, st); break;
        case 4: many_nc<4>(a, g, r, st); break;
        case 5: many_nc<5>(a, g, r, st); break;
        case 6: many_nc<6>(a, g, r, st); break;
        case 7: many_nc<7>(a, g, r, st); break;
        default: many_nc<8>(a, g, r, st); break;
    }
}
void launch_gdp_inputs(const Mat w[6], const __nv_bfloat16* x, int M, __nv_bfloat16* dst, cudaStream_t st) {
    int total = 0, ld[6];
    __nv_bfloat16* y[6];
    for (int i = 0; i < 6; ++i) { y[i] = dst + total; total += w[i].N; }
    for (int& v : ld) v = total;
    launch_lin_many(w, y, ld, 6, Act(x), M, st);
}
void trunk_scratch(cudaStream_t st) { (void)slot_for(st); }
#endif  // NCX_C2_SWEEP

}  // namespace ncx::c2

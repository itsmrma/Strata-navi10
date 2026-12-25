// ncx_c2_experts_pp.cu - the experts held by the card while Contour C2-Lite reads, 16 tokens per pass and more (see ncx_c2_experts_pp.hpp).
//
// One launch = one block per SM that stays until the work list is empty.  A task is one expert and up to 64 of its tokens; the block takes
// parts of tasks from a counter on the card, its warps take groups of 32 rows from a counter in shared memory and never wait for one another.
//  - Weights: neighbouring lanes read the pieces of one row, past the L1 (a lane per row makes 32 requests of each load).
//  - Decoding: a superblock of 32 rows is put in order once in shared memory, then a lane decodes 8 weights of 4 rows by table and PRMT, for
//    the 64 tokens at once.
//  - Products: m16n8k32, the sums stay in registers.
//  - Activations are read through the L1, in the order the products use them: the block keeps to 64 KB of shared memory to leave it the rest.
#include "ncx_c2_experts_pp.hpp"

#if defined(STRATA_USE_HIP)
namespace ncx::c2 {
bool xpp_on() { return false; }
bool xpp_supported(int, int) { return false; }
size_t xpp_prep_bytes(int) { return 0; }
XppPrep xpp_prep_at(void*, int, int) { return XppPrep{}; }
XppPrep xpp_turn_at(int8_t*, int, int, int) { return XppPrep{}; }
int xpp_turns(int, size_t) { return 0; }
void launch_xpp_prep(const XppPrep&, const int*, const int*, const __nv_bfloat16*, cudaStream_t) {}
void launch_xpp_sort(const XppPrep&, const int*, const int*, cudaStream_t) {}
void launch_xpp_latents(const XppPrep&, const int*, const __nv_bfloat16*, cudaStream_t) {}
void launch_xpp_pairs(const XppPrep&, const ExpDesc*, float, int8_t*, float*, cudaStream_t) {}
void xpp_check_arithmetic(float, unsigned long long bad[2]) { bad[0] = bad[1] = 0; }
void launch_xpp_experts(const ExpDesc*, const int*, const int*, int, int, float, ExpertScratch&, cudaStream_t) {}
}  // namespace ncx::c2
#else
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "nc_pdl.cuh"
#include "ncx_iq_codec.cuh"

namespace ncx::c2 {
namespace {

constexpr int LAT = 768, HID = 4096, NEXP = 512;
constexpr int NW = 12;                 // warps of a block (12: 168 registers each, which is what 64 sums and the loads under way need)
constexpr int NT = 8, TOK = 8 * NT;    // tokens of a task
constexpr int S1 = 1024, S2 = 5120;    // bytes per token of the activations laid out for the first and the second matrix
constexpr int PART1 = 32, UNIT1 = 4;   // first matrix: 128 groups of 32 rows, 4 units per task
constexpr int PART2 = 12, UNIT2 = 2;   // second matrix: 24 groups, 2 units
constexpr uint32_t DOT0 = 0x4B400000u; // an accumulator that starts here is, read as a float, 12582912 + the sum

template <class T> __device__ __forceinline__ T& ref(uint8_t* p) { return *reinterpret_cast<T*>(p); }
template <class T> __device__ __forceinline__ const T& ref(const uint8_t* p) { return *reinterpret_cast<const T*>(p); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { return __funnelshift_r(x, x, n); }

// ---- arithmetic: the operations of the former kernels without those that cannot change the result ----

// relu(clamp * tanh(x / clamp))^2
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}
// The same for a clamp that is a power of two (inv = 1 / clamp): tanhf as the CUDA library has it, for a positive argument
__device__ __forceinline__ float act_fast(float x, float clamp_scale, float inv) {
    const float v = fmaxf(x, 0.f) * inv, p = v * v;
    float r = fmaf(p, __uint_as_float(0x3C80F082u), __uint_as_float(0xBD563CAEu));
    r = fmaf(r, p, __uint_as_float(0x3E085941u));
    r = fmaf(r, p, __uint_as_float(0xBEAAA9EDu)) * p;
    r = fmaf(r, v, v);
    float e, q;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * __uint_as_float(0x4038AA3Bu)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(e + 1.0f));
    if (v >= 0.6f) r = fmaf(q, -2.0f, 1.0f);
    const float c = clamp_scale * r;
    return __fmul_rn(c, c);
}
// 127 / x, correctly rounded for x between TINY and 1e6
constexpr float TINY = 1e-30f;
__device__ __forceinline__ float div127(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    const float q = 127.0f * r;
    return fmaf(fmaf(-q, x, 127.0f), r, q);
}

__global__ void k_check_arithmetic(float clamp_scale, unsigned long long* __restrict__ bad) {
    unsigned long long n0 = 0, n1 = 0;
    for (uint32_t i = 0; i < 1024; ++i) {
        const float x = __uint_as_float((blockIdx.x << 20) | (threadIdx.x << 10) | i);
        n0 += __float_as_uint(act_fast(x, clamp_scale, 1.0f / clamp_scale)) != __float_as_uint(act_relu2(x, clamp_scale));
        if (x >= TINY && x <= 1e6f) n1 += __float_as_uint(div127(x)) != __float_as_uint(127.0f / x);
    }
    if (n0) atomicAdd(bad, n0);
    if (n1) atomicAdd(bad + 1, n1);
}

// ---- tables of a block ----
struct Tables {
    uint32_t xxs[256];    // IQ2_XXS: 8 magnitudes of a code as 4-bit indices (0, 1, 2 = 8, 25, 43); bit 2 is left for the sign
    uint32_t xs[512];     // IQ2_XS, the same
    uint32_t s1[2048];    // IQ1_S: 8 values 0..2 in 4 bits
    uint32_t x3[256];     // IQ3_XXS: 4 magnitudes
    uint32_t sg4[128];    // signs as bit 2 of 8 indices
    uint2 pl[16];         // IQ2_XS: the 3 magnitudes times the scale, as 128 * high + low: low bytes, high bytes
};

__device__ __forceinline__ void fill_tables(Tables& t) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint64_t g = iqtab::iq2xxs_grid[i];
        uint32_t v = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v |= static_cast<uint32_t>((g >> (8 * j + 4)) & 3u) << (4 * j);
        t.xxs[i] = v;
        t.x3[i] = iqtab::iq3xxs_grid[i];
    }
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        const uint64_t g = iqtab::iq2xs_grid[i];
        uint32_t v = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v |= static_cast<uint32_t>((g >> (8 * j + 4)) & 3u) << (4 * j);
        t.xs[i] = v;
    }
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        // the grid holds weight j in the low half of byte j, weight j + 4 in the high half
        const uint32_t g = iqtab::iq1s_grid_gpu[i];
        uint32_t v = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) v |= (((g >> (8 * j)) & 3u) | (((g >> (8 * j + 4)) & 3u) << 16)) << (4 * j);
        t.s1[i] = v;
    }
    for (int i = threadIdx.x; i < 128; i += blockDim.x) {
        const uint64_t s = iqtab::ksigns64[i];
        uint32_t v = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v |= static_cast<uint32_t>((s >> (8 * j)) & 1u) << (4 * j + 2);
        t.sg4[i] = v;
    }
    if (threadIdx.x < 16) {
        const int sc = 2 * static_cast<int>(threadIdx.x) + 1, m[3] = {8, 25, 43};
        uint32_t lo = 0, hi = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int v = m[j] * sc, l = ((v + 64) & 127) - 64;  // -64..63 and never 0, the scale being odd
            lo |= static_cast<uint32_t>(l & 255) << (8 * j);
            hi |= static_cast<uint32_t>((v - l) >> 7) << (8 * j);
        }
        t.pl[threadIdx.x] = make_uint2(lo, hi);
    }
}

// ---- shared memory of a block ----
constexpr int SLOTS = 64;
struct Unit {
    const uint8_t* rows;   // first row; null: the list is at its end
    int code, rb;          // format, bytes per row
    int s0, cnt, grp;      // pairs, first group of 32 rows
    int rank;              // written last
};
struct Block {
    Tables t;
    uint4 dot0;
    int seq, pad[3];
    Unit unit[SLOTS];
    uint8_t st[NW][4096];    // of a warp: a superblock of 32 rows
};
static_assert(sizeof(Block) <= 64512, "more than 64 KB of shared memory takes the L1 away from the activations");

constexpr int raw_chunks(int code) { return (iq_sbb(code) + (iq_sbb(code) % 4 ? 14 : 12) + 15) / 16; }  // 16-byte pieces that hold a superblock

__device__ __forceinline__ uint4 load_l2(const uint8_t* p) {
    uint4 v;
    asm("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// Superblock s of the 32 rows that start at rows (16-byte aligned), as it is in the file: raw_chunks pieces per row, read row after row
template <int CODE, int NSB>
__device__ __forceinline__ void fetch_sb(const uint8_t* __restrict__ rows, int s, int lane, uint8_t* st) {
    constexpr int SBB = iq_sbb(CODE), NC = raw_chunks(CODE);
    #pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int q = k * 32 + lane, r = q / NC, c = q % NC, o = r * (NSB * SBB) + s * SBB;
        // the last piece may lie past the end of the matrix
        const int cc = (CODE == DC_IQ2_XS && NC > 1) ? min(c, ((o & 15) + SBB - 1) >> 4) : c;
        ref<uint4>(st + q * 16) = load_l2(rows + ((o & ~15) + cc * 16));
    }
}
// The superblock of row lane out of those pieces: 32-bit words, the first one SKIP bytes (0 or 2) behind its start.  Returns the bytes skipped.
template <int CODE, int NSB, int SKIP, int N>
__device__ __forceinline__ uint32_t row_words(const uint8_t* st, int s, int lane, uint32_t (&d)[N]) {
    constexpr int SBB = iq_sbb(CODE), NC = raw_chunks(CODE), NA = N + (SKIP ? 1 : 0);
    const int m = lane * (NSB * SBB) + s * SBB;
    uint32_t a[4 * NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const uint4 v = ref<uint4>(st + (lane * NC + c) * 16);
        a[4 * c] = v.x;
        a[4 * c + 1] = v.y;
        a[4 * c + 2] = v.z;
        a[4 * c + 3] = v.w;
    }
    const bool m8 = m & 8, m4 = m & 4;
    #pragma unroll
    for (int i = 0; i < NA + 1; ++i) if (i + 2 < 4 * NC) a[i] = m8 ? a[i + 2] : a[i];
    #pragma unroll
    for (int i = 0; i < NA; ++i) a[i] = m4 ? a[i + 1] : a[i];
    if constexpr (SKIP) {
        const uint32_t sh = (m & 2) ? 32u : 16u;
        #pragma unroll
        for (int i = 0; i < N; ++i) d[i] = __funnelshift_rc(a[i], a[i + 1], sh);
        return (m & 2) ? a[0] >> 16 : a[0] & 0xFFFFu;
    } else {
        #pragma unroll
        for (int i = 0; i < N; ++i) d[i] = a[i];
        return 0u;
    }
}
__device__ __forceinline__ float half_plus(uint32_t k) { return __uint_as_float(0x4B000000u | k) - 8388607.5f; }  // k + 0.5 for a small k

// Superblock s of the 32 rows into st, in the order decode reads it.  [ib][row] everywhere: a lane takes 4 consecutive rows at once.
template <int CODE, int NSB>
__device__ __forceinline__ void stage_sb(const uint8_t* __restrict__ rows, int s, int lane, uint8_t* st) {
    fetch_sb<CODE, NSB>(rows, s, lane, st);
    __syncwarp();
    if constexpr (CODE == DC_IQ2_XXS) {
        uint32_t d[16];  // 8 times {4 codes, signs and scale}
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.25f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            ref<float>(st + 2048 + ib * 128 + lane * 4) = q * half_plus(d[2 * ib + 1] >> 28);
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        uint32_t d[24];  // 8 times 8 codes, then 8 times signs and scale
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.5f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            ref<uint32_t>(st + 2048 + ib * 128 + lane * 4) = d[16 + ib];
            ref<float>(st + 3072 + ib * 128 + lane * 4) = q * half_plus(d[16 + ib] >> 28);
        }
    } else if constexpr (CODE == DC_IQ1_S) {
        uint32_t d[12];  // 8 times 4 codes, then 8 times 16 bits: 4 x 3 high bits of the codes, scale, offset
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.25f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t h = __byte_perm(d[8 + ib / 2], 0u, (ib & 1) ? 0x3232u : 0x1010u);  // twice: bit 31 is the offset too
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[ib], h);
            ref<float>(st + 2048 + ib * 128 + lane * 4) = q * half_plus((h >> 12) & 7u);
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        uint32_t d[18];  // 8 times 4 x 16 bits: code, signs; then 8 bytes: 2 scales each
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.125f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            st[2048 + ib * 32 + lane] = static_cast<uint8_t>(d[16 + ib / 4] >> (8 * (ib & 3)));
        }
        ref<float>(st + 2304 + lane * 4) = q;
    } else {
        uint32_t d[21];  // Q2_K: 16 bytes: scale and minimum of 16 weights; 2 times 32 bytes: 4 x 32 codes of 2 bits; the two scales
        row_words<CODE, NSB, 0>(st, s, lane, d);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 4; ++k) ref<uint4>(st + (k >> 1) * 1024 + lane * 32 + (k & 1) * 16) = make_uint4(d[4 + 4 * k], d[5 + 4 * k], d[6 + 4 * k], d[7 + 4 * k]);
        #pragma unroll
        for (int k = 0; k < 16; ++k) st[2048 + k * 32 + lane] = static_cast<uint8_t>(d[k / 4] >> (8 * (k & 3)));
        ref<float2>(st + 2560 + lane * 8) = make_float2(iq_fp16(static_cast<uint16_t>(d[20])), -iq_fp16(static_cast<uint16_t>(d[20] >> 16)));
    }
    __syncwarp();
}

// Of a lane: rows 4 g to 4 g + 3 of the group, weights 8 tig to 8 tig + 7 of each 32
struct Lane {
    int g, tig;
    uint32_t r8, r7, r3;   // rotations that bring its byte, its 7 bits, its 3 bits to where a table index in bytes has them
};
__device__ __forceinline__ Lane lane_of(int lane) {
    const int t = lane & 3;
    return {lane >> 2, t, static_cast<uint32_t>(8 * t - 2) & 31u, static_cast<uint32_t>(7 * t - 2) & 31u, static_cast<uint32_t>(3 * t - 10) & 31u};
}
template <class T> __device__ __forceinline__ T look(const T* t, uint32_t bytes) { return *reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(t) + bytes); }

// The weights of a lane, for one group of 32
struct Dec {
    uint32_t w[4][2];
    uint32_t h[4][2];   // IQ2_XS: the high plane.  Q2_K: [][0] = 4 times the minimum of the 16 weights
    float s[4];
    float f[4];         // Q2_K: minus the scale of the minimums
};

template <int CODE>
__device__ __forceinline__ void decode(const Tables& t, const uint8_t* st, int ib, const Lane& L, Dec& d) {
    if constexpr (CODE == DC_IQ2_XXS || CODE == DC_IQ1_S) {
        const uint8_t* q = st + ib * 256 + L.g * 32;
        const uint4 a = ref<uint4>(q), b = ref<uint4>(q + 16);
        const uint32_t c[4] = {a.x, a.z, b.x, b.z}, x[4] = {a.y, a.w, b.y, b.w};
        const float4 s = ref<float4>(st + 2048 + ib * 128 + L.g * 16);
        d.s[0] = s.x;
        d.s[1] = s.y;
        d.s[2] = s.z;
        d.s[3] = s.w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (CODE == DC_IQ2_XXS) {
                const uint32_t n = look(t.xxs, rotr(c[j], L.r8) & 0x3FCu) | look(t.sg4, rotr(x[j], L.r7) & 0x1FCu);
                d.w[j][0] = __byte_perm(0x002B1908u, 0x00D5E7F8u, n);  // 8, 25, 43 and their opposites
                d.w[j][1] = __byte_perm(0x002B1908u, 0x00D5E7F8u, n >> 16);
            } else {
                // 8 * code - 7, or - 9 when the offset is on
                const uint32_t n = look(t.s1, (rotr(c[j], L.r8) & 0x3FCu) | (rotr(x[j], L.r3) & 0x1C00u)) | (static_cast<uint32_t>(static_cast<int>(x[j]) >> 31) & 0x44444444u);
                d.w[j][0] = __byte_perm(0x000901F9u, 0x0007FFF7u, n);
                d.w[j][1] = __byte_perm(0x000901F9u, 0x0007FFF7u, n >> 16);
            }
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const uint4 x = ref<uint4>(st + 2048 + ib * 128 + L.g * 16);
        const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
        const float4 s = ref<float4>(st + 3072 + ib * 128 + L.g * 16);
        d.s[0] = s.x;
        d.s[1] = s.y;
        d.s[2] = s.z;
        d.s[3] = s.w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t i = ref<uint16_t>(st + ib * 256 + (4 * L.g + j) * 8 + L.tig * 2);
            const uint32_t m0 = look(t.x3, (i << 2) & 0x3FCu), m1 = look(t.x3, (i >> 6) & 0x3FCu);
            const uint32_t n = look(t.sg4, rotr(xs[j], L.r7) & 0x1FCu) | 0x32103210u;
            // no byte is zero: the opposite of the four of them is one subtraction
            d.w[j][0] = __byte_perm(m0, 0x01010100u - m0, n);
            d.w[j][1] = __byte_perm(m1, 0x01010100u - m1, n >> 16);
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        const uint32_t k = ref<uint32_t>(st + 2048 + ib * 32 + L.g * 4);  // 2 scales of the 4 rows
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ref<uint16_t>(st + ib * 256 + (4 * L.g + j) * 8 + L.tig * 2);
            const uint32_t n = look(t.xs, (q << 2) & 0x7FCu) | look(t.sg4, (q >> 7) & 0x1FCu), n1 = n >> 16;
            const uint2 v = look(t.pl, rotr(k, static_cast<uint32_t>(8 * j + 4 * (L.tig >> 1) - 3) & 31u) & 0x78u);
            const uint32_t lo = 0x01010100u - v.x, hi = (0x80808080u - v.y) ^ 0x80808080u;  // opposites: a low byte is never zero, a high one may be
            d.w[j][0] = __byte_perm(v.x, lo, n);
            d.w[j][1] = __byte_perm(v.x, lo, n1);
            d.h[j][0] = __byte_perm(v.y, hi, n);
            d.h[j][1] = __byte_perm(v.y, hi, n1);
        }
    } else {
        const uint32_t k = ref<uint32_t>(st + 2048 + (2 * ib + (L.tig >> 1)) * 32 + L.g * 4);
        const int sh = 2 * (ib & 3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 q = ref<uint2>(st + (ib >> 2) * 1024 + (4 * L.g + j) * 32 + L.tig * 8);
            const uint32_t c = k >> (8 * j);
            d.w[j][0] = ((q.x >> sh) & 0x03030303u) * (c & 15u);
            d.w[j][1] = ((q.y >> sh) & 0x03030303u) * (c & 15u);
            d.h[j][0] = ((c >> 4) & 15u) * 0x01010101u;
        }
    }
}

__device__ __forceinline__ void mma(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b, const uint32_t (&k)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(k[0]), "r"(k[1]), "r"(k[2]), "r"(k[3]));
}
__device__ __forceinline__ float sum_f32(uint32_t v) { return __uint_as_float(v) - 12582912.0f; }

// Activations of a task as a lane reads them.  Per group of 8 tokens and per 32 columns: 32 bytes of each token side by side, and in a
// second area one float per token.  The last group of a task holds w tokens only.
// Offsets of 32 bits from the start of the buffer: an address in a register takes two.
struct Act {
    uint32_t pf, df;   // the first group: bytes, scales
    uint32_t pl, dl;   // the last one
    uint32_t sp, sd;   // bytes from 32 columns to the next in the last group
};
template <int K, int S>
__device__ __forceinline__ Act act_at(int s0, int cnt, int lane) {
    const int g = lane >> 2, tig = lane & 3, n = (cnt + 7) / 8 - 1, w = cnt - 8 * n, ww = (w + 1) & ~1;
    Act a;
    uint32_t b = static_cast<uint32_t>(s0) * S;
    a.pf = b + lane * 8;
    a.df = b + 8 * K + tig * 8;
    b += static_cast<uint32_t>(n) * (8 * S);
    a.pl = b + min(g, w - 1) * 32 + tig * 8;
    a.dl = b + w * K + min(tig, (ww >> 1) - 1) * 8;
    a.sp = 32 * w;
    a.sd = 4 * ww;
    return a;
}

// The unit of rank k, once it is known. Unit k + 64 takes its place only when the other warps have done about 64 units (700 groups or more): the warps of an SM all go forward, the oldest first
__device__ __forceinline__ Unit unit_at(const Block& b, int k) {
    const volatile Unit& u = b.unit[k & (SLOTS - 1)];
    while (u.rank != k) {}
    __threadfence_block();
    Unit r;
    r.rows = u.rows; r.code = u.code; r.rb = u.rb; r.s0 = u.s0; r.cnt = u.cnt; r.grp = u.grp; r.rank = k;
    return r;
}

// 32 rows x (at most) 64 tokens.  acc[n][2 j + i]: token 8 n + 2 tig + i, row 4 g + j
template <int CODE, int NSB, int S, int NTL>
__device__ __forceinline__ void mul32(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ act, Act a, const Tables& t, uint8_t* st, int lane, const uint32_t (&k0)[4], float (&acc)[NT][8]) {
    const Lane L = lane_of(lane);
    #pragma unroll 1
    for (int s = 0; s < NSB; ++s) {
        stage_sb<CODE, NSB>(rows, s, lane, st);
        Dec d;
        if constexpr (CODE == DC_IQ2_XS) {
            const float4 v = ref<float4>(st + 2304 + L.g * 16);
            d.s[0] = v.x;
            d.s[1] = v.y;
            d.s[2] = v.z;
            d.s[3] = v.w;
        } else if constexpr (CODE == DC_Q2_K) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = ref<float2>(st + 2560 + (4 * L.g + j) * 8);
                d.s[j] = v.x;
                d.f[j] = v.y;
            }
        }
        #pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            decode<CODE>(t, st, ib, L, d);
            #pragma unroll
            for (int n = 0; n < NTL; ++n) {
                const bool last = n == NTL - 1;
                const uint2 v = ref<uint2>(act + static_cast<size_t>(last ? a.pl : a.pf) + (last ? 0 : n * (8 * S)));
                const float2 x = ref<float2>(act + static_cast<size_t>(last ? a.dl : a.df) + (last ? 0 : n * (8 * S)));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t c[4];
                    mma(c, d.w[2 * h][0], d.w[2 * h + 1][0], d.w[2 * h][1], d.w[2 * h + 1][1], v, k0);
                    if constexpr (CODE == DC_IQ2_XS) {
                        uint32_t e[4];
                        mma(e, d.h[2 * h][0], d.h[2 * h + 1][0], d.h[2 * h][1], d.h[2 * h + 1][1], v, k0);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {  // the whole sum may pass the 2^22 that DOT0 holds (32 * 43 * 31 * 127 = 5.4 M); each plane does not, and FP32 holds their sum exactly
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.s[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), fmaf(128.0f, sum_f32(e[i]), sum_f32(c[i])), y);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.s[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), sum_f32(c[i]), y);
                        }
                    }
                    if constexpr (CODE == DC_Q2_K) {
                        uint32_t e[4];
                        mma(e, d.h[2 * h][0], d.h[2 * h + 1][0], d.h[2 * h][0], d.h[2 * h + 1][0], v, k0);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.f[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), sum_f32(e[i]), y);
                        }
                    }
                }
            }
            a.pf += 256;
            a.df += 32;
            a.pl += a.sp;
            a.dl += a.sd;
        }
    }
}

template <int CODE, int NSB, int S>
__device__ __forceinline__ void mul32_n(int ntl, const uint8_t* __restrict__ rows, const uint8_t* __restrict__ act, const Act& a, const Tables& t, uint8_t* st, int lane, const uint32_t (&k0)[4], float (&acc)[NT][8]) {
    switch (ntl) {
        case 1: mul32<CODE, NSB, S, 1>(rows, act, a, t, st, lane, k0, acc); break;
        case 2: mul32<CODE, NSB, S, 2>(rows, act, a, t, st, lane, k0, acc); break;
        case 3: mul32<CODE, NSB, S, 3>(rows, act, a, t, st, lane, k0, acc); break;
        case 4: mul32<CODE, NSB, S, 4>(rows, act, a, t, st, lane, k0, acc); break;
        case 5: mul32<CODE, NSB, S, 5>(rows, act, a, t, st, lane, k0, acc); break;
        case 6: mul32<CODE, NSB, S, 6>(rows, act, a, t, st, lane, k0, acc); break;
        case 7: mul32<CODE, NSB, S, 7>(rows, act, a, t, st, lane, k0, acc); break;
        default: mul32<CODE, NSB, S, 8>(rows, act, a, t, st, lane, k0, acc); break;
    }
}

__host__ __device__ __forceinline__ bool code_ok(int c) {
    return c == DC_IQ2_XXS || c == DC_IQ2_XS || c == DC_IQ3_XXS || c == DC_IQ1_S || c == DC_Q2_K;
}

template <int NSB, int S>
__device__ __forceinline__ void mul32_code(int code, int ntl, const uint8_t* __restrict__ rows, const uint8_t* __restrict__ act, const Act& a, const Tables& t, uint8_t* st, int lane, const uint32_t (&k0)[4],
                                           float (&acc)[NT][8]) {
    switch (code) {
        case DC_IQ2_XXS: mul32_n<DC_IQ2_XXS, NSB, S>(ntl, rows, act, a, t, st, lane, k0, acc); break;
        case DC_IQ2_XS: mul32_n<DC_IQ2_XS, NSB, S>(ntl, rows, act, a, t, st, lane, k0, acc); break;
        case DC_IQ3_XXS: mul32_n<DC_IQ3_XXS, NSB, S>(ntl, rows, act, a, t, st, lane, k0, acc); break;
        case DC_IQ1_S: mul32_n<DC_IQ1_S, NSB, S>(ntl, rows, act, a, t, st, lane, k0, acc); break;
        case DC_Q2_K: mul32_n<DC_Q2_K, NSB, S>(ntl, rows, act, a, t, st, lane, k0, acc); break;
        default: break;
    }
}

// ---- rounding of 32 values to int8: the arithmetic of iq_quant32_warp, without the sum ----
__device__ __forceinline__ uint32_t round4(const float (&v)[4], float inv) {
    uint32_t qw = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        qw |= static_cast<uint32_t>(q & 0xFF) << (8 * i);
    }
    return qw;
}
// the 32 values are in 8 lanes that follow one another, any sign
__device__ __forceinline__ float quant32(const float (&v)[4], uint32_t& qw) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    qw = round4(v, am > 0.f ? 127.0f / am : 0.f);
    return am > 0.f ? am * (1.0f / 127.0f) : 0.f;
}
// the 32 values are in the 8 lanes that have the same tig, none is negative
__device__ __forceinline__ float quant32_pos(const float (&v)[4], uint32_t& qw) {
    float am = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    #pragma unroll
    for (int o = 16; o > 2; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (am >= TINY) {
        // at most 127 without a test; adding 12582912 rounds to the nearest, halves to even, and leaves the integer in the low bits
        const float inv = div127(am);
        uint32_t f[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = __float_as_uint(__fadd_rn(__fmul_rn(v[i], inv), 12582912.0f));
        qw = __byte_perm(__byte_perm(f[0], f[1], 0x0040u), __byte_perm(f[2], f[3], 0x0040u), 0x5410u);
    } else qw = round4(v, am > 0.f ? 127.0f / am : 0.f);
    return am * (1.0f / 127.0f);
}

struct Task { int e, s0, cnt, pad; };

// First matrix (W1): latents -> activation -> int8 for the second one.  Second matrix: -> y
template <bool W1>
__global__ void __launch_bounds__(NW * 32, 1) k_mul(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const Task* __restrict__ tasks, int* __restrict__ cntr,
                                                    const uint8_t* __restrict__ act, float clamp_scale, uint8_t* __restrict__ out, float* __restrict__ y) {
    constexpr int PART = W1 ? PART1 : PART2, UNIT = W1 ? UNIT1 : UNIT2, CTR = W1 ? 1 : 2, AHEAD = PART > NW ? PART - NW : 0;
    extern __shared__ __align__(256) uint8_t smem[];
    Block& b = *reinterpret_cast<Block*>(smem);
    fill_tables(b.t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    if (tid < SLOTS) b.unit[tid].rank = -1;
    if (tid == 0) {
        b.seq = 0;
        b.dot0 = make_uint4(DOT0, DOT0, DOT0, DOT0);
    }
    ncpdl::wait();
    const int nu = cntr[0] * UNIT;
    auto fetch = [&](int k) {
        const int u = atomicAdd(cntr + CTR, 1);
        Unit& x = b.unit[k & (SLOTS - 1)];
        x.rows = nullptr;
        if (u < nu) {
            const Task tk = tasks[u / UNIT];
            const ExpDesc ed = tab[tk.e];
            const int c = W1 ? ed.c1 : ed.c2, rb = (W1 ? 3 : 16) * iq_sbb(c), grp = (u % UNIT) * PART;
            x.rows = ed.base + (W1 ? 0 : ed.w2off) + static_cast<size_t>(grp) * (32 * rb);
            x.code = code_ok(ed.c1) && code_ok(ed.c2) ? c : -1;
            x.rb = rb;
            x.s0 = tk.s0;
            x.cnt = tk.cnt;
            x.grp = grp;
        }
        __threadfence_block();
        *const_cast<volatile int*>(&x.rank) = k;
    };
    __syncthreads();
    if (tid == 0) fetch(0);
    uint8_t* st = b.st[warp];
    const uint4 k4 = b.dot0;
    const uint32_t k0[4] = {k4.x, k4.y, k4.z, k4.w};
    [[maybe_unused]] const float inv_clamp = 1.0f / clamp_scale;
    while (true) {
        int q = lane == 0 ? atomicAdd(&b.seq, 1) : 0;
        q = __shfl_sync(0xffffffffu, q, 0);
        const int k = q / PART, rg = q - k * PART;
        const Unit u = unit_at(b, k);
        // after its own unit is known: the units of a block must come in order, the first one past the end stops it
        if (!u.rows) break;
        if (rg == AHEAD && lane == 0) fetch(k + 1);
        const uint8_t* rows = u.rows + static_cast<size_t>(rg) * (32 * u.rb);
        const int grp = u.grp + rg, ntl = (u.cnt + 7) >> 3;
        float acc[NT][8];
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[n][j] = 0.f;
        if constexpr (W1) {
            mul32_code<3, S1>(u.code, ntl, rows, act, act_at<LAT, S1>(u.s0, u.cnt, lane), b.t, st, lane, k0, acc);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n >= ntl) break;
                const int w = n == ntl - 1 ? u.cnt - 8 * n : 8;
                uint8_t* o = out + static_cast<size_t>(u.s0 + 8 * n) * S2;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float r[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) r[j] = act_fast(acc[n][2 * j + i], clamp_scale, inv_clamp);
                    uint32_t qw;
                    const float d = quant32_pos(r, qw);
                    const int tok = 2 * tig + i;
                    if (tok < w) {
                        ref<uint32_t>(o + grp * 32 * w + tok * 32 + g * 4) = qw;
                        if (g == 0) ref<float>(o + HID * w + grp * 4 * ((w + 1) & ~1) + tok * 4) = d;
                    }
                }
            }
        } else {
            if (u.code >= 0) mul32_code<16, S2>(u.code, ntl, rows, act, act_at<HID, S2>(u.s0, u.cnt, lane), b.t, st, lane, k0, acc);
            else  // never half computed: a format that is not known here must be seen
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[n][j] = __uint_as_float(0x7FC00000u);
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int tok = 8 * n + 2 * tig + i;
                    if (tok < u.cnt)
                        *reinterpret_cast<float4*>(y + static_cast<size_t>(order[u.s0 + tok]) * LAT + grp * 32 + g * 4) = make_float4(acc[n][i], acc[n][2 + i], acc[n][4 + i], acc[n][6 + i]);
                }
        }
        __syncwarp();
    }
}

// ---- sort of the pairs by expert, the order of the caller kept inside an expert ----
constexpr int SCH = 1024;  // pairs per block

__device__ __forceinline__ void sort_masks(uint32_t (*m)[SCH / 32], const int* __restrict__ ids, const int* __restrict__ pl, int np, int& i, int& p, int& e) {
    uint32_t* z = m[0];
    for (int k = threadIdx.x; k < NEXP * SCH / 32; k += SCH) z[k] = 0u;
    __syncthreads();
    i = blockIdx.x * SCH + threadIdx.x;
    p = e = -1;
    if (i < np) {
        p = pl ? pl[i] : i;
        e = ids[p];
        atomicOr(&m[e][threadIdx.x >> 5], 1u << (threadIdx.x & 31));
    }
    __syncthreads();
}

__global__ void __launch_bounds__(SCH) k_sort_count(const int* __restrict__ ids, const int* __restrict__ pl, int np, int nch, int* __restrict__ hist) {
    extern __shared__ uint32_t sm[];
    uint32_t (*m)[SCH / 32] = reinterpret_cast<uint32_t (*)[SCH / 32]>(sm);
    ncpdl::wait();
    int i, p, e;
    sort_masks(m, ids, pl, np, i, p, e);
    if (threadIdx.x < NEXP) {
        int c = 0;
        #pragma unroll 4
        for (int w = 0; w < SCH / 32; ++w) c += __popc(m[threadIdx.x][w]);
        hist[threadIdx.x * nch + blockIdx.x] = c;
    }
}

// one value per thread of the block: sum of those of the threads before
__device__ __forceinline__ int block_scan(int v, int* sh) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += t;
    }
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    int b = 0;
    for (int w = 0; w < warp; ++w) b += sh[w];
    return b + x - v;
}

__global__ void __launch_bounds__(NEXP) k_sort_scan(int nch, int* __restrict__ hist, int* __restrict__ start) {
    __shared__ int sh[NEXP / 32];
    ncpdl::wait();
    int* h = hist + threadIdx.x * nch;
    int c = 0;
    for (int k = 0; k < nch; ++k) c += h[k];
    int s = block_scan(c, sh);
    start[threadIdx.x] = s;
    if (threadIdx.x == NEXP - 1) start[NEXP] = s + c;
    for (int k = 0; k < nch; ++k) {
        const int v = h[k];
        h[k] = s;
        s += v;
    }
}

__global__ void __launch_bounds__(SCH) k_sort_scatter(const int* __restrict__ ids, const int* __restrict__ pl, int np, int nch, const int* __restrict__ hist, int* __restrict__ order) {
    extern __shared__ uint32_t sm[];
    uint32_t (*m)[SCH / 32] = reinterpret_cast<uint32_t (*)[SCH / 32]>(sm);
    ncpdl::wait();
    int i, p, e;
    sort_masks(m, ids, pl, np, i, p, e);
    if (p >= 0) {
        const int w = threadIdx.x >> 5;
        int r = hist[e * nch + blockIdx.x] + __popc(m[e][w] & ((1u << (threadIdx.x & 31)) - 1u));
        for (int k = 0; k < w; ++k) r += __popc(m[e][k]);
        order[r] = p;
    }
}

// Latents of the pairs, in the order of the sort, rounded to int8 and laid out for the first matrix
constexpr int LW = 8;
__global__ void __launch_bounds__(LW * 32) k_latents(const int* __restrict__ ids, const __nv_bfloat16* __restrict__ z, int np, int K10, const int* __restrict__ order, const int* __restrict__ start,
                                                     uint8_t* __restrict__ lat) {
    const int lane = threadIdx.x & 31, pos = blockIdx.x * LW + (threadIdx.x >> 5);
    if (pos >= np) return;
    ncpdl::wait();
    const int p = order[pos], e = ids[p], s = start[e], rel = pos - s, n = rel >> 3, t = rel & 7;
    const int w = min(8, start[e + 1] - s - 8 * n), ww = (w + 1) & ~1;
    const __nv_bfloat16* zr = z + static_cast<size_t>(p / K10) * LAT;
    uint8_t* o = lat + static_cast<size_t>(s + 8 * n) * S1;
    #pragma unroll 1
    for (int r = 0; r < LAT / 128; ++r) {
        const uint2 x = *reinterpret_cast<const uint2*>(zr + r * 128 + lane * 4);
        const float v[4] = {__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xFFFF0000u), __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xFFFF0000u)};
        uint32_t qw;
        const float d = quant32(v, qw);
        const int kb = r * 4 + (lane >> 3);
        *reinterpret_cast<uint32_t*>(o + (kb * w + t) * 32 + (lane & 7) * 4) = qw;
        if ((lane & 7) == 0) *reinterpret_cast<float*>(o + LAT * w + (kb * ww + t) * 4) = d;
    }
}

// Work list of a group of experts: those of tab that are on the card, 64 tokens per task
__global__ void __launch_bounds__(NEXP) k_tasks(const ExpDesc* __restrict__ tab, const int* __restrict__ start, Task* __restrict__ tasks, int* __restrict__ cntr) {
    __shared__ int sh[NEXP / 32];
    ncpdl::wait();
    const int e = threadIdx.x, s = start[e], n = start[e + 1] - s;
    const int nt = tab[e].base != nullptr ? (n + TOK - 1) / TOK : 0;
    const int at = block_scan(nt, sh);
    for (int i = 0; i < nt; ++i) tasks[at + i] = Task{e, s + i * TOK, min(TOK, n - i * TOK), 0};
    if (e == NEXP - 1) {
        cntr[0] = at + nt;
        cntr[1] = 0;
        cntr[2] = 0;
    }
}

int sm_count() {
    static int n[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!n[dev]) cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev);
    return n[dev];
}

void set_attributes() {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (done[dev]) return;
    done[dev] = true;
    const int sm = (int)sizeof(Block);
    cudaFuncSetAttribute(k_mul<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(k_mul<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    cudaFuncSetAttribute(k_sort_count, cudaFuncAttributeMaxDynamicSharedMemorySize, NEXP * SCH / 8);
    cudaFuncSetAttribute(k_sort_scatter, cudaFuncAttributeMaxDynamicSharedMemorySize, NEXP * SCH / 8);
}

// A launch that is refused leaves the values of the pass before in place: stop at once instead, also for one before this one that nobody looked at
template <typename... KArgs, typename... Args>
void run(const char* name, void (*kern)(KArgs...), int grid, int block, size_t smem, cudaStream_t st, Args... args) {
    if (const cudaError_t before = cudaPeekAtLastError()) {
        std::fprintf(stderr, "[c2] experts, before %s: %s\n", name, cudaGetErrorString(before));
        std::exit(1);
    }
    ncpdl::launch(kern, dim3(grid), dim3(block), smem, st, args...);
    const cudaError_t e = cudaPeekAtLastError();
    if (e == cudaSuccess) return;
    cudaFuncAttributes f = {};
    cudaFuncGetAttributes(&f, kern);
    std::fprintf(stderr, "[c2] experts, %s (%d x %d, %zu bytes of shared memory): %s; at most %d threads and %d bytes, %d registers, %zu bytes of stack\n", name, grid, block, smem, cudaGetErrorString(e),
                 f.maxThreadsPerBlock, f.maxDynamicSharedSizeBytes, f.numRegs, f.localSizeBytes);
    std::exit(1);
}

inline size_t up256(size_t n) { return (n + 255) & ~static_cast<size_t>(255); }
inline int chunks(int np) { return (np + SCH - 1) / SCH; }

}  // namespace

bool xpp_on() {
    static const bool on = !std::getenv("NCX_C2_XPP") || std::atoi(std::getenv("NCX_C2_XPP")) != 0;
    return on;
}
bool xpp_supported(int c1, int c2) { return code_ok(c1) && code_ok(c2); }

size_t xpp_prep_bytes(int np) {
    return up256((size_t)np * 4) + up256((NEXP + 1) * 4) + up256((size_t)NEXP * chunks(np) * 4) + (size_t)np * S1 + up256((size_t)(np / TOK + NEXP) * sizeof(Task)) + 256;
}
XppPrep xpp_prep_at(void* mem, int np, int K10) {
    XppPrep p;
    uint8_t* m = static_cast<uint8_t*>(mem);
    p.np = np;
    p.K10 = K10;
    p.lat = m;                          m += (size_t)np * S1;
    p.order = reinterpret_cast<int*>(m); m += up256((size_t)np * 4);
    p.start = reinterpret_cast<int*>(m); m += up256((NEXP + 1) * 4);
    p.hist = reinterpret_cast<int*>(m);  m += up256((size_t)NEXP * chunks(np) * 4);
    p.tasks = reinterpret_cast<int*>(m); m += up256((size_t)(np / TOK + NEXP) * sizeof(Task));
    p.cnt = reinterpret_cast<int*>(m);
    return p;
}

XppPrep xpp_turn_at(int8_t* aq, int np, int K10, int k) {
    const uintptr_t a = (reinterpret_cast<uintptr_t>(aq) + (size_t)np * S2 + 255) & ~static_cast<uintptr_t>(255), m = a + (size_t)np * S1;
    const size_t one = xpp_prep_bytes(np) - (size_t)np * S1;
    XppPrep p = xpp_prep_at(reinterpret_cast<void*>(m + (size_t)k * one - (size_t)np * S1), np, K10);
    p.lat = reinterpret_cast<uint8_t*>(a);
    return p;
}

int xpp_turns(int np, size_t bytes) {
    const size_t one = xpp_prep_bytes(np) - (size_t)np * S1, fixed = (size_t)np * (S2 + S1) + 255;
    return bytes > fixed ? (int)std::min<size_t>((bytes - fixed) / one, 1024) : 0;
}

void launch_xpp_prep(const XppPrep& p, const int* d_ids, const int* d_pairs, const __nv_bfloat16* z, cudaStream_t st) {
    launch_xpp_sort(p, d_ids, d_pairs, st);
    launch_xpp_latents(p, d_ids, z, st);
}
void launch_xpp_sort(const XppPrep& p, const int* d_ids, const int* d_pairs, cudaStream_t st) {
    if (p.np <= 0) return;
    set_attributes();
    const int nch = chunks(p.np);
    run("count", k_sort_count, nch, SCH, NEXP * SCH / 8, st, d_ids, d_pairs, p.np, nch, p.hist);
    run("scan", k_sort_scan, 1, NEXP, 0, st, nch, p.hist, p.start);
    run("scatter", k_sort_scatter, nch, SCH, NEXP * SCH / 8, st, d_ids, d_pairs, p.np, nch, p.hist, p.order);
    if (g_probe) g_probe("x_sort");
}
void launch_xpp_latents(const XppPrep& p, const int* d_ids, const __nv_bfloat16* z, cudaStream_t st) {
    if (p.np <= 0) return;
    run("latents", k_latents, (p.np + LW - 1) / LW, LW * 32, 0, st, d_ids, z, p.np, p.K10, p.order, p.start, p.lat);
    if (g_probe) g_probe("x_lat");
}

void launch_xpp_pairs(const XppPrep& p, const ExpDesc* tab, float clamp_scale, int8_t* aq, float* y, cudaStream_t st) {
    if (p.np <= 0) return;
    set_attributes();
    Task* tasks = reinterpret_cast<Task*>(p.tasks);
    uint8_t* a = reinterpret_cast<uint8_t*>(aq);
    run("tasks", k_tasks, 1, NEXP, 0, st, tab, p.start, tasks, p.cnt);
    // x / clamp is taken as x * (1 / clamp) by the kernel: the same number for a power of two only
    int ex = 0;
    if (std::frexp(clamp_scale, &ex) != 0.5f) {
        std::fprintf(stderr, "[c2] experts: a clamp of %g is not a power of two\n", clamp_scale);
        std::exit(1);
    }
    run("first matrix", k_mul<true>, sm_count(), NW * 32, sizeof(Block), st, tab, p.order, tasks, p.cnt, p.lat, clamp_scale, a, nullptr);
    if (g_probe) g_probe("x_w1");
    run("second matrix", k_mul<false>, sm_count(), NW * 32, sizeof(Block), st, tab, p.order, tasks, p.cnt, a, clamp_scale, nullptr, y);
    if (g_probe) g_probe("x_w2");
}

void xpp_check_arithmetic(float clamp_scale, unsigned long long bad[2]) {
    unsigned long long* d = nullptr;
    cudaMalloc(&d, 16);
    cudaMemset(d, 0, 16);
    run("check", k_check_arithmetic, 4096, 1024, 0, 0, clamp_scale, d);
    cudaMemcpy(bad, d, 16, cudaMemcpyDeviceToHost);
    cudaFree(d);
}

void launch_xpp_experts(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale, ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0) return;
    // the activations take 5,120 of the 8,192 bytes per pair, the rest of the buffer holds what the sort and the latents need
    const uintptr_t m = (reinterpret_cast<uintptr_t>(sc.aq) + (size_t)np * S2 + 255) & ~static_cast<uintptr_t>(255);
    const XppPrep p = xpp_prep_at(reinterpret_cast<void*>(m), np, K10);
    launch_xpp_prep(p, d_ids, d_pairs, sc.z, st);
    launch_xpp_pairs(p, tab, clamp_scale, sc.aq, sc.y, st);
}

}  // namespace ncx::c2
#endif  // !STRATA_USE_HIP

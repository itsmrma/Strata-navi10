// ncx_cpu_expert_c2.cpp - AVX2 + FMA + F16C + BMI1 kernels of ncx_cpu_expert_c2.hpp (compiled with the AVX2 flags,
// runtime-dispatched).
//
// Each block of 256 weights is read in two passes. Pass 1 computes what sits at the end of a long dependency chain (32 sign
// bytes with their parity bit, 8 scales, masked indices), for a batch of blocks, into a small L1 buffer. Pass 2 does the
// products. In a single pass the products wait in the scheduler for the signs of their own block.
//
// Same integer sums per lane, same single fmadd per block in block order and same horizontal sum as ggml: the results
// are identical bit for bit (ncx_c2_test, part "cpu").
#include "ncx_cpu_expert_c2.hpp"

#include <immintrin.h>

#include <cstring>

#if defined(_MSC_VER)
#define C2_INLINE __forceinline
#define C2_NOINLINE __declspec(noinline)
#else
#define C2_INLINE inline __attribute__((always_inline))
#define C2_NOINLINE __attribute__((noinline))
#endif

namespace ncx::cpux {
namespace {

constexpr int DMAX = 64;       // blocks decoded per batch: 20 rows of W1 or 4 rows of W2

struct alignas(64) Dec {
    uint8_t sg[DMAX][32];      // sign bytes of the 32 groups of 8 weights (bit k set: weight k is negative)
    uint32_t sc[DMAX][8];      // odd scales, the same 16-bit value in both halves
    uint16_t id[DMAX][32];     // grid indices (IQ2_XS, IQ1_S)
};

C2_INLINE __m256i ld256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
C2_INLINE __m128i ld128(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
C2_INLINE __m128i ld64(const void* p) { return _mm_loadl_epi64(static_cast<const __m128i*>(p)); }
C2_INLINE void st256(void* p, __m256i v) { _mm256_store_si256(static_cast<__m256i*>(p), v); }
C2_INLINE __m128 half1(const uint8_t* p) { return _mm_cvtph_ps(ld64(p)); }  // reads 8 bytes, lane 0 is the value
C2_INLINE __m256i bcast128(const void* p) { return _mm256_broadcastsi128_si256(_mm_load_si128(static_cast<const __m128i*>(p))); }

// ---- horizontal sums: low half + high half, lanes 0+2 and 1+3, then their sum ----
C2_INLINE float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
C2_INLINE __m128 hsum8x4(const __m256* f) {  // the same for 4 rows
    __m128 a[4];
    for (int i = 0; i < 4; ++i) a[i] = _mm_add_ps(_mm256_castps256_ps128(f[i]), _mm256_extractf128_ps(f[i], 1));
    const __m128 u = _mm_add_ps(_mm_movelh_ps(a[0], a[1]), _mm_movehl_ps(a[1], a[0]));
    const __m128 v = _mm_add_ps(_mm_movelh_ps(a[2], a[3]), _mm_movehl_ps(a[3], a[2]));
    return _mm_add_ps(_mm_shuffle_ps(u, v, 0x88), _mm_shuffle_ps(u, v, 0xDD));
}

// ---- grids: 4 x 8 magnitudes, or 8 x 4 for IQ3_XXS ----
template <int CODE> const void* grid_of() {
    if constexpr (CODE == DC_IQ2_XXS) return iqtab::iq2xxs_grid;
    else if constexpr (CODE == DC_IQ2_XS) return iqtab::iq2xs_grid;
    else if constexpr (CODE == DC_IQ3_XXS) return iqtab::iq3xxs_grid;
    else return iqtab::iq1s_grid;
}
C2_INLINE __m256i grid4(const uint64_t* g, size_t a, size_t b, size_t c, size_t d) {
    const __m128 lo = _mm_loadh_pi(_mm_castsi128_ps(ld64(g + a)), reinterpret_cast<const __m64*>(g + b));
    const __m128 hi = _mm_loadh_pi(_mm_castsi128_ps(ld64(g + c)), reinterpret_cast<const __m64*>(g + d));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_castps_si128(lo)), _mm_castps_si128(hi), 1);
}

// Index loads are volatile: MSVC otherwise moves the eight look-ups of a block ahead of its products (they then wait in the
// scheduler), and turns the reload of a stored vector into vpextrw, twice the cost of a load.
#pragma pack(push, 1)
struct U16 { uint16_t v; };
struct U64 { uint64_t v; };
#pragma pack(pop)
C2_INLINE size_t rd16(const void* p) { return static_cast<const volatile U16*>(p)->v; }
C2_INLINE uint64_t rd64(const void* p) { return static_cast<const volatile U64*>(p)->v; }
// bits [k & 255, + k >> 8) of v: one operation that leaves v in place, where a shift needs a copy first
C2_INLINE size_t field(uint64_t v, uint64_t k) {
#if defined(_MSC_VER) && !defined(__clang__)
    return _bextr2_u64(v, k);
#elif defined(__BMI__)
    return __bextr_u64(v, k);
#else
    return (v >> (k & 255)) & ((1ull << (k >> 8)) - 1);
#endif
}
constexpr uint64_t kFields8[3] = {0x808, 0x810, 0x818}, kFields16[3] = {0x1010, 0x1020, 0x1030};

C2_INLINE __m256i grid4_u8(const uint64_t* g, const uint8_t* q, const uint64_t* k) {  // 4 indices, then 4 bytes not used here
    const uint64_t v = rd64(q);
    const size_t d = field(v, k[2]), c = field(v, k[1]), b = field(v, k[0]), a = (uint8_t)v;
    return grid4(g, a, b, c, d);
}
C2_INLINE __m256i grid4_u16(const uint64_t* g, const uint16_t* q, const uint64_t* k) {
    const uint64_t v = rd64(q);
    const size_t d = field(v, k[2]), c = field(v, k[1]), b = field(v, k[0]), a = (uint16_t)v;
    return grid4(g, a, b, c, d);
}
C2_INLINE __m128i grid4_u32(const uint32_t* g, const uint8_t* q) {
    const size_t v = rd16(q), w = rd16(q + 2);
    return _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128((int)g[(uint8_t)v]), (int)g[v >> 8], 1), (int)g[(uint8_t)w], 2), (int)g[w >> 8], 3);
}
C2_INLINE __m256i grid8_u8(const uint32_t* g, const uint8_t* q) {
    const __m128i lo = grid4_u32(g, q);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), grid4_u32(g, q + 4), 1);
}

// ---- pass 1 ----
C2_INLINE __m256i with_parity(__m256i s) {  // bit 7 of each byte = parity of its 7 low bits (bit 7 is 0 on entry)
    const __m256i par = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i n = _mm256_and_si256(_mm256_xor_si256(s, _mm256_srli_epi16(s, 4)), _mm256_set1_epi8(15));
    return _mm256_or_si256(s, _mm256_shuffle_epi8(par, n));
}
// 8 words: 4 x 7 sign bits, then the 4-bit scale at the top -> sign bytes and scales
C2_INLINE void signs28(__m256i w, uint8_t* sg, uint32_t* sc) {
    const __m256i t = _mm256_blend_epi16(w, _mm256_slli_epi32(w, 2), 0xAA);  // each 16-bit half: field, field << 7, junk
    const __m256i hi = _mm256_and_si256(t, _mm256_set1_epi16(0x3F80));
    st256(sg, with_parity(_mm256_add_epi16(_mm256_and_si256(t, _mm256_set1_epi16(0x007F)), _mm256_add_epi16(hi, hi))));
    const __m256i dup = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -1, 0, -1, 4, -1, 4, -1, 8, -1, 8, -1, 12, -1, 12, -1));
    st256(sc, _mm256_shuffle_epi8(_mm256_or_si256(_mm256_srli_epi32(w, 27), _mm256_set1_epi32(1)), dup));  // bit 27, a sign bit, gives way to the 1
}

template <int CODE> C2_INLINE void decode(const uint8_t* sb, Dec& D, int k) {
    if constexpr (CODE == DC_IQ2_XXS) {
        // groups in the order 0 1 4 5 | 2 3 6 7
        signs28(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(ld256(sb + 2)), _mm256_castsi256_ps(ld256(sb + 34)), 0xDD)), D.sg[k], D.sc[k]);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        signs28(ld256(sb + 66), D.sg[k], D.sc[k]);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const __m256i a = ld256(sb + 2), b = ld256(sb + 34), m9 = _mm256_set1_epi16(511);
        st256(D.id[k], _mm256_and_si256(a, m9));
        st256(D.id[k] + 16, _mm256_and_si256(b, m9));
        st256(D.sg[k], with_parity(_mm256_packus_epi16(_mm256_srli_epi16(a, 9), _mm256_srli_epi16(b, 9))));  // 0 1 4 5 | 2 3 6 7
        // 16 scales of 4 bits, one per 16 weights: low nibbles in the low lane, high nibbles in the high lane
        const __m128i n = _mm_cvtepu8_epi16(ld64(sb + 66));
        const __m256i e = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_add_epi16(n, n)), _mm_srli_epi16(n, 3), 1);
        st256(D.sc[k], _mm256_or_si256(_mm256_and_si256(e, _mm256_set1_epi16(0x1E)), _mm256_set1_epi16(1)));
    } else if constexpr (CODE == DC_IQ1_S) {
        const __m256i h = _mm256_broadcastsi128_si256(ld128(sb + 34));  // 8 words: 4 x 3 high index bits, 3-bit scale, sign of delta
        const __m256i r0 = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
        const __m256i r1 = _mm256_setr_epi8(8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15);
        const __m256i mul = _mm256_set1_epi64x(0x0010008004002000ll), m7 = _mm256_set1_epi16(0x700);
        st256(D.id[k], _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, r0), mul), 5), m7), _mm256_cvtepu8_epi16(ld128(sb + 2))));
        st256(D.id[k] + 16, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, r1), mul), 5), m7), _mm256_cvtepu8_epi16(ld128(sb + 18))));
        const __m128i q = _mm256_castsi256_si128(h);
        const __m128i ls = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q, 11), _mm_set1_epi16(14)), _mm_set1_epi16(1));
        st256(D.sc[k], _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(ls, ls)), _mm_unpackhi_epi16(ls, ls), 1));
        _mm_store_si128(reinterpret_cast<__m128i*>(D.sg[k]), _mm_sign_epi16(ls, _mm_or_si128(q, _mm_set1_epi16(1))));  // scale with the sign of delta
    }
}
template <int CODE> C2_NOINLINE void decode_batch(const uint8_t* p, int n, Dec& D) {
    for (int k = 0; k < n; ++k, p += iq_sbb(CODE)) decode<CODE>(p, D, k);
}

// ---- pass 2 ----
struct Consts {  // read through volatile pointers so that they stay in registers: MSVC would reload literal constants at each use
    __m256i rep[4], bits, tips;
    const void* grid;
    uint64_t k[3];
};
alignas(32) constexpr uint8_t kRep[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15}};
constexpr uint64_t kBits = 0x8040201008040201ull;
constexpr uint64_t kTips = 0x01406070787C7E7Full;  // added to an isolated bit: negative if the bit is set, positive (never 0) if not
constexpr uint64_t kOnes = 0x0101010101010101ull;
C2_INLINE __m256i bcast64(const uint64_t* p) { return _mm256_castpd_si256(_mm256_broadcast_sd(reinterpret_cast<const double*>(p))); }
template <int CODE> C2_INLINE void load_consts(Consts& c) {
    const uint8_t* volatile pr = &kRep[0][0];
    const uint64_t* volatile pb = CODE == DC_IQ1_S ? &kOnes : &kBits;
    const uint64_t* volatile pt = &kTips;
    const uint64_t* volatile pf = CODE == DC_IQ2_XXS ? kFields8 : kFields16;
    const void* volatile pg = grid_of<CODE>();
    const uint8_t* r = pr;
    for (int i = 0; i < 4; ++i) c.rep[i] = ld256(r + 32 * i);
    c.bits = bcast64(pb);
    c.tips = bcast64(pt);
    const uint64_t* f = pf;
    for (int i = 0; i < 3; ++i) c.k[i] = f[i];
    c.grid = pg;
}

// One block, M activation sets. The groups of 32 weights are done by halves (h, p): 0 1 4 5 then 2 3 6 7 for the two codes with
// 4 x 8 weights per word pair, 0 1 2 3 then 4 5 6 7 for the others. c.bits is all ones for IQ1_S, whose grid is signed.
template <int CODE, int M>
C2_INLINE void products(const Consts& c, const uint8_t* sb, const Dec& D, int k, const C2Act* const* x, __m256* f, __m128* f1) {
    __m256i acc[M];
    for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_si256();
    constexpr bool QUAD = CODE == DC_IQ2_XXS || CODE == DC_IQ2_XS;
#define C2_GROUP(h, p)                                                                                                            \
    {                                                                                                                             \
        constexpr int ib = QUAD ? ((p) & 1) | (((p) & 2) << 1) | ((h) << 1) : 4 * (h) + (p);                                      \
        __m256i g, t;                                                                                                             \
        if constexpr (CODE == DC_IQ2_XXS) g = grid4_u8(static_cast<const uint64_t*>(c.grid), sb + 2 + 8 * ib, c.k);               \
        else if constexpr (CODE == DC_IQ3_XXS) g = grid8_u8(iqtab::iq3xxs_grid, sb + 2 + 8 * ib);                                 \
        else g = grid4_u16(static_cast<const uint64_t*>(c.grid), D.id[k] + 4 * ib, c.k);                                          \
        const __m256i e = _mm256_shuffle_epi32(E, 0x55 * (CODE == DC_IQ2_XS ? ib & 3 : (p)));                                     \
        if constexpr (CODE != DC_IQ1_S) t = _mm256_add_epi8(_mm256_and_si256(_mm256_shuffle_epi8(S, c.rep[p]), c.bits), c.tips);  \
        else t = g;                                                                                                               \
        for (int m = 0; m < M; ++m) {                                                                                             \
            const __m256i v = _mm256_sign_epi8(_mm256_load_si256(reinterpret_cast<const __m256i*>(x[m]->qs + 32 * ib)), t);       \
            acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(_mm256_maddubs_epi16(CODE == DC_IQ1_S ? c.bits : g, v), e));      \
        }                                                                                                                         \
    }
    if constexpr (CODE == DC_IQ2_XS) {
        // scales: 16 words, unpacked to pairs: groups 0-3 in E0, 4-7 in E1; signs by halves as above
        const __m256i xe = _mm256_load_si256(reinterpret_cast<const __m256i*>(D.sc[k]));
        const __m256i E0 = _mm256_unpacklo_epi16(xe, xe), E1 = _mm256_unpackhi_epi16(xe, xe);
        const __m256i S0 = bcast128(D.sg[k]), S1 = bcast128(D.sg[k] + 16);
        { const __m256i S = S0, E = E0; C2_GROUP(0, 0) C2_GROUP(0, 1) }
        { const __m256i S = S1, E = E0; C2_GROUP(1, 0) C2_GROUP(1, 1) }
        { const __m256i S = S0, E = E1; C2_GROUP(0, 2) C2_GROUP(0, 3) }
        { const __m256i S = S1, E = E1; C2_GROUP(1, 2) C2_GROUP(1, 3) }
    } else {
        { const __m256i S = CODE == DC_IQ1_S ? _mm256_setzero_si256() : bcast128(D.sg[k]), E = bcast128(D.sc[k]); C2_GROUP(0, 0) C2_GROUP(0, 1) C2_GROUP(0, 2) C2_GROUP(0, 3) }
        { const __m256i S = CODE == DC_IQ1_S ? _mm256_setzero_si256() : bcast128(D.sg[k] + 16), E = bcast128(D.sc[k] + 4); C2_GROUP(1, 0) C2_GROUP(1, 1) C2_GROUP(1, 2) C2_GROUP(1, 3) }
    }
#undef C2_GROUP
    const __m128 dw = half1(sb);
    for (int m = 0; m < M; ++m) {
        const __m128 d = _mm_mul_ss(dw, _mm_load_ss(&x[m]->d));
        f[m] = _mm256_fmadd_ps(_mm256_broadcastss_ps(d), _mm256_cvtepi32_ps(acc[m]), f[m]);
        if constexpr (CODE == DC_IQ1_S) {
            __m128i v = _mm_madd_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(D.sg[k])), ld128(x[m]->sum32));
            v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
            v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 1));
            f1[m] = _mm_fmadd_ss(d, _mm_cvtepi32_ps(v), f1[m]);
        }
    }
}

// Prefetch: AHEAD bytes, rounded up to whole rows so that a row is either entirely before `end` or entirely in the next range.
constexpr int AHEAD = 6144;
struct Fetch {
    const uint8_t* end;        // end of the range
    ptrdiff_t dist, jump;      // distance, and what to add to it for the rows that fall past `end`
    Fetch(const uint8_t* e, size_t row, const uint8_t* next) : end(e), dist((ptrdiff_t)((AHEAD + row - 1) / row * row)), jump(next ? next - e : -dist) {}
    // What to prefetch while the row at sb is computed. Read back through a volatile: when MSVC knows how far this is from sb, it
    // addresses the whole block relative to it, with more offsets than there are registers.
    const uint8_t* at(const uint8_t* sb) const {
        const uint8_t* volatile p = sb + dist < end ? sb + dist : sb + dist + jump;
        return p;
    }
};

// nr rows (at most DMAX blocks, already decoded in D) starting at sb. NSB: blocks per row when known at compile time, else 0.
template <int CODE, int M, int NSB>
C2_NOINLINE void products_batch(const uint8_t* sb, const Dec& D, int nsb, int nr, const C2Act* const* xs, float* const* outs, int i, const Fetch& fe) {
    constexpr int SBB = iq_sbb(CODE);
    constexpr float K = CODE == DC_IQ3_XXS ? 0.25f : 0.125f;
    alignas(32) __m256 F[M][DMAX];
    alignas(16) float F1[M][DMAX];
    if constexpr (NSB) nsb = NSB;
    Consts c;
    load_consts<CODE>(c);
    int k = 0;
    for (int r = 0; r < nr; ++r) {
        const uint8_t* pf = fe.at(sb);
        __m256 f[M];
        __m128 f1[M];
        const C2Act* x[M];
        for (int m = 0; m < M; ++m) { f[m] = _mm256_setzero_ps(); f1[m] = _mm_setzero_ps(); x[m] = xs[m]; }
#define C2_BLOCK()                                                                                                                \
    {                                                                                                                             \
        _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);                                                             \
        if constexpr (SBB > 66) _mm_prefetch(reinterpret_cast<const char*>(pf + SBB / 2), _MM_HINT_T0);                           \
        products<CODE, M>(c, sb, D, k, x, f, f1);                                                                                 \
        sb += SBB;                                                                                                                \
        pf += SBB;                                                                                                                \
        ++k;                                                                                                                      \
        for (int m = 0; m < M; ++m) ++x[m];                                                                                       \
    }
        if constexpr (NSB == 3) { C2_BLOCK() C2_BLOCK() C2_BLOCK() }
        else for (int s = 0; s < nsb; ++s) C2_BLOCK()
#undef C2_BLOCK
        for (int m = 0; m < M; ++m) {
            F[m][r] = f[m];
            if constexpr (CODE == DC_IQ1_S) _mm_store_ss(&F1[m][r], f1[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        int r = 0;
        for (; r + 4 <= nr; r += 4) {
            const __m128 h = hsum8x4(F[m] + r);
            if constexpr (CODE == DC_IQ1_S) _mm_storeu_ps(outs[m] + i + r, _mm_fmadd_ps(_mm_set1_ps(0.125f), _mm_load_ps(F1[m] + r), h));
            else _mm_storeu_ps(outs[m] + i + r, _mm_mul_ps(_mm_set1_ps(K), h));
        }
        for (; r < nr; ++r) {
            if constexpr (CODE == DC_IQ1_S) outs[m][i + r] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(0.125f), _mm_load_ss(&F1[m][r]), _mm_set_ss(hsum8(F[m][r]))));
            else outs[m][i + r] = K * hsum8(F[m][r]);
        }
    }
}

template <int CODE, int M>
void rows_dot(const uint8_t* base, int nsb, int r0, int nrows, const C2Act* const* xs, float* const* outs, const uint8_t* next) {
    const size_t row = (size_t)nsb * iq_sbb(CODE);
    const uint8_t* sb = base + (size_t)r0 * row;
    const Fetch fe(sb + (size_t)nrows * row, row, next);
    const int batch = nsb == 3 ? 20 : nsb >= DMAX ? 1 : DMAX / nsb;
    Dec D;
    for (int i = 0; i < nrows; i += batch) {
        const int nr = nrows - i < batch ? nrows - i : batch;
        decode_batch<CODE>(sb, nr * nsb, D);
        if (nsb == 3) products_batch<CODE, M, 3>(sb, D, nsb, nr, xs, outs, i, fe);
        else products_batch<CODE, M, 0>(sb, D, nsb, nr, xs, outs, i, fe);
        sb += (size_t)nr * row;
    }
}

// Q2_K: 16 bytes scale | min << 4, 64 bytes of 2-bit codes in 4 planes per 128 weights, d, dmin. One pass is enough.
template <int M>
void rows_dot_q2k(const uint8_t* base, int nsb, int r0, int nrows, const C2Act* const* xs, float* const* outs, const uint8_t* next) {
    constexpr int SBB = iq_sbb(DC_Q2_K);
    const size_t row = (size_t)nsb * SBB;
    const uint8_t* sb = base + (size_t)r0 * row;
    const Fetch fe(sb + (size_t)nrows * row, row, next);
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(15);
    alignas(32) static constexpr uint8_t kPair[4][32] = {
        {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
        {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
        {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
        {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15}};
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* pf = fe.at(sb);
        __m256 f[M];
        for (int m = 0; m < M; ++m) f[m] = _mm256_setzero_ps();
        for (int s = 0; s < nsb; ++s, sb += SBB, pf += SBB) {
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pf + SBB / 2), _MM_HINT_T0);
            const __m128i ms = ld128(sb);
            const __m256i mins = _mm256_cvtepi8_epi16(_mm_and_si128(_mm_srli_epi16(ms, 4), m4));
            const __m256i scs = _mm256_cvtepi8_epi16(_mm_and_si128(ms, m4));
            const __m256i s0 = _mm256_permute2x128_si256(scs, scs, 0x00), s1 = _mm256_permute2x128_si256(scs, scs, 0x11);
            const __m128 dd = half1(sb + 76);  // bytes 76..83: d is lane 2, dmin lane 3
            const __m128 dw = _mm_movehl_ps(dd, dd), dn = _mm_shuffle_ps(dd, dd, 0xFF);
            __m256i acc[M];
            for (int m = 0; m < M; ++m) acc[m] = _mm256_setzero_si256();
            for (int j = 0; j < 2; ++j) {
                const __m256i b = ld256(sb + 16 + 32 * j), S = j ? s1 : s0;
#define C2_PLANE(q)                                                                                                               \
    {                                                                                                                             \
        const __m256i c = _mm256_and_si256((q) ? _mm256_srli_epi16(b, 2 * (q)) : b, m3);                                          \
        const __m256i e = _mm256_shuffle_epi8(S, _mm256_load_si256(reinterpret_cast<const __m256i*>(kPair[q])));                  \
        for (int m = 0; m < M; ++m)                                                                                               \
            acc[m] = _mm256_add_epi32(acc[m], _mm256_madd_epi16(e, _mm256_maddubs_epi16(c, _mm256_load_si256(reinterpret_cast<const __m256i*>(xs[m][s].qs + 128 * j + 32 * (q)))))); \
    }
                C2_PLANE(0) C2_PLANE(1) C2_PLANE(2) C2_PLANE(3)
#undef C2_PLANE
            }
            for (int m = 0; m < M; ++m) {
                const __m128 qd = _mm_load_ss(&xs[m][s].d);
                // the minimums first, as ggml does: -(q.d * dmin), then q.d * d
                const __m128 dm = _mm_mul_ss(_mm_xor_ps(qd, _mm_set_ss(-0.0f)), dn);
                f[m] = _mm256_fmadd_ps(_mm256_broadcastss_ps(dm), _mm256_cvtepi32_ps(_mm256_madd_epi16(mins, ld256(xs[m][s].sum16))), f[m]);
                f[m] = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_mul_ss(qd, dw)), _mm256_cvtepi32_ps(acc[m]), f[m]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = hsum8(f[m]);
    }
}

using RowsFn = void (*)(const uint8_t*, int, int, int, const C2Act* const*, float* const*, const uint8_t*);
template <int CODE> constexpr RowsFn kRows[C2_MMAX] = {rows_dot<CODE, 1>, rows_dot<CODE, 2>, rows_dot<CODE, 3>, rows_dot<CODE, 4>};
constexpr RowsFn kRowsQ2k[C2_MMAX] = {rows_dot_q2k<1>, rows_dot_q2k<2>, rows_dot_q2k<3>, rows_dot_q2k<4>};

}  // namespace

void c2_rows_dot(int code, const uint8_t* base, int K, int r0, int nrows, const C2Act* const* xs, int M, float* const* outs, const uint8_t* next) {
    const int nsb = K >> 8;
    switch (code) {
        case DC_IQ2_XXS: kRows<DC_IQ2_XXS>[M - 1](base, nsb, r0, nrows, xs, outs, next); break;
        case DC_IQ2_XS: kRows<DC_IQ2_XS>[M - 1](base, nsb, r0, nrows, xs, outs, next); break;
        case DC_IQ3_XXS: kRows<DC_IQ3_XXS>[M - 1](base, nsb, r0, nrows, xs, outs, next); break;
        case DC_IQ1_S: kRows<DC_IQ1_S>[M - 1](base, nsb, r0, nrows, xs, outs, next); break;
        case DC_Q2_K: kRowsQ2k[M - 1](base, nsb, r0, nrows, xs, outs, next); break;
        default: break;  // the caller checks c2_code()
    }
}

void c2_prefetch(const uint8_t* p) {
    for (int o = 0; o < AHEAD; o += 64) _mm_prefetch(reinterpret_cast<const char*>(p + o), _MM_HINT_T0);
}

void c2_quantize(const float* x, int nb, C2Act* q) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), ones = _mm256_set1_epi16(1), ones8 = _mm256_set1_epi8(1);
    for (int b = 0; b < nb; ++b, x += 256, ++q) {
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < 256; i += 32) {
            a0 = _mm256_max_ps(a0, _mm256_and_ps(absm, _mm256_loadu_ps(x + i)));
            a1 = _mm256_max_ps(a1, _mm256_and_ps(absm, _mm256_loadu_ps(x + i + 8)));
            a2 = _mm256_max_ps(a2, _mm256_and_ps(absm, _mm256_loadu_ps(x + i + 16)));
            a3 = _mm256_max_ps(a3, _mm256_and_ps(absm, _mm256_loadu_ps(x + i + 24)));
        }
        a0 = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
        __m128 a = _mm_max_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        a = _mm_max_ps(a, _mm_movehl_ps(a, a));
        a = _mm_max_ss(a, _mm_movehdup_ps(a));
        const float amax = _mm_cvtss_f32(a);
        if (amax == 0.f) { std::memset(q, 0, sizeof(*q)); continue; }
        const float inv = 127.0f / amax;
        q->d = 1.0f / inv;
        const __m256 vi = _mm256_set1_ps(inv);
        for (int g = 0; g < 8; ++g) {
            const float* p = x + 32 * g;
            const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(vi, _mm256_loadu_ps(p))), i1 = _mm256_cvtps_epi32(_mm256_mul_ps(vi, _mm256_loadu_ps(p + 8)));
            const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(vi, _mm256_loadu_ps(p + 16))), i3 = _mm256_cvtps_epi32(_mm256_mul_ps(vi, _mm256_loadu_ps(p + 24)));
            const __m256i v = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3)), order);
            _mm256_store_si256(reinterpret_cast<__m256i*>(q->qs + 32 * g), v);
            const __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, v), ones);   // 8 sums of 4
            const __m128i s8 = _mm_hadd_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));  // 4 sums of 8
            const __m128i s16 = _mm_hadd_epi32(s8, s8);
            const int a16 = _mm_cvtsi128_si32(s16), b16 = _mm_extract_epi32(s16, 1);
            q->sum16[2 * g] = (int16_t)a16;
            q->sum16[2 * g + 1] = (int16_t)b16;
            q->sum32[g] = (int16_t)(a16 + b16);
        }
    }
}

}  // namespace ncx::cpux

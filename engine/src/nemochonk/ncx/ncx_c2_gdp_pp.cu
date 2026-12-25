// ncx_c2_gdp_pp.cu - the recurrent (GDP) layers of Contour C2-Lite while it reads, see ncx_c2_gdp_pp.hpp.  NCX_C2_GDP=0: the former path.
//
// One head, state S [64 dv][128 dk], one token, with k^ = k / sqrt(|k|^2 + 1e-6) and q^ = q / sqrt(|q|^2 + 1e-6) / sqrt(128):
//   S *= g;   for u = 0..2: S += beta_u (v_u - S k^_u) k^_u^T;   o = S q^
// Here 16 tokens (a slice) are solved at once.  j = 3 t + u numbers the 48 vectors k; gr(t, t') = g(t'+1) .. g(t), gp(t) = g(0) .. g(t):
//   P = S [K; Q]^T                      64 x (48 + 16)
//   R = V - gp P_k / |k|                right-hand sides, 64 x 48
//   U = R C_k^T                         what each vector adds, 64 x 48
//   O = gp P_q / |q| + R C_q^T          outputs, 64 x 16
//   S = gp(15) S + (gr(15, t) U / |k|) K
// C only depends on the inputs of the slice:  C_k (I + N diag(beta)) = diag(beta),  C_q (I + N diag(beta)) = A diag(beta), with
//   N [i][j] = gr(ti, tj) k^_i.k^_j for j < i,   A [t][j] = gr(t, tj) q^_t.k^_j for tj <= t.
// Every step k -> I - beta k^ k^^T is a contraction, so the entries of C stay below 1 in size and C is as accurate as N.
//
// Products run on the tensor cores in BF16.  k, q and v are BF16 numbers already; S, R, U and C are cut in two BF16 pieces (16 bits),
// which costs what TF32 costs on these cards and is a hundred times more accurate.  Sums, S itself and C are FP32.
//
// One block per head, alone on its SM, three groups of four warps on successive slices:
//   inputs   conv1d + SiLU of k and q (slice i + 2) and of v (slice i + 1), gated norm of the outputs (slice i - 1)
//   factors  Gram matrix and C (slice i + 1)
//   state    16 rows dv per warp, in registers from the first token to the last (slice i).  The output of an mma has the layout of
//            the operand A of the next one, so S -> P -> R -> U -> S never leaves the registers.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "ncx_c2_gdp_pp.hpp"

#if defined(STRATA_USE_HIP)
namespace ncx::c2 {
bool gdp_pp_on() { return false; }
void launch_gdp_prefill(const __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*, __nv_bfloat16*,
                        const __nv_bfloat16*, const float*, const float*, float*,
                        const __nv_bfloat16*, __nv_bfloat16*, int, int, float, float, cudaStream_t) {}
}  // namespace ncx::c2
#else
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Tuning builds only, nothing here is defined in the engine.  C2_GDP_CLOCK, C2_GDP_MARK: the time at which a group is done with a step, or
// passes a place in it.  C2_ALONE: the state group without the work of the two others.  C2_B, C2_C: reads asked for earlier, no gain.
#ifndef C2_GDP_CLOCK
#define C2_GDP_CLOCK(group, step)
#define C2_GDP_MARK(group, place)
#endif

namespace ncx::c2 {
namespace {

using bf16 = __nv_bfloat16;

// a row of d_fused: q [24][128], k [24][3][128], v [24][3][64], gate [24][64], decay [24], beta [24][3]
constexpr int STRIDE = 18528, K_OFF = 3072, V_OFF = 12288, G_OFF = 16896, D_OFF = 18432, B_OFF = 18456;
constexpr int DK = 128, DV = 64;
constexpr int B = 16, M = 3 * B;  // tokens and vectors k of a slice
constexpr int GROUP = 4 * 32, THREADS = 3 * GROUP;
enum { FACTORS = 0, STATE = 1, INPUTS = 2 };  // the first warps win the tensor cores: those that wait for nobody come after

// Operand B of an mma, 8 rows by 16 columns: lane 4 r + c holds the columns 2c, 2c + 1 (x) and 2c + 8, 2c + 9 (y) of row r
using Op = uint2;
// The same in two pieces: x, z the first one, y, w the second one.  Until C is complete, (x, y) and (z, w) are FP32 numbers
using Op2 = uint4;

struct Factors {
    Op2 c[18][32];          // C_k then C_q [48 + 16][48], the tiles that are not null (see tile_of), the last one for the others
    float a[M + B];         // -gp / |k|, then gp / |q|
    float b[M];             // gr(15, t) / |k|
    float g_all, pad[3];    // gp(15)
};
struct Shared {
    Op kq[3][8][8][32];     // K then Q [48 + 16][128]: [columns / 16][rows / 8]
    uint2 v[2][4][6][32];   // V [64][48], laid out as the output of an mma: [rows / 16][columns / 8]
    Factors fa[2];
    float beta[2][M];
    float gr[2][B][B + 1];  // gr(t, t'), then gp(t)
    float n[M + B][M];      // N, then A
    float inv[M + B];       // 1 / |k|, then 1 / |q| / sqrt(128)
    bf16 o[2][B][DV];
};
// Alone on its SM: these cards give 100 KB of shared memory to an SM, 99 KB to a block
static_assert(sizeof(Shared) > 50 * 1024 && sizeof(Shared) <= 99 * 1024, "one block per SM");

// Tiles of C (8 rows, 16 columns): row i stops at column i in C_k, at column 3 t + 2 in C_q
constexpr int tile_of(int k, int n) { return k == 0 ? n : k == 1 ? (n >= 2 ? n + 6 : 17) : n == 4 ? 14 : n == 5 ? 15 : n == 7 ? 16 : 17; }
struct Tables {
    uint16_t v[M];         // byte offset of column j in v
    uint8_t c[3][8];       // tile_of
};
constexpr Tables make_tables() {
    Tables t{};
    for (int j = 0; j < M; ++j) t.v[j] = (uint16_t)((j >> 3) * 256 + ((j & 7) >> 1) * 8 + (j & 1) * 2);
    for (int k = 0; k < 3; ++k)
        for (int n = 0; n < 8; ++n) t.c[k][n] = (uint8_t)tile_of(k, n);
    return t;
}
__constant__ const Tables TAB = make_tables();
// Tiles (16 rows, 8 columns) of [K; Q] K^T that are needed, for the four warps: rows / 16 * 8 + columns / 8
__constant__ const uint8_t GRAM[4][5] = {{0, 1, 8, 9, 10}, {11, 16, 17, 18, 19}, {20, 21, 24, 25, 25}, {26, 27, 28, 29, 29}};

__device__ __forceinline__ float lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t r;
    memcpy(&r, &v, 4);
    return r;
}
__device__ __forceinline__ float bf(const bf16* p) { return __bfloat162float(*p); }
// x = p + r, to about 2^-17 |x|
__device__ __forceinline__ void split(float x0, float x1, uint32_t& p, uint32_t& r) {
    p = pack(x0, x1);
    r = pack(x0 - lo(p), x1 - hi(p));
}
// 1 / (1 + exp(-x)) to about 2e-7.  The IEEE division has a slow path, hence a branch, and the compiler no longer interleaves the channels
__device__ __forceinline__ float sigmoid(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + expf(-x)));
    return r;
}
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ int third(int j) { return (j * 43) >> 7; }  // j / 3, j < 48

// d [16][8] += a [16][16] b^T.  Lane 4 r + c holds d (r, 2c), (r, 2c + 1), (r + 8, 2c), (r + 8, 2c + 1)
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two neighbouring outputs (columns 0-7 and 8-15) -> the operand A made of them, in two pieces
__device__ __forceinline__ void operand(const float (&x)[4], const float (&y)[4], uint32_t (&p)[4], uint32_t (&r)[4]) {
    split(x[0], x[1], p[0], r[0]);
    split(x[2], x[3], p[1], r[1]);
    split(y[0], y[1], p[2], r[2]);
    split(y[2], y[3], p[3], r[3]);
}
__device__ __forceinline__ void group_sync() { asm volatile("bar.sync 1, %0;" :: "n"(GROUP) : "memory"); }
// The Gram matrix goes first on the tensor cores: the factors depend on it, and the state, which always has products ready, would starve it
__device__ __forceinline__ void gram_done() { asm volatile("bar.arrive 2, %0;" :: "n"(2 * GROUP) : "memory"); }
__device__ __forceinline__ void gram_wait() { asm volatile("bar.sync 2, %0;" :: "n"(2 * GROUP) : "memory"); }

// ---------------------------------------------------------------------------------------------- inputs
// The conv is cut in 11 shares of 64 channels, one warp each, two channels per lane: 0-5 k, 6-7 q, 8-10 v
struct Place { int u, d, c, col; };  // which of the three k or v, place in the vector, channel in its conv state, column of d_fused
__device__ __forceinline__ Place place_of(int share, int h, int lane) {
    Place p;
    const bool v = share >= 8, k = share < 6;
    p.u = v ? share - 8 : k ? share >> 1 : 0;
    p.d = (v ? 0 : (share & 1) * 64) + 2 * lane;
    p.c = v ? (h * 3 + p.u) * DV + p.d : k ? (h * 3 + p.u) * DK + p.d : h * DK + p.d;
    p.col = (v ? V_OFF : k ? K_OFF : 0) + p.c;
    return p;
}
struct Channels { uint2 w0, w1; uint32_t p0, p1, p2; };  // weights of the two channels; their last three inputs, oldest first

// The inputs of a share over a slice; past the end, the last one
__device__ __forceinline__ void fetch(const bf16* __restrict__ rows, int tc, int col, uint32_t (&x)[B]) {
    #pragma unroll
    for (int t = 0; t < B; ++t) x[t] = *reinterpret_cast<const uint32_t*>(rows + (size_t)min(t, tc - 1) * STRIDE + col);
}

// Conv1d + SiLU of one share over a slice; last: leaves the conv state of the next pass
__device__ __forceinline__ void conv(const uint32_t (&x)[B], const bf16* __restrict__ rows, int tc, bool last, bf16* __restrict__ state, Channels& ch, int share,
                                     int h, int lane, Op (&kq)[8][8][32], uint2 (&v)[4][6][32]) {
    const bool is_v = share >= 8, is_k = share < 6;
    const Place at = place_of(share, h, lane);
    const int d = at.d;
    uint32_t y[B];
    if (last) {
        uint16_t* s = reinterpret_cast<uint16_t*>(state + (size_t)at.c * 3);
        #pragma unroll
        for (int e = 0; e < 3; ++e) {
            const int t = tc - 3 + e;
            const uint32_t z = t >= 0 ? *reinterpret_cast<const uint32_t*>(rows + (size_t)t * STRIDE + at.col) : t == -1 ? ch.p2 : t == -2 ? ch.p1 : ch.p0;
            s[e] = (uint16_t)z;
            s[3 + e] = (uint16_t)(z >> 16);
        }
    }
    // K and Q by rows, V by columns
    char* by_row = reinterpret_cast<char*>(kq) + (is_k ? at.u : M) * 32 + (d >> 4) * 2048 + ((d & 7) >> 1) * 8 + ((d >> 3) & 1) * 4;
    char* by_col = reinterpret_cast<char*>(v) + (d >> 4) * 1536 + (d & 7) * 32 + ((d >> 3) & 1) * 4;
    const float a0 = lo(ch.w0.x), a1 = hi(ch.w0.x), a2 = lo(ch.w0.y), a3 = hi(ch.w0.y);
    const float b0 = lo(ch.w1.x), b1 = hi(ch.w1.x), b2 = lo(ch.w1.y), b3 = hi(ch.w1.y);
    float sa0 = lo(ch.p0), sa1 = lo(ch.p1), sa2 = lo(ch.p2), sb0 = hi(ch.p0), sb1 = hi(ch.p1), sb2 = hi(ch.p2);
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float xa = lo(x[t]), xb = hi(x[t]);
        const float ya = fmaf(sa0, a0, fmaf(sa1, a1, fmaf(sa2, a2, xa * a3)));
        const float yb = fmaf(sb0, b0, fmaf(sb1, b1, fmaf(sb2, b2, xb * b3)));
        y[t] = pack(silu(ya), silu(yb)) & (t < tc ? 0xFFFFFFFFu : 0u);  // a short slice ends with null vectors
        sa0 = sa1; sa1 = sa2; sa2 = xa;
        sb0 = sb1; sb1 = sb2; sb2 = xb;
    }
    if (is_v) {
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            char* q = by_col + TAB.v[3 * t + at.u];
            *reinterpret_cast<uint16_t*>(q) = (uint16_t)y[t];
            *reinterpret_cast<uint16_t*>(q + 32) = (uint16_t)(y[t] >> 16);
        }
    } else {
        const int step = is_k ? 96 : 32;
        #pragma unroll
        for (int t = 0; t < B; ++t) *reinterpret_cast<uint32_t*>(by_row + step * t) = y[t];
    }
    ch.p0 = x[B - 3];
    ch.p1 = x[B - 2];
    ch.p2 = x[B - 1];
}

// beta, gr and gp of a slice.  The logarithms of the decays are added up before the exponential: a decay close to 1 loses less than rounded alone
__device__ __forceinline__ void decays(const bf16* __restrict__ rows, int tc, int h, int lane, float nega, float bias, float lowest, float (&gr)[B][B + 1],
                                       float (&beta)[M]) {
    float x = 0.f, y[3] = {0.f, 0.f, 0.f};
    if (lane < tc) {
        const bf16* row = rows + (size_t)lane * STRIDE;
        x = fmaxf(nega * softplus(bf(row + D_OFF + h) + bias), lowest);
        #pragma unroll
        for (int u = 0; u < 3; ++u) y[u] = sigmoid(bf(row + B_OFF + h * 3 + u));
    }
    if (lane < B) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) beta[3 * lane + u] = y[u];
    }
    const int from = lane == B ? -1 : lane;
    float sum = 0.f;
    #pragma unroll
    for (int t = 0; t < B; ++t) {
        const float z = __shfl_sync(0xffffffffu, x, t);
        sum += t > from ? z : 0.f;
        const float e = t < from ? 0.f : expf(sum);
        if (lane <= B) gr[t][lane] = e;
    }
}

// z = o silu(gate);  out = z / sqrt(mean z^2 + eps) * weight.  Four tokens per warp
__device__ __forceinline__ void gated_norm(const bf16* __restrict__ rows, const bf16* __restrict__ weight, bf16* __restrict__ out, const bf16 (&o)[B][DV],
                                           int h, int H, int tc, int w, int lane, float eps) {
    const uint32_t wt = *reinterpret_cast<const uint32_t*>(weight + h * DV + 2 * lane);
    uint32_t x[B / 4], z[B / 4];
    float y0[B / 4], y1[B / 4], s[B / 4];
    #pragma unroll
    for (int i = 0; i < B / 4; ++i) {
        x[i] = *reinterpret_cast<const uint32_t*>(&o[4 * w + i][2 * lane]);
        z[i] = *reinterpret_cast<const uint32_t*>(rows + (size_t)min(4 * w + i, tc - 1) * STRIDE + G_OFF + h * DV + 2 * lane);
    }
    #pragma unroll
    for (int i = 0; i < B / 4; ++i) {
        y0[i] = lo(x[i]) * silu(lo(z[i]));
        y1[i] = hi(x[i]) * silu(hi(z[i]));
        s[i] = y0[i] * y0[i] + y1[i] * y1[i];
    }
    #pragma unroll
    for (int k = 16; k > 0; k >>= 1)
        #pragma unroll
        for (int i = 0; i < B / 4; ++i) s[i] += __shfl_xor_sync(0xffffffffu, s[i], k);
    #pragma unroll
    for (int i = 0; i < B / 4; ++i) {
        const float r = rsqrtf(s[i] * (1.0f / DV) + eps);
        x[i] = pack(y0[i] * r * lo(wt), y1[i] * r * hi(wt));
    }
    #pragma unroll
    for (int i = 0; i < B / 4; ++i)
        if (4 * w + i < tc) *reinterpret_cast<uint32_t*>(out + ((size_t)(4 * w + i) * H + h) * DV + 2 * lane) = x[i];
}

// ---------------------------------------------------------------------------------------------- factors
// Row `row` of C, columns p .. p + 7: four pairs, 16 bytes apart
__device__ __forceinline__ char* panel(Factors& fa, int row, int p) {
    return reinterpret_cast<char*>(fa.c[TAB.c[p >> 4][row >> 3]]) + (row & 7) * 64 + (p & 8);
}
__device__ __forceinline__ float2& pair(char* p, int e) { return *reinterpret_cast<float2*>(p + 16 * e); }

__device__ __forceinline__ void factors(const Op (&kq)[8][8][32], const float (&gr)[B][B + 1], const float (&beta)[M], Factors& fa, Shared& sm, int w, int lane) {
    const int r = lane >> 2, c2 = (lane & 3) * 2;
    // [K; Q] K^T, and |q|^2 in the last warp
    int tr[5], tn[5];
    float g[5][4];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        const int e = GRAM[w][i];
        tr[i] = e >> 3;
        tn[i] = e & 7;
        #pragma unroll
        for (int k = 0; k < 4; ++k) g[i][k] = 0.f;
    }
    float s0 = 0.f, s1 = 0.f;
    for (int k = 0; k < 8; ++k) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            if (i == 4 && w >= 2) break;
            const uint2 a0 = kq[k][2 * tr[i]][lane], a1 = kq[k][2 * tr[i] + 1][lane], b = kq[k][tn[i]][lane];
            const uint32_t a[4] = {a0.x, a1.x, a0.y, a1.y};
            mma(g[i], a, b.x, b.y);
            if (i == 3 && w == 3) {
                s0 += lo(a0.x) * lo(a0.x) + hi(a0.x) * hi(a0.x) + lo(a0.y) * lo(a0.y) + hi(a0.y) * hi(a0.y);
                s1 += lo(a1.x) * lo(a1.x) + hi(a1.x) * hi(a1.x) + lo(a1.y) * lo(a1.y) + hi(a1.y) * hi(a1.y);
            }
        }
    }
    gram_done();
    C2_GDP_MARK(FACTORS, 0);
    if (w == 3) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        if (c2 == 0) {
            sm.inv[M + r] = rsqrtf(s0 + 1e-6f) * rsqrtf((float)DK);
            sm.inv[M + r + 8] = rsqrtf(s1 + 1e-6f) * rsqrtf((float)DK);
        }
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i)  // diagonal of K K^T
        if (tr[i] < 3 && (tn[i] >> 1) == tr[i] && (r & 6) == c2) {
            const float e0 = (r & 1) ? g[i][1] : g[i][0], e1 = (r & 1) ? g[i][3] : g[i][2];
            sm.inv[tn[i] * 8 + r] = rsqrtf(((tn[i] & 1) ? e1 : e0) + 1e-6f);
        }
    C2_GDP_MARK(FACTORS, 1);
    group_sync();
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        if (i == 4 && w >= 2) break;
        const int i0 = tr[i] * 16 + r, j0 = tn[i] * 8 + c2;
        const bool q = tr[i] == 3;
        const int t0 = q ? r : third(i0), t1 = q ? r + 8 : third(i0 + 8), u0 = third(j0), u1 = third(j0 + 1);
        const float v0 = sm.inv[i0], v1 = sm.inv[i0 + 8], w0 = sm.inv[j0], w1 = sm.inv[j0 + 1];
        *reinterpret_cast<float2*>(&sm.n[i0][j0]) = make_float2(g[i][0] * (v0 * w0) * gr[t0][u0], g[i][1] * (v0 * w1) * gr[t0][u1]);
        *reinterpret_cast<float2*>(&sm.n[i0 + 8][j0]) = make_float2(g[i][2] * (v1 * w0) * gr[t1][u0], g[i][3] * (v1 * w1) * gr[t1][u1]);
    }
    if (w >= 2) {
        const int j = (w - 2) * 32 + lane, t = j < M ? third(j) : j - M;
        const float gp = gr[t][B], v = sm.inv[j];
        fa.a[j] = j < M ? -gp * v : gp * v;
        if (j < M) fa.b[j] = gr[B - 1][t] * v;
        if (j == 0) fa.g_all = gr[B - 1][B];
    }
    C2_GDP_MARK(FACTORS, 2);
    group_sync();
    // C by halves of 24 columns.  Rows 0-23 stop at column 23: C11 = D1 (I + N11 D1)^-1 with D = diag(beta).  The others: with E the identity
    // (C_k) or A (C_q), C2 = E2 D2 (I + N22 D2)^-1, then C1 = (E1 - C2 N21) C11.  First C11 and C2, a row per lane:
    //   c_j = beta_j (e_j - sum over i > j of c_i N [i][j]), j from 23 down
    float x[M / 2];
    const int row = (w & 1) * 32 + lane, from = row < M / 2 ? 0 : M / 2;
    if (w >= 2) {
        const float* e = &sm.n[row][from];
        #pragma unroll
        for (int j = 0; j < M / 2; ++j) x[j] = row < M ? (row == from + j ? 1.f : 0.f) : e[j];
        #pragma unroll
        for (int j = M / 2 - 1; j >= 0; --j) {
            x[j] *= beta[from + j];
            const float* n = &sm.n[from + j][from];
            #pragma unroll
            for (int k = 0; k + 1 < j; k += 2) {
                const float2 y = *reinterpret_cast<const float2*>(n + k);
                x[k] = fmaf(-x[j], y.x, x[k]);
                x[k + 1] = fmaf(-x[j], y.y, x[k + 1]);
            }
            if (j & 1) x[j - 1] = fmaf(-x[j], n[j - 1], x[j - 1]);
        }
        #pragma unroll
        for (int j = 0; j < M / 2; j += 2) pair(panel(fa, row, from + (j & ~7)), (j & 7) >> 1) = make_float2(x[j], x[j + 1]);
    }
    C2_GDP_MARK(FACTORS, 3);
    group_sync();
    // C1: ten rows per warp, three lanes per row, eight columns per lane
    const int third_ = third(lane), row1 = M / 2 + min(w * 10 + third_, 39), q = lane - 3 * third_;
    float z[8], y[M / 2];
    {
        const float* e = &sm.n[row1][8 * q];
        #pragma unroll
        for (int k = 0; k < 8; ++k) z[k] = row1 < M ? 0.f : e[k];
    }
    #pragma unroll 1
    for (int j = M / 2; j < M; j += 8) {
        const char* c = panel(fa, row1, j);
        #pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float2 v = *reinterpret_cast<const float2*>(c + 8 * i);
            #pragma unroll
            for (int k = 0; k < 8; k += 4) {
                const float4 a = *reinterpret_cast<const float4*>(&sm.n[j + i][8 * q + k]), b = *reinterpret_cast<const float4*>(&sm.n[j + i + 1][8 * q + k]);
                z[k] = fmaf(-v.y, b.x, fmaf(-v.x, a.x, z[k]));
                z[k + 1] = fmaf(-v.y, b.y, fmaf(-v.x, a.y, z[k + 1]));
                z[k + 2] = fmaf(-v.y, b.z, fmaf(-v.x, a.z, z[k + 2]));
                z[k + 3] = fmaf(-v.y, b.w, fmaf(-v.x, a.w, z[k + 3]));
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        #pragma unroll
        for (int k = 0; k < 8; ++k) y[8 * i + k] = __shfl_sync(0xffffffffu, z[k], min(3 * third_ + i, 31));
    #pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = 0.f;
    #pragma unroll
    for (int i = 0; i < M / 2; ++i) {
        const char* c = panel(fa, i, 8 * q);
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const float2 v = *reinterpret_cast<const float2*>(c + 8 * k);
            z[k] = fmaf(y[i], v.x, z[k]);
            z[k + 1] = fmaf(y[i], v.y, z[k + 1]);
        }
    }
    C2_GDP_MARK(FACTORS, 4);
    group_sync();
    // in two pieces
    if (lane < 30) {
        char* c = panel(fa, row1, 8 * q);
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            uint2 v;
            split(z[k], z[k + 1], v.x, v.y);
            *reinterpret_cast<uint2*>(c + 8 * k) = v;
        }
    }
    if (w >= 2) {
        #pragma unroll
        for (int j = 0; j < M / 2; j += 2) {
            uint2 v;
            split(x[j], x[j + 1], v.x, v.y);
            *reinterpret_cast<uint2*>(&pair(panel(fa, row, from + (j & ~7)), (j & 7) >> 1)) = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------- state
__device__ __forceinline__ void advance(float (&s)[16][4], const Op (&kq)[8][8][32], const uint2 (&v)[6][32], const Factors& fa, bf16 (&o)[B][DV], int w, int lane) {
    const int r = lane >> 2, c2 = (lane & 3) * 2;
    // P = S [K; Q]^T
    float p[8][4];
    #pragma unroll
    for (int n = 0; n < 8; ++n)
        #pragma unroll
        for (int e = 0; e < 4; ++e) p[n][e] = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t x[4], y[4];
        operand(s[2 * k], s[2 * k + 1], x, y);
#ifdef C2_B
        uint2 b[8];
        #pragma unroll
        for (int n = 0; n < 8; ++n) b[n] = kq[k][n][lane];
        if (k == 0) gram_wait();
        #pragma unroll
        for (int n = 0; n < 8; n += 2) {
            const uint2 b0 = b[n], b1 = b[n + 1];
#else
        #pragma unroll
        for (int n = 0; n < 8; n += 2) {
            const uint2 b0 = kq[k][n][lane], b1 = kq[k][n + 1][lane];
#endif
            mma(p[n], x, b0.x, b0.y);
            mma(p[n + 1], x, b1.x, b1.y);
            mma(p[n], y, b0.x, b0.y);
            mma(p[n + 1], y, b1.x, b1.y);
        }
    }
    C2_GDP_MARK(STATE, 0);
    // R = V - gp P_k / |k|, and the part of O that comes from the state before the slice
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const float2 a = *reinterpret_cast<const float2*>(&fa.a[8 * n + c2]);
        if (n < 6) {
            const uint2 z = v[n][lane];
            p[n][0] = fmaf(a.x, p[n][0], lo(z.x));
            p[n][1] = fmaf(a.y, p[n][1], hi(z.x));
            p[n][2] = fmaf(a.x, p[n][2], lo(z.y));
            p[n][3] = fmaf(a.y, p[n][3], hi(z.y));
        } else {
            p[n][0] *= a.x;
            p[n][1] *= a.y;
            p[n][2] *= a.x;
            p[n][3] *= a.y;
        }
    }
    // U = R C_k^T, O += R C_q^T
    float u[6][4];
    #pragma unroll
    for (int n = 0; n < 6; ++n)
        #pragma unroll
        for (int e = 0; e < 4; ++e) u[n][e] = 0.f;
    #pragma unroll
    for (int k = 2; k >= 0; --k) {
        uint32_t x[4], y[4];
        operand(p[2 * k], p[2 * k + 1], x, y);
        #pragma unroll
        for (int n = 2 * k; n < 8; n += 2) {
            float (&d0)[4] = n < 6 ? u[n < 6 ? n : 0] : p[n];
            float (&d1)[4] = n < 6 ? u[n < 6 ? n + 1 : 0] : p[n + 1];
            const bool both = tile_of(k, n) != 17;  // else nothing in this tile
            uint4 b0{};
            if (both) b0 = fa.c[tile_of(k, n)][lane];
            const uint4 b1 = fa.c[tile_of(k, n + 1)][lane];
            if (both) mma(d0, x, b0.x, b0.z);
            mma(d1, x, b1.x, b1.z);
            if (both) mma(d0, x, b0.y, b0.w);
            mma(d1, x, b1.y, b1.w);
            if (both) mma(d0, y, b0.x, b0.z);
            mma(d1, y, b1.x, b1.z);
        }
    }
    #pragma unroll
    for (int n = 6; n < 8; ++n) {
        const int t = (n - 6) * 8 + c2;
        const uint32_t y0 = pack(p[n][0], p[n][1]), y1 = pack(p[n][2], p[n][3]);
        reinterpret_cast<uint16_t&>(o[t][w * 16 + r]) = (uint16_t)y0;
        reinterpret_cast<uint16_t&>(o[t + 1][w * 16 + r]) = (uint16_t)(y0 >> 16);
        reinterpret_cast<uint16_t&>(o[t][w * 16 + r + 8]) = (uint16_t)y1;
        reinterpret_cast<uint16_t&>(o[t + 1][w * 16 + r + 8]) = (uint16_t)(y1 >> 16);
    }
    C2_GDP_MARK(STATE, 2);
    // S = gp(15) S + (gr(15, t) U / |k|) K.  The operand B holds K by columns: four numbers of kq in two words
    const float g = fa.g_all;
    #pragma unroll
    for (int n = 0; n < 16; ++n)
        #pragma unroll
        for (int e = 0; e < 4; ++e) s[n][e] *= g;
    const char* mine = reinterpret_cast<const char*>(kq) + c2 * 32 + (r >> 1) * 8 + (r & 1) * 2;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        #pragma unroll
        for (int n = 2 * k; n < 2 * k + 2; ++n) {
            const float2 b = *reinterpret_cast<const float2*>(&fa.b[8 * n + c2]);
            u[n][0] *= b.x;
            u[n][1] *= b.y;
            u[n][2] *= b.x;
            u[n][3] *= b.y;
        }
        uint32_t x[4], y[4];
        operand(u[2 * k], u[2 * k + 1], x, y);
        #pragma unroll
        for (int n = 0; n < 16; n += 2) {
            uint32_t b[2][2];
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const char* q = mine + k * 512 + (n >> 1) * 2048 + e * 4;
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    b[e][i] = (uint32_t)*reinterpret_cast<const uint16_t*>(q + i * 256) | (uint32_t)*reinterpret_cast<const uint16_t*>(q + i * 256 + 32) << 16;
            }
            mma(s[n], x, b[0][0], b[0][1]);
            mma(s[n + 1], x, b[1][0], b[1][1]);
            mma(s[n], y, b[0][0], b[0][1]);
            mma(s[n + 1], y, b[1][0], b[1][1]);
        }
    }
}

// ---------------------------------------------------------------------------------------------- kernel
__global__ void __launch_bounds__(THREADS, 1) k_gdp_read(const bf16* __restrict__ fused, bf16* __restrict__ q_conv, bf16* __restrict__ k_conv,
                                                         bf16* __restrict__ v_conv, const bf16* __restrict__ conv_w, const float* __restrict__ A_log,
                                                         const float* __restrict__ dt_bias, float* __restrict__ ssm, const bf16* __restrict__ o_norm_w,
                                                         bf16* __restrict__ out, int T, int H, float lowest, float eps) {
    extern __shared__ __align__(16) char smem[];
    Shared& sm = *reinterpret_cast<Shared*>(smem);
    const int h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 3, group = tid / GROUP;
    const int slices = (T + B - 1) / B;
    // step i: state on slice i - 2, factors on i - 1, inputs on i (v: i - 1, norm: i - 3)
    if (group == STATE) {
        const int r = lane >> 2, c2 = (lane & 3) * 2;
        float* mine = ssm + (size_t)h * DV * DK + (w * 16 + r) * DK + c2;
        float s[16][4];
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const float2 x = *reinterpret_cast<const float2*>(mine + 8 * n), y = *reinterpret_cast<const float2*>(mine + 8 * DK + 8 * n);
            s[n][0] = x.x; s[n][1] = x.y; s[n][2] = y.x; s[n][3] = y.y;
        }
        for (int i = 0; i < slices + 3; ++i) {
            const int a = i - 2;
#ifdef C2_B
            if (a >= 0 && a < slices) advance(s, sm.kq[a % 3], sm.v[a & 1][w], sm.fa[a & 1], sm.o[a & 1], w, lane);
            else gram_wait();
#else
            gram_wait();
            if (a >= 0 && a < slices) advance(s, sm.kq[a % 3], sm.v[a & 1][w], sm.fa[a & 1], sm.o[a & 1], w, lane);
#endif
            C2_GDP_CLOCK(STATE, i);
            __syncthreads();
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            *reinterpret_cast<float2*>(mine + 8 * n) = make_float2(s[n][0], s[n][1]);
            *reinterpret_cast<float2*>(mine + 8 * DK + 8 * n) = make_float2(s[n][2], s[n][3]);
        }
    } else if (group == FACTORS) {
        // the only part of the tiles in use that no slice writes: rows 16-23, columns 24-31
        if (w == 0 && (lane >> 3) == 2) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) pair(panel(sm.fa[e >> 2], lane, M / 2), e & 3) = make_float2(0.f, 0.f);
        }
        for (int i = 0; i < slices + 3; ++i) {
            const int a = i - 1;
#ifdef C2_ALONE
            gram_done();
            if (T < 0)
#endif
            if (a >= 0 && a < slices) factors(sm.kq[a % 3], sm.gr[a & 1], sm.beta[a & 1], sm.fa[a & 1], sm, w, lane);
            else gram_done();
            C2_GDP_CLOCK(FACTORS, i);
            __syncthreads();
        }
    } else {
        const float nega = -expf(A_log[h]), bias = dt_bias[h];
        // the shares of this warp: w, w + 4, w + 8.  `ch` is the current one, the others wait behind it
        Channels ch{}, ch1{}, ch2{};
        for (int k = 0; k < 3; ++k) {
            const int share = 4 * k + w;
            if (share < 11) {
                const Place at = place_of(share, h, lane);
                const uint2* wt = reinterpret_cast<const uint2*>(conv_w + (size_t)at.col * 4);
                const uint16_t* p = reinterpret_cast<const uint16_t*>((share >= 8 ? v_conv : share < 6 ? k_conv : q_conv) + (size_t)at.c * 3);
                ch.w0 = wt[0];
                ch.w1 = wt[1];
                ch.p0 = (uint32_t)p[0] | ((uint32_t)p[3] << 16);
                ch.p1 = (uint32_t)p[1] | ((uint32_t)p[4] << 16);
                ch.p2 = (uint32_t)p[2] | ((uint32_t)p[5] << 16);
            }
            const Channels x = ch;
            ch = ch1; ch1 = ch2; ch2 = x;
        }
#ifdef C2_C
        // The rows of a share are asked for while the share before is computed
        uint32_t next[B];
        const auto ask = [&](int i, int k) {
            const int share = min(4 * k + w, 10), a = min(max(share >= 8 ? i - 1 : i, 0), slices - 1);
            fetch(fused + (size_t)(a * B) * STRIDE, min(B, T - a * B), place_of(share, h, lane).col, next);
        };
        ask(0, 0);
#endif
        for (int i = 0; i < slices + 3; ++i) {
#ifdef C2_ALONE
            if (T > 0) { __syncthreads(); continue; }
#endif
            #pragma unroll 1
            for (int k = 0; k < 3; ++k) {
                const int share = 4 * k + w, a = share >= 8 && share < 11 ? i - 1 : i;
                uint32_t x[B];
#ifdef C2_C
                #pragma unroll
                for (int t = 0; t < B; ++t) x[t] = next[t];
                ask(k == 2 ? i + 1 : i, k == 2 ? 0 : k + 1);
#endif
                if (a >= 0 && a < slices) {
                    const bf16* rows = fused + (size_t)(a * B) * STRIDE;
                    const int tc = min(B, T - a * B);
                    if (share == 11) decays(rows, tc, h, lane, nega, bias, lowest, sm.gr[a & 1], sm.beta[a & 1]);
                    else {
#ifndef C2_C
                        fetch(rows, tc, place_of(share, h, lane).col, x);
#endif
                        conv(x, rows, tc, a == slices - 1, share >= 8 ? v_conv : share < 6 ? k_conv : q_conv, ch, share, h, lane, sm.kq[a % 3], sm.v[a & 1]);
                    }
                }
                const Channels done = ch;
                ch = ch1; ch1 = ch2; ch2 = done;
                C2_GDP_MARK(INPUTS, k);
            }
            if (i >= 3) gated_norm(fused + (size_t)((i - 3) * B) * STRIDE, o_norm_w, out + (size_t)((i - 3) * B) * H * DV, sm.o[(i - 3) & 1], h, H, min(B, T - (i - 3) * B), w, lane, eps);
            C2_GDP_CLOCK(INPUTS, i);
            __syncthreads();
        }
    }
}

}  // namespace

bool gdp_pp_on() {
    static const bool on = [] {
        const char* e = std::getenv("NCX_C2_GDP");
        return !e || std::atoi(e) != 0;
    }();
    return on;
}

void launch_gdp_prefill(const __nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                        const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias, float* ssm,
                        const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_onorm, int T, int H, float decay_lower_bound, float eps,
                        cudaStream_t st) {
    if (T < 1) return;
    static const cudaError_t ready = cudaFuncSetAttribute(k_gdp_read, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Shared));
    if (ready == cudaSuccess)
        k_gdp_read<<<H, THREADS, sizeof(Shared), st>>>(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias, ssm, o_norm_w, d_onorm, T, H,
                                                       decay_lower_bound, eps);
    const cudaError_t e = ready != cudaSuccess ? ready : cudaPeekAtLastError();
    if (e != cudaSuccess) {  // a launch that is refused leaves the outputs of the pass before
        std::fprintf(stderr, "ncx: GDP reading kernel not launched (%zu bytes of shared memory): %s\n", sizeof(Shared), cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace ncx::c2
#endif  // !STRATA_USE_HIP

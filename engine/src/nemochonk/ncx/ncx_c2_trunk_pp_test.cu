// ncx_c2_trunk_pp_test.cu - checks and timings of the trunk products for reading (ncx_c2_trunk_pp.cu) on the real matrices of a GGUF
// file, against the former path of ncx_main.cu for more than 8 rows (decode to BF16, then cuBLAS: what the engine runs with
// NCX_C2_TPP=0) and the sums in double.  CMake target of the same name.
//
//   ncx_c2_trunk_pp_test <model.gguf> [checks] [speed] [pass] [--rows 9,17,100,512,1500,4096] [--layers N] [--scratch bytes] [--only role] [--mode 1|2]
//
//   checks  one matrix of each shape and format.  Error against the sums in double, for the former BF16 path, for the products of
//           the writing side (ncx_c2_trunk.cu) and for the new ones; the same bits whatever the number of rows, the working memory
//           and the grouping of matrices; nothing written outside the rows and columns asked for
//   speed   one matrix of each shape and format, former path and new products, then the sum for one token
//   pass    every matrix of the trunk, checked on 16 rows against the writing products and the former path; then every trunk product
//           of a pass, on the real matrices, kind by kind, then layer after layer
//   Name at least one: without any, the matrices are loaded and nothing is checked.
//   --mode: 1 int8, 2 FP16, as NCX_C2_TPP (both); --only: the matrices whose name, without its layer, holds this text; --layers: the first N layers in pass
//
// Pass: every check says "ok", the last line is "no failed check", exit code 0 ("WRONG" and 1: a check failed, 2: wrong argument, file or
// CUDA error).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "nc_kernels.cuh"
#include "nc_pdl.cuh"
#include "ncx_c2_trunk.hpp"
#include "ncx_c2_trunk_pp.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

using bf16 = __nv_bfloat16;
using namespace strata::nemochonk;  // the kernels of nc_kernels.cuh
namespace c2 = ncx::c2;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static constexpr float CLAMP = 16.0f;  // of the engine (ncx_main.cu)
static constexpr int H = 3072, ROW = 18528, KMAX = 12288;

static cudaStream_t g_st;
static cublasHandle_t g_cb;
static int g_bad = 0;
static c2::Scratch g_tmp;
static bf16* g_wbf = nullptr;    // the BF16 matrix of the former path (d_wscratch)

static float bf(const bf16& v) { return __bfloat162float(v); }
template <class T> static T* card(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static void to_card(void* d, const void* h, size_t bytes) {
    CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}
template <class T>
static std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ------------------------------------------------------------------------------------------------ the matrices
struct M {
    std::string role;
    int layer = -1, code = 0, N = 0, K = 0, count = 0;  // count: matrices of the same role, format and shape in the file
    bool mtp = false;                                   // of the prediction block, not of the trunk
    size_t bytes = 0;
    const uint8_t* gg = nullptr;                        // GGUF order, on the card (null when only the layout is kept)
    c2::Mat m;                                          // as the engine keeps it on the card
};
static std::vector<M> g_all;
static std::map<std::string, int> g_by_name;
static const M* lay(int l, const char* s) { auto it = g_by_name.find("layers." + std::to_string(l) + "." + s); return it == g_by_name.end() ? nullptr : &g_all[(size_t)it->second]; }

static bool load(ncx::Pack& pk, bool everything, const std::string& only) {
    static const char* const roles[] = {
        "attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta", "attention.wo", "attention.indexer.wk",
        "attention.indexer.wq_b", "ffn.ffn.w1", "ffn.ffn.w2", "shared_experts.w1", "shared_experts.w2", "routed_expert_down_proj", "routed_expert_up_proj"};
    size_t up = 0;
    std::map<std::string, int> seen;
    for (auto& t : pk.tensors) {
        std::string role = t.name;
        const bool mtp = role.rfind("mtp_layers.0.", 0) == 0;
        if (mtp && !everything) role = role.substr(4);
        if (role.rfind("layers.", 0) != 0) continue;
        const int layer = mtp ? 1000 : std::atoi(role.c_str() + 7);
        role = role.substr(role.find('.', 7) + 1);
        const size_t dot = role.rfind(".weight");
        if (dot == std::string::npos || dot + 7 != role.size()) continue;
        role.resize(dot);
        if (std::find_if(std::begin(roles), std::end(roles), [&](const char* r) { return role == r; }) == std::end(roles)) continue;
        if (!only.empty() && role.find(only) == std::string::npos) continue;
        if (!c2::tpp_supported(c2::layout_for(t.code), t.rows(), t.cols())) { std::printf("  %s: code %d, %lld x %lld: not for these products, skipped\n", t.name.c_str(), t.code, (long long)t.rows(), (long long)t.cols()); continue; }
        const std::string kind = role + (mtp ? " mtp " : " ") + std::to_string(t.code) + " " + std::to_string(t.rows()) + "x" + std::to_string(t.cols());
        auto it = seen.find(kind);
        if (it != seen.end()) { ++g_all[(size_t)it->second].count; if (!everything) continue; }
        M m;
        m.role = role; m.layer = layer; m.mtp = mtp; m.code = t.code; m.N = (int)t.rows(); m.K = (int)t.cols(); m.bytes = (size_t)t.bytes;
        uint8_t* d = card<uint8_t>(m.bytes);
        to_card(d, pk.ptr(t), m.bytes);
        m.gg = d;
        m.m.layout = c2::layout_for(m.code);
        m.m.N = m.N;
        m.m.K = m.K;
        m.m.raw = d;
        if (m.m.layout != m.code) {
            uint8_t* r = card<uint8_t>(c2::layout_bytes(m.m.layout, m.N, m.K));
            c2::launch_relayout(m.code, d, r, m.N, m.K, g_st);
            CK(cudaStreamSynchronize(g_st));
            m.m.raw = r;
            if (it != seen.end()) { CK(cudaFree(d)); m.gg = nullptr; }
        }
        up += m.bytes;
        if (it == seen.end()) { m.count = 1; seen[kind] = (int)g_all.size(); }
        g_by_name["layers." + std::to_string(layer) + "." + role] = (int)g_all.size();
        g_all.push_back(m);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    std::printf("%zu matrices on the card, %.3f GB, %.2f GiB free\n", g_all.size(), up / 1e9, fr / 1073741824.0);
    return !g_all.empty();
}
static std::vector<const M*> distinct() {
    std::vector<const M*> v;
    for (auto& m : g_all) if (m.count) v.push_back(&m);
    return v;
}
static const char* fmt(int code) {
    return code == ncx::C_Q4_K ? "Q4_K" : code == ncx::C_Q5_K ? "Q5_K" : code == ncx::C_Q6_K ? "Q6_K" : code == ncx::C_Q8_0 ? "Q8_0" : code == ncx::C_IQ4_XS ? "IQ4_XS" : "?";
}
static bool relu2_role(const std::string& r) { return r == "ffn.ffn.w2" || r == "shared_experts.w2"; }

// ------------------------------------------------------------------------------------------------ activations
// Row m does not depend on the number of rows.  Normal values with another scale per row, one in 700 thirty times larger; rows 5 to
// 11 of each 64 are hard: zeros, a single value, a constant, groups of zeros, tiny values, one huge value, one value per group
static bool hard(int m) { return (m & 63) >= 5 && (m & 63) <= 11; }
__device__ uint32_t mix(uint32_t h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    return h;
}
__global__ void k_fill(bf16* x, int rows, int K, uint32_t seed) {
    const int m = blockIdx.x, r = m & 63;
    if (m >= rows) return;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const uint32_t h = mix((uint32_t)m * 0x9E3779B1u + (uint32_t)k * 0x85ebca77u + seed), h2 = mix(h + 0x27d4eb2fu), h3 = mix(h2 + 0x165667b1u);
        const float u = ((float)(h >> 8) + 1.0f) * (1.0f / 16777217.0f), a = (float)(h2 >> 8) * (6.2831853f / 16777216.0f);
        float v = (0.4f + 0.02f * (float)(m % 37)) * sqrtf(-2.0f * logf(u)) * cosf(a);
        if (h3 % 700u == 0) v *= 30.0f;
        if (r == 5) v = 0.0f;
        if (r == 6) v = k == (int)(h3 % 1u) + (m * 131) % K ? 1.7f : 0.0f;
        if (r == 7) v = 0.8125f;
        if (r == 8 && ((k >> 5) & 1)) v = 0.0f;
        if (r == 9) v *= 1e-14f;
        if (r == 10 && k == (m * 57) % K) v = 5000.0f;
        if (r == 11 && (k & 31) != (m & 31)) v = 0.0f;
        x[(size_t)m * K + k] = __float2bfloat16_rn(v);
    }
}
static void fill(bf16* x, int rows, int K, uint32_t seed) {
    k_fill<<<rows, 256, 0, g_st>>>(x, rows, K, seed);
    CK(cudaStreamSynchronize(g_st));
}

// ------------------------------------------------------------------------------------------------ products
static int g_launches = 0;
static void former(const M& m, const bf16* x, bf16* xact, int rows, bf16* y, bool act) {  // ncx_main.cu: qlin, qlin_act
    if (m.m.layout == c2::L_Q6_K) c2::launch_layout_decode_bf16(m.m.raw, m.N, m.K, g_wbf, g_st);
    else ncx::launch_decode_bf16(m.code, m.m.raw, m.N, m.K, false, nullptr, g_wbf, g_st);
    if (act) { nc_clamped_relu2_inplace(xact, (int64_t)rows * m.K, CLAMP, g_st); x = xact; ++g_launches; }
    nc_bf16_linear(g_cb, x, g_wbf, y, rows, m.N, m.K, g_st);
    g_launches += 2;
}
static void fresh(const M& m, const bf16* x, int rows, bf16* y, bool act) { c2::launch_tpp(m.m, c2::Act(x, act, CLAMP), rows, y, m.N, g_tmp, g_st); }
static const char* const MODE[3] = {"former", "int8", "FP16"};  // tpp_set_mode
static std::vector<int> g_modes = {1, 2};

// ------------------------------------------------------------------------------------------------ checks
// The sums in double: rows of x (already double) times the decoded matrix
__global__ void k_exact(const float* w, const double* x, int N, int K, int R, double* y) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t)N * R) return;
    const float* pw = w + (i % N) * K;
    const double* px = x + (i / N) * K;
    double s = 0;
    for (int k = 0; k < K; ++k) s += (double)pw[k] * px[k];
    y[i] = s;
}
template <class T>
__global__ void k_differ(const T* a, int lda, const T* b, int ldb, int rows, int N, unsigned* count) {  // values with other bits
    const int m = blockIdx.x;
    unsigned c = 0;
    for (int n = threadIdx.x; n < N; n += blockDim.x) {
        const T u = a[(size_t)m * lda + n], v = b[(size_t)m * ldb + n];
        if constexpr (sizeof(T) == 2) c += __bfloat16_as_ushort(u) != __bfloat16_as_ushort(v);
        else c += __float_as_uint(u) != __float_as_uint(v);
    }
    if (c) atomicAdd(count, c);
}
template <class T>
static unsigned differ(const T* a, int lda, const T* b, int ldb, int rows, int N) {
    static unsigned* d = card<unsigned>(1);
    CK(cudaMemsetAsync(d, 0, 4, g_st));
    k_differ<T><<<rows, 256, 0, g_st>>>(a, lda, b, ldb, rows, N, d);
    CK(cudaStreamSynchronize(g_st));
    unsigned c = 0;
    CK(cudaMemcpy(&c, d, 4, cudaMemcpyDeviceToHost));
    return c;
}
// bytes other than 0xFF in the columns N .. ld - 1 of all rows and in the rows after the last one
__global__ void k_touched(const uint16_t* y, int ld, int N, int rows, int rows_all, unsigned* count) {
    const int m = blockIdx.x;
    unsigned c = 0;
    for (int n = m < rows ? N + threadIdx.x : threadIdx.x; n < ld; n += blockDim.x) c += y[(size_t)m * ld + n] != 0xFFFFu;
    if (c && m < rows_all) atomicAdd(count, c);
}

static void verdict(const char* what, bool ok, const char* detail = "") {
    if (!ok) ++g_bad;
    std::printf("    %-74s %s%s\n", what, ok ? "ok" : "WRONG", detail);
}
struct Err { double all, worst; };  // over the ordinary rows: L2 of the difference over L2 of the reference; the worst row
template <class T>
static Err error_of(const std::vector<T>& y, const std::vector<double>& ref, const std::vector<int>& rows, int N, bool of_hard) {
    double d = 0, r = 0, worst = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (hard(rows[i]) != of_hard) continue;
        double di = 0, ri = 0;
        for (int n = 0; n < N; ++n) {
            double v;
            if constexpr (sizeof(T) == 2) v = bf(y[i * N + n]); else v = (double)y[i * N + n];
            const double e = v - ref[i * N + n];
            di += e * e;
            ri += ref[i * N + n] * ref[i * N + n];
        }
        d += di;
        r += ri;
        if (ri > 0) worst = std::max(worst, std::sqrt(di / ri));
        else if (di > 0) worst = 1e9;
    }
    return {r > 0 ? std::sqrt(d / r) : 0.0, worst};
}
template <class T>
static std::vector<T> gather(const T* y, int ld, const std::vector<int>& rows, int N) {
    std::vector<T> v(rows.size() * N);
    CK(cudaDeviceSynchronize());
    for (size_t i = 0; i < rows.size(); ++i) CK(cudaMemcpy(v.data() + i * N, y + (size_t)rows[i] * ld, N * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

static void checks(const std::vector<int>& Ms) {
    const int Mx = *std::max_element(Ms.begin(), Ms.end());
    std::printf("\n== checks: relative error = L2 norm of the difference over the L2 norm of the sums in double, all rows of the matrix, 64 rows of activations out of %d ==\n", Mx);
    std::vector<int> rows;  // the rows compared with the sums in double
    for (int i = 0; i < 64; ++i) rows.push_back(i < 20 ? i : i == 63 ? Mx - 1 : (i * 613 + 29) % Mx);
    for (int& r : rows) r = std::min(r, Mx - 1);
    const auto list = distinct();
    size_t max_n = ROW, max_nk = 0;
    for (auto* m : list) { max_n = std::max(max_n, (size_t)m->N); max_nk = std::max(max_nk, (size_t)m->N * m->K); }
    constexpr int GAP = 40;
    const size_t ny = (size_t)(Mx + 1) * (max_n + GAP);
    bf16 *dx = card<bf16>((size_t)Mx * KMAX), *dxa = card<bf16>((size_t)Mx * KMAX), *yb = card<bf16>(ny);
    float *ya = card<float>(ny), *yc = card<float>(ny), *dw = card<float>(max_nk), *xf = card<float>((size_t)Mx * KMAX);
    double *dd = card<double>(rows.size() * KMAX), *dy = card<double>(rows.size() * max_n);
    unsigned* cnt = card<unsigned>(1);
    std::printf("  over all ordinary rows, then the worst one, then the worst of the hard rows\n");
    for (const M* pm : list) {
        const M& m = *pm;
        const bool act = relu2_role(m.role);
        const int N = m.N, K = m.K, ld = N + GAP;
        fill(dx, Mx, K, 3u + (uint32_t)N);
        // references: the activations themselves, and rounded to int8 per 32 values
        std::vector<double> xd(rows.size() * K), xq(rows.size() * K);
        {
            std::vector<bf16> xs(K);
            for (size_t i = 0; i < rows.size(); ++i) {
                CK(cudaMemcpy(xs.data(), dx + (size_t)rows[i] * K, K * 2, cudaMemcpyDeviceToHost));
                for (int b = 0; b < K; b += 32) {
                    float v[32], am = 0;
                    for (int k = 0; k < 32; ++k) {
                        const float x = bf(xs[b + k]);
                        double e = x;
                        v[k] = x;
                        if (act) {
                            const double c = CLAMP * std::tanh((double)x / CLAMP);
                            e = c > 0 ? c * c : 0.0;
                            v[k] = (float)e;
                        }
                        xd[i * K + b + k] = e;
                        am = std::max(am, std::fabs(v[k]));
                    }
                    const float d = am > 0 ? am * (1.0f / 127.0f) : 0.f, inv = am > 0 ? 127.0f / am : 0.f;
                    for (int k = 0; k < 32; ++k) xq[i * K + b + k] = (double)d * std::max(-127.0f, std::min(127.0f, std::nearbyintf(v[k] * inv)));
                }
            }
        }
        ncx::launch_decode_f32(m.code, m.gg, N, K, false, nullptr, dw, g_st);
        auto exact = [&](const std::vector<double>& x) {
            to_card(dd, x.data(), x.size() * 8);
            const int64_t n = (int64_t)N * (int64_t)rows.size();
            k_exact<<<(unsigned)((n + 255) / 256), 256, 0, g_st>>>(dw, dd, N, K, (int)rows.size(), dy);
            return fetch(dy, (size_t)n);
        };
        const std::vector<double> ref = exact(xd), refq = exact(xq);

        // the former path
        CK(cudaMemcpyAsync(dxa, dx, (size_t)Mx * K * 2, cudaMemcpyDeviceToDevice, g_st));
        former(m, dx, dxa, Mx, yb, act);
        const auto y_old = gather(yb, N, rows, N);
        // the writing products, 8 rows at a time
        std::vector<float> y_wr(rows.size() * N);
        {
            for (size_t i = 0; i < rows.size(); i += 8) {
                for (size_t j = 0; j < 8; ++j) CK(cudaMemcpyAsync(dxa + j * K, dx + (size_t)rows[i + j] * K, K * 2, cudaMemcpyDeviceToDevice, g_st));
                c2::launch_lin(m.m, c2::Act(dxa, act, CLAMP), 8, yc, g_st);
                CK(cudaStreamSynchronize(g_st));
                CK(cudaMemcpy(y_wr.data() + i * N, yc, (size_t)8 * N * 4, cudaMemcpyDeviceToHost));
            }
        }
        const Err eo = error_of(y_old, ref, rows, N, false), ew = error_of(y_wr, ref, rows, N, false), eq = error_of(refq, ref, rows, N, false), ewi = error_of(y_wr, refq, rows, N, false);
        char sh[48];
        std::snprintf(sh, sizeof sh, "%dx%d%s", N, K, m.mtp ? " (MTP)" : "");
        std::printf("  %s, %s, %s%s: BF16 (former path) %.3e %.3e %.1e; writing products %.3e %.3e %.1e; activations rounded to int8, exact sums %.3e\n", m.role.c_str(), fmt(m.code), sh, act ? ", relu2" : "",
                    eo.all, eo.worst, error_of(y_old, ref, rows, N, true).worst, ew.all, ew.worst, error_of(y_wr, ref, rows, N, true).worst, eq.all);
        for (const int mode : g_modes) {
        const bool half = mode == 2 || m.code == ncx::C_Q6_K;  // Q6_K goes in FP16 in both modes: checked once
        if (half && mode != g_modes.back()) continue;
        c2::tpp_set_mode(mode);
        // the new products: FP32 output with a gap after each row, then BF16
        CK(cudaMemsetAsync(ya, 0xFF, (size_t)(Mx + 1) * ld * 4, g_st));
        c2::launch_tpp(m.m, c2::Act(dx, act, CLAMP), Mx, ya, ld, g_tmp, g_st);
        CK(cudaStreamSynchronize(g_st));
        CK(cudaGetLastError());
        const auto y_new = gather(ya, ld, rows, N);
        CK(cudaMemsetAsync(yb, 0xFF, (size_t)(Mx + 1) * ld * 2, g_st));
        c2::launch_tpp(m.m, c2::Act(dx, act, CLAMP), Mx, yb, ld, g_tmp, g_st);
        const auto y_newb = gather(yb, ld, rows, N);
        const Err en = error_of(y_new, ref, rows, N, false), eb = error_of(y_newb, ref, rows, N, false), hn = error_of(y_new, ref, rows, N, true);
        std::printf("   %s: FP32 output %.3e %.3e %.1e; BF16 output %.3e %.3e\n", MODE[half ? 2 : 1], en.all, en.worst, hn.worst, eb.all, eb.worst);
        char s[200];
        if (!half) {
            const Err ei = error_of(y_new, refq, rows, N, false), hi = error_of(y_new, refq, rows, N, true);
            std::snprintf(s, sizeof s, "  (%.1e, worst row %.1e, hard rows %.1e; writing products %.1e)", ei.all, ei.worst, hi.worst, ewi.all);
            verdict("against the sums in double of the rounded activations, below 5e-4", ei.all < 5e-4 && ei.worst < 2e-3 && hi.worst < 5e-3, s);
        } else {
            std::snprintf(s, sizeof s, "  (hard rows %.1e)", hn.worst);
            verdict("against the exact sums, below 1.5e-3", en.all < 1.5e-3 && en.worst < 3e-3 && hn.worst < 5e-2, s);
        }

        // nothing outside; the same bits again, in BF16, from float activations, for fewer rows, in less working memory
        auto touched = [&](const void* y, int wds, int nrows) {
            CK(cudaMemsetAsync(cnt, 0, 4, g_st));
            k_touched<<<Mx + 1, 256, 0, g_st>>>(static_cast<const uint16_t*>(y), ld * wds, N * wds, nrows, Mx + 1, cnt);
            return fetch(cnt, 1)[0];
        };
        bool clean = touched(ya, 2, Mx) == 0 && touched(yb, 1, Mx) == 0;
        std::vector<bf16> want(y_new.size());
        for (size_t i = 0; i < want.size(); ++i) want[i] = __float2bfloat16(y_new[i]);
        bool same = std::memcmp(want.data(), y_newb.data(), want.size() * 2) == 0;
        verdict("BF16 output: the float output, rounded", same);
        std::string bad;
        for (int mm : Ms) {
            CK(cudaMemsetAsync(yc, 0xFF, (size_t)(Mx + 1) * ld * 4, g_st));
            c2::launch_tpp(m.m, c2::Act(dx, act, CLAMP), mm, yc, ld, g_tmp, g_st);
            const unsigned c = differ(yc, ld, ya, ld, mm, N);
            if (c) bad += " " + std::to_string(mm) + " rows: " + std::to_string(c) + " values;";
            clean = clean && touched(yc, 2, mm) == 0;
        }
        verdict("the same bits whatever the number of rows, and when launched again", bad.empty(), bad.c_str());
        {
            c2::Scratch small = g_tmp;
            small.bytes = c2::tpp_scratch_min(K) + ((size_t)5 << 20);
            nc_bf16_to_f32(dx, xf, (int64_t)Mx * K, g_st);
            CK(cudaMemsetAsync(yc, 0xFF, (size_t)(Mx + 1) * ld * 4, g_st));
            c2::launch_tpp(m.m, c2::Act(xf, act, CLAMP), Mx, yc, ld, small, g_st);
            const unsigned c = differ(yc, ld, ya, ld, Mx, N);
            verdict("the same bits from float activations and in the least working memory", c == 0);
            clean = clean && touched(yc, 2, Mx) == 0;
        }
        verdict("nothing written outside the rows and columns of the product", clean);
        std::fflush(stdout);
        }
    }
    // the inputs of a GDP layer and of a DSA layer together
    for (int kind = 0; kind < 2; ++kind) {
        static const char* const in[2][6] = {{"attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta"}, {"attention.wq", "attention.wk", "attention.wv", "attention.indexer.wk", nullptr, nullptr}};
        for (int l = 0; l < 64; ++l) {
            c2::Mat w[6];
            int n = 0;
            for (; n < 6 && in[kind][n]; ++n) {
                const M* m = nullptr;  // any layer will do: the matrices of a kind have the same shape
                for (auto& a : g_all) if (a.role == in[kind][n] && (kind == 0 ? a.N > 256 || n >= 3 : n == 0 || a.N <= 256)) { m = &a; break; }
                if (!m) break;
                w[n] = m->m;
            }
            if (n < (kind ? 4 : 6)) break;
            fill(dx, Mx, H, 77);
            for (const int mode : g_modes) {
            c2::tpp_set_mode(mode);
            bool ok = true;
            int total = 0;
            for (int i = 0; i < n; ++i) total += w[i].N;
            for (int mm : Ms) {
                bf16* y[6];
                int ld[6], o = 0;
                for (int i = 0; i < n; ++i) { y[i] = yb + o; ld[i] = total; o += w[i].N; }
                CK(cudaMemsetAsync(yb, 0xFF, (size_t)(Mx + 1) * total * 2, g_st));
                if (kind == 0) c2::launch_tpp_gdp_inputs(w, dx, mm, yb, g_tmp, g_st);
                else c2::launch_tpp_many(w, y, ld, n, c2::Act(dx), mm, g_tmp, g_st);
                bf16* one = reinterpret_cast<bf16*>(yc);
                for (int i = 0; i < n; ++i) {
                    c2::launch_tpp(w[i], c2::Act(dx), mm, one, w[i].N, g_tmp, g_st);
                    ok = ok && differ(one, w[i].N, y[i], total, mm, w[i].N) == 0;
                }
            }
            std::printf("  %s, %s\n", kind ? "the four inputs of a DSA layer in one call" : "the six inputs of a GDP layer in one call", MODE[mode]);
            verdict("the bits of the separate products, for every number of rows", ok && (kind || total == ROW));
            }
            break;
        }
    }
    CK(cudaDeviceSynchronize());
    for (void* p : {(void*)dx, (void*)dxa, (void*)yb, (void*)ya, (void*)yc, (void*)dw, (void*)xf, (void*)dd, (void*)dy, (void*)cnt}) CK(cudaFree(p));
}

// Every matrix of the trunk, 16 rows of activations: int8 against the writing products, which have the same arithmetic; FP16 against
// the former path, whose own error is the larger one
__global__ void k_gap(const float* a, const float* b, int N, double2* out) {  // a block per row: sums of (a - b)^2 and of b^2
    __shared__ double2 s[256];
    double2 t = make_double2(0.0, 0.0);
    for (int n = threadIdx.x; n < N; n += 256) {
        const double u = a[(size_t)blockIdx.x * N + n], v = b[(size_t)blockIdx.x * N + n];
        t.x += (u - v) * (u - v);
        t.y += v * v;
    }
    s[threadIdx.x] = t;
    __syncthreads();
    for (int h = 128; h; h >>= 1) {
        if ((int)threadIdx.x < h) { s[threadIdx.x].x += s[threadIdx.x + h].x; s[threadIdx.x].y += s[threadIdx.x + h].y; }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = s[0];
}
static void every_matrix() {
    constexpr int R = 16;
    bf16 *x = card<bf16>((size_t)R * KMAX), *xa = card<bf16>((size_t)R * KMAX), *yb = card<bf16>((size_t)R * KMAX);
    float *a = card<float>((size_t)R * KMAX), *b = card<float>((size_t)R * KMAX);
    double2* g = card<double2>(R);
    double worst[2] = {0, 0}, row[2] = {0, 0};
    std::string which[2];
    for (const M& m : g_all) {
        const bool act = relu2_role(m.role);
        fill(x, R, m.K, 11u + (uint32_t)m.layer);
        for (int mode = 1; mode <= 2; ++mode) {
            const bool half = mode == 2 || m.code == ncx::C_Q6_K;
            if (half && mode == 1) continue;
            c2::tpp_set_mode(mode);
            c2::launch_tpp(m.m, c2::Act(x, act, CLAMP), R, a, m.N, g_tmp, g_st);
            if (half) {
                CK(cudaMemcpyAsync(xa, x, (size_t)R * m.K * 2, cudaMemcpyDeviceToDevice, g_st));
                former(m, x, xa, R, yb, act);
                nc_bf16_to_f32(yb, b, (int64_t)R * m.N, g_st);
            } else for (int r = 0; r < R; r += 8) c2::launch_lin(m.m, c2::Act(x + (size_t)r * m.K, act, CLAMP), 8, b + (size_t)r * m.N, g_st);
            k_gap<<<R, 256, 0, g_st>>>(a, b, m.N, g);
            const auto v = fetch(g, R);
            double d = 0, n = 0;
            for (int r = 0; r < R; ++r) {
                if (hard(r)) continue;
                d += v[r].x;
                n += v[r].y;
                row[mode - 1] = std::max(row[mode - 1], std::sqrt(v[r].x / v[r].y));
            }
            const double e = std::sqrt(d / n);
            if (!(e <= worst[mode - 1])) { worst[mode - 1] = e; which[mode - 1] = "layer " + std::to_string(m.layer) + " " + m.role; }
        }
    }
    CK(cudaGetLastError());
    std::printf("\n== every matrix of the trunk (%zu), %d rows: relative difference of the worst matrix, of the worst row ==\n", g_all.size(), R);
    char s[200];
    std::snprintf(s, sizeof s, "  (%.1e, row %.1e; %s)", worst[0], row[0], which[0].c_str());
    verdict("int8 against the writing products, below 5e-4", worst[0] < 5e-4 && row[0] < 2e-3, s);
    std::snprintf(s, sizeof s, "  (%.1e, row %.1e; %s)", worst[1], row[1], which[1].c_str());
    verdict("FP16 against the former path, below 4e-3", worst[1] < 4e-3 && row[1] < 1e-2, s);
    for (void* p : {(void*)x, (void*)xa, (void*)yb, (void*)a, (void*)b, (void*)g}) CK(cudaFree(p));
}

// ------------------------------------------------------------------------------------------------ timings
static cudaEvent_t g_a, g_b;
static double timed(const std::function<void()>& f, int passes = 3) {  // microseconds on the card
    double best = 1e18;
    for (int i = 0; i < passes; ++i) {
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(g_a, g_st));
        f();
        CK(cudaEventRecord(g_b, g_st));
        CK(cudaEventSynchronize(g_b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, g_a, g_b));
        best = std::min(best, 1000.0 * ms);
    }
    CK(cudaGetLastError());
    return best;
}

static void speed(const std::vector<int>& Ms) {
    const int Mx = *std::max_element(Ms.begin(), Ms.end());
    std::printf("\n== each product alone: us, and 10^12 multiplications per second ==\n");
    bf16 *dx = card<bf16>((size_t)Mx * KMAX), *dxa = card<bf16>((size_t)Mx * KMAX), *y = card<bf16>((size_t)Mx * ROW);
    fill(dx, Mx, KMAX, 5);
    std::vector<double> sum(Ms.size() * 3);
    std::printf("  %-24s %-6s %-12s  x", "role", "format", "shape");
    for (int mm : Ms) std::printf(" | %5d rows: former, int8, FP16                ", mm);
    std::printf("\n");
    for (const M* pm : distinct()) {
        const M& m = *pm;
        if (m.mtp) continue;
        const bool act = relu2_role(m.role);
        char sh[32];
        std::snprintf(sh, sizeof sh, "%dx%d", m.N, m.K);
        std::printf("  %-24s %-6s %-12s %2d", m.role.c_str(), fmt(m.code), sh, m.count);
        for (size_t i = 0; i < Ms.size(); ++i) {
            const double mac = (double)m.N * m.K * Ms[i] * 1e-6;
            std::printf(" |");
            for (int mode = 0; mode < 3; ++mode) {
                c2::tpp_set_mode(mode);
                const double t = timed([&] { if (mode) fresh(m, dx, Ms[i], y, act); else former(m, dx, dxa, Ms[i], y, act); });
                std::printf(" %8.1f %5.1f ", t, mac / t);
                sum[i * 3 + mode] += t * m.count / Ms[i];
            }
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    std::printf("  sum for one token, us:                        ");
    for (size_t i = 0; i < Ms.size(); ++i) std::printf(" | %8.1f        %8.1f        %8.1f       ", sum[i * 3], sum[i * 3 + 1], sum[i * 3 + 2]);
    std::printf("\n");
    for (void* p : {(void*)dx, (void*)dxa, (void*)y}) CK(cudaFree(p));
}

static bool is_gdp(int l) { return lay(l, "attention.wgate") != nullptr; }
static bool is_dsa(int l) { return !is_gdp(l) && lay(l, "attention.wq") != nullptr; }
static const char* const GDP_IN[6] = {"attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta"};
static const char* const DSA_IN[4] = {"attention.wq", "attention.wk", "attention.wv", "attention.indexer.wk"};

static void pass(const std::vector<int>& Ms, int layers) {
    const int Mx = *std::max_element(Ms.begin(), Ms.end());
    std::printf("\n== the trunk products of a pass, on the matrices of every layer (us per token; former: decode, cuBLAS, activation, columns side by side) ==\n");
    bf16 *x = card<bf16>((size_t)Mx * KMAX), *xa = card<bf16>((size_t)Mx * KMAX), *y = card<bf16>((size_t)Mx * ROW), *y2 = card<bf16>((size_t)Mx * ROW), *router = card<bf16>((size_t)512 * H);
    fill(x, Mx, KMAX, 5);
    fill(router, 512, H, 9);
    int nl = 0;
    for (auto& m : g_all) nl = std::max(nl, m.layer + 1);
    nl = std::min(nl, layers);
    using F = std::function<void(int, int, int)>;  // layer, rows, mode
    auto one = [&](const char* s, bool act = false) { return [=](int l, int mm, int nw) { const M* m = lay(l, s); if (!m) return; if (nw) fresh(*m, x, mm, y, act); else former(*m, x, xa, mm, y, act); }; };
    const F gdp = [=](int l, int mm, int nw) {
        if (!is_gdp(l)) return;
        if (nw) {
            c2::Mat w[6];
            for (int i = 0; i < 6; ++i) w[i] = lay(l, GDP_IN[i])->m;
            c2::launch_tpp_gdp_inputs(w, x, mm, y, g_tmp, g_st);
            return;
        }
        bf16* o[6];
        int n[6];
        size_t at = 0;
        for (int i = 0; i < 6; ++i) { const M* m = lay(l, GDP_IN[i]); n[i] = m->N; o[i] = y + at; at += (size_t)m->N * mm; former(*m, x, xa, mm, o[i], false); }
        ncx::launch_pack_6_bf16(o[0], n[0], o[1], n[1], o[2], n[2], o[3], n[3], o[4], n[4], o[5], n[5], y2, mm, g_st);
        ++g_launches;
    };
    const F dsa = [=](int l, int mm, int nw) {
        if (!is_dsa(l)) return;
        c2::Mat w[4];
        bf16* o[4];
        int ld[4];
        size_t at = 0;
        for (int i = 0; i < 4; ++i) { const M* m = lay(l, DSA_IN[i]); w[i] = m->m; ld[i] = m->N; o[i] = y + at; at += (size_t)m->N * mm; if (!nw) former(*m, x, xa, mm, o[i], false); }
        if (nw) c2::launch_tpp_many(w, o, ld, 4, c2::Act(x), mm, g_tmp, g_st);
    };
    const F wo = one("attention.wo");
    struct Kind { const char* name; F f; };
    const std::vector<Kind> kinds = {
        {"GDP: q, k, v, gate, alpha, beta", gdp},
        {"GDP: output", [=](int l, int mm, int nw) { if (is_gdp(l)) wo(l, mm, nw); }},
        {"DSA: q, k, v, k of the indexer", dsa},
        {"DSA: q of the indexer", one("attention.indexer.wq_b")},
        {"DSA: output", [=](int l, int mm, int nw) { if (is_dsa(l)) wo(l, mm, nw); }},
        {"dense: w1", one("ffn.ffn.w1")},
        {"dense: w2", one("ffn.ffn.w2", true)},
        {"shared expert: w1", one("shared_experts.w1")},
        {"shared expert: w2", one("shared_experts.w2", true)},
        {"latents: down", one("routed_expert_down_proj")},
        {"latents: up", one("routed_expert_up_proj")},
        {"router (BF16 in all)", [=](int l, int mm, int) { if (lay(l, "routed_expert_down_proj")) nc_bf16_linear(g_cb, x, router, y, mm, 512, H, g_st); }},
    };
    std::printf("  %-34s", "");
    for (int mm : Ms) std::printf(" | %5d rows: former, int8, FP16", mm);
    std::printf("\n");
    std::vector<double> sum(Ms.size() * 3);
    for (const auto& k : kinds) {
        std::printf("  %-34s", k.name);
        for (size_t i = 0; i < Ms.size(); ++i) {
            std::printf(" |");
            for (int mode = 0; mode < 3; ++mode) {
                c2::tpp_set_mode(mode);
                const double t = timed([&] { for (int l = 0; l < nl; ++l) k.f(l, Ms[i], mode); }) / Ms[i];
                sum[i * 3 + mode] += t;
                std::printf(" %9.2f", t);
            }
            std::printf(" ");
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    std::printf("  %-34s", "sum");
    for (size_t i = 0; i < Ms.size(); ++i) std::printf(" | %9.2f %9.2f %9.2f ", sum[i * 3], sum[i * 3 + 1], sum[i * 3 + 2]);
    std::printf("\n  %-34s", "one pass, layer after layer");
    for (int mm : Ms) {
        std::printf(" |");
        for (int mode = 0; mode < 3; ++mode) {
            c2::tpp_set_mode(mode);
            std::printf(" %9.2f", timed([&] { for (int l = 0; l < nl; ++l) for (const auto& k : kinds) k.f(l, mm, mode); }, 2) / mm);
        }
        std::printf(" ");
    }
    std::printf("\n");
    for (void* p : {(void*)x, (void*)xa, (void*)y, (void*)y2, (void*)router}) CK(cudaFree(p));
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx_c2_trunk_pp_test <model.gguf> [checks] [speed] [pass] [--rows 9,17,100,512,1500,4096] [--layers N] [--scratch bytes] [--only role] [--mode 1|2]\n"); return 2; }
    bool what[3] = {};
    std::vector<int> Ms;
    int layers = 1 << 20;
    size_t scratch = (size_t)9216 * 3072 * 2;
    std::string only;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "checks") what[0] = true;
        else if (a == "speed") what[1] = true;
        else if (a == "pass") what[2] = true;
        else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--scratch" && i + 1 < argc) scratch = (size_t)std::atoll(argv[++i]);
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--mode" && i + 1 < argc) g_modes = {std::atoi(argv[++i])};
        else if (a == "--rows" && i + 1 < argc) { for (const char* s = argv[++i]; *s; ) { Ms.push_back(std::max(1, std::atoi(s))); while (*s && *s != ',') ++s; if (*s) ++s; } }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (Ms.empty()) Ms = {9, 17, 100, 512, 1500, 4096};
    CK(cudaStreamCreate(&g_st));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    if (cublasCreate(&g_cb) != CUBLAS_STATUS_SUCCESS || cublasSetStream(g_cb, g_st) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cuBLAS\n"); return 2; }
    ncpdl::g_on = 1;  // as the engine on a card of compute capability 9.0 or later
    c2::trunk_scratch(g_st);
    {
        ncx::Pack pk;
        std::string err;
        if (!pk.open(argv[1], err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        if (!load(pk, what[2], only)) return 2;
    }
    g_wbf = card<bf16>((size_t)KMAX * H);
    g_tmp.bytes = scratch;
    g_tmp.p = card<uint8_t>(scratch);
    std::printf("working memory of the new products: %.1f MB; of the former path: %.1f MB\n", scratch / 1e6, KMAX * (double)H * 2 / 1e6);
    if (what[0]) checks(Ms);
    if (what[1]) speed(Ms);
    if (what[2]) every_matrix();
    if (what[2]) pass(Ms, layers);
    std::printf(g_bad ? "\n%d CHECKS FAILED\n" : "\nno failed check\n", g_bad);
    return g_bad ? 1 : 0;
}

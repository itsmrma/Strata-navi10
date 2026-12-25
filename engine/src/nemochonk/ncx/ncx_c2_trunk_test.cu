// ncx_c2_trunk_test.cu - checks and timings of the trunk products for writing (ncx_c2_trunk.cu) on the real matrices of a GGUF file,
// against the former products (k_gemv_iq_q8 of ncx_iq_trunk.cuh, BF16 for the matrices kept decoded: what the engine runs with
// NCX_C2_TRUNK=0) and the sums in double.  CMake target of the same name.
//
//   ncx_c2_trunk_test <model.gguf> [checks] [speed] [token] [launch] [--rows 1,2,4,8] [--layers N]
//
//   checks  against the former kernel and against the sums in double; the same bits for 1 to 8 rows, in launches and in captured
//           graphs (other shapes of kernels), for the products of several matrices and for the residual write; the rounding of the
//           activations and the layout of Q6_K bit for bit
//   speed   every shape and format of the trunk, former and new products, in plain launches and in captured graphs.  The real matrix
//           is repeated in a buffer larger than the L2 of the card and the products walk it
//   token   every product of the trunk for one pass, layer after layer, on the matrices of the file
//   launch  what an empty launch costs
//   none of these words: all four.  --rows: rows per pass in speed and token (1); --layers: the first N layers in token (all)
//
// Pass: every check says "ok", the last line is "ALL CHECKS PASS", exit code 0 ("DIFFERENT" and 1: a check failed or the model cannot be
// read, 2: wrong argument or CUDA error).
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
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

using bf16 = __nv_bfloat16;
using namespace strata::nemochonk;  // the kernels of nc_kernels.cuh
namespace c2 = ncx::c2;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static constexpr float CLAMP = 16.0f;  // of the engine (ncx_main.cu)
static constexpr int H = 3072, ROW = 18528;

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float bf(const bf16& v) { return __bfloat162float(v); }

__global__ void k_nothing(int) {}

// Finished on return: cudaMemcpy from pageable memory and cudaMemset may return before the card is done, and the kernels run on a
// stream that does not wait for them
static void to_card(void* d, const void* h, size_t bytes) {
    CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}
static void fill_card(void* d, int v, size_t bytes) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(d, v, bytes));
    CK(cudaDeviceSynchronize());
}

// ------------------------------------------------------------------------------------------------ the matrices
struct M {
    std::string name, role;
    int layer = -1, code = 0, N = 0, K = 0;
    size_t bytes = 0;            // GGUF
    const uint8_t* gg = nullptr; // on the card, GGUF order
    c2::Mat m;                   // on the card, layout of the new products
    const bf16* dec = nullptr;   // on the card, decoded: the former path keeps these as BF16 (latents, k and v of the DSA layers, indexer)
};
static std::vector<M> g_all;
static std::map<std::string, int> g_by_name;
static cudaStream_t g_st;
static cublasHandle_t g_cb;
static int g_bad = 0;

static const M* get(const std::string& n) { auto it = g_by_name.find(n); return it == g_by_name.end() ? nullptr : &g_all[(size_t)it->second]; }
static const M* lay(int l, const char* s) { return get("layers." + std::to_string(l) + "." + s); }

static bool load(ncx::Pack& pk, bool with_former) {
    static const char* const roles[] = {
        "attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta", "attention.wo", "attention.indexer.wk",
        "attention.indexer.wq_b", "ffn.ffn.w1", "ffn.ffn.w2", "shared_experts.w1", "shared_experts.w2", "routed_expert_down_proj", "routed_expert_up_proj", "output"};
    size_t up = 0, extra = 0;
    for (auto& t : pk.tensors) {
        std::string role = t.name;
        int layer = -1;
        if (role.rfind("layers.", 0) == 0) {
            layer = std::atoi(role.c_str() + 7);
            role = role.substr(role.find('.', 7) + 1);
        }
        const size_t dot = role.rfind(".weight");
        if (dot == std::string::npos || dot + 7 != role.size()) continue;
        role.resize(dot);
        if (std::find_if(std::begin(roles), std::end(roles), [&](const char* r) { return role == r; }) == std::end(roles)) continue;
        if (!c2::trunk_supported(t.code, t.rows(), t.cols())) { std::printf("  %s: code %d, %lld x %lld: not for these products, skipped\n", t.name.c_str(), t.code, (long long)t.rows(), (long long)t.cols()); continue; }
        M m;
        m.name = t.name; m.role = role; m.layer = layer; m.code = t.code; m.N = (int)t.rows(); m.K = (int)t.cols(); m.bytes = (size_t)t.bytes;
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, m.bytes));
        to_card(d, pk.ptr(t), m.bytes);
        up += m.bytes;
        m.gg = d;
        m.m.layout = c2::layout_for(m.code);
        m.m.N = m.N;
        m.m.K = m.K;
        m.m.raw = d;
        if (m.m.layout != m.code) {
            uint8_t* r = nullptr;
            const size_t rb = c2::layout_bytes(m.m.layout, m.N, m.K);
            CK(cudaMalloc(&r, rb));
            c2::launch_relayout(m.code, d, r, m.N, m.K, g_st);
            CK(cudaStreamSynchronize(g_st));
            m.m.raw = r;
            extra += rb;
        }
        const bool as_bf16 = role == "routed_expert_down_proj" || role == "routed_expert_up_proj" || role == "attention.indexer.wk" || role == "attention.indexer.wq_b" ||
                             ((role == "attention.wk" || role == "attention.wv") && m.N == 256);
        if (with_former && as_bf16) {
            bf16* b = nullptr;
            CK(cudaMalloc(&b, (size_t)m.N * m.K * 2));
            ncx::launch_decode_bf16(m.code, d, m.N, m.K, false, nullptr, b, g_st);
            CK(cudaStreamSynchronize(g_st));
            m.dec = b;
            extra += (size_t)m.N * m.K * 2;
        }
        g_by_name[role == "output" ? "output" : "layers." + std::to_string(layer) + "." + role] = (int)g_all.size();
        g_all.push_back(m);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    std::printf("%zu matrices of the trunk, %.3f GB on the card, %.3f GB of second copies for the comparison, %.2f GiB free\n", g_all.size(), up / 1e9, extra / 1e9, fr / 1073741824.0);
    return !g_all.empty();
}
// one matrix of each role, format and shape
static std::vector<const M*> distinct() {
    std::vector<const M*> v;
    std::map<std::string, bool> seen;
    for (auto& m : g_all) {
        const std::string k = m.role + " " + std::to_string(m.code) + " " + std::to_string(m.N) + "x" + std::to_string(m.K);
        if (!seen[k]) { seen[k] = true; v.push_back(&m); }
    }
    return v;
}
static const char* fmt(int code) {
    return code == ncx::C_Q4_K ? "Q4_K" : code == ncx::C_Q5_K ? "Q5_K" : code == ncx::C_Q6_K ? "Q6_K" : code == ncx::C_Q8_0 ? "Q8_0" : code == ncx::C_IQ4_XS ? "IQ4_XS" : "?";
}
static bool relu2_role(const M& m) { return m.role == "ffn.ffn.w2" || m.role == "shared_experts.w2"; }

struct Graph {
    cudaGraphExec_t e = nullptr;
    explicit Graph(const std::function<void()>& f) {
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
        f();
        CK(cudaStreamEndCapture(g_st, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
    }
    ~Graph() {
        cudaDeviceSynchronize();
        cudaGraphExecDestroy(e);
    }
    void go() const { CK(cudaGraphLaunch(e, g_st)); }
};

// ------------------------------------------------------------------------------------------------ checks
static void verdict(const char* what, bool ok, const char* detail = "") {
    if (!ok) ++g_bad;
    std::printf("    %-66s %s%s\n", what, ok ? "ok" : "DIFFERENT", detail);
}
struct Diff { double rel, worst; size_t n; };
template <class A, class B>
static Diff diff(const std::vector<A>& a, const std::vector<B>& b, size_t n) {
    double d2 = 0, r2 = 0, w = 0;
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = (double)a[i], y = (double)b[i];
        d2 += (x - y) * (x - y);
        r2 += y * y;
        w = std::max(w, std::fabs(x - y));
        c += x != y;
    }
    const double rms = std::sqrt(r2 / (double)n);
    return {r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2), rms > 0 ? w / rms : w, c};
}
template <class T>
static std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static std::vector<float> widen(const std::vector<bf16>& b) {
    std::vector<float> v(b.size());
    for (size_t i = 0; i < b.size(); ++i) v[i] = bf(b[i]);
    return v;
}
template <class T>
static size_t bits_differ(const T* a, const T* b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return c;
}

// activations like those of a pass: normal values, another scale per row, a few large ones, one group of 32 zeros
static std::vector<bf16> activations(int rows, int K, uint32_t seed) {
    std::vector<bf16> x((size_t)rows * K);
    uint64_t s = seed * 7919ull + 17;
    auto uni = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double)((s >> 33) + 1) / 2147483649.0; };
    for (int m = 0; m < rows; ++m) {
        const double scale = 0.4 + 0.35 * m;
        for (int k = 0; k < K; ++k) {
            double v = scale * std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni());
            if ((k * 31 + m) % 977 == 0) v *= 12.0;
            if (k / 32 == 5 + m) v = 0.0;
            x[(size_t)m * K + k] = __float2bfloat16((float)v);
        }
    }
    return x;
}

static void checks() {
    std::printf("\n== checks (8 rows of activations; relative: L2 norm of the difference over the L2 norm of the reference) ==\n");
    constexpr int MR = 8, NEX = 2048;  // rows of each matrix compared with the sums in double
    const auto list = distinct();
    size_t max_n = 0, max_nk = 0;
    for (auto* m : list) { max_n = std::max(max_n, (size_t)m->N); max_nk = std::max(max_nk, (size_t)std::min(m->N, NEX) * m->K); }
    bf16 *dx, *dyb, *dex;
    float *dxf, *dyf, *dw, *dstr, *dpar;
    CK(cudaMalloc(&dx, (size_t)MR * 12288 * 2));
    CK(cudaMalloc(&dxf, (size_t)MR * 12288 * 4));
    CK(cudaMalloc(&dyb, (size_t)MR * std::max<size_t>(max_n, ROW) * 2));
    CK(cudaMalloc(&dyf, (size_t)MR * max_n * 4));
    CK(cudaMalloc(&dw, max_nk * 4));
    CK(cudaMalloc(&dstr, (size_t)MR * 3 * H * 4));
    CK(cudaMalloc(&dex, (size_t)MR * H * 2));
    CK(cudaMalloc(&dpar, 6 * 4));
    c2::Quant dq;
    CK(cudaMalloc(&dq.q, (size_t)MR * 12288));
    CK(cudaMalloc(&dq.s, (size_t)MR * 12288 / 32 * sizeof(float2)));
    const float par[6] = {0.93f, 1.07f, 0.41f, 0.991f, 0.87f, 1.0f};  // write factors, retention factors
    to_card(dpar, par, sizeof par);
    double worst_old = 0, worst_exact = 0;

    for (const M* pm : list) {
        const M& m = *pm;
        const size_t ny = (size_t)MR * m.N;
        std::printf("  %-26s %-6s %6d x %5d   (%s)\n", m.role.c_str(), fmt(m.code), m.N, m.K, m.name.c_str());
        const std::vector<bf16> x = activations(MR, m.K, 3u + (uint32_t)m.N);
        std::vector<float> xf(x.size());
        for (size_t i = 0; i < x.size(); ++i) xf[i] = bf(x[i]);
        to_card(dx, x.data(), x.size() * 2);
        to_card(dxf, xf.data(), xf.size() * 4);

        // the rounding of the activations
        c2::launch_quant(c2::Act(dx), MR, m.K, dq, g_st);
        const std::vector<int8_t> qc = fetch(dq.q, (size_t)MR * m.K);
        const std::vector<float2> qs = fetch(dq.s, (size_t)MR * m.K / 32);
        size_t bad_q = 0;
        for (size_t b = 0; b < qs.size(); ++b) {
            float am = 0;
            for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(xf[b * 32 + k]));
            const float d = am > 0 ? am * (1.0f / 127.0f) : 0.f, inv = am > 0 ? 127.0f / am : 0.f;
            int sum = 0;
            for (int k = 0; k < 32; ++k) {
                const int q = (int)std::max(-127.0f, std::min(127.0f, std::nearbyintf(xf[b * 32 + k] * inv)));
                sum += q;
                bad_q += q != qc[b * 32 + k];
            }
            bad_q += qs[b].x != d || qs[b].y != d * (float)sum;
        }
        verdict("rounding of the activations: the codes and scales computed on the host", bad_q == 0);

        // former kernel, one row at a time, float output
        std::vector<float> old_f;
        for (int r = 0; r < MR; ++r) ncx::launch_gemv_iq_f32(m.code, m.gg, dx + (size_t)r * m.K, 1, m.N, m.K, dyf + (size_t)r * m.N, g_st);
        old_f = fetch(dyf, ny);
        // new product, one row at a time
        fill_card(dyf, 0xFF, ny * 4);
        for (int r = 0; r < MR; ++r) c2::launch_lin(m.m, c2::Act(dx + (size_t)r * m.K), 1, dyf + (size_t)r * m.N, g_st);
        const std::vector<float> one = fetch(dyf, ny);
        const Diff a = diff(one, old_f, ny);
        worst_old = std::max(worst_old, a.rel);
        char s[160];
        std::snprintf(s, sizeof s, "   relative %.2e, worst value %.2e of the rms", a.rel, a.worst);
        verdict("against the former kernel (float, below 1e-6)", a.rel < 1e-6, s);

        // the same bits for 2 to 8 rows together
        bool same = true;
        for (int mm = 2; mm <= MR; ++mm) {
            fill_card(dyf, 0xFF, ny * 4);
            c2::launch_lin(m.m, c2::Act(dx), mm, dyf, g_st);
            const std::vector<float> v = fetch(dyf, (size_t)mm * m.N);
            const size_t c = bits_differ(v.data(), one.data(), v.size());
            if (c) { same = false; std::printf("    %d rows together: %zu values differ\n", mm, c); }
        }
        verdict("the same bits for 1 row and for 2 to 8 rows together", same);
        same = true;
        for (int mm = 1; mm <= MR; ++mm) {  // captured: the activations are rounded by a kernel of their own more often
            Graph g([&] { c2::launch_lin(m.m, c2::Act(dx), mm, dyf, g_st); });
            fill_card(dyf, 0xFF, ny * 4);
            g.go();
            const std::vector<float> v = fetch(dyf, (size_t)mm * m.N);
            const size_t c = bits_differ(v.data(), one.data(), v.size());
            if (c) { same = false; std::printf("    %d rows together in a graph: %zu values differ\n", mm, c); }
        }
        fill_card(dyf, 0xFF, ny * 4);
        c2::launch_lin(m.m, c2::Act(dq), MR, dyf, g_st);
        const std::vector<float> pre = fetch(dyf, ny);
        verdict("the same bits in captured graphs, and with activations rounded before", same && bits_differ(pre.data(), one.data(), ny) == 0);
        // BF16 output, float input
        fill_card(dyb, 0xFF, ny * 2);
        c2::launch_lin(m.m, c2::Act(dxf), MR, dyb, g_st);
        const std::vector<bf16> yb = fetch(dyb, ny);
        std::vector<bf16> want(ny);
        for (size_t i = 0; i < ny; ++i) want[i] = __float2bfloat16(one[i]);
        verdict("BF16 output from float activations: the same bits", bits_differ(yb.data(), want.data(), ny) == 0);
        // former BF16 output: how many roundings fall on the other side
        for (int r = 0; r < MR; ++r) ncx::launch_gemv_iq_bf16(m.code, m.gg, dx + (size_t)r * m.K, 1, m.N, m.K, false, CLAMP, dyb + (size_t)r * m.N, g_st);
        const std::vector<bf16> ob = fetch(dyb, ny);
        std::printf("    BF16 values that differ from the former kernel: %zu of %zu\n", bits_differ(ob.data(), yb.data(), ny), ny);

        // sums in double on the first rows: with the rounded activations (what the kernels compute) and with the activations themselves
        const int nx = std::min(m.N, NEX);
        ncx::launch_decode_f32(m.code, m.gg, nx, m.K, false, nullptr, dw, g_st);
        const std::vector<float> w = fetch(dw, (size_t)nx * m.K);
        std::vector<double> ex((size_t)MR * nx), ei((size_t)MR * nx);
        std::vector<float> got((size_t)MR * nx);
        std::vector<double> xq((size_t)m.K);
        for (int r = 0; r < MR; ++r) {
            const float* xr = xf.data() + (size_t)r * m.K;
            for (int b = 0; b < m.K; b += 32) {
                float am = 0;
                for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(xr[b + k]));
                const float d = am > 0 ? am * (1.0f / 127.0f) : 0.f, inv = am > 0 ? 127.0f / am : 0.f;
                for (int k = 0; k < 32; ++k) xq[(size_t)(b + k)] = (double)d * std::max(-127.0f, std::min(127.0f, std::nearbyintf(xr[b + k] * inv)));
            }
            for (int n = 0; n < nx; ++n) {
                const float* wr = w.data() + (size_t)n * m.K;
                double q = 0, e = 0;
                for (int k = 0; k < m.K; ++k) { q += (double)wr[k] * xq[(size_t)k]; e += (double)wr[k] * (double)xr[k]; }
                ei[(size_t)r * nx + n] = q;
                ex[(size_t)r * nx + n] = e;
                got[(size_t)r * nx + n] = one[(size_t)r * m.N + n];
            }
        }
        const Diff q = diff(got, ei, got.size()), e = diff(got, ex, got.size());
        worst_exact = std::max(worst_exact, q.rel);
        std::snprintf(s, sizeof s, "   relative %.2e", q.rel);
        verdict("against the sums in double, rounded activations (below 1e-6)", q.rel < 1e-6, s);
        std::printf("    against the sums in double, activations not rounded: relative %.2e (rounding of the activations to int8)\n", e.rel);

        if (relu2_role(m)) {
            for (int r = 0; r < MR; ++r) c2::launch_lin(m.m, c2::Act(dx + (size_t)r * m.K, true, CLAMP), 1, dyf + (size_t)r * m.N, g_st);
            const std::vector<float> r1 = fetch(dyf, ny);
            c2::launch_lin(m.m, c2::Act(dxf, true, CLAMP), MR, dyb, g_st);
            const std::vector<bf16> r8 = fetch(dyb, ny);
            for (size_t i = 0; i < ny; ++i) want[i] = __float2bfloat16(r1[i]);
            verdict("relu^2 first: 1 row and 8 rows together give the same bits", bits_differ(r8.data(), want.data(), ny) == 0);
            for (int r = 0; r < MR; ++r) ncx::launch_gemv_iq_bf16(m.code, m.gg, dx + (size_t)r * m.K, 1, m.N, m.K, true, CLAMP, dyb + (size_t)r * m.N, g_st);
            const std::vector<bf16> ro = fetch(dyb, ny);
            const Diff d = diff(widen(r8), widen(ro), ny);
            std::printf("    relu^2 first, BF16 values that differ from the former kernel: %zu of %zu (relative %.2e)\n", bits_differ(ro.data(), r8.data(), ny), ny, d.rel);
        }
        if (m.N == H && m.K <= 12288) {  // products that end on the wide streams
            const std::vector<bf16> e2 = activations(MR, H, 99);
            to_card(dex, e2.data(), e2.size() * 2);
            std::vector<float> s0((size_t)MR * 3 * H);
            for (size_t i = 0; i < s0.size(); ++i) s0[i] = bf(e2[i % e2.size()]) * (1.0f + 0.001f * (float)(i % 1013));
            bool ok = true;
            for (int mm : {1, 3, 8})
                for (int with : {0, 1}) {
                    to_card(dstr, s0.data(), s0.size() * 4);
                    c2::launch_lin(m.m, c2::Act(dx), mm, dyb, g_st);
                    nc_wide_write(dstr, with ? dex : dyb, with ? dyb : nullptr, dpar, dpar + 3, 0.1f, mm, H, 3, g_st, true);
                    const std::vector<float> sep = fetch(dstr, (size_t)mm * 3 * H);
                    to_card(dstr, s0.data(), s0.size() * 4);
                    c2::Residual rs;
                    rs.streams = dstr; rs.wp = dpar; rs.rp = dpar + 3; rs.extra = with ? dex : nullptr;
                    c2::launch_lin_residual(m.m, c2::Act(dx), mm, rs, g_st);
                    const std::vector<float> tog = fetch(dstr, (size_t)mm * 3 * H);
                    ok = ok && bits_differ(sep.data(), tog.data(), tog.size()) == 0;
                }
            verdict("residual write in the same launch: the bits of nc_wide_write", ok);
        }
        if (m.m.layout != m.code && (size_t)m.N * m.K <= max_nk) {
            const size_t n = (size_t)m.N * m.K;
            ncx::launch_decode_bf16(m.code, m.gg, m.N, m.K, false, nullptr, reinterpret_cast<bf16*>(dw), g_st);
            const std::vector<bf16> d0 = fetch(reinterpret_cast<bf16*>(dw), n);
            c2::launch_layout_decode_bf16(m.m.raw, m.N, m.K, reinterpret_cast<bf16*>(dw), g_st);
            const std::vector<bf16> d1 = fetch(reinterpret_cast<bf16*>(dw), n);
            verdict("the layout decodes to the bits of launch_decode_bf16", bits_differ(d0.data(), d1.data(), n) == 0);
            // the same matrix in GGUF order: another order of summation, so other last bits
            c2::Mat gg = m.m;
            gg.layout = m.code;
            gg.raw = m.gg;
            for (int r = 0; r < MR; ++r) c2::launch_lin(gg, c2::Act(dx + (size_t)r * m.K), 1, dyf + (size_t)r * m.N, g_st);
            const std::vector<float> g1 = fetch(dyf, ny);
            same = true;
            for (int mm = 2; mm <= MR; ++mm) {
                c2::launch_lin(gg, c2::Act(dx), mm, dyf, g_st);
                const std::vector<float> v = fetch(dyf, (size_t)mm * m.N);
                same = same && bits_differ(v.data(), g1.data(), v.size()) == 0;
            }
            const Diff dg = diff(g1, old_f, ny);
            std::snprintf(s, sizeof s, "   relative %.2e", dg.rel);
            verdict("GGUF order: against the former kernel, the same bits for 1 to 8 rows", same && dg.rel < 1e-6, s);
        }
        std::fflush(stdout);
    }

    // several matrices in one launch
    for (int l = 0; l < 64; ++l) {
        if (!lay(l, "attention.wgate")) continue;
        std::printf("  the six inputs of GDP layer %d in one launch\n", l);
        const M* p[6] = {lay(l, "attention.wq"), lay(l, "attention.wk"), lay(l, "attention.wv"), lay(l, "attention.wgate"), lay(l, "attention.wdecay"), lay(l, "attention.wbeta")};
        c2::Mat mats[6];
        bool all = true;
        for (int i = 0; i < 6; ++i) { all = all && p[i]; if (p[i]) mats[i] = p[i]->m; }
        if (!all) break;
        const std::vector<bf16> x = activations(MR, H, 41);
        to_card(dx, x.data(), x.size() * 2);
        std::vector<bf16> sep((size_t)MR * ROW), old((size_t)MR * ROW);
        int col = 0;
        for (int i = 0; i < 6; ++i) {
            c2::launch_lin(mats[i], c2::Act(dx), MR, dyb, g_st);
            const std::vector<bf16> v = fetch(dyb, (size_t)MR * p[i]->N);
            ncx::launch_gemv_iq_bf16(p[i]->code, p[i]->gg, dx, MR, p[i]->N, H, false, CLAMP, dyb, g_st);
            const std::vector<bf16> o = fetch(dyb, (size_t)MR * p[i]->N);
            for (int r = 0; r < MR; ++r) {
                std::memcpy(sep.data() + (size_t)r * ROW + col, v.data() + (size_t)r * p[i]->N, (size_t)p[i]->N * 2);
                std::memcpy(old.data() + (size_t)r * ROW + col, o.data() + (size_t)r * p[i]->N, (size_t)p[i]->N * 2);
            }
            col += p[i]->N;
        }
        bool ok = col == ROW;
        size_t c_old = 0;
        for (int mm = 1; mm <= MR; ++mm) {
            fill_card(dyb, 0xFF, (size_t)MR * ROW * 2);
            c2::launch_gdp_inputs(mats, dx, mm, dyb, g_st);
            const std::vector<bf16> v = fetch(dyb, (size_t)mm * ROW);
            ok = ok && bits_differ(v.data(), sep.data(), v.size()) == 0;
            if (mm == MR) c_old = bits_differ(v.data(), old.data(), v.size());
            Graph g([&] { c2::launch_gdp_inputs(mats, dx, mm, dyb, g_st); });
            fill_card(dyb, 0xFF, (size_t)MR * ROW * 2);
            g.go();
            const std::vector<bf16> u = fetch(dyb, (size_t)mm * ROW);
            ok = ok && bits_differ(u.data(), sep.data(), u.size()) == 0;
        }
        verdict("1 to 8 rows, launched and captured: the bits of the six separate products", ok);
        std::printf("    BF16 values that differ from the six former products: %zu of %zu\n", c_old, (size_t)MR * ROW);
        break;
    }
    std::printf("  worst relative difference: %.2e with the former kernel, %.2e with the sums in double\n", worst_old, worst_exact);
    for (void* p : {(void*)dx, (void*)dxf, (void*)dyb, (void*)dyf, (void*)dw, (void*)dstr, (void*)dex, (void*)dpar, (void*)dq.q, (void*)dq.s}) CK(cudaFree(p));
}

// ------------------------------------------------------------------------------------------------ timings
static cudaEvent_t g_a, g_b;
static double timed(const std::function<void()>& f, int passes = 4) {  // microseconds on the card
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

static void speed(const std::vector<int>& rows) {
    std::printf("\n== speed of each product (us per product and GB/s of weights read; launches: one after the other in a stream; graph: captured, dependent launches) ==\n");
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t cap = std::min<size_t>((size_t)320 << 20, fr / 3 & ~(size_t)0xFFFFF);
    uint8_t *b0, *b1;
    bf16* dx;
    float* dy;
    CK(cudaMalloc(&b0, cap));
    CK(cudaMalloc(&b1, cap));
    CK(cudaMalloc(&dx, (size_t)8 * 12288 * 2));
    CK(cudaMalloc(&dy, (size_t)8 * 262144 * 4));
    const std::vector<bf16> x = activations(8, 12288, 5);
    to_card(dx, x.data(), x.size() * 2);
    std::printf("  %-24s %-6s %-13s %7s rows |  former, launches  |  former, graph     |  new, launches     |  new, graph\n", "role", "format", "shape", "MB");
    for (const M* pm : distinct()) {
        const M& m = *pm;
        const bool act = relu2_role(m), head = m.role == "output";
        const size_t nb = c2::layout_bytes(m.m.layout, m.N, m.K), s0 = (m.bytes + 255) & ~(size_t)255, s1 = (nb + 255) & ~(size_t)255;
        const size_t db = m.dec ? (size_t)m.N * m.K * 2 : 0, sd = (db + 255) & ~(size_t)255;
        const size_t old_step = m.dec ? sd : s0;
        const uint8_t *p0 = m.dec ? reinterpret_cast<const uint8_t*>(m.dec) : m.gg, *p1 = m.m.raw;
        int c0 = 1, c1 = 1;
        if (!head) {  // copies of the real matrix, to walk more than the L2
            c0 = (int)std::min<size_t>(cap / old_step, 128);
            c1 = (int)std::min<size_t>(cap / s1, 128);
            for (int i = 0; i < c0; ++i) CK(cudaMemcpyAsync(b0 + (size_t)i * old_step, p0, m.dec ? db : m.bytes, cudaMemcpyDeviceToDevice, g_st));
            for (int i = 0; i < c1; ++i) CK(cudaMemcpyAsync(b1 + (size_t)i * s1, p1, nb, cudaMemcpyDeviceToDevice, g_st));
            CK(cudaStreamSynchronize(g_st));
            p0 = b0;
            p1 = b1;
        }
        for (int mm : rows) {
            const int n = head ? 3 : (int)std::max<size_t>(16, std::min<size_t>(128, (size_t)1200000000 / m.bytes));
            auto former = [&] {
                for (int i = 0; i < n; ++i) {
                    const uint8_t* p = p0 + (size_t)(i % c0) * old_step;
                    if (m.dec) nc_bf16_linear(g_cb, dx, reinterpret_cast<const bf16*>(p), reinterpret_cast<bf16*>(dy), mm, m.N, m.K, g_st);
                    else if (head) ncx::launch_gemv_iq_f32(m.code, p, dx, mm, m.N, m.K, dy, g_st);
                    else ncx::launch_gemv_iq_bf16(m.code, p, dx, mm, m.N, m.K, act, CLAMP, reinterpret_cast<bf16*>(dy), g_st);
                }
            };
            auto fresh = [&] {
                for (int i = 0; i < n; ++i) {
                    c2::Mat w = m.m;
                    w.raw = p1 + (size_t)(i % c1) * s1;
                    if (head) c2::launch_lin(w, c2::Act(dx), mm, dy, g_st);
                    else c2::launch_lin(w, c2::Act(dx, act, CLAMP), mm, reinterpret_cast<bf16*>(dy), g_st);
                }
            };
            const double t0 = timed(former) / n, t2 = timed(fresh) / n;
            double t1, t3;
            { Graph g(former); t1 = timed([&] { g.go(); }) / n; }
            { Graph g(fresh); t3 = timed([&] { g.go(); }) / n; }
            const double ob = m.dec ? (double)db : (double)m.bytes;
            char sh[32];
            std::snprintf(sh, sizeof sh, "%dx%d", m.N, m.K);
            std::printf("  %-24s %-6s %-13s %7.2f %4d | %8.2f us %6.1f | %8.2f us %6.1f | %8.2f us %6.1f | %8.2f us %6.1f\n", m.role.c_str(), m.dec ? "(bf16)" : fmt(m.code), sh, nb / 1e6, mm,
                        t0, ob / t0 / 1e3, t1, ob / t1 / 1e3, t2, nb / t2 / 1e3, t3, nb / t3 / 1e3);
            std::fflush(stdout);
        }
    }
    for (void* p : {(void*)b0, (void*)b1, (void*)dx, (void*)dy}) CK(cudaFree(p));
}

// ---- the launches of one pass, layer after layer: the products and what goes with them (rows put side by side, residual writes)
struct Pass {
    bf16 *x, *y, *y2;   // activations [8][12288], outputs
    float *logits;      // [8][262144]
    float *streams;     // [8][3][H]
    float *par;         // write factors, retention factors
    int launches = 0;
};
static void old_lin(Pass& p, const M* m, int mm, bf16* y, bool act = false) {
    ++p.launches;
    if (m->dec) nc_bf16_linear(g_cb, p.x, m->dec, y, mm, m->N, m->K, g_st);
    else ncx::launch_gemv_iq_bf16(m->code, m->gg, p.x, mm, m->N, m->K, act, CLAMP, y, g_st);
}
static void old_write(Pass& p, int mm, const bf16* u, const bf16* extra) {
    ++p.launches;
    nc_wide_write(p.streams, u, extra, p.par, p.par + 3, 0.1f, mm, H, 3, g_st, true);
}
static c2::Residual residual(const Pass& p, const bf16* extra = nullptr) {
    c2::Residual r;
    r.streams = p.streams; r.wp = p.par; r.rp = p.par + 3; r.extra = extra;
    return r;
}
static bool is_gdp(int l) { return lay(l, "attention.wgate") != nullptr; }
static bool is_dsa(int l) { return !is_gdp(l) && lay(l, "attention.wq") != nullptr; }
static const char* const GDP_IN[6] = {"attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta"};
static const char* const DSA_IN[4] = {"attention.wq", "attention.wk", "attention.wv", "attention.indexer.wk"};

static void former_in(Pass& p, int l, int mm) {
    if (is_gdp(l)) {
        bf16* out[6];
        int n[6];
        size_t o = 0;
        for (int i = 0; i < 6; ++i) {
            const M* m = lay(l, GDP_IN[i]);
            n[i] = m->N;
            out[i] = p.y + o;
            o += (size_t)m->N * mm;
            old_lin(p, m, mm, out[i]);
        }
        if (mm > 1) { ++p.launches; ncx::launch_pack_6_bf16(out[0], n[0], out[1], n[1], out[2], n[2], out[3], n[3], out[4], n[4], out[5], n[5], p.y2, mm, g_st); }
    } else {
        for (const char* s : DSA_IN) old_lin(p, lay(l, s), mm, p.y);
    }
}
static void new_in(Pass& p, int l, int mm) {
    ++p.launches;
    if (is_gdp(l)) {
        c2::Mat w[6];
        for (int i = 0; i < 6; ++i) w[i] = lay(l, GDP_IN[i])->m;
        c2::launch_gdp_inputs(w, p.x, mm, p.y, g_st);
    } else {
        c2::Mat w[4];
        bf16* y[4];
        int ld[4];
        size_t o = 0;
        for (int i = 0; i < 4; ++i) { w[i] = lay(l, DSA_IN[i])->m; ld[i] = w[i].N; y[i] = p.y + o; o += (size_t)w[i].N * mm; }
        c2::launch_lin_many(w, y, ld, 4, c2::Act(p.x), mm, g_st);
    }
}
static void former_layer(Pass& p, int l, int mm) {
    if (is_gdp(l) || is_dsa(l)) former_in(p, l, mm);
    if (is_dsa(l)) old_lin(p, lay(l, "attention.indexer.wq_b"), mm, p.y);
    if (const M* o = lay(l, "attention.wo")) { old_lin(p, o, mm, p.y); old_write(p, mm, p.y, nullptr); }
    if (const M* w = lay(l, "ffn.ffn.w1")) { old_lin(p, w, mm, p.y); old_lin(p, lay(l, "ffn.ffn.w2"), mm, p.y, true); old_write(p, mm, p.y, nullptr); }
    if (const M* w = lay(l, "routed_expert_down_proj")) {
        old_lin(p, w, mm, p.y);
        old_lin(p, lay(l, "shared_experts.w1"), mm, p.y);
        old_lin(p, lay(l, "shared_experts.w2"), mm, p.y2, true);
        old_lin(p, lay(l, "routed_expert_up_proj"), mm, p.y);
        old_write(p, mm, p.y, p.y2);
    }
}
static void new_layer(Pass& p, int l, int mm) {
    auto go = [&](const char* s, bf16* y, bool act = false) { ++p.launches; c2::launch_lin(lay(l, s)->m, c2::Act(p.x, act, CLAMP), mm, y, g_st); };
    auto wr = [&](const char* s, bool act, const bf16* extra) { ++p.launches; c2::launch_lin_residual(lay(l, s)->m, c2::Act(p.x, act, CLAMP), mm, residual(p, extra), g_st); };
    if (is_gdp(l) || is_dsa(l)) new_in(p, l, mm);
    if (is_dsa(l)) go("attention.indexer.wq_b", p.y);
    if (lay(l, "attention.wo")) wr("attention.wo", false, nullptr);
    if (lay(l, "ffn.ffn.w1")) { go("ffn.ffn.w1", p.y); wr("ffn.ffn.w2", true, nullptr); }
    if (lay(l, "routed_expert_down_proj")) {
        go("routed_expert_down_proj", p.y);
        go("shared_experts.w1", p.y);
        go("shared_experts.w2", p.y2, true);
        wr("routed_expert_up_proj", false, p.y2);
    }
}
static Pass make_pass() {
    Pass p;
    CK(cudaMalloc(&p.x, (size_t)8 * 12288 * 2));
    CK(cudaMalloc(&p.y, (size_t)8 * ROW * 2));
    CK(cudaMalloc(&p.y2, (size_t)8 * ROW * 2));
    CK(cudaMalloc(&p.logits, (size_t)8 * 262144 * 4));
    CK(cudaMalloc(&p.streams, (size_t)8 * 3 * H * 4));
    CK(cudaMalloc(&p.par, 6 * 4));
    const std::vector<bf16> x = activations(8, 12288, 5);
    to_card(p.x, x.data(), x.size() * 2);
    fill_card(p.streams, 0, (size_t)8 * 3 * H * 4);
    const float par[6] = {0.93f, 1.07f, 0.41f, 0.991f, 0.87f, 0.95f};
    to_card(p.par, par, sizeof par);
    return p;
}
static void free_pass(Pass& p) {
    CK(cudaDeviceSynchronize());
    for (void* q : {(void*)p.x, (void*)p.y, (void*)p.y2, (void*)p.logits, (void*)p.streams, (void*)p.par}) CK(cudaFree(q));
}

// the inputs of the attention layers, all layers one after the other (their matrices fill the L2 many times over)
static void inputs(const std::vector<int>& rows) {
    std::printf("\n== inputs of the attention layers (us per layer) ==\n");
    Pass p = make_pass();
    for (int kind = 0; kind < 2; ++kind) {
        std::vector<int> ls;
        double b0 = 0, b1 = 0;
        for (int l = 0; l < 256; ++l)
            if (kind ? is_dsa(l) : is_gdp(l)) {
                ls.push_back(l);
                for (int i = 0; i < (kind ? 4 : 6); ++i) {
                    const M* m = lay(l, kind ? DSA_IN[i] : GDP_IN[i]);
                    b0 += m->dec ? (double)m->N * m->K * 2 : (double)m->bytes;
                    b1 += (double)c2::layout_bytes(m->m.layout, m->N, m->K);
                }
            }
        if (ls.empty()) continue;
        const double n = (double)ls.size();
        for (int mm : rows) {
            auto f0 = [&] { for (int l : ls) former_in(p, l, mm); };
            auto f1 = [&] { for (int l : ls) new_in(p, l, mm); };
            const double t0 = timed(f0) / n, t2 = timed(f1) / n;
            double t1, t3;
            { Graph g(f0); t1 = timed([&] { g.go(); }) / n; }
            { Graph g(f1); t3 = timed([&] { g.go(); }) / n; }
            std::printf("  %-22s %d row%s %6.2f MB | former: launches %8.2f us %6.1f, graph %8.2f us %6.1f | new: launches %8.2f us %6.1f, graph %8.2f us %6.1f GB/s\n", kind ? "DSA (q, k, v, index k)" : "GDP (six matrices)", mm,
                        mm > 1 ? "s" : " ", b1 / n / 1e6, t0, b0 / n / t0 / 1e3, t1, b0 / n / t1 / 1e3, t2, b1 / n / t2 / 1e3, t3, b1 / n / t3 / 1e3);
            std::fflush(stdout);
        }
    }
    free_pass(p);
}

static void token(const std::vector<int>& rows, int max_layers) {
    std::printf("\n== one pass over the trunk: the products of every layer in order with their residual writes, then the output matrix; nothing else of the engine ==\n");
    Pass p = make_pass();
    int layers = 0;
    for (auto& m : g_all) layers = std::max(layers, m.layer + 1);
    layers = std::min(layers, max_layers);
    double b0 = 0, b1 = 0;
    for (auto& m : g_all)
        if (m.layer < layers) {
            b0 += m.dec ? (double)m.N * m.K * 2 : (double)m.bytes;
            b1 += (double)c2::layout_bytes(m.m.layout, m.N, m.K);
        }
    const M* out = get("output");
    auto head_old = [&](int mm) { if (out) { ++p.launches; ncx::launch_gemv_iq_f32(out->code, out->gg, p.x, mm, out->N, out->K, p.logits, g_st); } };
    auto head_new = [&](int mm) { if (out) { ++p.launches; c2::launch_lin(out->m, c2::Act(p.x), mm, p.logits, g_st); } };
    // from the first call of the host to the end on the card
    auto host = [&](const std::function<void()>& f) {
        double best = 1e18;
        for (int i = 0; i < 8; ++i) {
            CK(cudaDeviceSynchronize());
            const double t0 = now_us();
            f();
            CK(cudaStreamSynchronize(g_st));
            best = std::min(best, now_us() - t0);
        }
        return best;
    };
    std::printf("  %d layers; weights read: %.3f GB by the former products, %.3f GB by the new ones\n", layers, b0 / 1e9, b1 / 1e9);
    for (int mm : rows) {
        auto all_old = [&] { for (int l = 0; l < layers; ++l) former_layer(p, l, mm); head_old(mm); };
        auto all_new = [&] { for (int l = 0; l < layers; ++l) new_layer(p, l, mm); head_new(mm); };
        p.launches = 0; all_old(); const int n_old = p.launches;
        p.launches = 0; all_new(); const int n_new = p.launches;
        const double t_old = host(all_old), t_new = host(all_new);
        double g_old, g_new, l_old = 0, l_new = 0;
        { Graph g(all_old); g_old = host([&] { g.go(); }); }
        { Graph g(all_new); g_new = host([&] { g.go(); }); }
        for (int which = 0; which < 2; ++which) {  // one graph per layer
            std::vector<Graph*> gs;
            for (int l = 0; l < layers; ++l) gs.push_back(new Graph([&, l] { if (which) new_layer(p, l, mm); else former_layer(p, l, mm); }));
            gs.push_back(new Graph([&] { if (which) head_new(mm); else head_old(mm); }));
            (which ? l_new : l_old) = host([&] { for (auto* g : gs) g->go(); });
            for (auto* g : gs) delete g;
        }
        std::printf("  %d row%s  former, %3d products and writes: %8.1f us in launches, %8.1f us in one graph per layer, %8.1f us in one graph\n", mm, mm > 1 ? "s" : " ", n_old, t_old, l_old, g_old);
        std::printf("          new,    %3d products:            %8.1f us in launches, %8.1f us in one graph per layer, %8.1f us in one graph  (%.1f, %.1f, %.1f GB/s)\n", n_new, t_new, l_new, g_new,
                    b1 / t_new / 1e3, b1 / l_new / 1e3, b1 / g_new / 1e3);
        std::fflush(stdout);
    }
    free_pass(p);
}

static void launch_cost() {
    std::printf("\n== an empty launch ==\n");
    const int n = 500;
    for (int pdl = 0; pdl < 2; ++pdl) {
        ncpdl::g_on = pdl;
        auto f = [&] { for (int i = 0; i < n; ++i) ncpdl::launch(k_nothing, dim3(1), dim3(32), 0, g_st, 0); };
        const double t0 = now_us();
        f();
        const double h = (now_us() - t0) / n;
        const double c = timed(f) / n;
        Graph g(f);
        const double q = timed([&] { g.go(); }) / n;
        std::printf("  dependent launch %d: the call %.2f us, the card %.2f us per launch; in a graph %.2f us per kernel\n", pdl, h, c, q);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx_c2_trunk_test <model.gguf> [checks] [speed] [token] [launch] [--rows 1,2,4,8] [--layers N]\n"); return 2; }
    bool what[4] = {};
    std::vector<int> rows;
    int layers = 1 << 20;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "checks") what[0] = true;
        else if (a == "speed") what[1] = true;
        else if (a == "token") what[2] = true;
        else if (a == "launch") what[3] = true;
        else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--rows" && i + 1 < argc) { for (const char* s = argv[++i]; *s; ) { rows.push_back(std::max(1, std::min(8, std::atoi(s)))); while (*s && *s != ',') ++s; if (*s) ++s; } }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!what[0] && !what[1] && !what[2] && !what[3]) what[0] = what[1] = what[2] = what[3] = true;
    if (rows.empty()) rows = {1};
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    cublasCreate(&g_cb);
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("%s, sm_%d%d, %d SM\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    if (what[3]) launch_cost();
    ncpdl::g_on = pr.major >= 9 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0) ? 1 : 0;  // as the engine
    if (what[0] || what[1] || what[2]) {
        const double t0 = now_us();
        ncx::Pack pk;
        std::string err;
        if (!pk.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        c2::trunk_scratch(g_st);
        if (!load(pk, what[1] || what[2])) { std::fprintf(stderr, "no trunk matrix\n"); return 1; }
        std::printf("loaded in %.1f s\n", (now_us() - t0) / 1e6);
    }
    if (what[0]) checks();
    if (what[2]) { token(rows, layers); inputs(rows); }
    if (what[1]) speed(rows);
    std::printf("\n%s\n", g_bad ? "SOME CHECKS FAILED" : what[0] ? "ALL CHECKS PASS" : "done");
    return g_bad ? 1 : 0;
}

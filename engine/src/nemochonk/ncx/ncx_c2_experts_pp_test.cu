// ncx_c2_experts_pp_test.cu - checks and timings of the expert kernels for reading (ncx_c2_experts_pp.cu) against the former ones:
// launch_expert_pairs of ncx_kernels.cu, what the engine runs with NCX_C2_XPP=0.  CMake target of the same name.
//
//   ncx_c2_experts_pp_test <model.gguf> <routes.bin> [check] [speed] [quick] [tasks] [arithmetic] [C ...]
//
//   check       the same bits as the former kernels: 8 layers, real experts, real routings of 16 to 4,096 tokens, made-up latents
//   speed       us per token over the 28 MoE layers, before and after
//   quick       the same on 4 layers, each part apart, in chunks of C tokens (512 and 4096 when no number is given)
//   tasks       cost of a task by its number of tokens
//   arithmetic  the short forms of the activation and of 127 / x, on every float
//   several of these words: one after the other, stops at the first wrong result; none: quick
//
// Pass: check ends with "0 wrong", arithmetic with 0 differences, exit code 0 (1: something is wrong or missing, 3: CUDA error).  The
// other parts only measure.  NCX_XPP_ALONE=1: quick and tasks leave the former kernels out.
//
// routes.bin: the experts chosen for real texts, written by the engine itself.  The longest text is used, 9,000 tokens at least:
//   NCX_ROUTE_TRACE=routes.bin ncx golden --model <model.gguf> --ctx 24576 --prompts texts.json --out <folder>
// with texts.json = [{"id": "a name", "ids": [token ids]}, ...].
//
// Takes 2 GB of card memory: one layer of experts at a time (1 GB), read with ncx::Pack, and the buffers of 4,096 tokens.
#include "ncx_c2_experts_pp.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "nc_pdl.cuh"

using namespace ncx;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(3); } } while (0)
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static const int NE = 512, NL = 28, K10 = 10;
static const float CLAMP = 16.0f;  // of the engine (ncx_main.cu)
static const int LAY[NL] = {3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37};
static int slot_of(int layer) { return (int)(std::find(LAY, LAY + NL, layer) - LAY); }

// ---- routings: [MoE slot, T, position] in int32, then T x 10 experts in uint16; a text starts at slot 0, position 0 ----
struct Text {
    std::vector<uint16_t> r;
    int T = 0;
    const uint16_t* at(int t, int m) const { return &r[((size_t)t * NL + m) * K10]; }
};
static std::vector<Text> g_texts;
static const Text* g_text = nullptr;  // the longest
static bool read_routes(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    int32_t h[3];
    std::vector<uint16_t> v;
    int base = 0;
    while (std::fread(h, 4, 3, f) == 3) {
        const int m = h[0], T = h[1], pos = h[2];
        if (m < 0 || m >= NL || T < 1 || T > (1 << 20) || (g_texts.empty() && (m || pos))) { std::fclose(f); return false; }  // not a trace
        v.resize((size_t)T * K10);
        if (std::fread(v.data(), 2, v.size(), f) != v.size() || std::any_of(v.begin(), v.end(), [](uint16_t x) { return x >= NE; })) { std::fclose(f); return false; }
        if (m == 0 && pos == 0) g_texts.push_back({});
        Text& t = g_texts.back();
        if (m == 0) {
            base = t.T;
            t.T += T;
            t.r.resize((size_t)t.T * NL * K10);
        }
        if (T != t.T - base) { std::fclose(f); return false; }  // every layer has the tokens of the first one
        for (int i = 0; i < T; ++i) std::memcpy(&t.r[((size_t)(base + i) * NL + m) * K10], &v[(size_t)i * K10], K10 * 2);
    }
    std::fclose(f);
    for (const Text& t : g_texts) if (!g_text || t.T > g_text->T) g_text = &t;
    return true;
}

// ---- card memory ----
static const size_t SLOT = 2015232;  // the largest expert
static Pack g_pack;
static uint8_t* d_w = nullptr;
static uint8_t* h_buf = nullptr;
static ExpDesc* d_tab = nullptr;
static int *d_ids = nullptr, *d_pairs = nullptr;
static __nv_bfloat16* d_z = nullptr;
static ExpertScratch g_sc;       // of the former kernels
static ExpertScratch g_xs;       // of the new ones: only z, aq and y
static float* d_y = nullptr;     // = g_xs.y
static void* d_prep = nullptr;   // for the calls in two parts
static const size_t GUARD = 1 << 20;
static int g_maxt = 0;
static int g_layer = -1;
static std::vector<ExpDesc> g_all;  // the experts of the layer on the card

static void alloc(int maxt) {
    if (g_maxt >= maxt) return;
    g_maxt = maxt;
    const size_t P = (size_t)maxt * K10;
    CK(cudaMalloc(&d_w, SLOT * NE));
    CK(cudaMallocHost(&h_buf, SLOT * 8));
    CK(cudaMalloc(&d_tab, NE * sizeof(ExpDesc)));
    CK(cudaMalloc(&d_ids, P * 4));
    CK(cudaMalloc(&d_pairs, P * 4));
    CK(cudaMalloc(&d_z, (size_t)maxt * 768 * 2));
    CK(cudaMalloc(&g_sc.aq, P * 8192));
    CK(cudaMalloc(&g_sc.y, P * 768 * 4));
    CK(cudaMalloc(&g_sc.h, 4096));
    CK(cudaMalloc(&g_sc.as, P * 128));
    CK(cudaMalloc(&d_y, P * 768 * 4));
    g_xs.y = d_y;
    CK(cudaMalloc(&g_xs.aq, P * 8192 + GUARD));
    CK(cudaMalloc(&d_prep, c2::xpp_prep_bytes((int)P)));
}
static bool load_layer(int layer) {
    if (g_layer == layer) return true;
    const int m = slot_of(layer);
    g_all.assign(NE, ExpDesc{nullptr, 0, 0, 0, 0});
    for (int e0 = 0; e0 < NE; e0 += 8) {
        for (int e = e0; e < e0 + 8; ++e) {
            const Expert& x = g_pack.expert(m, e);
            if (x.bytes > SLOT || !g_pack.pread_expert(x, h_buf + (size_t)(e - e0) * SLOT)) {
                std::printf("layer %d, expert %d: cannot be read\n", layer, e);
                return false;
            }
            g_all[e] = ExpDesc{d_w + (size_t)e * SLOT, x.w2off, x.c1, x.c2, x.flags};
        }
        CK(cudaMemcpy(d_w + (size_t)e0 * SLOT, h_buf, SLOT * 8, cudaMemcpyHostToDevice));
    }
    g_layer = layer;
    return true;
}
static const char* fmt(int c) { return c == C_IQ2_XXS ? "IQ2_XXS" : c == C_IQ2_XS ? "IQ2_XS" : c == C_IQ3_XXS ? "IQ3_XXS" : c == C_IQ1_S ? "IQ1_S" : c == C_Q2_K ? "Q2_K" : "?"; }
static void put_table(const std::function<bool(int)>& present) {
    std::vector<ExpDesc> t = g_all;
    for (int e = 0; e < NE; ++e) if (!present(e)) t[e].base = nullptr;
    CK(cudaMemcpy(d_tab, t.data(), NE * sizeof(ExpDesc), cudaMemcpyHostToDevice));
}
static std::vector<int> put_routes(const Text& X, int m, int from, int T) {
    std::vector<int> v((size_t)T * K10);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K10; ++k) v[(size_t)t * K10 + k] = X.at(from + t, m)[k];
    CK(cudaMemcpy(d_ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return v;
}
static void put_latents(int T, int kind, unsigned seed) {
    std::vector<__nv_bfloat16> z((size_t)T * 768);
    std::mt19937 g(seed);
    std::normal_distribution<float> n(0.f, 1.f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    for (int t = 0; t < T; ++t) {
        const float amp = kind == 0 ? std::exp(n(g) * 0.7f) * 2.f : kind == 2 ? 1e4f : 1.f;
        const int one = (int)(u(g) * 767.99f);
        for (int j = 0; j < 768; ++j) {
            float x = n(g) * amp;
            if (kind == 1) x = 0.f;                                                        // all zero
            if (kind == 3) x = j == one ? n(g) * 30.f : 0.f;                               // a single value
            if (kind == 4) x = (u(g) < 0.02f) ? n(g) * 1e3f : n(g) * 1e-3f;                // a few very large ones
            if (kind == 5) x = (j & 1 ? -1.f : 1.f) * 100.f;                               // every code at +-127
            if (kind == 6) x = n(g) * 1e-20f;                                              // underflow behind the activation
            z[(size_t)t * 768 + j] = __float2bfloat16(x);
        }
    }
    CK(cudaMemcpy(d_z, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
}

static void run_old(int T, const int* pl, int np, cudaStream_t st = 0) {
    launch_expert_prep(d_z, T, g_sc, st);
    set_expert_rows(T);
    launch_expert_pairs(d_tab, d_ids, pl, np, K10, CLAMP, nullptr, g_sc, st);
}
static void run_new(int T, const int* pl, int np, cudaStream_t st = 0) {
    launch_expert_prep(d_z, T, g_xs, st);
    c2::launch_xpp_experts(d_tab, d_ids, pl, np, K10, CLAMP, g_xs, st);
}

// ---- checks ----
static int g_bad = 0, g_ok = 0;
static void verdict(bool ok, const char* what) {
    (ok ? g_ok : g_bad)++;
    if (!ok) std::printf("   WRONG: %s\n", what);
}
struct Diff { size_t n = 0, diff = 0, nonzero = 0, nan = 0; double worst = 0; size_t p = 0; int j = 0; float x = 0, y = 0; };
static Diff compare(const std::vector<int>& ids, int T, const std::function<bool(int)>& present) {
    static std::vector<float> a, b;
    const size_t P = (size_t)T * K10;
    a.resize(P * 768);
    b.resize(P * 768);
    CK(cudaMemcpy(a.data(), g_sc.y, P * 3072, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_y, P * 3072, cudaMemcpyDeviceToHost));
    Diff d;
    for (size_t p = 0; p < P; ++p) {
        const bool in = present(ids[p]);
        for (int j = 0; j < 768; ++j) {
            const float x = in ? a[p * 768 + j] : -77.0f, y = b[p * 768 + j];
            ++d.n;
            if (std::memcmp(&x, &y, 4)) {
                if (!d.diff++) { d.p = p; d.j = j; d.x = x; d.y = y; }
                d.worst = std::max(d.worst, std::fabs((double)x - (double)y));
            }
            if (in && x != 0.f) ++d.nonzero;
            if (std::isnan(y)) ++d.nan;
        }
    }
    return d;
}
static void same_bits(const char* what, const std::vector<int>& ids, int T, const std::function<bool(int)>& present, const std::vector<int>* list = nullptr, bool groups = false) {
    const size_t P = (size_t)T * K10;
    put_table(present);
    int np = (int)P;
    const int* pl = nullptr;
    if (list) {
        np = (int)list->size();
        CK(cudaMemcpy(d_pairs, list->data(), (size_t)np * 4, cudaMemcpyHostToDevice));
        pl = d_pairs;
    }
    static std::vector<float> fill;
    fill.assign(P * 768, -77.0f);
    CK(cudaMemcpy(d_y, fill.data(), P * 3072, cudaMemcpyHostToDevice));
    CK(cudaMemset(g_xs.aq, 0xA5, P * 8192 + GUARD));
    run_old(T, pl, np);
    if (!groups) run_new(T, pl, np);
    else {
        const c2::XppPrep p = c2::xpp_prep_at(d_prep, np, K10);
        c2::launch_xpp_prep(p, d_ids, pl, d_z, 0);
        for (int g = 0; g < NE; g += 72) {
            put_table([&](int e) { return present(e) && e >= g && e < g + 72; });
            c2::launch_xpp_pairs(p, d_tab, CLAMP, g_xs.aq, d_y, 0);
            CK(cudaDeviceSynchronize());
        }
        put_table(present);
    }
    CK(cudaDeviceSynchronize());
    // nothing past what the engine allocates for T tokens
    static std::vector<uint8_t> guard(GUARD);
    CK(cudaMemcpy(guard.data(), g_xs.aq + P * 8192, GUARD, cudaMemcpyDeviceToHost));
    const bool inside = std::all_of(guard.begin(), guard.end(), [](uint8_t v) { return v == 0xA5; });
    if (!inside) std::printf("   written past the end of sc.aq\n");
    const Diff d = compare(ids, T, present);
    const bool ok = d.diff == 0 && d.nan == 0 && inside;
    std::printf("   T=%5d %-44s %9zu numbers, %5.1f %% not zero, %zu different%s", T, what, d.n, 100.0 * d.nonzero / d.n, d.diff, ok ? "\n" : "");
    if (!ok) {
        // place of the first wrong value among the tokens of its expert, in the order of the sort
        int rank = 0, count = 0;
        for (size_t p = 0; p < P; ++p) if (ids[p] == ids[d.p]) { ++count; rank += p < d.p; }
        std::printf(", gap %.3g, %zu NaN  <-- WRONG, first at pair %zu (expert %d, token %d of %d), column %d: %.9g instead of %.9g\n", d.worst, d.nan, d.p, ids[d.p], rank, count, d.j, d.y, d.x);
    }
    verdict(ok, what);
    std::fflush(stdout);
}
// The pairs of the list only, whatever the others hold
static void same_bits_list(const char* what, const std::vector<int>& ids, int T, const std::vector<int>& list) {
    std::vector<int> in;
    for (int p : list) if (p < T * K10) in.push_back(p);
    if (in.empty()) in.push_back(0);
    const int np = (int)in.size();
    put_table([](int) { return true; });
    CK(cudaMemcpy(d_pairs, in.data(), (size_t)np * 4, cudaMemcpyHostToDevice));
    const size_t n = (size_t)T * K10 * 768;
    std::vector<float> a(n, -77.0f), b(n);
    CK(cudaMemcpy(g_sc.y, a.data(), n * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y, a.data(), n * 4, cudaMemcpyHostToDevice));
    run_old(T, d_pairs, np);
    run_new(T, d_pairs, np);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(a.data(), g_sc.y, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_y, n * 4, cudaMemcpyDeviceToHost));
    const bool ok = !std::memcmp(a.data(), b.data(), n * 4);
    std::printf("   T=%5d %-44s %s\n", T, what, ok ? "same bits" : "WRONG");
    verdict(ok, what);
}
static int check_main() {
    alloc(4096);
    const Text& X = *g_text;
    auto all = [](int) { return true; };
    for (int layer : {3, 4, 5, 7, 14, 23, 28, 36}) {
        if (!load_layer(layer)) return 1;
        const int m = slot_of(layer);
        std::printf("layer %d: %s + %s\n", layer, fmt(g_all[0].c1), fmt(g_all[0].c2));
        put_latents(4096, 0, 11 + layer);
        for (int T : {16, 17, 63, 64, 500, 512, 4096}) {
            const std::vector<int> v = put_routes(X, m, 4096, T);
            same_bits("all present", v, T, all);
            if (T == 16 || T == 4096) same_bits("one sort, 8 groups of 72", v, T, all, nullptr, true);
            // the same twice more: nothing may depend on which SM takes which task
            static std::vector<float> a, b;
            a.resize((size_t)T * K10 * 768);
            b.resize(a.size());
            CK(cudaMemcpy(a.data(), d_y, a.size() * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < 2; ++r) {
                CK(cudaMemset(d_y, 0, a.size() * 4));
                run_new(T, nullptr, T * K10);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(b.data(), d_y, a.size() * 4, cudaMemcpyDeviceToHost));
                verdict(!std::memcmp(a.data(), b.data(), a.size() * 4), "two runs differ");
            }
        }
        {
            const int T = 2000;
            const std::vector<int> v = put_routes(X, m, 7000, T);
            auto third = [](int e) { return e % 3 == 1; };
            same_bits("one expert out of three", v, T, third);
            std::vector<int> pl;
            auto grp = [](int e) { return e >= 72 && e < 144; };
            for (int p = 0; p < T * K10; ++p) if (grp(v[p])) pl.push_back(p);
            same_bits("group 72..143, list of pairs", v, T, grp, &pl);
            // short lists: 1 pair, then 3
            for (int n : {1, 3}) {
                std::vector<int> few(pl.begin(), pl.begin() + n);
                same_bits_list(n == 1 ? "a single pair" : "three pairs", v, 16, few);
            }
        }
        {
            // experts 0..8 asked by every token, one more by a few, the others never
            const int T = 777;
            std::vector<int> v((size_t)T * K10);
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < K10; ++k) v[(size_t)t * K10 + k] = k < 9 ? (k + t) % 9 : 9 + (t * 7) % 300;
            CK(cudaMemcpy(d_ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            same_bits("nine experts for every token", v, T, all);
        }
        for (int kind = 1; kind <= 6; ++kind) {
            static const char* const name[7] = {"", "zero latents", "very large latents", "a single value that is not zero", "a few very large values", "every code at +-127", "tiny latents"};
            put_latents(600, kind, 100 + kind);
            const std::vector<int> v = put_routes(X, m, 1000, 600);
            same_bits(name[kind], v, 600, all);
        }
    }
    std::printf("%d checks right, %d wrong\n", g_ok, g_bad);
    return g_bad ? 1 : 0;
}

static int arithmetic_main() {
    unsigned long long bad[2];
    c2::xpp_check_arithmetic(CLAMP, bad);
    std::printf("every float: %llu differences on the activation, %llu on 127 / x\n", bad[0], bad[1]);
    return bad[0] || bad[1] ? 1 : 0;
}

// ---- timings ----
static const bool g_alone = std::getenv("NCX_XPP_ALONE") != nullptr;
static std::map<std::string, double> g_part;
static double g_t0 = 0;
static void probe(const char* name) {
    CK(cudaDeviceSynchronize());
    const double t = now_s();
    g_part[name] += t - g_t0;
    g_t0 = t;
}
template <class F>
static double best_us(int n, F&& f) {
    double b = 1e9;
    for (int p = 0; p < 3; ++p) {
        CK(cudaDeviceSynchronize());
        const double t = now_s();
        for (int i = 0; i < n; ++i) f();
        CK(cudaDeviceSynchronize());
        b = std::min(b, (now_s() - t) / n);
    }
    return b * 1e6;
}
static int quick_main(const std::vector<int>& sizes) {
    alloc(4096);
    const Text& X = *g_text;
    put_latents(4096, 0, 5);
    for (int layer : {14, 5, 28, 3}) {
        if (!load_layer(layer)) return 1;
        const int m = slot_of(layer);
        std::printf("layer %d: %s + %s\n", layer, fmt(g_all[0].c1), fmt(g_all[0].c2));
        put_table([](int) { return true; });
        for (int C : sizes) {
            put_routes(X, m, 4096, C);
            const int np = C * K10, n = C >= 2048 ? 3 : C >= 256 ? 8 : 40;
            const double o = g_alone ? 0. : best_us(n, [&] { run_old(C, nullptr, np); }), w = best_us(n, [&] { run_new(C, nullptr, np); });
            auto parts = [&](const std::function<void()>& f) {
                g_part.clear();
                g_probe = probe;
                for (int i = 0; i < 4; ++i) {
                    CK(cudaDeviceSynchronize());
                    g_t0 = now_s();
                    f();
                    CK(cudaDeviceSynchronize());
                }
                g_probe = nullptr;
                char s[200];
                std::snprintf(s, sizeof s, "w1 %.1f, w2 %.1f", g_part["x_w1"] / 4 * 1e6 / C * NL, g_part["x_w2"] / 4 * 1e6 / C * NL);
                return std::string(s);
            };
            const std::string po = g_alone ? "-" : parts([&] { run_old(C, nullptr, np); });
            const c2::XppPrep p = c2::xpp_prep_at(d_prep, np, K10);
            const double tp = best_us(n, [&] { c2::launch_xpp_prep(p, d_ids, nullptr, d_z, 0); });
            const std::string pn = parts([&] { c2::launch_xpp_pairs(p, d_tab, CLAMP, g_xs.aq, d_y, 0); });
            std::printf("  C=%4d, us per token for 28 layers like this one: before %6.1f (%s) | now %6.1f (sort and latents %.1f, %s)\n", C, o / C * NL, po.c_str(), w / C * NL, tp / C * NL, pn.c_str());
            std::fflush(stdout);
        }
    }
    return 0;
}
// Every expert asked by exactly k tokens: what a task costs, by its number of tokens.  Given in cycles of one SM per step of the inner
// loop (32 rows x 32 weights, k tokens), for 30 SMs at 2.75 GHz: 3,072 steps per task and matrix.
static int tasks_main() {
    alloc(4096);
    const int E = 510;
    put_latents(4096, 0, 5);
    for (int layer : {14, 5, 28, 3}) {
        if (!load_layer(layer)) return 1;
        put_table([](int) { return true; });
        std::printf("layer %d: %s + %s, cycles of one SM per step of 32 rows x 32 weights\n", layer, fmt(g_all[0].c1), fmt(g_all[0].c2));
        for (int k : {1, 8, 16, 32, 48, 56, 64}) {
            const int T = E * k / K10, np = E * k;
            std::vector<int> v((size_t)np);
            for (int p = 0; p < np; ++p) v[p] = p % E;
            CK(cudaMemcpy(d_ids, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            const c2::XppPrep p = c2::xpp_prep_at(d_prep, np, K10);
            c2::launch_xpp_prep(p, d_ids, nullptr, d_z, 0);
            auto one = [&](const std::function<void()>& f) {
                double b1 = 1e9, b2 = 1e9;
                g_probe = probe;
                for (int i = 0; i < 4; ++i) {
                    CK(cudaDeviceSynchronize());
                    g_part.clear();
                    g_t0 = now_s();
                    f();
                    CK(cudaDeviceSynchronize());
                    b1 = std::min(b1, g_part["x_w1"]);
                    b2 = std::min(b2, g_part["x_w2"]);
                }
                g_probe = nullptr;
                const double c = 30 * 2.75e9 / (E * 3072.0);
                return std::make_pair(b1 * c, b2 * c);
            };
            const auto o = g_alone ? std::make_pair(0., 0.) : one([&] { run_old(T, nullptr, np); });
            const auto n = one([&] { c2::launch_xpp_pairs(p, d_tab, CLAMP, g_xs.aq, d_y, 0); });
            std::printf("  %2d tokens per expert: before w1 %6.1f, w2 %6.1f | now w1 %6.1f, w2 %6.1f\n", k, o.first, o.second, n.first, n.second);
            std::fflush(stdout);
        }
    }
    return 0;
}
static int speed_main() {
    alloc(4096);
    const Text& X = *g_text;
    put_latents(4096, 0, 5);
    // a layer of weights for each pair of formats, the routings of all the layers
    struct Fam { int rep; std::vector<int> layers; };
    const std::vector<Fam> fams = {{14, {14, 15, 17, 18, 19, 20, 22, 24}}, {5, {5, 8, 9, 10, 12, 13}}, {28, {28, 30, 32, 33, 34, 36, 37}}, {23, {23, 27, 29}}, {4, {4, 25}}, {3, {3, 7}}};
    const std::vector<int> sizes = {512, 1024, 2048, 4096};
    std::map<int, double> o_all, n_all, o_grp, n_grp;
    for (const Fam& f : fams) {
        if (!load_layer(f.rep)) return 1;
        for (int layer : f.layers) {
            const int m = slot_of(layer);
            for (int C : sizes) {
                put_routes(X, m, 4096, C);
                const int np = C * K10;
                put_table([](int) { return true; });
                o_all[C] += best_us(2, [&] { run_old(C, nullptr, np); });
                n_all[C] += best_us(2, [&] { run_new(C, nullptr, np); });
                const c2::XppPrep p = c2::xpp_prep_at(d_prep, np, K10);
                n_grp[C] += best_us(2, [&] { c2::launch_xpp_prep(p, d_ids, nullptr, d_z, 0); });
                for (int g = 0; g < NE; g += 72) {
                    put_table([&](int e) { return e >= g && e < g + 72; });
                    o_grp[C] += best_us(1, [&] { run_old(C, nullptr, np); });
                    n_grp[C] += best_us(1, [&] { c2::launch_xpp_pairs(p, d_tab, CLAMP, g_xs.aq, d_y, 0); });
                }
            }
        }
    }
    std::printf("us per token, 28 layers, routings of the longest text\n");
    for (int C : sizes)
        std::printf("  C=%4d: all present, before %6.1f, now %6.1f | 8 groups of 72, before %6.1f, now %6.1f\n", C, o_all[C] / C, n_all[C] / C, o_grp[C] / C, n_grp[C] / C);
    return 0;
}

int main(int argc, char** argv) {
    std::vector<std::string> modes;
    std::vector<int> sizes;
    bool usage = argc < 3;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (std::isdigit((unsigned char)a[0])) sizes.push_back(std::atoi(a.c_str()));
        else modes.push_back(a);
        usage |= sizes.size() && (sizes.back() < 16 || sizes.back() > 4096);
        usage |= modes.size() && modes.back() != "check" && modes.back() != "speed" && modes.back() != "quick" && modes.back() != "tasks" && modes.back() != "arithmetic";
    }
    if (usage) {
        std::printf("usage: ncx_c2_experts_pp_test <model.gguf> <routes.bin> [check] [speed] [quick] [tasks] [arithmetic] [C ...]\n"
                    "routes.bin: written by the engine with NCX_ROUTE_TRACE=<path>; C: tokens per chunk of quick, 16 to 4096\n");
        return 1;
    }
    const std::string model = argv[1], routes = argv[2];
    if (sizes.empty()) sizes = {512, 4096};
    if (modes.empty()) modes = {"quick"};
    if (!read_routes(routes.c_str())) {
        std::printf("%s: cannot be read\n", routes.c_str());
        return 1;
    }
    if (!g_text || g_text->T < 9000) {
        std::printf("%s: the longest text has %d tokens, 9000 are needed\n", routes.c_str(), g_text ? g_text->T : 0);
        return 1;
    }
    std::string err;
    if (!g_pack.open(model, err)) {
        std::printf("model: %s\n", err.c_str());
        return 1;
    }
    ncpdl::g_on = !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0);  // as the engine does
    set_gguf_iq_experts(true);
    for (const std::string& m : modes) {
        const double t0 = now_s();
        const int r = m == "check" ? check_main() : m == "arithmetic" ? arithmetic_main() : m == "speed" ? speed_main() : m == "tasks" ? tasks_main() : quick_main(sizes);
        std::printf("%s: %.0f s\n", m.c_str(), now_s() - t0);
        std::fflush(stdout);
        if (r) return r;
    }
    return 0;
}

// ncx_c2_experts_test.cu - checks and timings of the expert kernels for writing (ncx_c2_experts.cu) against those they replace: the
// single-expert kernels of ncx_iq_experts.cuh, what the engine runs with NCX_C2_XW=0.  CMake target of the same name.
//
//   ncx_c2_experts_test <model.gguf> <routes.bin> [bits] [speed] [token]
//
//   bits    every pair of formats, real experts and random bytes, 1 to 8 rows, any number of experts present, shared experts, hard latents;
//           launched and captured, tables, ids and latents changed between two replays; then 28 layers in a row in one graph
//   speed   by number of experts present, one row, then 2 to 8 rows of a real text
//   token   the 28 layers of a token in one graph, real expert numbers, 73% of the experts present, 1.6 GiB of experts at distinct addresses
//   none of these words: all three.  430 GB/s in the tables: what the memory of an RTX 5060 gives
//
// Pass: bits ends with "all the bits are the same", exit code 0 (2 and "FAILED: n": n values differ, the line says "DIFFERENT"; 1: wrong
// argument or file; 3: CUDA error).  speed and token only measure.
//
// routes.bin: the experts asked for by real texts, records of int32[3] (MoE layer, tokens, position) then tokens x 10 uint16.  The longest text
// is used, more than 1,000 tokens.  The engine writes it:
//   NCX_ROUTE_TRACE=routes.bin ncx golden --model <model.gguf> --ctx 24576 --prompts texts.json --out <folder>
// with texts.json = [{"id": "a name", "ids": [token ids]}, ...].
#include "ncx_c2_experts.hpp"
#include "ncx_pack.hpp"
#include "../nc_pdl.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); std::exit(3); } } while (0)

using bf16 = __nv_bfloat16;
using ncx::ExpDesc;
static constexpr int TOPK = ncx::c2::XW_TOPK, TMAX = ncx::c2::XW_ROWS, LAT = 768, NEXP = 512;
static constexpr float CLAMP = 16.0f;
static cudaStream_t st;
static ncx::c2::ExpertWork work;
static ncx::ExpertScratch sc;

// ------------------------------------------------------------------------------------------------ tools
struct Rng {
    uint64_t s = 88172645463325252ull;
    uint32_t u32() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
    int below(int n) { return (int)(u32() % (uint32_t)n); }
    double uni() { return (u32() + 1.0) / 4294967297.0; }
    double normal() { return std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni()); }
};
template <class T> static T* dev(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> static void up(T* d, const std::vector<T>& h) { CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize()); }
static std::vector<uint32_t> down(const float* p, size_t n) { std::vector<uint32_t> v(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); return v; }
static size_t differ(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) { size_t n = 0; for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i]; return n; }

struct Graph {
    cudaGraphExec_t e = nullptr;
    size_t nodes = 0;
    explicit Graph(const std::function<void()>& f) {
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        f();
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphGetNodes(g, nullptr, &nodes));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
    }
    ~Graph() { cudaDeviceSynchronize(); cudaGraphExecDestroy(e); }
    void run() { CK(cudaGraphLaunch(e, st)); }
    Graph(const Graph&) = delete;
};
// median time of f() on the card, in us
static double timed(const std::function<void()>& f, int reps = 15) {
    std::vector<cudaEvent_t> ev((size_t)reps + 1);
    for (auto& e : ev) CK(cudaEventCreate(&e));
    f();
    CK(cudaEventRecord(ev[0], st));
    for (int i = 0; i < reps; ++i) { f(); CK(cudaEventRecord(ev[(size_t)i + 1], st)); }
    CK(cudaStreamSynchronize(st));
    std::vector<float> t((size_t)reps);
    for (int i = 0; i < reps; ++i) CK(cudaEventElapsedTime(&t[(size_t)i], ev[(size_t)i], ev[(size_t)i + 1]));
    for (auto& e : ev) cudaEventDestroy(e);
    std::sort(t.begin(), t.end());
    return t[(size_t)reps / 2] * 1000.0;
}
static double timed_graph(const std::function<void()>& f, int reps = 15) { Graph g(f); return timed([&] { g.run(); }, reps); }

// The former kernels: launch_expert_pairs as c2_slice calls it with NCX_C2_XW=0
static void old_path(const ExpDesc* tab, const int* ids, const bf16* z, int rows, float* y, int topk = TOPK) {
    sc.y = y;
    ncx::launch_expert_prep(z, rows, sc, st);
    ncx::set_expert_rows(rows);
    ncx::launch_expert_pairs(tab, ids, nullptr, rows * topk, topk, CLAMP, nullptr, sc, st);
}
static void new_path(const ExpDesc* tab, const int* ids, const bf16* z, int rows, int c1, int c2, float* y, bool ready = false, int topk = TOPK) {
    ncx::c2::launch_experts(tab, ids, z, rows, topk, c1, c2, CLAMP, ready, work, y, st);
}

// What launch_publish of ncx_c2_step.cu does: the ids and the latents to the host, then a flag.  early: lets the next kernel start at once
struct Pub { float z[TMAX * LAT]; int ids[TMAX * TOPK]; uint32_t flag; };
__global__ void k_publish_like(const int* __restrict__ ids, const bf16* __restrict__ z, Pub* __restrict__ out, int rows, bool early) {
    ncpdl::wait();
    if (early) ncpdl::trigger();
    const int tid = threadIdx.x;
    for (int i = tid; i < rows * LAT; i += 256) out->z[i] = __bfloat162float(z[i]);
    if (tid < rows * TOPK) out->ids[tid] = ids[tid];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) out->flag = 1;
}
static Pub* d_pub;
static void publish(const int* ids, const bf16* z, int rows, bool early) { ncpdl::launch(k_publish_like, dim3(1), dim3(256), 0, st, ids, z, d_pub, rows, early); }

// ------------------------------------------------------------------------------------------------ experts
static const char* nm(int c) {
    return c == ncx::C_IQ2_XXS ? "IQ2_XXS" : c == ncx::C_IQ2_XS ? "IQ2_XS" : c == ncx::C_IQ3_XXS ? "IQ3_XXS" : c == ncx::C_IQ1_S ? "IQ1_S" : c == ncx::C_Q2_K ? "Q2_K" : "?";
}
static int sbb(int c) { return c == ncx::C_IQ2_XXS ? 66 : c == ncx::C_IQ2_XS ? 74 : c == ncx::C_IQ3_XXS ? 98 : c == ncx::C_IQ1_S ? 50 : 84; }
static size_t matrix_bytes(int c) { return (size_t)12288 * sbb(c); }

struct Set {  // n experts of one pair of formats on the card
    int c1 = 0, c2 = 0, n = 0, layer = -1;
    uint32_t w2off = 0;
    size_t stride = 0;
    uint8_t* slab = nullptr;
    void shape(int a, int b, int count) { c1 = a; c2 = b; n = count; w2off = (uint32_t)((matrix_bytes(a) + 63) & ~(size_t)63); stride = (w2off + matrix_bytes(b) + 255) & ~(size_t)255; }
    void place(const std::vector<uint8_t>& h) { slab = dev<uint8_t>(h.size()); up(slab, h); }
    ExpDesc desc(int slot) const { return {slab + (size_t)(slot % n) * stride, w2off, (uint8_t)c1, (uint8_t)c2, 0}; }
    void drop() { if (slab) cudaFree(slab); slab = nullptr; }
};

// Where a tensor starts in a GGUF file: the Pack leaves the MTP layer out
static const uint8_t* gguf_tensor(const uint8_t* m, const std::string& name) {
    size_t o = 8;
    auto u32 = [&] { uint32_t v; std::memcpy(&v, m + o, 4); o += 4; return v; };
    auto u64 = [&] { uint64_t v; std::memcpy(&v, m + o, 8); o += 8; return v; };
    auto str = [&] { const uint64_t n = u64(); std::string s(reinterpret_cast<const char*>(m + o), (size_t)n); o += (size_t)n; return s; };
    static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    const uint64_t nt = u64(), nk = u64();
    size_t align = 32;
    std::function<void(uint32_t)> skip = [&](uint32_t t) {
        if (t == 8) { const uint64_t n = u64(); o += (size_t)n; return; }
        if (t != 9) { o += (size_t)size[t]; return; }
        const uint32_t e = u32();
        const uint64_t n = u64();
        if (e == 8 || e == 9) for (uint64_t i = 0; i < n; ++i) skip(e);
        else o += (size_t)n * size[e];
    };
    for (uint64_t i = 0; i < nk; ++i) {
        const std::string k = str();
        const uint32_t t = u32();
        if (k == "general.alignment") { uint32_t v; std::memcpy(&v, m + o, 4); align = v; }
        skip(t);
    }
    uint64_t at = ~0ull;
    for (uint64_t i = 0; i < nt; ++i) {
        const std::string k = str();
        const uint32_t nd = u32();
        o += 8 * (size_t)nd + 4;
        const uint64_t off = u64();
        if (k == name) at = off;
    }
    return at == ~0ull ? nullptr : m + (o + align - 1) / align * align + at;
}

static bool load_layer(const ncx::Pack& pk, int moe, int first, int n, Set& s) {
    const ncx::Expert& x0 = pk.expert(moe, 0);
    s.shape(x0.c1, x0.c2, n);
    s.layer = pk.moe_ids[(size_t)moe];
    if (s.w2off != x0.w2off || s.w2off + matrix_bytes(s.c2) > x0.bytes) { std::printf("unexpected expert layout\n"); return false; }
    std::vector<uint8_t> h(s.stride * (size_t)n);
    for (int e = 0; e < n; ++e) if (!pk.pread_expert(pk.expert(moe, (first + e) % NEXP), h.data() + (size_t)e * s.stride)) return false;
    s.place(h);
    return true;
}
static bool load_mtp(const ncx::Pack& pk, int n, Set& s) {
    const uint8_t *a = gguf_tensor(pk.map, "blk.40.ffn_up_exps.weight"), *b = gguf_tensor(pk.map, "blk.40.ffn_down_exps.weight");
    if (!a || !b) return false;
    s.shape(ncx::C_Q2_K, ncx::C_Q2_K, n);
    s.layer = 40;
    std::vector<uint8_t> h(s.stride * (size_t)n);
    for (int e = 0; e < n; ++e) {
        std::memcpy(h.data() + (size_t)e * s.stride, a + (size_t)e * matrix_bytes(s.c1), matrix_bytes(s.c1));
        std::memcpy(h.data() + (size_t)e * s.stride + s.w2off, b + (size_t)e * matrix_bytes(s.c2), matrix_bytes(s.c2));
    }
    s.place(h);
    return true;
}
// Random bytes: every code, sign and scale; the FP16 scales are kept finite
static void load_random(int c1, int c2, int n, Rng& r, Set& s) {
    s.shape(c1, c2, n);
    std::vector<uint8_t> h(s.stride * (size_t)n);
    for (size_t i = 0; i + 4 <= h.size(); i += 4) { const uint32_t v = r.u32(); std::memcpy(&h[i], &v, 4); }
    auto finite = [&](uint8_t* p) { if ((p[1] & 0x7C) == 0x7C) p[1] &= (uint8_t)~0x40; };
    for (int e = 0; e < n; ++e)
        for (int k = 0; k < 2; ++k) {
            const int c = k ? c2 : c1;
            uint8_t* m = h.data() + (size_t)e * s.stride + (k ? s.w2off : 0);
            for (int b = 0; b < 12288; ++b) {
                if (c == ncx::C_Q2_K) { finite(m + b * 84 + 80); finite(m + b * 84 + 82); }
                else finite(m + b * sbb(c));
            }
        }
    s.place(h);
}

// ------------------------------------------------------------------------------------------------ what the texts ask for
struct Routes {
    std::vector<std::vector<uint16_t>> ids;  // the longest text, per MoE layer: tokens x 10
    std::vector<std::vector<int>> rank;      // per MoE layer and expert: its place by number of uses over all the texts
    int tokens = 0, kept = 0;                // the `kept` most used experts of a layer are present: 73% of the requests
    bool open(const char* path, int layers) {
        std::FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        std::vector<std::vector<std::vector<uint16_t>>> text;
        std::vector<std::vector<int>> use((size_t)layers, std::vector<int>(NEXP, 0));
        int32_t h[3];
        while (std::fread(h, 4, 3, f) == 3) {
            if (h[0] < 0 || h[0] >= layers || h[1] < 1 || h[1] > (1 << 20) || (text.empty() && (h[0] || h[2]))) { std::fclose(f); return false; }  // not a trace
            std::vector<uint16_t> v((size_t)h[1] * TOPK);
            if (std::fread(v.data(), 2, v.size(), f) != v.size() || std::any_of(v.begin(), v.end(), [](uint16_t x) { return x >= NEXP; })) { std::fclose(f); return false; }
            if (h[0] == 0 && h[2] == 0) text.emplace_back((size_t)layers);
            for (uint16_t e : v) ++use[(size_t)h[0]][e];
            auto& t = text.back()[(size_t)h[0]];
            t.insert(t.end(), v.begin(), v.end());
        }
        std::fclose(f);
        for (auto& t : text) if (ids.empty() || t[0].size() > ids[0].size()) ids = t;
        if (ids.empty()) return false;
        for (const auto& l : ids) if (l.size() != ids[0].size()) return false;  // every layer has the tokens of the first one
        tokens = (int)(ids[0].size() / TOPK);
        rank.assign((size_t)layers, std::vector<int>(NEXP));
        std::vector<double> hits(NEXP, 0.0);
        double all = 0;
        for (int m = 0; m < layers; ++m) {
            std::vector<int> o(NEXP);
            for (int i = 0; i < NEXP; ++i) o[(size_t)i] = i;
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return use[(size_t)m][(size_t)a] > use[(size_t)m][(size_t)b]; });
            for (int i = 0; i < NEXP; ++i) rank[(size_t)m][(size_t)o[(size_t)i]] = i;
            for (uint16_t e : ids[(size_t)m]) { ++hits[(size_t)rank[(size_t)m][e]]; ++all; }
        }
        for (double s = 0; kept < NEXP && s < 0.73 * all; ++kept) s += hits[(size_t)kept];
        return tokens > 1000;
    }
    bool present(int m, int e) const { return rank[(size_t)m][(size_t)e] < kept; }
} routes;

// ------------------------------------------------------------------------------------------------ bits
// Latents of one row.  Kinds: 0 usual values, then all zero, very large, near the largest number, tiny, a single value, constant, groups of zeros, zeros of both signs
static constexpr int KINDS = 9;
static void latent_row(bf16* z, int kind, Rng& r) {
    const int one = r.below(LAT);
    for (int i = 0; i < LAT; ++i) {
        const double g = 4.0 * r.normal();
        double v = g;
        if (kind == 1) v = 0;
        if (kind == 2) v = g * 1e18;
        if (kind == 3) v = r.uni() < 0.5 ? 3.3e38 : -3.3e38;
        if (kind == 4) v = g * 1e-39;
        if (kind == 5) v = i == one ? 7.0 : 0.0;
        if (kind == 6) v = 1.0;
        if (kind == 7) v = (i / 32) & 1 ? 0.0 : g * 100.0;
        if (kind == 8) v = r.uni() < 0.5 ? -0.0 : 0.0;
        z[i] = __float2bfloat16((float)v);
    }
}
struct Tally { size_t runs = 0, values = 0, bad = 0; };

// One pair of formats: the same table, ids and latents through both paths
static void check_set(const Set& s, Rng& r, int trials, int topk, Tally& launched, Tally& replayed, Tally& split) {
    const size_t ny = (size_t)TMAX * TOPK * LAT;
    ExpDesc* d_tab = dev<ExpDesc>(NEXP);
    int* d_ids = dev<int>(TMAX * TOPK);
    bf16* d_z = dev<bf16>(TMAX * LAT);
    float *y0 = dev<float>(ny), *y1 = dev<float>(ny);
    std::vector<ExpDesc> tab(NEXP);
    std::vector<int> ids(TMAX * TOPK);
    std::vector<bf16> z(TMAX * LAT);
    auto draw = [&](int trial) {
        // the experts are given real-looking numbers; 0%, then some, then all of them are absent
        static const double absent[6] = {0.27, 0.0, 0.5, 0.8, 1.0, 0.1};
        const double pa = absent[trial % 6];
        for (int e = 0; e < NEXP; ++e) {
            tab[(size_t)e] = s.desc(e * 7 + 3);
            if (r.uni() < pa) tab[(size_t)e].base = nullptr;
        }
        const int pool = trial % 3 == 0 ? 12 : trial % 3 == 1 ? 30 : NEXP;  // few different experts: the rows share them
        for (int t = 0; t < TMAX; ++t)
            for (int k = 0; k < topk; ++k) {
                bool again = true;
                while (again) {
                    ids[(size_t)(t * topk + k)] = r.below(pool);
                    again = false;
                    for (int q = 0; q < k; ++q) again |= ids[(size_t)(t * topk + q)] == ids[(size_t)(t * topk + k)];
                }
            }
        for (int t = 0; t < TMAX; ++t) latent_row(z.data() + (size_t)t * LAT, trial < 2 ? 0 : r.below(KINDS), r);
        up(d_tab, tab);
        up(d_ids, ids);
        up(d_z, z);
    };
    auto blank = [&](float* y) { CK(cudaMemset(y, 0x5A, ny * 4)); };  // the rows of the absent experts must keep it
    auto same = [&](int T, const std::vector<uint32_t>& a, Tally& t) {
        const std::vector<uint32_t> b = down(y1, ny);
        ++t.runs;
        t.values += (size_t)T * topk * LAT;
        t.bad += differ(a, b);
    };
    for (int T = 1; T <= TMAX; ++T) {
        draw(0);
        old_path(d_tab, d_ids, d_z, T, y0, topk);  // the former path makes its buffers on first use
        Graph g([&] { new_path(d_tab, d_ids, d_z, T, s.c1, s.c2, y1, false, topk); });
        Graph gr([&] { publish(d_ids, d_z, T, true); new_path(d_tab, d_ids, d_z, T, s.c1, s.c2, y1, true, topk); });
        for (int i = 0; i < trials; ++i) {
            draw(i);
            blank(y0);
            old_path(d_tab, d_ids, d_z, T, y0, topk);
            const std::vector<uint32_t> ref = down(y0, ny);
            blank(y1);
            new_path(d_tab, d_ids, d_z, T, s.c1, s.c2, y1, false, topk);
            same(T, ref, launched);
            ncpdl::g_on = 0;
            blank(y1);
            new_path(d_tab, d_ids, d_z, T, s.c1, s.c2, y1, false, topk);
            same(T, ref, launched);
            ncpdl::g_on = 1;
            blank(y1);
            g.run();
            same(T, ref, replayed);
            blank(y1);
            gr.run();
            same(T, ref, replayed);
            if (T > 1) {  // each row alone
                blank(y1);
                for (int t = 0; t < T; ++t) new_path(d_tab, d_ids + t * topk, d_z + t * LAT, 1, s.c1, s.c2, y1 + (size_t)t * topk * LAT, false, topk);
                same(T, ref, split);
            }
        }
    }
    cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_z); cudaFree(y0); cudaFree(y1);
}

// Places of the card that take another expert between two replays: a second stream writes it, the address in the table stays the same, as a promotion
// does.  The weights that a kernel reads ahead of its wait must be the new ones.  Few experts: their weights could still be in the L1 cache.
static void check_places(const Set& s, Rng& r, Tally& t) {
    constexpr int PLACES = 3, GO = 6;
    const size_t bytes = PLACES * s.stride, ny = (size_t)TMAX * TOPK * LAT;
    uint8_t* h = nullptr;
    CK(cudaMallocHost(&h, 2 * bytes));
    CK(cudaMemcpy(h, s.slab, 2 * bytes, cudaMemcpyDeviceToHost));
    cudaStream_t cp;
    CK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
    ExpDesc* d_tab = dev<ExpDesc>(NEXP);
    int* d_ids = dev<int>(TMAX * TOPK);
    bf16* d_z = dev<bf16>(TMAX * LAT);
    float *y0 = dev<float>(ny), *y1 = dev<float>(ny);
    std::vector<ExpDesc> tab(NEXP, ExpDesc{nullptr, 0, 0, 0, 0});
    for (int e = 0; e < PLACES; ++e) tab[(size_t)e] = s.desc(e);
    std::vector<bf16> z(TMAX * LAT);
    for (int q = 0; q < TMAX; ++q) latent_row(z.data() + (size_t)q * LAT, 0, r);
    up(d_tab, tab);
    up(d_z, z);
    for (int T : {1, 4})
        for (int n = 1; n <= PLACES; ++n) {
            std::vector<int> ids(TMAX * TOPK);
            for (int p = 0; p < TMAX * TOPK; ++p) ids[(size_t)p] = p % TOPK < n ? p % TOPK : 100 + p % TOPK;
            up(d_ids, ids);
            std::vector<uint32_t> ref[2];
            CK(cudaMemset(y0, 0x5A, ny * 4));
            CK(cudaMemset(y1, 0x5A, ny * 4));
            for (int c = 1; c >= 0; --c) {
                CK(cudaMemcpy(s.slab, h + (size_t)c * bytes, bytes, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());
                old_path(d_tab, d_ids, d_z, T, y0);
                ref[c] = down(y0, ny);
            }
            if (!differ(ref[0], ref[1])) { std::printf("the two sets of experts give the same results\n"); ++t.bad; }
            Graph g([&] { new_path(d_tab, d_ids, d_z, T, s.c1, s.c2, y1); });
            g.run();
            for (int i = 1; i <= GO; ++i) {
                CK(cudaMemcpyAsync(s.slab, h + (size_t)(i & 1) * bytes, bytes, cudaMemcpyHostToDevice, cp));
                CK(cudaStreamSynchronize(cp));
                g.run();
                ++t.runs;
                t.values += (size_t)T * n * LAT;
                t.bad += differ(down(y1, ny), ref[i & 1]);
            }
        }
    cudaStreamDestroy(cp);
    cudaFreeHost(h);
    cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_z); cudaFree(y0); cudaFree(y1);
}

// ------------------------------------------------------------------------------------------------ a token: every MoE layer in order
struct Token {
    static constexpr int PER_LAYER = 36;
    std::vector<Set> layer;
    int nt = 0;
    ExpDesc* d_tab = nullptr;   // [token][layer][NEXP]
    int* d_ids = nullptr;       // [token][layer][TMAX * TOPK]
    bf16* d_z = nullptr;        // [layer][TMAX][LAT]
    std::vector<double> experts, pairs;  // per layer: read and asked for, mean over the tokens
    size_t bytes = 0;
    bool open(const ncx::Pack& pk) {
        Rng r;
        layer.resize(pk.moe_ids.size());
        for (size_t m = 0; m < layer.size(); ++m) {
            if (!load_layer(pk, (int)m, (int)m * 17, PER_LAYER, layer[m])) return false;
            bytes += layer[m].stride * PER_LAYER;
        }
        std::vector<bf16> z(layer.size() * TMAX * LAT);
        for (auto& v : z) v = __float2bfloat16((float)(4.0 * r.normal()));
        d_z = dev<bf16>(z.size());
        up(d_z, z);
        return true;
    }
    // nt windows of T tokens spread over the text.  The present experts of a layer take the places of the card in turn, so that a call never finds
    // its weights in the L2 cache; a number asked by several rows keeps its place
    void windows(int tokens, int T) {
        nt = tokens;
        const size_t nl = layer.size();
        std::vector<ExpDesc> tab((size_t)nt * nl * NEXP, ExpDesc{nullptr, 0, 0, 0, 0});
        std::vector<int> ids((size_t)nt * nl * TMAX * TOPK, 0);
        experts.assign(nl, 0.0);
        pairs.assign(nl, 0.0);
        std::vector<int> next(nl, 0);
        for (int t = 0; t < nt; ++t) {
            const size_t pos = 1500 + (size_t)t * (size_t)((routes.tokens - 1600) / nt);
            for (size_t m = 0; m < nl; ++m) {
                ExpDesc* tb = &tab[((size_t)t * nl + m) * NEXP];
                for (int k = 0; k < T * TOPK; ++k) {
                    const int e = routes.ids[m][pos * TOPK + (size_t)k];
                    ids[((size_t)t * nl + m) * TMAX * TOPK + (size_t)k] = e;
                    if (!routes.present((int)m, e)) continue;
                    pairs[m] += 1.0 / nt;
                    if (tb[e].base) continue;
                    tb[e] = layer[m].desc(next[m]++);
                    experts[m] += 1.0 / nt;
                }
            }
        }
        if (d_tab) { cudaFree(d_tab); cudaFree(d_ids); }
        d_tab = dev<ExpDesc>(tab.size());
        d_ids = dev<int>(ids.size());
        up(d_tab, tab);
        up(d_ids, ids);
    }
    const ExpDesc* tab(int t, size_t m) const { return d_tab + ((size_t)t * layer.size() + m) * NEXP; }
    const int* ids(int t, size_t m) const { return d_ids + ((size_t)t * layer.size() + m) * TMAX * TOPK; }
    const bf16* z(size_t m) const { return d_z + m * TMAX * LAT; }
    void old_layer(int t, size_t m, int T, float* y) const { old_path(tab(t, m), ids(t, m), z(m), T, y); }
    void new_layer(int t, size_t m, int T, float* y, bool ready = false) const { new_path(tab(t, m), ids(t, m), z(m), T, layer[m].c1, layer[m].c2, y, ready); }
};

// All the layers in one graph, each with its own output: a kernel that starts before the previous one is over must not disturb it
static void check_chain(Token& k, Tally& t) {
    const size_t nl = k.layer.size();
    for (int T : {1, 2, 3, 4, 8}) {
        k.windows(8, T);
        const size_t ny = nl * TMAX * TOPK * LAT;
        float *y0 = dev<float>(ny), *y1 = dev<float>(ny);
        for (int i = 0; i < k.nt; ++i) {
            CK(cudaMemset(y0, 0x5A, ny * 4));
            for (size_t m = 0; m < nl; ++m) k.old_layer(i, m, T, y0 + m * TMAX * TOPK * LAT);
            const std::vector<uint32_t> ref = down(y0, ny);
            for (int ready = 0; ready < 2; ++ready) {
                Graph g([&] {
                    for (size_t m = 0; m < nl; ++m) {
                        if (ready) publish(k.ids(i, m), k.z(m), T, true);
                        k.new_layer(i, m, T, y1 + m * TMAX * TOPK * LAT, ready != 0);
                    }
                });
                for (int again = 0; again < 3; ++again) {
                    CK(cudaMemset(y1, 0x5A, ny * 4));
                    g.run();
                    ++t.runs;
                    t.values += nl * (size_t)T * TOPK * LAT;
                    t.bad += differ(down(y1, ny), ref);
                }
            }
        }
        cudaFree(y0); cudaFree(y1);
    }
}

// ------------------------------------------------------------------------------------------------ speed
static void speed_set(const Set& s) {
    constexpr int CALLS = 24;
    int* d_ids = dev<int>(CALLS * TOPK);
    ExpDesc* d_tab = dev<ExpDesc>(NEXP);
    bf16* d_z = dev<bf16>(LAT);
    float* y = dev<float>((size_t)TOPK * LAT);
    Rng r;
    std::vector<bf16> z(LAT);
    latent_row(z.data(), 0, r);
    up(d_z, z);
    std::vector<ExpDesc> tab(NEXP, ExpDesc{nullptr, 0, 0, 0, 0});
    for (int e = 0; e < s.n; ++e) tab[(size_t)e] = s.desc(e);
    up(d_tab, tab);
    std::printf("layer %2d  %-7s / %-7s  %.2f MB per expert, %.2f us at 430 GB/s\n", s.layer, nm(s.c1), nm(s.c2), (matrix_bytes(s.c1) + matrix_bytes(s.c2)) / 1e6, (matrix_bytes(s.c1) + matrix_bytes(s.c2)) / 4.3e5);
    static const char* title[4] = {"former, launched", "former, graph", "new, launched", "new, graph"};
    for (int way = 0; way < 4; ++way) {
        std::printf("  %-17s", title[way]);
        for (int n = 0; n <= TOPK; ++n) {
            std::vector<int> ids(CALLS * TOPK, NEXP - 1);
            int e = 0;
            for (int c = 0; c < CALLS; ++c) for (int k = 0; k < TOPK; ++k) if ((k * n) / TOPK != ((k + 1) * n) / TOPK) ids[(size_t)(c * TOPK + k)] = e++ % s.n;
            up(d_ids, ids);
            const auto f = [&] {
                for (int c = 0; c < CALLS; ++c) {
                    if (way < 2) old_path(d_tab, d_ids + c * TOPK, d_z, 1, y);
                    else new_path(d_tab, d_ids + c * TOPK, d_z, 1, s.c1, s.c2, y);
                }
            };
            std::printf(" %6.2f", (way & 1 ? timed_graph(f) : timed(f)) / CALLS);
        }
        std::printf("\n");
        std::fflush(stdout);
    }
    cudaFree(d_ids); cudaFree(d_tab); cudaFree(d_z); cudaFree(y);
}

static void speed_token(Token& k, bool detail) {
    const size_t nl = k.layer.size();
    float* y = dev<float>((size_t)TMAX * TOPK * LAT);
    std::printf("a whole token: %zu layers in one graph, experts of the %d most used of each layer present; us per token, mean of 12 places of the text\n", nl, routes.kept);
    std::printf("  rows  experts  pairs    GB  at 430 GB/s |  former     new |  after the publication: waits for it, ready, ready and started early\n");
    for (int T = 1; T <= TMAX; ++T) {
        k.windows(12, T);
        double ne = 0, np = 0, gb = 0;
        for (size_t m = 0; m < nl; ++m) { ne += k.experts[m]; np += k.pairs[m]; gb += k.experts[m] * (double)(matrix_bytes(k.layer[m].c1) + matrix_bytes(k.layer[m].c2)) / 1e9; }
        double t[5] = {};
        for (int i = 0; i < k.nt; ++i) {
            t[0] += timed_graph([&] { for (size_t m = 0; m < nl; ++m) k.old_layer(i, m, T, y); }, 7) / k.nt;
            t[1] += timed_graph([&] { for (size_t m = 0; m < nl; ++m) k.new_layer(i, m, T, y); }, 7) / k.nt;
            t[2] += timed_graph([&] { for (size_t m = 0; m < nl; ++m) { publish(k.ids(i, m), k.z(m), T, false); k.new_layer(i, m, T, y); } }, 7) / k.nt;
            t[3] += timed_graph([&] { for (size_t m = 0; m < nl; ++m) { publish(k.ids(i, m), k.z(m), T, false); k.new_layer(i, m, T, y, true); } }, 7) / k.nt;
            t[4] += timed_graph([&] { for (size_t m = 0; m < nl; ++m) { publish(k.ids(i, m), k.z(m), T, true); k.new_layer(i, m, T, y, true); } }, 7) / k.nt;
        }
        std::printf("  %4d  %7.1f %6.1f %5.3f  %9.0f   | %7.0f %7.0f |  %7.0f %7.0f %7.0f\n", T, ne, np, gb, gb / 430e-6, t[0], t[1], t[2], t[3], t[4]);
        std::fflush(stdout);
    }
    if (detail)
        for (int T : {1, 4}) {
            k.windows(24, T);
            std::printf("by layer, %d row%s: 24 places of the text in one graph; us per call\n  layer  formats              experts  pairs  at 430 GB/s   former      new   new per expert\n", T, T > 1 ? "s" : "");
            for (size_t m = 0; m < nl; ++m) {
                const Set& s = k.layer[m];
                const double a = timed_graph([&] { for (int i = 0; i < k.nt; ++i) k.old_layer(i, m, T, y); }) / k.nt, b = timed_graph([&] { for (int i = 0; i < k.nt; ++i) k.new_layer(i, m, T, y); }) / k.nt;
                std::printf("  %5d  %-7s / %-7s    %7.2f %6.2f  %9.1f    %7.2f  %7.2f   %7.2f\n", s.layer, nm(s.c1), nm(s.c2), k.experts[m], k.pairs[m],
                            k.experts[m] * (double)(matrix_bytes(s.c1) + matrix_bytes(s.c2)) / 4.3e5, a, b, b / k.experts[m]);
            }
            std::fflush(stdout);
        }
    cudaFree(y);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::printf("usage: ncx_c2_experts_test <model.gguf> <routes.bin> [bits] [speed] [token]\nroutes.bin: written by the engine with NCX_ROUTE_TRACE=<path>\n"); return 1; }
    bool bits = argc == 3, speed = argc == 3, token = argc == 3;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        bits |= a == "bits";
        speed |= a == "speed";
        token |= a == "token";
        if (a != "bits" && a != "speed" && a != "token") { std::printf("unknown argument %s\n", a.c_str()); return 1; }
    }
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    const char* pdl = std::getenv("NCX_PDL");
    ncpdl::g_on = pr.major >= 9 && !(pdl && std::atoi(pdl) == 0);
    std::printf("%s, %d SM, %zu bytes of shared memory per SM; early starts %s\n", pr.name, pr.multiProcessorCount, (size_t)pr.sharedMemPerMultiprocessor, ncpdl::g_on ? "on" : "off");
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    ncx::Pack pk;
    std::string err;
    if (!pk.open(argv[1], err)) { std::printf("%s\n", err.c_str()); return 1; }
    if (!routes.open(argv[2], (int)pk.moe_ids.size())) { std::printf("cannot use %s: a trace of NCX_ROUTE_TRACE with a text of more than 1000 tokens is needed\n", argv[2]); return 1; }
    ncx::set_gguf_iq_experts(true);
    ncx::set_expert_shapes(4, 2, 1);  // as the engine does for a GGUF
    sc.aq = dev<int8_t>((size_t)TMAX * TOPK * 8192);
    sc.h = dev<float>(4096);
    sc.as = dev<float>((size_t)TMAX * TOPK * 32);
    if (!ncx::c2::experts_init(work)) { std::printf("no memory\n"); return 1; }
    {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, sizeof(Pub), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&p, p, 0));
        d_pub = static_cast<Pub*>(p);
    }
    size_t bad = 0;
    std::vector<int> firsts;  // one MoE layer per pair of formats
    for (size_t m = 0; m < pk.moe_ids.size(); ++m) {
        bool seen = false;
        for (int q : firsts) seen |= pk.expert(q, 0).c1 == pk.expert((int)m, 0).c1 && pk.expert(q, 0).c2 == pk.expert((int)m, 0).c2;
        if (!seen) firsts.push_back((int)m);
    }
    if (bits) {
        Rng r;
        std::printf("bits: values that differ from the former path, out of the values compared\n");
        auto line = [&](const char* what, const Set& s, int trials) {
            Tally a, b, c, d;
            check_set(s, r, trials, TOPK, a, b, c);
            check_set(s, r, trials / 3, 6, a, b, c);  // the MTP head asks for six
            check_places(s, r, d);
            const size_t n = a.bad + b.bad + c.bad + d.bad;
            std::printf("  %-6s %-7s / %-7s  launched %zu / %zu   in a graph %zu / %zu   rows one by one %zu / %zu   places reused %zu / %zu%s\n", what, nm(s.c1), nm(s.c2), a.bad, a.values, b.bad, b.values,
                        c.bad, c.values, d.bad, d.values, n ? "   DIFFERENT" : "");
            std::fflush(stdout);
            bad += n;
        };
        for (int m : firsts) {
            Set s;
            if (!load_layer(pk, m, 100, 24, s)) { std::printf("cannot read layer %d\n", m); return 1; }
            line(("l. " + std::to_string(s.layer)).c_str(), s, 12);
            s.drop();
        }
        Set mtp;
        if (load_mtp(pk, 24, mtp)) { line("MTP", mtp, 12); mtp.drop(); } else { std::printf("  no MTP experts in this file\n"); ++bad; }
        const int all[5] = {ncx::C_IQ2_XXS, ncx::C_IQ2_XS, ncx::C_IQ3_XXS, ncx::C_IQ1_S, ncx::C_Q2_K};
        for (int a : all) for (int b : all) {
            Set s;
            load_random(a, b, 12, r, s);
            line("random", s, 6);
            s.drop();
        }
        for (int c = 0; c < 256; ++c) {
            const bool known = std::find(all, all + 5, c) != all + 5;
            if (ncx::c2::experts_supported(c, all[0]) != known || ncx::c2::experts_supported(all[1], c) != known) { std::printf("  experts_supported(%d): wrong\n", c); ++bad; }
        }
    }
    if (speed) {
        std::printf("speed: us per call, one row, 0 to 10 experts present\n");
        for (int m : firsts) { Set s; if (!load_layer(pk, m, 0, 48, s)) return 1; speed_set(s); s.drop(); }
        Set mtp;
        if (load_mtp(pk, 48, mtp)) { speed_set(mtp); mtp.drop(); }
    }
    if (token || bits) {
        Token k;
        if (!k.open(pk)) { std::printf("cannot read the experts\n"); return 1; }
        std::printf("%.2f GiB of experts loaded\n", (double)k.bytes / (1 << 30));
        if (bits) {
            Tally t;
            check_chain(k, t);
            std::printf("  28 layers in a row, each with its own output: %zu graphs run, %zu / %zu values differ%s\n", t.runs, t.bad, t.values, t.bad ? "   DIFFERENT" : "");
            bad += t.bad;
        }
        if (token) speed_token(k, true);
    }
    if (bits) std::printf(bad ? "FAILED: %zu\n" : "all the bits are the same\n", bad);
    ncx::c2::experts_free(work);
    return bad ? 2 : 0;
}

// ncx_c2_dsa_pp_test.cu - checks and timings of ncx_c2_dsa_pp.cu (DSA attention and wide streams of a long read) on real weights, against the
// former kernels (nc_kernels.cu, ncx_dsa_prefill.cuh: what the engine runs with NCX_C2_DPP=0) and sums in double.  CMake target of the same name.
//
//   ncx_c2_dsa_pp_test prepare <model.gguf> <prompts.json> <dir>        once: writes <dir>/layer-NN.bin, about 0.25 GB for each of the 8 DSA layers
//   ncx_c2_dsa_pp_test <model.gguf> <dir> [checks] [long] [wide] [speed] [former] [dump] [--layers 3,17,36] [--at 0,4096,12288,28672,61440]
//
//   prepare  the trunk of the file read over 65,536 tokens of real texts, passes of 4,096, without the routed experts (shared experts,
//            dense layers and every mixer are there).  Layer 3 gets its true inputs (no expert before it), the later DSA layers plausible
//            ones.  Kept for each DSA layer: keys, values and indexer keys of every position, and its input rows for some passes
//   checks   positions against the former kernels and against sums in double, attention against double, streams bit for bit
//   long     the positions again, in contexts of up to 262,144 tokens, and the longest launch there can be
//   wide     checks and speed of the streams alone
//   speed    the new kernels beside the former ones, by context length
//   former   the former kernels alone, with the tiles of the engine, by context length
//   dump     the selection of the former kernels, their queries and some rows of scores, written in <dir>
//   Name at least one: without any, nothing is run.  --at: 0, 4096, 8192, 12288, 28672, 45056 or 61440, the passes that prepare keeps.
//
// Pass (checks, long, wide): every line says "ok", none "WRONG", the last one "all checks passed (0 failed)", exit code 0 (1: a check
// failed, 2: wrong argument or CUDA error, 3: a file is missing).
// prompts.json: [{"ids": [token ids]}, ...], the texts one after the other, repeated until there are 65,536 tokens.  <dir> must exist.
// Made for an 8 GB card.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "nc_kernels.cuh"
#include "ncx_c2_dsa_pp.hpp"
#include "nc_pdl.cuh"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

namespace ncx { namespace c2 { extern float g_dsa_margin; } }

using bf16 = __nv_bfloat16;
using namespace strata::nemochonk;  // the kernels of nc_kernels.cuh

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

// of the engine (ncx_main.cu)
static constexpr int H = 3072, R = 3, IDIM = 4096, DENSE = 12288;
static constexpr int GDP_HEADS = 24, DQ = 3072, DK = 9216, DV = 4608, DG = 1536, DD = 24, DB = 72, GDP_FUSED = 18528;
static constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048;
static constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f;

static constexpr int CTX = 65536, CH = 4096;                          // context and passes of the data files
static constexpr int LONG = 262144;                                   // context of the `long` checks
static const int KEPT[] = {0, 4096, 8192, 12288, 28672, 45056, 61440};  // passes whose input rows are kept
static constexpr int N_KEPT = 7;
static const int DSA_LAYERS[] = {3, 7, 12, 17, 22, 27, 32, 36};

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static cudaStream_t g_st;
static cublasHandle_t g_cb;
static cudaEvent_t g_a, g_b;
static ncx::Pack g_pk;
static int g_sm = 0;

[[noreturn]] static void die(const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); std::exit(3); }

template <class T> static T* card(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static void to_card(void* d, const void* h, size_t bytes) {
    CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}
static void fill_card(void* d, int v, size_t bytes) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(d, v, bytes));
    CK(cudaDeviceSynchronize());
}
template <class T> static std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ------------------------------------------------------------------------------------------------ weights
static const ncx::Tensor* need(const std::string& n) {
    const ncx::Tensor* t = g_pk.find(n);
    if (!t) die("missing tensor " + n);
    return t;
}
static bool have(const std::string& n) { return g_pk.find(n) != nullptr; }
static bf16* up_bf16(const std::string& name, int N, int K) {  // as Engine::up_bf16
    const ncx::Tensor* t = need(name);
    if (t->numel() != (int64_t)N * K) die("shape of " + name);
    bf16* d = card<bf16>((size_t)N * K);
    if (t->code == ncx::C_BF16) to_card(d, g_pk.ptr(*t), (size_t)N * K * 2);
    else if (t->code == ncx::C_F32) {
        std::vector<bf16> v((size_t)N * K);
        const float* f = reinterpret_cast<const float*>(g_pk.ptr(*t));
        for (size_t i = 0; i < v.size(); ++i) v[i] = __float2bfloat16(f[i]);
        to_card(d, v.data(), v.size() * 2);
    } else {
        uint8_t* raw = card<uint8_t>(t->bytes);
        to_card(raw, g_pk.ptr(*t), t->bytes);
        ncx::launch_decode_bf16(t->code, raw, N, K, false, nullptr, d, g_st);
        CK(cudaStreamSynchronize(g_st));
        CK(cudaFree(raw));
    }
    return d;
}
static float* up_f32(const std::string& name, int n) {
    const ncx::Tensor* t = need(name);
    if (t->numel() != n || t->code != ncx::C_F32) die("expected F32: " + name);
    float* d = card<float>(n);
    to_card(d, g_pk.ptr(*t), (size_t)n * 4);
    return d;
}
struct Dsa {
    bf16 *wq, *wk, *wv, *wo, *idx_wk, *idx_wq_b, *idx_wp, *qn_w, *qn_b, *kn_w, *kn_b;
};
static Dsa up_dsa(int l) {
    const std::string p = "layers." + std::to_string(l) + ".attention.";
    Dsa d;
    d.wq = up_bf16(p + "wq.weight", ATT_HEADS * ATT_HD, H);
    d.wk = up_bf16(p + "wk.weight", ATT_HD, H);
    d.wv = up_bf16(p + "wv.weight", ATT_HD, H);
    d.wo = up_bf16(p + "wo.weight", H, ATT_HEADS * ATT_HD);
    d.idx_wk = up_bf16(p + "indexer.wk.weight", IDX_HD, H);
    d.idx_wq_b = up_bf16(p + "indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
    d.idx_wp = up_bf16(p + "indexer.weights_proj.weight", IDX_HEADS, H);
    d.qn_w = up_bf16(p + "indexer.q_input_norm.weight", 1, H);
    d.qn_b = up_bf16(p + "indexer.q_input_norm.bias", 1, H);
    d.kn_w = up_bf16(p + "indexer.k_norm.weight", 1, IDX_HD);
    d.kn_b = up_bf16(p + "indexer.k_norm.bias", 1, IDX_HD);
    return d;
}
static void free_all(std::initializer_list<void*> v) {
    CK(cudaDeviceSynchronize());
    for (void* p : v) if (p) CK(cudaFree(p));
}
static void free_dsa(Dsa& d) { free_all({d.wq, d.wk, d.wv, d.wo, d.idx_wk, d.idx_wq_b, d.idx_wp, d.qn_w, d.qn_b, d.kn_w, d.kn_b}); }
static void lin(const bf16* x, const bf16* w, bf16* y, int M, int N, int K) { nc_bf16_linear(g_cb, x, w, y, M, N, K, g_st, nullptr); }

// ------------------------------------------------------------------------------------------------ one DSA pass, as Engine::run_dsa
struct Pass {  // buffers of a pass of CH rows (alloc_row_scratch), and the caches
    bf16 *x, *q, *k, *v, *o, *iqin, *iq, *ik, *ikn, *iw;
    int32_t* top;
    float* scores;
    size_t score_elems = 0;
    bf16 *kc, *vc, *ikc;
};
static Pass make_pass(int ctx = CTX) {
    Pass p;
    p.x = card<bf16>((size_t)CH * H);
    p.q = card<bf16>((size_t)CH * ATT_HEADS * ATT_HD);
    p.k = card<bf16>((size_t)CH * ATT_HD);
    p.v = card<bf16>((size_t)CH * ATT_HD);
    p.o = card<bf16>((size_t)CH * ATT_HEADS * ATT_HD);
    p.iqin = card<bf16>((size_t)CH * H);
    p.iq = card<bf16>((size_t)CH * IDX_HEADS * IDX_HD);
    p.ik = card<bf16>((size_t)CH * IDX_HD);
    p.ikn = card<bf16>((size_t)CH * IDX_HD);
    p.iw = card<bf16>((size_t)CH * IDX_HEADS);
    p.top = card<int32_t>((size_t)CH * DSA_TOPK);
    p.score_elems = (size_t)32 * ctx;  // d_idx_scores of the engine: idx_tile() rows of the whole context
    p.scores = card<float>(p.score_elems);
    p.kc = card<bf16>((size_t)ctx * ATT_HD);
    p.vc = card<bf16>((size_t)ctx * ATT_HD);
    p.ikc = card<bf16>((size_t)ctx * IDX_HD);
    return p;
}
static void free_pass(Pass& p) { free_all({p.x, p.q, p.k, p.v, p.o, p.iqin, p.iq, p.ik, p.ikn, p.iw, p.top, p.scores, p.kc, p.vc, p.ikc}); }

static void dsa_inputs(const Dsa& d, Pass& p, int T) {
    lin(p.x, d.wq, p.q, T, ATT_HEADS * ATT_HD, H);
    lin(p.x, d.wk, p.k, T, ATT_HD, H);
    lin(p.x, d.wv, p.v, T, ATT_HD, H);
    lin(p.x, d.idx_wk, p.ik, T, IDX_HD, H);
    nc_layernorm_bf16(p.ik, d.kn_w, d.kn_b, p.ikn, T, IDX_HD, DSA_EPS, g_st);
}
static void dsa_append(Pass& p, int p0, int T) {
    nc_kv_cache_append(p.k, p.v, p.kc, p.vc, p0, T, ATT_HD, g_st, NcKvType::BF16);
    nc_idx_k_cache_append(p.ikn, p.ikc, p0, T, IDX_HD, g_st);
}
static void dsa_query(const Dsa& d, Pass& p, int T) {
    lin(p.x, d.idx_wp, p.iw, T, IDX_HEADS, H);
    nc_layernorm_bf16(p.x, d.qn_w, d.qn_b, p.iqin, T, H, DSA_EPS, g_st);
    lin(p.iqin, d.idx_wq_b, p.iq, T, IDX_HEADS * IDX_HD, H);
}
static int former_tile(const Pass& p, int p0, int T, int ctx) {  // dyn_tile of run_dsa for an engine of `ctx` tokens
    const size_t elems = std::min(p.score_elems, (size_t)32 * ctx), fit = elems / (size_t)(p0 + T);
    int t = std::max(32, (int)std::min<size_t>((size_t)T, fit));
    if (t > 32) t = std::max(32, t & ~31);
    return t;
}
static void former_scores(const Pass& p, int p0, int T, int tile, bool scores, bool select) {
    for (int t0 = 0; t0 < T; t0 += tile) {
        const int tc = std::min(tile, T - t0);
        if (scores && !ncx::launch_dsa_indexer_scores_fast(p.iq + (size_t)t0 * IDX_HEADS * IDX_HD, p.iw + (size_t)t0 * IDX_HEADS, p.ikc, p.scores, p0 + t0, tc, IDX_HEADS, IDX_HD, g_sm, g_st))
            nc_dsa_indexer_topk(p.iq + (size_t)t0 * IDX_HEADS * IDX_HD, p.iw + (size_t)t0 * IDX_HEADS, p.ikc, p.scores, p.top + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, g_st,
                                nullptr, true, true);
        if (select) ncx::launch_topk_det_fast(p.scores, p0 + t0 + tc, p.top + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, g_st);
    }
}
static void former_attention(const Pass& p, int p0, int T) {
    if (!ncx::launch_mqa_prefill_whole_row(p.q, p.kc, p.vc, p0 + T > DSA_TOPK ? p.top : nullptr, DSA_TOPK, p.o, p0, T, ATT_HEADS, g_sm, g_st)) die("former attention");
}

// ------------------------------------------------------------------------------------------------ prepare
static std::vector<int> read_tokens(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) die(std::string("cannot open ") + path);
    std::string s;
    char buf[65536];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n);
    std::fclose(f);
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(s.data(), s.size(), j, err)) die("prompts: " + err);
    std::vector<int> all, one;
    for (int turn = 0; (int)all.size() < CTX; ++turn)  // the texts one after the other, then again from the longest
        for (size_t i = 0; i < j.arr.size(); ++i) {
            const ncx::Json* ids = j.arr[turn ? j.arr.size() - 1 - i : i].get("ids");
            if (!ids) die("prompts: no ids");
            for (auto& v : ids->arr) all.push_back((int)v.i64());
        }
    all.resize(CTX);
    return all;
}

static void prepare(const char* prompts, const std::string& dir) {
    const std::vector<int> ids = read_tokens(prompts);
    float* streams = card<float>((size_t)CTX * R * H);
    {
        const ncx::Tensor* e = need("tok_embeddings.weight");
        const size_t rb = (size_t)ncx::matrix_bytes(e->code, 1, H);
        std::vector<uint8_t> raw((size_t)CH * rb);
        uint8_t* draw = card<uint8_t>(raw.size());
        bf16* emb = card<bf16>((size_t)CH * H);
        for (int c = 0; c < CTX; c += CH) {
            for (int t = 0; t < CH; ++t) std::memcpy(raw.data() + (size_t)t * rb, g_pk.ptr(*e) + (size_t)ids[(size_t)(c + t)] * rb, rb);
            to_card(draw, raw.data(), raw.size());
            ncx::launch_decode_bf16(e->code, draw, CH, H, false, nullptr, emb, g_st);
            nc_embed_to_wide_streams(emb, streams + (size_t)c * R * H, CH, H, R, g_st);
            CK(cudaStreamSynchronize(g_st));
        }
        free_all({draw, emb});
    }
    Pass p = make_pass();
    bf16* mixer = card<bf16>((size_t)CH * H);
    bf16* mid = card<bf16>((size_t)CH * DENSE);
    bf16* part = card<bf16>((size_t)CH * GDP_FUSED);
    bf16* fused = card<bf16>((size_t)CH * GDP_FUSED);
    bf16* go = card<bf16>((size_t)CH * DG);
    bf16* gn = card<bf16>((size_t)CH * DG);
    const size_t wy_bytes = nc_gdp_wy_workspace_bytes(256, GDP_HEADS);
    uint8_t* wy = card<uint8_t>(wy_bytes);
    ncx::reserve_gdp_halo(CH);
    const int last = DSA_LAYERS[7];
    for (int l = 0; l <= last; ++l) {
        const double t0 = now_us();
        const std::string L = "layers." + std::to_string(l) + ".", A = L + "attention.";
        const bool dsa = std::find(std::begin(DSA_LAYERS), std::end(DSA_LAYERS), l) != std::end(DSA_LAYERS);
        bf16* an = up_bf16(L + "attention_norm.weight", 1, H);
        float* ar = up_f32(L + "attention_connection.reader.read_logit", 3);
        float* aw = up_f32(L + "attention_connection.writer.write_logit", 3);
        float* at = up_f32(L + "attention_connection.writer.discount.retention_logit", 3);
        FILE* f = nullptr;
        std::vector<std::vector<bf16>> kept;
        if (dsa) {
            Dsa d = up_dsa(l);
            char name[64];
            std::snprintf(name, sizeof name, "/layer-%02d.bin", l);
            f = std::fopen((dir + name).c_str(), "wb");
            if (!f) die("cannot write in " + dir);
            for (int c = 0; c < CTX; c += CH) {
                float* s = streams + (size_t)c * R * H;
                nc_wide_read_rmsnorm(s, ar, an, p.x, CH, H, R, EPS, g_st, true, nullptr);
                if (std::find(std::begin(KEPT), std::end(KEPT), c) != std::end(KEPT)) kept.push_back(fetch(p.x, (size_t)CH * H));
                dsa_inputs(d, p, CH);
                dsa_append(p, c, CH);
                dsa_query(d, p, CH);
                former_scores(p, c, CH, former_tile(p, c, CH, CTX), true, true);
                former_attention(p, c, CH);
                lin(p.o, d.wo, mixer, CH, H, ATT_HEADS * ATT_HD);
                nc_wide_write(s, mixer, nullptr, aw, at, MAX_FORGET, CH, H, R, g_st, true);
                CK(cudaStreamSynchronize(g_st));
            }
            for (const bf16* c : {p.kc, p.vc}) { const auto v = fetch(c, (size_t)CTX * ATT_HD); std::fwrite(v.data(), 2, v.size(), f); }
            { const auto v = fetch(p.ikc, (size_t)CTX * IDX_HD); std::fwrite(v.data(), 2, v.size(), f); }
            for (auto& v : kept) std::fwrite(v.data(), 2, v.size(), f);
            std::fclose(f);
            free_dsa(d);
        } else {
            static const char* const in[6] = {"wq", "wk", "wv", "wgate", "wdecay", "wbeta"};
            static const int n[6] = {DQ, DK, DV, DG, DD, DB};
            bf16 *w[6], *y[6];
            size_t o = 0;
            for (int i = 0; i < 6; ++i) { w[i] = up_bf16(A + in[i] + ".weight", n[i], H); y[i] = part + o; o += (size_t)n[i] * CH; }
            bf16* wo = up_bf16(A + "wo.weight", H, DG);
            bf16* conv = up_bf16(A + "w_conv1d.weight", DQ + DK + DV, 4);
            float* alog = up_f32(A + "decay.A_log", GDP_HEADS);
            float* dtb = up_f32(A + "decay.dt_bias", GDP_HEADS);
            bf16* on = up_bf16(A + "o_norm.weight", 1, DG);
            bf16 *qs = card<bf16>((size_t)DQ * 3), *ks = card<bf16>((size_t)DK * 3), *vs = card<bf16>((size_t)DV * 3);
            float* ssm = card<float>((size_t)GDP_HEADS * 64 * 128);
            fill_card(qs, 0, (size_t)DQ * 6); fill_card(ks, 0, (size_t)DK * 6); fill_card(vs, 0, (size_t)DV * 6);
            fill_card(ssm, 0, (size_t)GDP_HEADS * 64 * 128 * 4);
            for (int c = 0; c < CTX; c += CH) {
                float* s = streams + (size_t)c * R * H;
                nc_wide_read_rmsnorm(s, ar, an, p.x, CH, H, R, EPS, g_st, true, nullptr);
                for (int i = 0; i < 6; ++i) lin(p.x, w[i], y[i], CH, n[i], H);
                ncx::launch_pack_6_bf16(y[0], n[0], y[1], n[1], y[2], n[2], y[3], n[3], y[4], n[4], y[5], n[5], fused, CH, g_st);
                ncx::launch_gdp_prefill_fused(fused, qs, ks, vs, conv, alog, dtb, ssm, on, go, gn, wy, wy_bytes, CH, GDP_HEADS, -1e30f, EPS, g_st);
                lin(gn, wo, mixer, CH, H, DG);
                nc_wide_write(s, mixer, nullptr, aw, at, MAX_FORGET, CH, H, R, g_st, true);
                CK(cudaStreamSynchronize(g_st));
            }
            for (int i = 0; i < 6; ++i) free_all({w[i]});
            free_all({wo, conv, alog, dtb, on, qs, ks, vs, ssm});
        }
        free_all({an, ar, aw, at});
        if (have(L + "ffn_norm.weight")) {
            const bool dense = have(L + "ffn.ffn.w1.weight");
            const int im = dense ? DENSE : IDIM;
            const std::string W = L + (dense ? "ffn.ffn." : "shared_experts.");
            bf16* fn = up_bf16(L + "ffn_norm.weight", 1, H);
            float* fr = up_f32(L + "ffn_connection.reader.read_logit", 3);
            float* fw = up_f32(L + "ffn_connection.writer.write_logit", 3);
            float* ft = up_f32(L + "ffn_connection.writer.discount.retention_logit", 3);
            bf16 *w1 = up_bf16(W + "w1.weight", im, H), *w2 = up_bf16(W + "w2.weight", H, im);
            for (int c = 0; c < CTX; c += CH) {
                float* s = streams + (size_t)c * R * H;
                nc_wide_read_rmsnorm(s, fr, fn, p.x, CH, H, R, EPS, g_st, true, nullptr);
                lin(p.x, w1, mid, CH, im, H);
                nc_clamped_relu2_inplace(mid, (int64_t)CH * im, CLAMP, g_st);
                lin(mid, w2, mixer, CH, H, im);
                nc_wide_write(s, mixer, nullptr, fw, ft, MAX_FORGET, CH, H, R, g_st, true);
                CK(cudaStreamSynchronize(g_st));
            }
            free_all({fn, fr, fw, ft, w1, w2});
        }
        const auto look = fetch(streams + (size_t)(CTX - 1) * R * H, (size_t)R * H);
        double e = 0;
        for (float v : look) e += (double)v * v;
        std::printf("layer %2d %s %.2f s, last row of the streams: rms %.4f\n", l, dsa ? "DSA" : "GDP", (now_us() - t0) / 1e6, std::sqrt(e / (double)look.size()));
        std::fflush(stdout);
    }
    free_pass(p);
    free_all({streams, mixer, mid, part, fused, go, gn, wy});
}

// ------------------------------------------------------------------------------------------------ data of one layer
static void load_layer(const std::string& dir, int l, Pass& p, std::vector<std::vector<bf16>>& rows) {
    char name[64];
    std::snprintf(name, sizeof name, "/layer-%02d.bin", l);
    FILE* f = std::fopen((dir + name).c_str(), "rb");
    if (!f) die("no " + dir + name + " (run prepare)");
    std::vector<bf16> v;
    auto rd = [&](size_t n) { v.resize(n); if (std::fread(v.data(), 2, n, f) != n) die(std::string("short file ") + name); };
    rd((size_t)CTX * ATT_HD); to_card(p.kc, v.data(), v.size() * 2);
    rd((size_t)CTX * ATT_HD); to_card(p.vc, v.data(), v.size() * 2);
    rd((size_t)CTX * IDX_HD); to_card(p.ikc, v.data(), v.size() * 2);
    rows.assign(N_KEPT, {});
    for (int i = 0; i < N_KEPT; ++i) { rd((size_t)CH * H); rows[(size_t)i] = v; }
    std::fclose(f);
}
static const std::vector<bf16>& kept_rows(const std::vector<std::vector<bf16>>& rows, int p0) {
    for (int i = 0; i < N_KEPT; ++i) if (KEPT[i] == p0) return rows[(size_t)i];
    die("no input rows at " + std::to_string(p0));
}

static double timed(const std::function<void()>& f, int passes = 3) {  // microseconds on the card, best of a few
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

static void former(const std::string& dir, const std::vector<int>& layers, const std::vector<int>& at) {
    std::printf("\n== the former kernels, passes of %d rows; us per token for the 8 DSA layers (8 x the layer measured) ==\n", CH);
    std::printf("  layer  context        tile |  scores  select  both | attention | keys, queries, norms\n");
    Pass p = make_pass();
    for (int l : layers) {
        Dsa d = up_dsa(l);
        std::vector<std::vector<bf16>> rows;
        load_layer(dir, l, p, rows);
        for (int p0 : at) {
            to_card(p.x, kept_rows(rows, p0).data(), (size_t)CH * H * 2);
            const double u = 8.0 / CH;
            const double t_in = timed([&] { dsa_inputs(d, p, CH); dsa_append(p, p0, CH); dsa_query(d, p, CH); }) * u;
            const int tile = former_tile(p, p0, CH, CTX);
            const double t_s = timed([&] { former_scores(p, p0, CH, tile, true, false); }) * u;
            const double t_b = timed([&] { former_scores(p, p0, CH, tile, true, true); }) * u;
            const double t_a = timed([&] { former_attention(p, p0, CH); }) * u;
            std::printf("  %5d  %6d-%-6d %5d | %7.2f %7.2f %6.2f | %7.2f   | %6.2f\n", l, p0, p0 + CH, tile, t_s, t_b - t_s, t_b, t_a, t_in);
            std::fflush(stdout);
        }
        free_dsa(d);
    }
    free_pass(p);
}

static void dump(const std::string& dir, const std::vector<int>& layers, const std::vector<int>& at) {
    Pass p = make_pass();
    for (int l : layers) {
        Dsa d = up_dsa(l);
        std::vector<std::vector<bf16>> rows;
        load_layer(dir, l, p, rows);
        for (int p0 : at) {
            to_card(p.x, kept_rows(rows, p0).data(), (size_t)CH * H * 2);
            dsa_query(d, p, CH);
            former_scores(p, p0, CH, former_tile(p, p0, CH, CTX), true, true);
            const auto top = fetch(p.top, (size_t)CH * DSA_TOPK);
            // rows of scores: 32 neighbours at 2,048
            ncx::launch_dsa_indexer_scores_fast(p.iq + (size_t)2048 * IDX_HEADS * IDX_HD, p.iw + (size_t)2048 * IDX_HEADS, p.ikc, p.scores, p0 + 2048, 32, IDX_HEADS, IDX_HD, g_sm, g_st);
            const auto sc = fetch(p.scores, (size_t)32 * (p0 + 2048 + 32));
            char name[96];
            std::snprintf(name, sizeof name, "/top-%02d-%05d.bin", l, p0);
            FILE* f = std::fopen((dir + name).c_str(), "wb");
            if (!f) die("cannot write in " + dir);
            std::fwrite(top.data(), 4, top.size(), f);
            std::fclose(f);
            std::snprintf(name, sizeof name, "/scores-%02d-%05d.bin", l, p0);
            f = std::fopen((dir + name).c_str(), "wb");
            std::fwrite(sc.data(), 4, sc.size(), f);
            std::fclose(f);
            const auto iq = fetch(p.iq, (size_t)CH * IDX_HEADS * IDX_HD), iw = fetch(p.iw, (size_t)CH * IDX_HEADS);  // the queries of the pass
            std::snprintf(name, sizeof name, "/query-%02d-%05d.bin", l, p0);
            f = std::fopen((dir + name).c_str(), "wb");
            std::fwrite(iq.data(), 2, iq.size(), f);
            std::fwrite(iw.data(), 2, iw.size(), f);
            std::fclose(f);
        }
        free_dsa(d);
    }
    free_pass(p);
}

// ------------------------------------------------------------------------------------------------ checks
static int g_failed = 0;
static void say(bool ok, const char* what, const std::string& more) {
    std::printf("  %-5s %-58s %s\n", ok ? "ok" : "WRONG", what, more.c_str());
    std::fflush(stdout);
    if (!ok) ++g_failed;
}
template <class... A> static std::string fmt(const char* f, A... a) { char b[400]; std::snprintf(b, sizeof b, f, a...); return b; }

static std::vector<bf16> rows_from(const std::vector<std::vector<bf16>>& rows, int p0, int T) {  // input rows of positions p0 .. p0 + T - 1
    std::vector<bf16> v((size_t)T * H);
    for (int t = 0; t < T; ++t) std::memcpy(&v[(size_t)t * H], &kept_rows(rows, (p0 + t) / CH * CH)[(size_t)((p0 + t) % CH) * H], (size_t)H * 2);
    return v;
}
static bool new_select(const Pass& p, int p0, int T) {
    return ncx::c2::launch_dsa_select(p.iq, p.iw, p.ikc, p0, T, p.o, (size_t)CH * ATT_HEADS * ATT_HD * 2, p.iqin, (size_t)CH * H * 2, p.top, g_st);
}
struct Gap { int rows = 0, other = 0; double worst = 0; };  // chosen positions that the sums in double would not choose, and how far from the limit
static Gap against_double(const std::vector<bf16>& iq, const std::vector<bf16>& iw, const std::vector<bf16>& ikc, const std::vector<int32_t>& top, int p0, const std::vector<int>& which) {
    Gap g;
    std::vector<float> k(ikc.size());
    for (size_t i = 0; i < k.size(); ++i) k[i] = __bfloat162float(ikc[i]);
    for (int t : which) {
        const int len = p0 + t + 1;
        const int32_t* row = &top[(size_t)t * DSA_TOPK];
        ++g.rows;
        if (len <= DSA_TOPK) {
            for (int i = 0; i < DSA_TOPK; ++i) if (row[i] != (i < len ? i : -1)) { ++g.other; g.worst = 1e9; }
            continue;
        }
        float q[IDX_HEADS * IDX_HD];
        double w[IDX_HEADS];
        for (int i = 0; i < IDX_HEADS * IDX_HD; ++i) q[i] = __bfloat162float(iq[(size_t)t * IDX_HEADS * IDX_HD + i]);
        for (int h = 0; h < IDX_HEADS; ++h) w[h] = __bfloat162float(iw[(size_t)t * IDX_HEADS + h]);
        std::vector<double> s((size_t)len), size((size_t)len);
        for (int j = 0; j < len; ++j)
            for (int h = 0; h < IDX_HEADS; ++h) {
                double d = 0, a = 0;
                for (int i = 0; i < IDX_HD; ++i) { const double v = (double)q[h * IDX_HD + i] * k[(size_t)j * IDX_HD + i]; d += v; a += std::fabs(v); }
                s[(size_t)j] += w[h] * std::max(d, 0.0);
                size[(size_t)j] += std::fabs(w[h]) * a;
            }
        std::vector<double> o = s;
        std::nth_element(o.begin(), o.begin() + (DSA_TOPK - 1), o.end(), std::greater<double>());
        const double th = o[DSA_TOPK - 1];
        std::vector<char> in((size_t)len);
        bool order = true;
        for (int i = 0; i < DSA_TOPK; ++i) {
            if (row[i] < 0 || row[i] >= len || (i && row[i] <= row[i - 1])) { order = false; break; }
            in[(size_t)row[i]] = 1;
        }
        if (!order) { ++g.other; g.worst = 1e9; continue; }
        for (int j = 0; j < len; ++j)
            if ((s[(size_t)j] > th && !in[(size_t)j]) || (s[(size_t)j] < th && in[(size_t)j])) {
                ++g.other;
                g.worst = std::max(g.worst, std::fabs(s[(size_t)j] - th) / size[(size_t)j]);  // relative to the sum of the sizes of the products
            }
    }
    return g;
}
static std::vector<int> some_rows(int T, int n) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) { const int t = n == 1 ? T - 1 : (int)((int64_t)i * (T - 1) / (n - 1)); if (v.empty() || v.back() != t) v.push_back(t); }
    return v;
}
static void compare_lists(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int T, int& rows, int& pos) {
    rows = pos = 0;
    for (int t = 0; t < T; ++t) {
        const int32_t *x = &a[(size_t)t * DSA_TOPK], *y = &b[(size_t)t * DSA_TOPK];
        if (!std::memcmp(x, y, DSA_TOPK * 4)) continue;
        ++rows;
        std::vector<int32_t> d;
        std::set_difference(x, x + DSA_TOPK, y, y + DSA_TOPK, std::back_inserter(d));
        pos += (int)d.size();
    }
}
struct Err { double worst = 0, sum = 0; int64_t n = 0; };
static void attention_double(const std::vector<bf16>& q, const std::vector<float>& k, const std::vector<float>& v, const int32_t* list, int len, int t, std::vector<double>& ref) {
    ref.assign(ATT_HEADS * ATT_HD, 0.0);
    std::vector<double> z((size_t)len);
    for (int h = 0; h < ATT_HEADS; ++h) {
        float qf[ATT_HD];
        for (int i = 0; i < ATT_HD; ++i) qf[i] = __bfloat162float(q[((size_t)t * ATT_HEADS + h) * ATT_HD + i]);
        double mx = -1e300, sum = 0;
        for (int j = 0; j < len; ++j) {
            const float* kr = &k[(size_t)(list ? list[j] : j) * ATT_HD];
            double d = 0;
            for (int i = 0; i < ATT_HD; ++i) d += (double)qf[i] * kr[i];
            z[(size_t)j] = d / 16.0;
            mx = std::max(mx, z[(size_t)j]);
        }
        double* o = &ref[(size_t)h * ATT_HD];
        for (int j = 0; j < len; ++j) {
            const double w = std::exp(z[(size_t)j] - mx);
            sum += w;
            const float* vr = &v[(size_t)(list ? list[j] : j) * ATT_HD];
            for (int i = 0; i < ATT_HD; ++i) o[i] += w * vr[i];
        }
        for (int i = 0; i < ATT_HD; ++i) o[i] /= sum;
    }
}
static void add_error(Err& e, const std::vector<double>& ref, const bf16* out) {  // relative, head by head
    for (int h = 0; h < ATT_HEADS; ++h) {
        double d = 0, n = 0;
        for (int i = 0; i < ATT_HD; ++i) { const double r = ref[(size_t)h * ATT_HD + i], x = __bfloat162float(out[h * ATT_HD + i]) - r; d += x * x; n += r * r; }
        const double v = std::sqrt(d / n);
        e.worst = v > e.worst || v != v ? v : e.worst; e.sum += v; ++e.n;
    }
}

static void check_layer(const std::string& dir, int l) {
    std::printf("\n== layer %d ==\n", l);
    Pass p = make_pass();
    Dsa d = up_dsa(l);
    std::vector<std::vector<bf16>> rows;
    load_layer(dir, l, p, rows);
    const auto ikc = fetch(p.ikc, (size_t)CTX * IDX_HD);
    std::vector<float> kf((size_t)CTX * ATT_HD), vf((size_t)CTX * ATT_HD);
    { const auto a = fetch(p.kc, kf.size()), b = fetch(p.vc, vf.size()); for (size_t i = 0; i < kf.size(); ++i) { kf[i] = __bfloat162float(a[i]); vf[i] = __bfloat162float(b[i]); } }
    static const int at[][2] = {{0, 4096}, {0, 2048}, {0, 9}, {500, 77}, {2000, 48}, {2000, 100}, {2040, 9}, {2047, 33}, {3000, 1000}, {4000, 200}, {4090, 40}, {8092, 200}, {8000, 4096}, {8191, 9},
                                {12288, 31}, {12288, 32}, {12288, 4096}, {13000, 65}, {28672, 1111}, {28672, 4096}, {45056, 4096}, {61440, 17}, {61440, 63}, {61440, 4096}, {65527, 9}};
    for (const auto& c : at) {
        const int p0 = c[0], T = c[1];
        to_card(p.x, rows_from(rows, p0, T).data(), (size_t)T * H * 2);
        dsa_inputs(d, p, T);
        dsa_query(d, p, T);
        const auto q = fetch(p.q, (size_t)T * ATT_HEADS * ATT_HD);
        const std::string name = fmt("%d-%d (%d rows)", p0, p0 + T, T);
        const bool sparse = p0 + T > DSA_TOPK;
        std::vector<int32_t> was;
        if (sparse) {
            const auto iq = fetch(p.iq, (size_t)T * IDX_HEADS * IDX_HD), iw = fetch(p.iw, (size_t)T * IDX_HEADS);
            fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
            former_scores(p, p0, T, former_tile(p, p0, T, CTX), true, true);
            was = fetch(p.top, (size_t)T * DSA_TOPK);
            fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
            fill_card(p.o, 0x7F, (size_t)CH * ATT_HEADS * ATT_HD * 2);
            const bool done = new_select(p, p0, T);
            const auto now = fetch(p.top, (size_t)T * DSA_TOPK);
            int nr = 0, np = 0;
            compare_lists(was, now, T, nr, np);
            const Gap g = against_double(iq, iw, ikc, now, p0, some_rows(T, p0 + T > 20000 ? 3 : 6)), g0 = against_double(iq, iw, ikc, was, p0, some_rows(T, p0 + T > 20000 ? 3 : 6));
            // fewer than 32 rows: the former path has other kernels, whose scores have other last bits
            say(done && (T >= 32 ? nr == 0 : g.worst < 1e-6), ("positions " + name).c_str(),
                fmt("other than the former kernel: %d rows, %d positions; than double, %d rows: %d (gap %.1e), former %d (%.1e)", nr, np, g.rows, g.other, g.worst, g0.other, g0.worst));
        }
        // the attention over the lists of the former kernel
        if (sparse) to_card(p.top, was.data(), was.size() * 4);
        fill_card(p.o, 0x7F, (size_t)CH * ATT_HEADS * ATT_HD * 2);
        former_attention(p, p0, T);
        const auto o0 = fetch(p.o, (size_t)T * ATT_HEADS * ATT_HD);
        fill_card(p.o, 0x7F, (size_t)CH * ATT_HEADS * ATT_HD * 2);
        const bool done = ncx::c2::launch_dsa_attention(p.q, p.kc, p.vc, sparse ? p.top : nullptr, p0, T, p.o, g_st);
        const auto o1 = fetch(p.o, (size_t)CH * ATT_HEADS * ATT_HD);
        bool inside = true;
        for (size_t i = (size_t)T * ATT_HEADS * ATT_HD; i < o1.size(); ++i) if (reinterpret_cast<const uint16_t&>(o1[i]) != 0x7F7F) inside = false;
        Err e0, e1, er;
        std::vector<double> ref;
        for (int t : some_rows(T, 5)) {
            attention_double(q, kf, vf, sparse ? &was[(size_t)t * DSA_TOPK] : nullptr, std::min(DSA_TOPK, p0 + t + 1), t, ref);
            add_error(e0, ref, &o0[(size_t)t * ATT_HEADS * ATT_HD]);
            add_error(e1, ref, &o1[(size_t)t * ATT_HEADS * ATT_HD]);
            std::vector<bf16> best(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) best[i] = __float2bfloat16((float)ref[i]);
            add_error(er, ref, best.data());
        }
        // every row against the former kernel, head by head: a row the reference does not look at may not go wrong unseen
        double far = 0;
        for (int64_t h = 0; h < (int64_t)T * ATT_HEADS; ++h) {
            double x = 0, n = 0;
            for (int i = 0; i < ATT_HD; ++i) { const double a = __bfloat162float(o0[(size_t)h * ATT_HD + i]), b = __bfloat162float(o1[(size_t)h * ATT_HD + i]); x += (a - b) * (a - b); n += a * a; }
            const double v = std::sqrt(x / n);
            far = v > far || v != v ? v : far;
        }
        say(done && inside && e1.worst < 0.004 && far < 0.008, ("attention " + name).c_str(),
            fmt("error to double, mean / worst: new %.5f / %.5f, former %.5f / %.5f, rounding alone %.5f; new to former, worst row %.5f", e1.sum / e1.n, e1.worst, e0.sum / e0.n, e0.worst, er.sum / er.n, far));
    }

    // rows that the threshold does not serve: k_dsa_redo must give the same lists
    for (float margin : {-20.0f, -1.0f, 0.0f, 2.0f, 9.0f, 1000.0f}) {
        const int p0 = 28672, T = 512;
        to_card(p.x, rows_from(rows, p0, T).data(), (size_t)T * H * 2);
        dsa_query(d, p, T);
        former_scores(p, p0, T, former_tile(p, p0, T, CTX), true, true);
        const auto was = fetch(p.top, (size_t)T * DSA_TOPK);
        fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
        const float keep = ncx::c2::g_dsa_margin;
        ncx::c2::g_dsa_margin = margin;
        const bool done = new_select(p, p0, T);
        ncx::c2::g_dsa_margin = keep;
        const auto now = fetch(p.top, (size_t)T * DSA_TOPK);
        const auto count = fetch(reinterpret_cast<const uint32_t*>(p.iqin), T);
        int again = 0, nr = 0, np = 0;
        for (uint32_t c : count) again += c < 2048 || c > 4096;
        compare_lists(was, now, T, nr, np);
        say(done && nr == 0, fmt("threshold with a margin of %g", margin).c_str(), fmt("%d rows of %d done again; %d rows differ", again, T, nr));
    }

    // equal scores: the lowest positions win.  Keys repeated every `period` positions, then queries of zero (every score is 0)
    for (int period : {64, 1000, 5000, 0}) {
        const int p0 = 12288, T = 256;
        std::vector<bf16> k = ikc;
        if (period) for (int i = period; i < CTX; ++i) std::memcpy(&k[(size_t)i * IDX_HD], &k[(size_t)(i - period) * IDX_HD], IDX_HD * 2);
        to_card(p.ikc, k.data(), k.size() * 2);
        to_card(p.x, rows_from(rows, p0, T).data(), (size_t)T * H * 2);
        dsa_query(d, p, T);
        if (!period) fill_card(p.iq, 0, (size_t)T * IDX_HEADS * IDX_HD * 2);
        former_scores(p, p0, T, former_tile(p, p0, T, CTX), true, true);
        const auto was = fetch(p.top, (size_t)T * DSA_TOPK);
        fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
        const bool done = new_select(p, p0, T);
        const auto now = fetch(p.top, (size_t)T * DSA_TOPK);
        int nr = 0, np = 0;
        compare_lists(was, now, T, nr, np);
        say(done && nr == 0, period ? fmt("equal scores, keys repeated every %d", period).c_str() : "equal scores, all of them 0", fmt("%d rows of %d differ", nr, T));
    }
    free_dsa(d);
    free_pass(p);
}

// Contexts above 65,536 tokens: no data of that length is kept, the other three quarters of the keys are made from the first
static void check_long(const std::string& dir, int l) {
    std::printf("\n== layer %d, up to %d tokens ==\n", l, LONG);
    Pass p = make_pass(LONG);
    Dsa d = up_dsa(l);
    std::vector<std::vector<bf16>> rows;
    load_layer(dir, l, p, rows);
    std::vector<bf16> k = fetch(p.ikc, (size_t)LONG * IDX_HD);
    auto query = [&](int T) {
        to_card(p.x, rows[N_KEPT - 1].data(), (size_t)T * H * 2);
        dsa_query(d, p, T);
    };
    auto compare = [&](const std::string& name, int p0, int T, float margin, bool sums) {
        const auto iq = fetch(p.iq, (size_t)T * IDX_HEADS * IDX_HD), iw = fetch(p.iw, (size_t)T * IDX_HEADS);
        fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
        former_scores(p, p0, T, former_tile(p, p0, T, LONG), true, true);
        const auto was = fetch(p.top, (size_t)T * DSA_TOPK);
        fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
        fill_card(p.o, 0x7F, (size_t)CH * ATT_HEADS * ATT_HD * 2);
        const float keep = ncx::c2::g_dsa_margin;
        ncx::c2::g_dsa_margin = margin;
        const bool done = new_select(p, p0, T);
        ncx::c2::g_dsa_margin = keep;
        const auto now = fetch(p.top, (size_t)T * DSA_TOPK);
        const auto count = fetch(reinterpret_cast<const uint32_t*>(p.iqin), T);
        int again = 0, nr = 0, np = 0, high = 0, top = 0;
        uint32_t most = 0;
        for (uint32_t c : count) { again += c < 2048 || c > (p0 + T > 32768 ? 8192u : 4096u); most = std::max(most, c); }
        for (int32_t v : now) { high += v >= CTX; top += v >= 2 * CTX; }
        compare_lists(was, now, T, nr, np);
        Gap g;
        if (sums) g = against_double(iq, iw, k, now, p0, some_rows(T, 3));
        say(done && (T >= 32 ? nr == 0 : g.worst < 1e-6), name.c_str(), fmt("%d-%d: %d rows, %d positions other than the former kernel; %d rows done again, %u candidates at most, %.0f %% of the places above 65,536, %.0f %% above 131,072; than double %d (gap %.1e)",
                                                                             p0, p0 + T, nr, np, again, most, 100.0 * high / now.size(), 100.0 * top / now.size(), g.other, g.worst));
    };
    for (int kind = 0; kind < 3; ++kind) {  // 0: the same keys four times, every score is there as often; 1: in another order, with other last bits; 2: the later the louder, most of the places are at the end
        for (int i = 0; i < LONG - CTX; ++i) {
            const int part = i / CTX;
            const int from = kind ? (int)(((uint32_t)i * (40503u + 2u * (uint32_t)part) + 977u) & (uint32_t)(CTX - 1)) : i % CTX;
            for (int j = 0; j < IDX_HD; ++j) {
                bf16 v = k[(size_t)from * IDX_HD + j];
                if (kind) {
                    uint16_t u;
                    std::memcpy(&u, &v, 2);
                    u ^= (uint16_t)(((uint32_t)i * 2654435761u >> (j % 27)) & 3u);
                    std::memcpy(&v, &u, 2);
                }
                if (kind == 2) v = __float2bfloat16(__bfloat162float(v) * (1.25f + 0.125f * part));
                k[(size_t)(CTX + i) * IDX_HD + j] = v;
            }
        }
        to_card(p.ikc, k.data(), k.size() * 2);
        const std::string name = kind == 0 ? "the same keys four times" : kind == 1 ? "keys in another order" : "the later the louder";
        static const int at[][2] = {{61440, 4096}, {61441, 4095}, {63488, 4096}, {65530, 9}, {65535, 40}, {65536, 64}, {65536, 4096}, {80001, 1111}, {98304, 4096}, {126976, 4096}, {131000, 72}, {131063, 9},
                                    {131068, 9}, {131071, 40}, {131072, 64}, {130000, 4096}, {131072, 4096}, {196608, 4096}, {200001, 1111}, {258048, 4096}, {262072, 72}, {262135, 9}};
        for (const auto& c : at) { query(c[1]); compare(name, c[0], c[1], ncx::c2::g_dsa_margin, true); }
        for (int p0 : {98304, 196608, 261632})
            for (float margin : {-20.0f, -1.0f, 0.0f, 2.0f, 9.0f, 1000.0f}) { query(512); compare(name + fmt(", margin %g", margin), p0, 512, margin, false); }
    }
    for (int p0 : {98304, 196608}) {
        query(256);
        fill_card(p.iq, 0, (size_t)256 * IDX_HEADS * IDX_HD * 2);
        compare("equal scores, all of them 0", p0, 256, ncx::c2::g_dsa_margin, false);
    }
    for (int p0 : {28672, 61440, 65536, 98304, 126976, 131072, 196608, 258048}) {
        query(CH);
        const double a = timed([&] { former_scores(p, p0, CH, former_tile(p, p0, CH, LONG), true, true); }), b = timed([&] { new_select(p, p0, CH); });
        std::printf("  %d-%d: former %.0f us, new %.0f us (%.2f and %.2f us per token and layer)\n", p0, p0 + CH, a, b, a / CH, b / CH);
    }
    // the longest work there can be: every score is 0, so that every row is done again.  Windows gives a launch two seconds
    for (int p0 : {61440, 126976, 192512, 258048}) {
        const int turns = CH / 512;
        query(CH);
        fill_card(p.iq, 0, (size_t)CH * IDX_HEADS * IDX_HD * 2);
        fill_card(p.top, 0x5A, (size_t)CH * DSA_TOPK * 4);
        bool done = false;
        const double s = timed([&] { done = new_select(p, p0, CH); }, 1) * 1e-6;
        const auto now = fetch(p.top, (size_t)CH * DSA_TOPK);
        size_t off = 0;
        for (size_t i = 0; i < now.size(); ++i) off += now[i] != (int32_t)(i % DSA_TOPK);
        say(done && off == 0 && s / turns < 0.5, fmt("%d-%d: every row done again", p0, p0 + CH).c_str(), fmt("%zu places differ; %.2f s in %d turns, %.0f ms each", off, s, turns, 1e3 * s / turns));
    }
    free_dsa(d);
    free_pass(p);
}

static void random_normal(std::vector<float>& v, uint64_t seed, float sigma) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    for (auto& f : v) {
        double s = 0;
        for (int i = 0; i < 6; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; s += (double)(x >> 40) / 16777216.0 - 0.5; }
        f = (float)(s * 1.41421356) * sigma;
    }
}
struct Wide {
    float *s0, *s, *want;
    bf16 *u, *e, *o1, *o2, *w1, *w2, *n1, *n2;
    float *ar, *aw, *at, *fr, *fw, *ft;
};
static Wide make_wide(int T) {
    Wide w;
    std::vector<float> f((size_t)T * R * H);
    random_normal(f, 5, 1.0f);
    for (size_t i = 0; i < f.size(); ++i) f[i] *= (i / H) % 3 == 0 ? 0.4f : (i / H) % 3 == 1 ? 1.0f : 3.0f;
    w.s0 = card<float>(f.size()); w.s = card<float>(f.size()); w.want = card<float>(f.size());
    to_card(w.s0, f.data(), f.size() * 4);
    std::vector<float> g((size_t)T * H);
    std::vector<bf16> b(g.size());
    for (bf16** d : {&w.u, &w.e}) {
        random_normal(g, d == &w.u ? 7 : 9, 0.7f);
        for (size_t i = 0; i < g.size(); ++i) b[i] = __float2bfloat16(g[i]);
        *d = card<bf16>(b.size());
        to_card(*d, b.data(), b.size() * 2);
    }
    for (bf16** d : {&w.o1, &w.o2, &w.w1, &w.w2}) *d = card<bf16>((size_t)T * H);
    const std::string L = "layers.5.";
    w.n1 = up_bf16(L + "attention_norm.weight", 1, H);
    w.n2 = up_bf16(L + "ffn_norm.weight", 1, H);
    w.ar = up_f32(L + "attention_connection.reader.read_logit", 3);
    w.aw = up_f32(L + "attention_connection.writer.write_logit", 3);
    w.at = up_f32(L + "attention_connection.writer.discount.retention_logit", 3);
    w.fr = up_f32(L + "ffn_connection.reader.read_logit", 3);
    w.fw = up_f32(L + "ffn_connection.writer.write_logit", 3);
    w.ft = up_f32(L + "ffn_connection.writer.discount.retention_logit", 3);
    return w;
}
static void free_wide(Wide& w) { free_all({w.s0, w.s, w.want, w.u, w.e, w.o1, w.o2, w.w1, w.w2, w.n1, w.n2, w.ar, w.aw, w.at, w.fr, w.fw, w.ft}); }

static void check_wide() {
    std::printf("\n== streams: bits of nc_wide_write and nc_wide_read_rmsnorm ==\n");
    for (int T : {4096, 9, 131}) {
        Wide w = make_wide(T);
        const size_t ns = (size_t)T * R * H, no = (size_t)T * H;
        for (int write = 0; write < 3; ++write)
            for (int reads = write ? 0 : 1; reads < 3; ++reads) {
                CK(cudaMemcpy(w.want, w.s0, ns * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(w.s, w.s0, ns * 4, cudaMemcpyDeviceToDevice));
                fill_card(w.w1, 0, no * 2); fill_card(w.w2, 0, no * 2); fill_card(w.o1, 0, no * 2); fill_card(w.o2, 0, no * 2);
                const bf16* extra = write == 2 ? w.e : nullptr;
                if (write) nc_wide_write(w.want, w.u, extra, w.aw, w.at, MAX_FORGET, T, H, R, g_st, true);
                if (reads > 0) nc_wide_read_rmsnorm(w.want, w.ar, w.n1, w.w1, T, H, R, EPS, g_st, true, nullptr);
                if (reads > 1) nc_wide_read_rmsnorm(w.want, w.fr, w.n2, w.w2, T, H, R, EPS, g_st, true, nullptr);
                const ncx::c2::WideWrite ww = {w.u, extra, w.aw, w.at};
                const ncx::c2::WideRead rr[2] = {{w.ar, w.n1, w.o1}, {w.fr, w.n2, w.o2}};
                ncx::c2::launch_wide(w.s, write ? &ww : nullptr, rr, reads, T, H, EPS, g_st);
                const auto a = fetch(w.want, ns), b = fetch(w.s, ns);
                const auto x1 = fetch(w.w1, no), y1 = fetch(w.o1, no), x2 = fetch(w.w2, no), y2 = fetch(w.o2, no);
                size_t ds = 0, d1 = 0, d2 = 0;
                for (size_t i = 0; i < ns; ++i) ds += std::memcmp(&a[i], &b[i], 4) != 0;
                for (size_t i = 0; i < no; ++i) { d1 += std::memcmp(&x1[i], &y1[i], 2) != 0; d2 += std::memcmp(&x2[i], &y2[i], 2) != 0; }
                say(ds + d1 + d2 == 0, fmt("%4d rows, %s, %d reads", T, write == 0 ? "no write" : write == 1 ? "write" : "write of two updates", reads).c_str(), fmt("values that differ: streams %zu, reads %zu %zu", ds, d1, d2));
            }
        free_wide(w);
    }
}

// ------------------------------------------------------------------------------------------------ speed
static void speed(const std::string& dir, const std::vector<int>& layers, const std::vector<int>& at) {
    std::printf("\n== passes of %d rows; us per token for the 8 DSA layers (8 x the layer measured) ==\n", CH);
    std::printf("  layer  context        | index: former     new   | attention: former   new\n");
    Pass p = make_pass();
    for (int l : layers) {
        Dsa d = up_dsa(l);
        std::vector<std::vector<bf16>> rows;
        load_layer(dir, l, p, rows);
        for (int p0 : at) {
            to_card(p.x, kept_rows(rows, p0).data(), (size_t)CH * H * 2);
            const double u = 8.0 / CH;
            dsa_inputs(d, p, CH); dsa_query(d, p, CH);
            const int tile = former_tile(p, p0, CH, CTX);
            const double t_s = timed([&] { former_scores(p, p0, CH, tile, true, true); }) * u;
            const double t_a = timed([&] { former_attention(p, p0, CH); }) * u;
            const double n_s = timed([&] { new_select(p, p0, CH); }, 5) * u;
            const double n_a = timed([&] { ncx::c2::launch_dsa_attention(p.q, p.kc, p.vc, p.top, p0, CH, p.o, g_st); }, 5) * u;
            std::printf("  %5d  %6d-%-6d |       %7.2f %7.2f   |         %7.2f %7.2f\n", l, p0, p0 + CH, t_s, n_s, t_a, n_a);
            std::fflush(stdout);
        }
        free_dsa(d);
    }
    free_pass(p);
}
static void speed_wide() {
    std::printf("\n== streams, passes of %d rows: us per launch, traffic of the streams alone in GB/s ==\n", CH);
    Wide w = make_wide(CH);
    const double mb = (double)CH * R * H * 4 / 1e3;  // bytes / 1e3 = GB/s when divided by us
    const ncx::c2::WideWrite w1 = {w.u, nullptr, w.aw, w.at}, w2 = {w.u, w.e, w.aw, w.at};
    const ncx::c2::WideRead rr[2] = {{w.ar, w.n1, w.o1}, {w.fr, w.n2, w.o2}};
    CK(cudaMemcpy(w.s, w.s0, (size_t)CH * R * H * 4, cudaMemcpyDeviceToDevice));
    auto line = [&](const char* n, double t, int dir) { std::printf("  %-46s %8.1f us  %6.0f GB/s\n", n, t, mb * dir / t); std::fflush(stdout); };
    line("former read", timed([&] { nc_wide_read_rmsnorm(w.s, w.ar, w.n1, w.o1, CH, H, R, EPS, g_st, true, nullptr); }, 5), 1);
    line("former write", timed([&] { nc_wide_write(w.s, w.u, nullptr, w.aw, w.at, MAX_FORGET, CH, H, R, g_st, true); }, 5), 2);
    line("former write of two updates", timed([&] { nc_wide_write(w.s, w.u, w.e, w.aw, w.at, MAX_FORGET, CH, H, R, g_st, true); }, 5), 2);
    line("former read + read", timed([&] { nc_wide_read_rmsnorm(w.s, w.ar, w.n1, w.o1, CH, H, R, EPS, g_st, true, nullptr); nc_wide_read_rmsnorm(w.s, w.fr, w.n2, w.o2, CH, H, R, EPS, g_st, true, nullptr); }, 5), 2);
    line("former write + read", timed([&] { nc_wide_write(w.s, w.u, nullptr, w.aw, w.at, MAX_FORGET, CH, H, R, g_st, true); nc_wide_read_rmsnorm(w.s, w.ar, w.n1, w.o1, CH, H, R, EPS, g_st, true, nullptr); }, 5), 3);
    line("new read", timed([&] { ncx::c2::launch_wide(w.s, nullptr, rr, 1, CH, H, EPS, g_st); }, 5), 1);
    line("new write", timed([&] { ncx::c2::launch_wide(w.s, &w1, nullptr, 0, CH, H, EPS, g_st); }, 5), 2);
    line("new write of two updates", timed([&] { ncx::c2::launch_wide(w.s, &w2, nullptr, 0, CH, H, EPS, g_st); }, 5), 2);
    line("new two reads", timed([&] { ncx::c2::launch_wide(w.s, nullptr, rr, 2, CH, H, EPS, g_st); }, 5), 1);
    line("new write and read", timed([&] { ncx::c2::launch_wide(w.s, &w1, rr, 1, CH, H, EPS, g_st); }, 5), 2);
    line("new write and two reads", timed([&] { ncx::c2::launch_wide(w.s, &w1, rr, 2, CH, H, EPS, g_st); }, 5), 2);
    line("new write of two updates and two reads", timed([&] { ncx::c2::launch_wide(w.s, &w2, rr, 2, CH, H, EPS, g_st); }, 5), 2);
    free_wide(w);
}

static std::vector<int> ints(const char* s) {
    std::vector<int> v;
    while (*s) {
        v.push_back(std::atoi(s));
        while (*s && *s != ',') ++s;
        if (*s) ++s;
    }
    return v;
}

int main(int argc, char** argv) {
    const bool prep = argc > 1 && std::string(argv[1]) == "prepare";
    if (argc < (prep ? 5 : 3)) {
        std::fprintf(stderr, "usage: ncx_c2_dsa_pp_test prepare <model.gguf> <prompts.json> <dir>\n"
                             "       ncx_c2_dsa_pp_test <model.gguf> <dir> [checks] [long] [wide] [speed] [former] [dump] [--layers 3,17,36] [--at 0,4096,12288,28672,61440]\n");
        return 2;
    }
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    cublasCreate(&g_cb);
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    g_sm = nc_device_sm_version(0);
    std::printf("%s, sm_%d%d, %d SM, shared memory of a block %zu bytes at most\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount, pr.sharedMemPerBlockOptin);
    ncpdl::g_on = pr.major >= 9 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0) ? 1 : 0;  // as the engine
    std::string err;
    if (!g_pk.open(argv[prep ? 2 : 1], err)) die("open: " + err);
    if (prep) { prepare(argv[3], argv[4]); return 0; }
    const std::string dir = argv[2];
    bool w_former = false, w_dump = false, w_checks = false, w_speed = false, w_wide = false, w_long = false;
    std::vector<int> layers = {3, 17, 36}, at = {0, 4096, 12288, 28672, 61440};
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "former") w_former = true;
        else if (a == "dump") w_dump = true;
        else if (a == "checks") w_checks = true;
        else if (a == "speed") w_speed = true;
        else if (a == "long") w_long = true;  // contexts above 65,536 tokens
        else if (a == "wide") w_wide = true;  // checks and speed of the streams alone
        else if (a == "--layers" && i + 1 < argc) layers = ints(argv[++i]);
        else if (a == "--at" && i + 1 < argc) at = ints(argv[++i]);
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (w_former) former(dir, layers, at);
    if (w_dump) dump(dir, layers, at);
    if (w_speed) speed(dir, layers, at);
    if (w_speed || w_wide) speed_wide();
    if (w_checks || w_wide) check_wide();
    if (w_checks) for (int l : layers) check_layer(dir, l);
    if (w_long) for (int l : layers) check_long(dir, l);
    if (w_checks || w_wide || w_long) std::printf("\n%s (%d failed)\n", g_failed ? "FAILED" : "all checks passed", g_failed);
    return g_failed ? 1 : 0;
}

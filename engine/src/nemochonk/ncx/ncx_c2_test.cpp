// ncx_c2_test.cpp - number checks of every GGUF codec path on REAL rows of a NemoChonk GGUF, against the
// dequantisation of llama.cpp (dequantize_row_* of ggml-base, loaded at run time; nothing of ggml is linked in).
// CMake target of the same name.
//   ncx_c2_test <model.gguf> <ggml-base.dll> [--rows 64] [--per-class 24] [--only decode|gemv|experts|cpu|bench] [--seed 1]
// The part "cpu" also loads ggml-cpu-haswell.dll from the folder of ggml-base.dll: the AVX2 experts must give the same bits
// as its vec_dot (activation function of the engine in between), for any split of the work.
// ggml-base.dll: from a release of llama.cpp for Windows (made with b13665), its other files beside it.
//
// References, all in double precision:
//   exact   float activations, dequantised weights                      (what a loss-free engine would give)
//   q32     activations rounded to int8 per 32 values (device kernels)  (same rounding as the CUDA backend of llama.cpp)
//   q256    activations rounded to int8 per 256 values (CPU kernels)    (same rounding as the CPU backend of llama.cpp)
// A kernel must match its own rounding reference closely; the distance to `exact` is the rounding noise.
//
// Pass: every line of a check ends with "ok", none with "FAIL", the last one is "RESULT: PASS (0 failures)", exit code 0 (1: a check failed, wrong
// argument or file, 2: CUDA error).  bench only measures.
#include "ncx_cpu_expert.hpp"
#include "ncx_cpu_expert_c2.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ncx::cpux { void post128_avx2(float* h, int mode); }  // the activation of the AVX2 experts (ncx_cpu_expert_impl.hpp)

namespace {

constexpr int L = 768, I4 = 4096;
void set_env(const char* name, const char* value) {  // an empty value removes the variable
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    if (*value) setenv(name, value, 1); else unsetenv(name);
#endif
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

using DeqFn = void (*)(const void*, float*, int64_t);
struct Ggml {
    std::map<int, DeqFn> fn;
    bool load(const std::string& path) {
        const std::pair<int, const char*> names[] = {
            {ncx::C_IQ1_S, "iq1_s"}, {ncx::C_IQ1_M, "iq1_m"}, {ncx::C_IQ2_XXS, "iq2_xxs"}, {ncx::C_IQ2_XS, "iq2_xs"},
            {ncx::C_IQ2_S, "iq2_s"}, {ncx::C_IQ3_XXS, "iq3_xxs"}, {ncx::C_IQ3_S, "iq3_s"}, {ncx::C_IQ4_XS, "iq4_xs"},
            {ncx::C_Q2_K, "q2_K"}, {ncx::C_Q4_K, "q4_K"}, {ncx::C_Q5_K, "q5_K"}, {ncx::C_Q6_K, "q6_K"}, {ncx::C_Q8_0, "q8_0"}};
#if defined(_WIN32)
        std::string win = path;
        std::replace(win.begin(), win.end(), '/', '\\');
        HMODULE h = LoadLibraryExA(win.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!h) { std::fprintf(stderr, "cannot load %s (error %lu)\n", path.c_str(), GetLastError()); return false; }
        for (auto& n : names) fn[n.first] = reinterpret_cast<DeqFn>(GetProcAddress(h, (std::string("dequantize_row_") + n.second).c_str()));
#else
        void* h = dlopen(path.c_str(), RTLD_NOW);
        if (!h) { std::fprintf(stderr, "cannot load %s\n", path.c_str()); return false; }
        for (auto& n : names) fn[n.first] = reinterpret_cast<DeqFn>(dlsym(h, (std::string("dequantize_row_") + n.second).c_str()));
#endif
        return true;
    }
    void rows(int code, const uint8_t* src, int nrows, int cols, std::vector<float>& out) const {
        out.resize((size_t)nrows * cols);
        if (code == ncx::C_F32) { std::memcpy(out.data(), src, out.size() * 4); return; }
        auto it = fn.find(code);
        if (it == fn.end() || !it->second) { std::fprintf(stderr, "no reference for code %d\n", code); std::exit(1); }
        const size_t rb = (size_t)ncx::matrix_bytes(code, 1, (uint64_t)cols);
        for (int r = 0; r < nrows; ++r) it->second(src + (size_t)r * rb, out.data() + (size_t)r * cols, cols);
    }
};

const char* cname(int c) {
    switch (c) {
        case ncx::C_IQ1_S: return "IQ1_S"; case ncx::C_IQ1_M: return "IQ1_M"; case ncx::C_IQ2_XXS: return "IQ2_XXS";
        case ncx::C_IQ2_XS: return "IQ2_XS"; case ncx::C_IQ2_S: return "IQ2_S"; case ncx::C_IQ3_XXS: return "IQ3_XXS";
        case ncx::C_IQ3_S: return "IQ3_S"; case ncx::C_IQ4_XS: return "IQ4_XS"; case ncx::C_Q2_K: return "Q2_K";
        case ncx::C_Q4_K: return "Q4_K"; case ncx::C_Q5_K: return "Q5_K"; case ncx::C_Q6_K: return "Q6_K";
        case ncx::C_Q8_0: return "Q8_0"; case ncx::C_F32: return "F32"; case ncx::C_BF16: return "BF16"; default: return "?";
    }
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

float bf16_round(float f) { return __bfloat162float(__float2bfloat16(f)); }

// int8 rounding of n values per block of B (amax / 127, nearest even), returned as the values the kernel really uses
void round_blocks(const float* x, int n, int B, std::vector<double>& out) {
    out.resize((size_t)n);
    for (int b = 0; b < n; b += B) {
        float am = 0.f;
        for (int i = 0; i < B; ++i) am = std::max(am, std::fabs(x[b + i]));
        const float d = am > 0.f ? am * (1.0f / 127.0f) : 0.f, inv = am > 0.f ? 127.0f / am : 0.f;
        for (int i = 0; i < B; ++i) {
            const float q = std::max(-127.f, std::min(127.f, std::nearbyint(x[b + i] * inv)));
            out[(size_t)(b + i)] = (double)d * (double)q;
        }
    }
}
// CPU backend of llama.cpp: one row product at a time, activations in block_q8_K
struct GgmlCpu {
    struct Traits {  // ggml_type_traits_cpu
        void (*from_float)(const float*, void*, int64_t);
        void (*vec_dot)(int, float*, size_t, const void*, size_t, const void*, size_t, int);
        int vec_dot_type;
        int64_t nrows;
    };
    struct Q8K { float d; int8_t qs[256]; int16_t bsums[16]; };
    const Traits* (*get)(int) = nullptr;
    bool load(std::string base) {
        const size_t p = base.find_last_of("/\\");
        base = (p == std::string::npos ? std::string() : base.substr(0, p + 1));
#if defined(_WIN32)
        base += "ggml-cpu-haswell.dll";
        std::replace(base.begin(), base.end(), '/', '\\');
        HMODULE h = LoadLibraryExA(base.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!h) { std::fprintf(stderr, "cannot load %s (error %lu)\n", base.c_str(), GetLastError()); return false; }
        get = reinterpret_cast<const Traits* (*)(int)>(GetProcAddress(h, "ggml_get_type_traits_cpu"));
        if (auto init = reinterpret_cast<void (*)()>(GetProcAddress(h, "ggml_cpu_init"))) init();
#else
        base += "libggml-cpu-haswell.so";
        void* h = dlopen(base.c_str(), RTLD_NOW);
        if (!h) { std::fprintf(stderr, "cannot load %s\n", base.c_str()); return false; }
        get = reinterpret_cast<const Traits* (*)(int)>(dlsym(h, "ggml_get_type_traits_cpu"));
        if (auto init = reinterpret_cast<void (*)()>(dlsym(h, "ggml_cpu_init"))) init();
#endif
        return get != nullptr;
    }
    static int type(int code) {  // ggml_type of the codes that have an int8 expert kernel
        switch (code) {
            case ncx::C_Q2_K: return 10; case ncx::C_IQ2_XXS: return 16; case ncx::C_IQ2_XS: return 17;
            case ncx::C_IQ3_XXS: return 18; case ncx::C_IQ1_S: return 19; default: return -1;
        }
    }
    void quantise(const float* x, int n, std::vector<Q8K>& q) const {
        q.assign((size_t)n / 256, Q8K{});  // sums of a null block are not written by ggml
        get(15)->from_float(x, q.data(), n);
    }
    void rows(int code, const uint8_t* w, int r0, int nrows, int cols, const std::vector<Q8K>& q, float* out) const {
        const size_t rb = (size_t)ncx::matrix_bytes(code, 1, (uint64_t)cols);
        for (int r = 0; r < nrows; ++r) get(type(code))->vec_dot(cols, out + r, 0, w + (size_t)(r0 + r) * rb, 0, q.data(), 0, 1);
    }
    // one expert; h: products of W1, qz, qa: the int8 activations of the two products
    void expert(int c1, int c2, const uint8_t* slab, uint32_t w2off, const float* z, float* h, float* y, std::vector<Q8K>& qz, std::vector<Q8K>& qa) const {
        quantise(z, L, qz);
        rows(c1, slab, 0, I4, L, qz, h);
        std::vector<float> a(h, h + I4);
        for (int b = 0; b < I4; b += 128) ncx::cpux::post128_avx2(a.data() + b, 1);
        quantise(a.data(), I4, qa);
        rows(c2, slab + w2off, 0, L, I4, qa, y);
    }
};
// the same product in double precision, with those int8 activations
void product_ref(const float* w, int rows, int cols, const std::vector<GgmlCpu::Q8K>& q, double* y) {
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) s += (double)w[(size_t)r * cols + c] * (double)q[(size_t)c >> 8].d * (double)q[(size_t)c >> 8].qs[c & 255];
        y[r] = s;
    }
}
int differing(const float* a, const float* b, int n) {  // values with other bits (+0 and -0 are the same)
    int k = 0;
    for (int i = 0; i < n; ++i) k += std::memcmp(a + i, b + i, 4) != 0 && !(a[i] == 0.f && b[i] == 0.f);
    return k;
}

double relu2(double h) { const double c = 16.0 * std::tanh(h / 16.0); return c > 0 ? c * c : 0.0; }

// one expert on one latent, rounding activations per B values (0 = exact)
void expert_ref(const float* w1, const float* w2, const float* z, int B, double* y) {
    std::vector<double> x((size_t)L), a((size_t)I4);
    if (B) round_blocks(z, L, B, x); else for (int i = 0; i < L; ++i) x[(size_t)i] = z[i];
    std::vector<float> af((size_t)I4);
    for (int r = 0; r < I4; ++r) {
        double s = 0;
        const float* w = w1 + (size_t)r * L;
        for (int c = 0; c < L; ++c) s += (double)w[c] * x[(size_t)c];
        a[(size_t)r] = relu2(s);
        af[(size_t)r] = (float)a[(size_t)r];
    }
    if (B) round_blocks(af.data(), I4, B, a);
    for (int r = 0; r < L; ++r) {
        double s = 0;
        const float* w = w2 + (size_t)r * I4;
        for (int c = 0; c < I4; ++c) s += (double)w[c] * a[(size_t)c];
        y[r] = s;
    }
}

template <typename F> void par(int n, F f) {
    const int nt = std::min(n, 12);
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back([=, &f] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& t : th) t.join();
}

struct Err { double n = 0, d = 0, worst = 0; };
void add_err(Err& e, const float* y, const double* r, int n) {
    double a = 0, b = 0;
    for (int i = 0; i < n; ++i) { const double df = (double)y[i] - r[i]; a += df * df; b += r[i] * r[i]; }
    e.n += a; e.d += b;
    e.worst = std::max(e.worst, b > 0 ? std::sqrt(a / b) : (a > 0 ? 1e9 : 0.0));
}
double rel(const Err& e) { return e.d > 0 ? std::sqrt(e.n / e.d) : (e.n > 0 ? 1e9 : 0.0); }

int g_fail = 0;
const char* verdict(bool ok) { if (!ok) ++g_fail; return ok ? "ok" : "FAIL"; }

struct ExpSet {  // experts of one codec pair, in host RAM, with their dequantised weights
    int c1 = 0, c2 = 0;
    uint32_t w2off = 0, bytes = 0;
    std::vector<uint8_t> raw;  // n slabs, 64-byte aligned start handled by `base`
    uint8_t* base = nullptr;
    int n = 0;
    std::vector<std::vector<float>> w1, w2;
    const uint8_t* slab(int i) const { return base + (size_t)i * bytes; }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <model.gguf> <ggml-base.dll> [--rows N] [--per-class N] [--only PART] [--seed N]\n", argv[0]); return 1; }
    int nrows = 64, per_class = 24, seed = 1;
    std::string only;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : "0"); };
        if (a == "--rows") nrows = std::atoi(nx().c_str());
        else if (a == "--per-class") per_class = std::atoi(nx().c_str());
        else if (a == "--only") only = nx();
        else if (a == "--seed") seed = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    auto want = [&](const char* s) { return only.empty() || only.find(s) != std::string::npos; };
    if (!want("decode") && !want("gemv") && !want("experts") && !want("cpu") && !want("bench")) { std::fprintf(stderr, "no part named %s\n", only.c_str()); return 1; }
    Ggml gg;
    if (!gg.load(argv[2])) return 1;
    ncx::Pack pk;
    std::string err;
    if (!pk.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    std::mt19937_64 rng((uint64_t)seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float outliers) {  // gaussian with a few large values, as real activations have
        for (auto& x : v) { x = nd(rng); if (outliers > 0 && (rng() & 255) == 0) x *= outliers; x = bf16_round(x); }
    };

    // one tensor per (role, codec): the role is the name without the layer number
    std::map<std::pair<std::string, int>, const ncx::Tensor*> cls;
    for (auto& t : pk.tensors) {
        if (!ncx::code_is_gguf_iq(t.code) || t.shape.size() < 2) continue;
        std::string role = t.name;
        if (role.rfind("layers.", 0) == 0) role = role.substr(role.find('.', 7) + 1);
        cls.insert({{role, t.code}, &t});
    }

    // ---------------------------------------------------------------- 1. decode to F32 / BF16 on the device
    if (want("decode")) {
        std::printf("== decode on the device vs ggml (max |diff| / max |w|) ==\n");
        for (auto& kv : cls) {
            const ncx::Tensor& t = *kv.second;
            const int K = (int)t.cols(), R = (int)std::min<int64_t>(nrows, t.rows());
            const size_t by = (size_t)ncx::matrix_bytes(t.code, (uint64_t)R, (uint64_t)K);
            std::vector<float> ref, got((size_t)R * K);
            std::vector<__nv_bfloat16> gotb((size_t)R * K);
            gg.rows(t.code, pk.ptr(t), R, K, ref);
            uint8_t* d = nullptr; float* o = nullptr; __nv_bfloat16* ob = nullptr;
            CK(cudaMalloc(&d, by)); CK(cudaMalloc(&o, got.size() * 4)); CK(cudaMalloc(&ob, got.size() * 2));
            CK(cudaMemcpy(d, pk.ptr(t), by, cudaMemcpyHostToDevice));
            ncx::launch_decode_f32(t.code, d, R, K, false, nullptr, o, 0);
            ncx::launch_decode_bf16(t.code, d, R, K, false, nullptr, ob, 0);
            CK(cudaMemcpy(got.data(), o, got.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(gotb.data(), ob, gotb.size() * 2, cudaMemcpyDeviceToHost));
            double mx = 0, df = 0, dfb = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                mx = std::max(mx, (double)std::fabs(ref[i]));
                df = std::max(df, std::fabs((double)got[i] - ref[i]));
                dfb = std::max(dfb, std::fabs((double)__bfloat162float(gotb[i]) - ref[i]));
            }
            const bool ok = df <= 2e-6 * mx && dfb <= 4.1e-3 * mx && mx > 0;
            std::printf("  %-44s %-8s %5d x %5d  f32 %.1e  bf16 %.1e  %s\n", kv.first.first.c_str(), cname(t.code), R, K, df / mx, dfb / mx, verdict(ok));
            cudaFree(d); cudaFree(o); cudaFree(ob);
        }
    }

    // ---------------------------------------------------------------- 2. trunk products, 1 to 8 tokens
    if (want("gemv")) {
        std::printf("== trunk products (relative L2 error; q32 = same rounding, exact = rounding noise) ==\n");
        for (auto& kv : cls) {
            const ncx::Tensor& t = *kv.second;
            const int K = (int)t.cols(), R = (int)std::min<int64_t>(nrows & ~7, t.rows());
            if ((K & 255) || K > 12288 || R < 8) continue;
            const size_t by = (size_t)ncx::matrix_bytes(t.code, (uint64_t)R, (uint64_t)K);
            std::vector<float> w;
            gg.rows(t.code, pk.ptr(t), R, K, w);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, by));
            CK(cudaMemcpy(d, pk.ptr(t), by, cudaMemcpyHostToDevice));
            for (int M : {1, 2, 3, 8}) {
                std::vector<float> x((size_t)M * K), y((size_t)M * R);
                fill(x, 8.f);
                std::vector<__nv_bfloat16> xb(x.size());
                for (size_t i = 0; i < x.size(); ++i) xb[i] = __float2bfloat16(x[i]);
                __nv_bfloat16* dx = nullptr; float* dy = nullptr;
                CK(cudaMalloc(&dx, xb.size() * 2)); CK(cudaMalloc(&dy, y.size() * 4));
                CK(cudaMemcpy(dx, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
                ncx::launch_gemv_iq_f32(t.code, d, dx, M, R, K, dy, 0);
                CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                Err eq, ex;
                for (int m = 0; m < M; ++m) {
                    std::vector<double> xq, rq((size_t)R), re((size_t)R);
                    round_blocks(x.data() + (size_t)m * K, K, 32, xq);
                    par(R, [&](int r) {
                        double a = 0, b = 0;
                        for (int c = 0; c < K; ++c) { const double wv = w[(size_t)r * K + c]; a += wv * xq[(size_t)c]; b += wv * x[(size_t)m * K + c]; }
                        rq[(size_t)r] = a; re[(size_t)r] = b;
                    });
                    add_err(eq, y.data() + (size_t)m * R, rq.data(), R);
                    add_err(ex, y.data() + (size_t)m * R, re.data(), R);
                }
                if (M == 1 || rel(eq) >= 2e-5)
                    std::printf("  %-44s %-8s M=%d  q32 %.1e  exact %.1e  %s\n", kv.first.first.c_str(), cname(t.code), M, rel(eq), rel(ex), verdict(rel(eq) < 2e-5));
                cudaFree(dx); cudaFree(dy);
            }
            cudaFree(d);
        }
    }

    // ---------------------------------------------------------------- experts: a few of each codec pair
    std::vector<ExpSet> sets;
    if (want("experts") || want("cpu") || want("bench")) {
        std::map<std::pair<int, int>, std::vector<size_t>> by_pair;
        for (size_t i = 0; i < pk.experts.size(); ++i) by_pair[{pk.experts[i].c1, pk.experts[i].c2}].push_back(i);
        for (auto& kv : by_pair) {
            auto ids = kv.second;
            std::shuffle(ids.begin(), ids.end(), rng);
            ExpSet s;
            s.c1 = kv.first.first; s.c2 = kv.first.second;
            s.n = std::min<int>(per_class, (int)ids.size());
            s.w2off = pk.experts[ids[0]].w2off; s.bytes = pk.experts[ids[0]].bytes;
            s.raw.resize((size_t)s.n * s.bytes + 64);
            s.base = s.raw.data() + ((64 - ((uintptr_t)s.raw.data() & 63)) & 63);
            for (int i = 0; i < s.n; ++i)
                if (!pk.pread_expert(pk.experts[ids[(size_t)i]], s.base + (size_t)i * s.bytes)) { std::fprintf(stderr, "read error\n"); return 1; }
            s.w1.resize((size_t)s.n); s.w2.resize((size_t)s.n);
            sets.push_back(std::move(s));
        }
        for (auto& s : sets) {
            s.base = s.raw.data() + ((64 - ((uintptr_t)s.raw.data() & 63)) & 63);
            const int nd_ = std::min(s.n, 12);  // dequantised copies only for the experts used in the number checks
            par(nd_, [&](int i) { gg.rows(s.c1, s.slab(i), I4, L, s.w1[(size_t)i]); gg.rows(s.c2, s.slab(i) + s.w2off, L, I4, s.w2[(size_t)i]); });
            std::printf("experts %-8s / %-8s: %d loaded, %.2f MB each\n", cname(s.c1), cname(s.c2), s.n, s.bytes / 1e6);
        }
    }

    // ---------------------------------------------------------------- 3. experts on the device
    if (want("experts")) {
        std::printf("== experts on the device (T tokens x 10 experts; q32 = same rounding) ==\n");
        ncx::set_gguf_iq_experts(true);
        for (auto& s : sets) {
            const int NE = std::min(s.n, 12);
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, (size_t)NE * s.bytes));
            CK(cudaMemcpy(d, s.base, (size_t)NE * s.bytes, cudaMemcpyHostToDevice));
            std::vector<ncx::ExpDesc> tab((size_t)512, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            for (int i = 0; i < NE; ++i) tab[(size_t)i] = {d + (size_t)i * s.bytes, s.w2off, (uint8_t)s.c1, (uint8_t)s.c2, 0};
            ncx::ExpDesc* d_tab = nullptr;
            CK(cudaMalloc(&d_tab, tab.size() * sizeof(ncx::ExpDesc)));
            CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            for (int T : {1, 2, 5, 8, 16, 100, 512}) {
                const int P = T * 10;
                std::vector<float> z((size_t)T * L);
                fill(z, 4.f);
                std::vector<int> ids((size_t)P);
                for (int t = 0; t < T; ++t) {  // 10 distinct experts per token
                    std::vector<int> p((size_t)NE);
                    for (int i = 0; i < NE; ++i) p[(size_t)i] = i;
                    std::shuffle(p.begin(), p.end(), rng);
                    for (int k = 0; k < 10; ++k) ids[(size_t)t * 10 + k] = p[(size_t)(k % NE)];
                }
                std::vector<__nv_bfloat16> zb(z.size());
                for (size_t i = 0; i < z.size(); ++i) zb[i] = __float2bfloat16(z[i]);
                int* d_ids; __nv_bfloat16* d_z;
                ncx::ExpertScratch sc;
                CK(cudaMalloc(&d_ids, ids.size() * 4)); CK(cudaMalloc(&d_z, zb.size() * 2));
                CK(cudaMalloc(&sc.h, (size_t)P * I4 * 4)); CK(cudaMalloc(&sc.y, (size_t)P * L * 4));
                CK(cudaMalloc(&sc.aq, (size_t)P * 8192)); CK(cudaMalloc(&sc.as, (size_t)P * 32 * 4));
                CK(cudaMemset(sc.y, 0, (size_t)P * L * 4));
                CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_z, zb.data(), zb.size() * 2, cudaMemcpyHostToDevice));
                ncx::set_expert_rows(T);
                ncx::launch_expert_prep(d_z, T, sc, 0);
                ncx::launch_expert_pairs(d_tab, d_ids, nullptr, P, 10, 16.0f, nullptr, sc, 0);
                CK(cudaDeviceSynchronize());
                std::vector<float> y((size_t)P * L);
                CK(cudaMemcpy(y.data(), sc.y, y.size() * 4, cudaMemcpyDeviceToHost));
                // check at most 60 pairs, spread over the call
                const int step = std::max(1, P / 60), nc = (P + step - 1) / step;
                std::vector<double> rq((size_t)nc * L), re((size_t)nc * L);
                par(nc, [&](int c) {
                    const int p = c * step, e = ids[(size_t)p];
                    expert_ref(s.w1[(size_t)e].data(), s.w2[(size_t)e].data(), z.data() + (size_t)(p / 10) * L, 32, rq.data() + (size_t)c * L);
                    expert_ref(s.w1[(size_t)e].data(), s.w2[(size_t)e].data(), z.data() + (size_t)(p / 10) * L, 0, re.data() + (size_t)c * L);
                });
                Err eq, ex;
                for (int c = 0; c < nc; ++c) {
                    add_err(eq, y.data() + (size_t)(c * step) * L, rq.data() + (size_t)c * L, L);
                    add_err(ex, y.data() + (size_t)(c * step) * L, re.data() + (size_t)c * L, L);
                }
                std::printf("  %-8s / %-8s T=%-4d q32 %.1e (worst %.1e)  exact %.1e  %s\n", cname(s.c1), cname(s.c2), T, rel(eq), eq.worst, rel(ex),
                            verdict(eq.worst < 1.5e-3));
                cudaFree(d_ids); cudaFree(d_z); cudaFree(sc.h); cudaFree(sc.y); cudaFree(sc.aq); cudaFree(sc.as);
            }
            cudaFree(d); cudaFree(d_tab);
        }
    }

    // ---------------------------------------------------------------- 4. experts on the processor
    uint8_t e8p[2048] = {};
    if (want("cpu")) {
        std::printf("== experts on the processor ==\n");
        GgmlCpu gc;
        if (!gc.load(argv[2])) return 1;
        const int NZ = 8;  // latents
        std::vector<float> z((size_t)NZ * L);
        fill(z, 4.f);
        for (int i = 256; i < 512; ++i) z[(size_t)3 * L + i] = 0.f;  // one null block
        for (int i = 0; i < L; ++i) z[(size_t)5 * L + i] = nd(rng) * 1e-3f;  // not representable in BF16
        // expected outputs: [set][expert * NZ + latent][768]
        std::vector<std::vector<float>> want_y(sets.size());
        std::vector<int> ne(sets.size());
        for (size_t k = 0; k < sets.size(); ++k) {
            auto& s = sets[k];
            const int NE = ne[k] = std::min(s.n, 12);
            if (GgmlCpu::type(s.c1) < 0 || GgmlCpu::type(s.c2) < 0) { ne[k] = 0; continue; }
            auto& W = want_y[k];
            W.resize((size_t)NE * NZ * L);
            std::vector<Err> e1((size_t)NE * NZ), e2((size_t)NE * NZ);
            par(NE * NZ, [&](int j) {
                const int e = j / NZ, m = j % NZ;
                std::vector<float> h((size_t)I4);
                std::vector<double> r1((size_t)I4), r2((size_t)L);
                std::vector<GgmlCpu::Q8K> qz, qa;
                float* y = W.data() + (size_t)j * L;
                gc.expert(s.c1, s.c2, s.slab(e), s.w2off, z.data() + (size_t)m * L, h.data(), y, qz, qa);
                product_ref(s.w1[(size_t)e].data(), I4, L, qz, r1.data());
                product_ref(s.w2[(size_t)e].data(), L, I4, qa, r2.data());
                add_err(e1[(size_t)j], h.data(), r1.data(), I4);
                add_err(e2[(size_t)j], y, r2.data(), L);
            });
            double w1 = 0, w2 = 0;
            for (auto& e : e1) w1 = std::max(w1, e.worst);
            for (auto& e : e2) w2 = std::max(w2, e.worst);
            // the kernels alone, on uneven ranges of rows, 1 to 4 activation vectors
            int64_t bad = 0, tot = 0;
            for (int M = 1; M <= ncx::cpux::C2_MMAX; ++M) for (int side = 0; side < 2; ++side) {
                const int code = side ? s.c2 : s.c1, K = side ? I4 : L, R = side ? L : I4;
                const uint8_t* w = s.slab(M % NE) + (side ? s.w2off : 0);
                std::vector<float> x((size_t)M * K), got((size_t)R), ref((size_t)R);
                fill(x, 4.f);
                std::vector<ncx::cpux::C2Act> q((size_t)M * K / 256);
                std::vector<std::vector<float>> o((size_t)M, std::vector<float>((size_t)R));
                ncx::cpux::c2_quantize(x.data(), (int)q.size(), q.data());
                for (int r = 0; r < R;) {
                    const int nr = std::min(R - r, 1 + (int)(rng() % 100));
                    const ncx::cpux::C2Act* xs[4]; float* outs[4];
                    for (int m = 0; m < M; ++m) { xs[m] = q.data() + (size_t)m * K / 256; outs[m] = o[(size_t)m].data() + r; }
                    ncx::cpux::c2_rows_dot(code, w, K, r, nr, xs, M, outs, (rng() & 1) ? w : nullptr);
                    r += nr;
                }
                for (int m = 0; m < M; ++m) {
                    std::vector<GgmlCpu::Q8K> qg;
                    gc.quantise(x.data() + (size_t)m * K, K, qg);
                    gc.rows(code, w, 0, R, K, qg, ref.data());
                    bad += differing(o[(size_t)m].data(), ref.data(), R); tot += R;
                }
            }
            std::printf("  %-8s / %-8s q256 (same int8 activations): up %.1e  down %.1e  %s | kernels vs ggml: %lld of %lld rows differ  %s\n", cname(s.c1), cname(s.c2),
                        w1, w2, verdict(w1 < 1e-5 && w2 < 1e-5), (long long)bad, (long long)tot, verdict(bad == 0));
        }
        // the pool against those outputs: threads, experts per call, tokens per expert, order of the jobs, how the threads wait
#if defined(_WIN32)
        GROUP_AFFINITY free0{}, free1{};
        GetThreadGroupAffinity(GetCurrentThread(), &free0);
#endif
        struct Case { int thr, reps; const char *var, *val; };
        for (const Case& pc : {Case{1, 150, "", ""}, {2, 150, "", ""}, {3, 150, "", ""}, {5, 150, "", ""}, {8, 2000, "", ""}, {12, 150, "", ""}, {16, 150, "", ""},
                               {8, 150, "NCX_CPU_SPIN_US", "0"}, {8, 150, "NCX_CPU_REST", "0"}, {8, 150, "NCX_CPU_PIN", "0"}}) {
            const int thr = pc.thr, reps = pc.reps;
            if (*pc.var) set_env(pc.var, pc.val);
            ncx::NcxCpuExpertPool pool(thr, e8p);
            if (!pool.force_isa("avx2")) { std::printf("  no AVX2 on this processor\n"); break; }
            int64_t bad = 0, unw = 0, tot = 0;
            for (int rp = 0; rp < reps; ++rp) {
                const size_t k = (size_t)(rng() % sets.size());
                auto& s = sets[k];
                if (!ne[k]) continue;
                // now and then many tokens: 1 to 40 on each of two experts, or 33 to 40 on each of 12 (more units than kept layouts)
                const int many = rp % 40 == 9 ? 1 : rp % 40 == 29 ? 2 : 0;
                const int nu = many == 1 ? 2 : (many || rp % 20 == 19) ? 12 : 1 + (int)(rng() % 10), mm = (rng() & 3) ? 1 : 1 + (int)(rng() % NZ);
                std::vector<std::pair<int, int>> em;  // (expert, latent), distinct unless there are many
                std::vector<int> pe((size_t)ne[k]);
                for (int i = 0; i < ne[k]; ++i) pe[(size_t)i] = i;
                std::shuffle(pe.begin(), pe.end(), rng);
                for (int u = 0; u < std::min(nu, ne[k]); ++u) {
                    const int M = many == 1 ? 1 + (int)(rng() % 40) : many ? 33 + (int)(rng() % 8) : mm == 1 ? 1 : 1 + (int)(rng() % mm), m0 = (int)(rng() % NZ);
                    for (int m = 0; m < M; ++m) em.push_back({pe[(size_t)u], (m0 + m) % NZ});
                }
                std::shuffle(em.begin(), em.end(), rng);
                std::vector<float> y(em.size() * L, NAN);
                std::vector<ncx::NcxCpuExpertJob> jobs;
                for (size_t j = 0; j < em.size(); ++j)
                    jobs.push_back({s.slab(em[j].first), s.w2off, (uint8_t)s.c1, (uint8_t)s.c2, 0, z.data() + (size_t)em[j].second * L, nullptr, y.data() + j * L});
                const bool whole = rng() & 1;
                const int us = (int)(rng() % 200);
                const auto call = [&] {
                    if (whole) { pool.run(jobs.data(), (int)jobs.size()); return; }
                    pool.submit(jobs.data(), (int)jobs.size());
                    std::this_thread::sleep_for(std::chrono::microseconds(us));
                    pool.wait();
                };
                if (rp % 25 == 24) std::thread(call).join(); else call();  // now and then from another thread
                for (size_t j = 0; j < em.size(); ++j) {
                    bad += differing(y.data() + j * L, want_y[k].data() + (size_t)(em[j].first * NZ + em[j].second) * L, L);
                    for (int i = 0; i < L; ++i) unw += std::isnan(y[j * L + i]);
                    tot += L;
                }
            }
            const std::string how = *pc.var ? std::string(", ") + pc.var + "=" + pc.val : "";
            std::printf("  pool of %2d threads%s, %4d random calls: %lld of %lld outputs differ from ggml, %lld not written  %s\n", thr, how.c_str(), reps, (long long)bad,
                        (long long)tot, (long long)unw, verdict(bad == 0 && unw == 0));
            if (*pc.var) set_env(pc.var, "");
        }
#if defined(_WIN32)
        GetThreadGroupAffinity(GetCurrentThread(), &free1);
        std::printf("  the calling thread has its affinity back  %s\n", verdict(free0.Mask == free1.Mask && free0.Group == free1.Group));
#endif
        // the previous kernels (one quantisation per call of the kernel) and the scalar set stay correct: rounding noise only
        for (const char* isa : {"avx2 before", "scalar"}) {
            set_env("NCX_C2_CPU", "0");
            ncx::NcxCpuExpertPool pool(8, e8p);
            if (!pool.force_isa(std::string(isa).substr(0, std::string(isa).find(' ')).c_str())) continue;
            for (auto& s : sets) {
                const int NE = std::min(s.n, 12);
                for (int M : {1, 4}) {  // M tokens on each expert
                    std::vector<float> y((size_t)NE * M * L, NAN);
                    std::vector<ncx::NcxCpuExpertJob> jobs;
                    for (int m = 0; m < M; ++m)
                        for (int e = 0; e < NE; ++e)
                            jobs.push_back({s.slab(e), s.w2off, (uint8_t)s.c1, (uint8_t)s.c2, 0, z.data() + (size_t)m * L, nullptr, y.data() + ((size_t)m * NE + e) * L});
                    pool.run(jobs.data(), (int)jobs.size());
                    std::vector<double> rq(y.size()), re(y.size());
                    par(NE * M, [&](int j) {
                        const int m = j / NE, e = j % NE;
                        expert_ref(s.w1[(size_t)e].data(), s.w2[(size_t)e].data(), z.data() + (size_t)m * L, 256, rq.data() + (size_t)j * L);
                        expert_ref(s.w1[(size_t)e].data(), s.w2[(size_t)e].data(), z.data() + (size_t)m * L, 0, re.data() + (size_t)j * L);
                    });
                    Err eq, ex;
                    for (int j = 0; j < NE * M; ++j) { add_err(eq, y.data() + (size_t)j * L, rq.data() + (size_t)j * L, L); add_err(ex, y.data() + (size_t)j * L, re.data() + (size_t)j * L, L); }
                    const bool scalar = !std::strcmp(isa, "scalar");  // float activations: compared with the exact product
                    std::printf("  %-11s %-8s / %-8s M=%d  q256 %.1e (worst %.1e)  exact %.1e  %s\n", isa, cname(s.c1), cname(s.c2), M, rel(eq), eq.worst, rel(ex),
                                verdict((scalar ? rel(ex) : rel(eq)) < (scalar ? 1e-5 : 1.5e-3)));
                }
            }
            set_env("NCX_C2_CPU", "");
        }
    }

    // ---------------------------------------------------------------- 5. speed of one decode-like call, per codec pair
    if (want("bench")) {
        std::printf("== speed: 10 experts, one token ==\n");
        ncx::set_gguf_iq_experts(true);
        for (auto& s : sets) {
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, (size_t)s.n * s.bytes));
            CK(cudaMemcpy(d, s.base, (size_t)s.n * s.bytes, cudaMemcpyHostToDevice));
            std::vector<ncx::ExpDesc> tab((size_t)512, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            for (int i = 0; i < s.n; ++i) tab[(size_t)i] = {d + (size_t)i * s.bytes, s.w2off, (uint8_t)s.c1, (uint8_t)s.c2, 0};
            ncx::ExpDesc* d_tab = nullptr; int* d_ids = nullptr; __nv_bfloat16* d_z = nullptr;
            CK(cudaMalloc(&d_tab, tab.size() * sizeof(ncx::ExpDesc)));
            CK(cudaMemcpy(d_tab, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            const int RUNS = 400;
            std::vector<int> ids((size_t)RUNS * 10);
            for (int r = 0; r < RUNS; ++r) for (int k = 0; k < 10; ++k) ids[(size_t)r * 10 + k] = (r * 10 + k) % s.n;
            CK(cudaMalloc(&d_ids, ids.size() * 4));
            CK(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> z((size_t)L);
            fill(z, 4.f);
            std::vector<__nv_bfloat16> zb((size_t)L);
            for (int i = 0; i < L; ++i) zb[(size_t)i] = __float2bfloat16(z[(size_t)i]);
            CK(cudaMalloc(&d_z, L * 2));
            CK(cudaMemcpy(d_z, zb.data(), L * 2, cudaMemcpyHostToDevice));
            ncx::ExpertScratch sc;
            CK(cudaMalloc(&sc.h, (size_t)10 * I4 * 4)); CK(cudaMalloc(&sc.y, (size_t)10 * L * 4)); CK(cudaMalloc(&sc.aq, (size_t)10 * 8192)); CK(cudaMalloc(&sc.as, (size_t)10 * 32 * 4));
            ncx::set_expert_rows(1);
            double best = 1e9;
            for (int pass = 0; pass < 3; ++pass) {
                CK(cudaDeviceSynchronize());
                const double t0 = now_s();
                for (int r = 0; r < RUNS; ++r) {
                    ncx::launch_expert_prep(d_z, 1, sc, 0);
                    ncx::launch_expert_pairs(d_tab, d_ids + (size_t)r * 10, nullptr, 10, 10, 16.0f, nullptr, sc, 0);
                }
                CK(cudaDeviceSynchronize());
                best = std::min(best, (now_s() - t0) / RUNS);
            }
            std::printf("  device    %-8s / %-8s %7.1f us per call  %6.0f GB/s\n", cname(s.c1), cname(s.c2), best * 1e6, 10.0 * s.bytes / best / 1e9);
            cudaFree(d); cudaFree(d_tab); cudaFree(d_ids); cudaFree(d_z); cudaFree(sc.h); cudaFree(sc.y); cudaFree(sc.aq); cudaFree(sc.as);
        }
        for (int thr : {1, 6, 8, 12, 16}) {
            ncx::NcxCpuExpertPool pool(thr, e8p);
            for (auto& s : sets) {
                std::vector<float> z((size_t)L), y((size_t)s.n * L);
                fill(z, 4.f);
                std::vector<ncx::NcxCpuExpertJob> jobs;
                for (int e = 0; e < s.n; ++e) jobs.push_back({s.slab(e), s.w2off, (uint8_t)s.c1, (uint8_t)s.c2, 0, z.data(), nullptr, y.data() + (size_t)e * L});
                double b5 = 1e9;
                for (int pass = 0; pass < 5; ++pass) {  // 5 experts per call, as one decode step gives the processor
                    const double t0 = now_s();
                    int calls = 0;
                    for (int e = 0; e + 5 <= s.n; e += 5, ++calls) pool.run(jobs.data() + e, 5);
                    b5 = std::min(b5, (now_s() - t0) / std::max(1, calls));
                }
                std::printf("  cpu %-6s %2d threads %-8s / %-8s %7.1f us per 5 experts  %6.1f GB/s\n", pool.isa(), thr, cname(s.c1), cname(s.c2), b5 * 1e6, 5.0 * s.bytes / b5 / 1e9);
            }
        }
    }
    std::printf("RESULT: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}

// ncx_c2_gdp_pp_test.cu - checks and timings of the GDP layers while reading (ncx_c2_gdp_pp.cu) on the real weights: against the scalar
// recurrence in double, and beside the former path (ncx_gdp_prefill.cuh, what the engine runs with NCX_C2_GDP=0).  CMake target of the
// same name.
//
//   ncx_c2_gdp_pp_test <folder> [checks] [lengths] [speed] [--layers 0,1,2] [--tokens 8192] [--pass 4096] [--repeat 5] [--modes 9,1,2,3,0]
//                      [--sizes 64,512,1500,4096]
//
//   checks   state and output after every pass against the recurrence in double, for this path (mode 9) and for the four scans of
//            ncx_gdp_prefill.cuh (0 WY in BF16, 1 sequential FP32, 2 slices FP32, 3 slices TF32)
//   lengths  passes of 1 to 4,096 tokens, one pass against several, the same run twice, null vectors, guard zones
//   speed    the 32 layers one after the other, each with its weights and state, former scans and this path
//   none of these words: all three.  In checks and lengths, the shared memory is full of NaN before every launch of this path
//
// The program measures and gives no verdict: exit code 0 when it ran to the end, 1 for a wrong argument, 2 for a missing weights.bin, an
// unknown layer or a CUDA error.  A missing or short fused-<layer>.bin only prints "no rows" or "not enough rows".  What is right:
//   lengths  no NaN, "same bits" everywhere, "written outside: 0", "input rows untouched", 0 numbers not finite and 0 not null for null
//            projections; state error of the order of 1e-5, output error that of the rounded reference (in brackets) to 1%
//   checks   this path about as close as scan 1, ten times closer than scan 3
//
// folder: files of raw numbers, little endian
//   weights.bin        for each of the 32 GDP layers: int32 number of the layer, conv_w BF16 [16896][4], A_log F32 [24], dt_bias F32 [24],
//                      weight of the output norm BF16 [1536], in the order of the engine (heads, then their three vectors)
//   fused-<layer>.bin  BF16 [tokens][18528]: q, k, v, gate, decay, beta before the conv, what run_gdp has in d_gdp_fused.  8,192 tokens for
//                      each layer of --layers (0,1,2,10,19,30,39 by default); lengths takes the fourth of the list (else the first), speed always 10
// The script that made ours is not in this repository: layers 0 to 2 computed on a real text, the others on mixes of real states.
//
// Takes 1 GB of card memory.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "ncx_c2_gdp_former.hpp"
#include "ncx_c2_gdp_pp.hpp"

using bf16 = __nv_bfloat16;
namespace c2 = ncx::c2;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static constexpr int ROW = 18528, QKV = 16896, H = 24, OUT = H * 64, STATE = H * 64 * 128;
static constexpr float EPS = 1e-5f, LOWEST = -1e30f;      // of run_gdp
static constexpr size_t WY_BYTES = 74833920;              // d_gdp_wy of the engine on an 8 GB card (256 tokens)
static constexpr int NEW = 9;

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bf16 to_bf(double x) { return __float2bfloat16_rn((float)x); }
static uint16_t bits(bf16 x) { uint16_t r; std::memcpy(&r, &x, 2); return r; }

template <typename T> static T* card(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
static void to_card(void* d, const void* h, size_t bytes) { CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize()); }
static void on_card(void* d, const void* s, size_t bytes) { CK(cudaMemcpy(d, s, bytes, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize()); }
template <typename T> static std::vector<T> to_host(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// ------------------------------------------------------------------------------------------------ the scalar recurrence in double
__device__ __forceinline__ double dbl(const bf16& x) { return (double)__bfloat162float(x); }
__device__ __forceinline__ double sum32(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// conv + SiLU in double, rounded once to BF16; the other columns are copied
__global__ void k_ref_conv(const bf16* raw, const bf16* conv_w, const bf16* q_conv, const bf16* k_conv, const bf16* v_conv, bf16* out, int T) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= ROW) return;
    if (c >= QKV) {
        for (int t = 0; t < T; ++t) out[(size_t)t * ROW + c] = raw[(size_t)t * ROW + c];
        return;
    }
    const bf16* s = c < 3072 ? q_conv + c * 3 : c < 12288 ? k_conv + (c - 3072) * 3 : v_conv + (c - 12288) * 3;
    const double w0 = dbl(conv_w[c * 4]), w1 = dbl(conv_w[c * 4 + 1]), w2 = dbl(conv_w[c * 4 + 2]), w3 = dbl(conv_w[c * 4 + 3]);
    double a = dbl(s[0]), b = dbl(s[1]), d = dbl(s[2]);
    for (int t = 0; t < T; ++t) {
        const double x = dbl(raw[(size_t)t * ROW + c]);
        const double y = a * w0 + b * w1 + d * w2 + x * w3;
        out[(size_t)t * ROW + c] = __double2bfloat16(y / (1.0 + exp(-y)));
        a = b; b = d; d = x;
    }
}
// c: q, k, v after the conv.  One row dv per warp, tokens and vectors one after the other
__global__ void k_ref_scan(const bf16* c, const float* A_log, const float* dt_bias, double* S, double* o, int T, double lowest) {
    const int h = blockIdx.x, dv = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    double* mine = S + (h * 64 + dv) * 128 + lane * 4;
    double s[4] = {mine[0], mine[1], mine[2], mine[3]};
    const double a = exp((double)A_log[h]), bias = dt_bias[h];
    for (int t = 0; t < T; ++t) {
        const bf16* row = c + (size_t)t * ROW;
        const double g = exp(fmax(-a * log1p(exp(dbl(row[18432 + h]) + bias)), lowest));
        for (int e = 0; e < 4; ++e) s[e] *= g;
        for (int u = 0; u < 3; ++u) {
            const bf16* p = row + 3072 + (h * 3 + u) * 128 + lane * 4;
            double k[4] = {dbl(p[0]), dbl(p[1]), dbl(p[2]), dbl(p[3])};
            const double inv = 1.0 / sqrt(sum32(k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3]) + 1e-6);
            for (int e = 0; e < 4; ++e) k[e] *= inv;
            const double beta = 1.0 / (1.0 + exp(-dbl(row[18456 + h * 3 + u])));
            const double d = beta * (dbl(row[12288 + (h * 3 + u) * 64 + dv]) - sum32(s[0] * k[0] + s[1] * k[1] + s[2] * k[2] + s[3] * k[3]));
            for (int e = 0; e < 4; ++e) s[e] += d * k[e];
        }
        const bf16* p = row + h * 128 + lane * 4;
        const double q[4] = {dbl(p[0]), dbl(p[1]), dbl(p[2]), dbl(p[3])};
        const double inv = 1.0 / sqrt((sum32(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) + 1e-6) * 128.0);
        const double y = sum32(s[0] * q[0] + s[1] * q[1] + s[2] * q[2] + s[3] * q[3]) * inv;
        if (lane == 0) o[((size_t)t * H + h) * 64 + dv] = y;
    }
    for (int e = 0; e < 4; ++e) mine[e] = s[e];
}
// gate and norm of the outputs, which the engine rounds to BF16 first; no rounding at the end
__global__ void k_ref_norm(const double* o, const bf16* raw, const bf16* weight, double* out, double eps) {
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    double y[2], s = 0.0;
    for (int e = 0; e < 2; ++e) {
        const double z = dbl(raw[(size_t)t * ROW + 16896 + h * 64 + 2 * lane + e]);
        y[e] = dbl(__double2bfloat16(o[((size_t)t * H + h) * 64 + 2 * lane + e])) * (z / (1.0 + exp(-z)));
        s += y[e] * y[e];
    }
    s = 1.0 / sqrt(sum32(s) / 64.0 + eps);
    for (int e = 0; e < 2; ++e) out[((size_t)t * H + h) * 64 + 2 * lane + e] = y[e] * s * dbl(weight[h * 64 + 2 * lane + e]);
}

// ------------------------------------------------------------------------------------------------ layers and states
struct Layer { int id = 0; bf16* conv = nullptr; float *A = nullptr, *dt = nullptr; bf16* norm = nullptr; };
struct State {
    float* s = nullptr;
    bf16 *q = nullptr, *k = nullptr, *v = nullptr;
    void make() { s = card<float>(STATE); q = card<bf16>(3072 * 3); k = card<bf16>(9216 * 3); v = card<bf16>(4608 * 3); }
    void zero() {
        CK(cudaMemset(s, 0, STATE * 4)); CK(cudaMemset(q, 0, 3072 * 6)); CK(cudaMemset(k, 0, 9216 * 6)); CK(cudaMemset(v, 0, 4608 * 6));
    }
    void from(const State& o) { on_card(s, o.s, STATE * 4); conv_from(o); }
    void conv_from(const State& o) { on_card(q, o.q, 3072 * 6); on_card(k, o.k, 9216 * 6); on_card(v, o.v, 4608 * 6); }
};
static std::vector<Layer> g_layers;
static bf16 *g_work = nullptr, *g_o = nullptr, *g_out = nullptr;  // d_gdp_fused, d_gdp_o, d_gdp_onorm of the engine
static uint8_t* g_wy = nullptr;
static bf16* g_ref = nullptr;                                    // d_gdp_fused after a conv in double
static double *g_do = nullptr, *g_dout = nullptr;
static int g_pass = 4096;
static std::vector<int> g_modes = {NEW, 1, 2, 3, 0}, g_sizes = {64, 512, 1500, 4096};

static void load_weights(const std::string& dir) {
    FILE* f = std::fopen((dir + "/weights.bin").c_str(), "rb");
    if (!f) { std::fprintf(stderr, "no weights.bin in %s\n", dir.c_str()); std::exit(2); }
    int32_t id;
    std::vector<uint16_t> conv(QKV * 4), norm(OUT);
    std::vector<float> a(H), d(H);
    while (std::fread(&id, 4, 1, f) == 1) {
        if (std::fread(conv.data(), 2, conv.size(), f) != conv.size() || std::fread(a.data(), 4, H, f) != H || std::fread(d.data(), 4, H, f) != H ||
            std::fread(norm.data(), 2, OUT, f) != OUT) std::exit(2);
        Layer l;
        l.id = id;
        l.conv = card<bf16>(QKV * 4); l.A = card<float>(H); l.dt = card<float>(H); l.norm = card<bf16>(OUT);
        to_card(l.conv, conv.data(), conv.size() * 2); to_card(l.A, a.data(), H * 4); to_card(l.dt, d.data(), H * 4); to_card(l.norm, norm.data(), OUT * 2);
        g_layers.push_back(l);
    }
    std::fclose(f);
}
static const Layer& layer(int id) {
    for (const Layer& l : g_layers) if (l.id == id) return l;
    std::fprintf(stderr, "layer %d is not a GDP layer\n", id);
    std::exit(2);
}
static int load_rows(const std::string& dir, int id, bf16* to, int n) {
    FILE* f = std::fopen((dir + "/fused-" + std::to_string(id) + ".bin").c_str(), "rb");
    if (!f) return 0;
    std::vector<uint16_t> buf((size_t)256 * ROW);
    int got = 0;
    while (got < n) {
        const size_t r = std::fread(buf.data(), ROW * 2, std::min(256, n - got), f);
        if (!r) break;
        to_card(to + (size_t)got * ROW, buf.data(), r * ROW * 2);
        got += (int)r;
    }
    std::fclose(f);
    return got;
}
// Shared memory keeps what the kernel before left there: a NaN everywhere (FP32 or BF16), so that a number read before it is written shows
static constexpr int POISON = 99 * 1024 / 4;
__global__ void k_poison() {
    extern __shared__ volatile uint32_t smem[];
    for (int i = threadIdx.x; i < POISON; i += blockDim.x) smem[i] = 0x7FC07FC0u;
    __syncthreads();
    const long long t = clock64();
    while (clock64() - t < 20000) {}  // long enough for every SM to get its block
}
static bool g_poison = true;
static void poison() {
    static const cudaError_t e = cudaFuncSetAttribute(k_poison, cudaFuncAttributeMaxDynamicSharedMemorySize, POISON * 4);
    CK(e);
    cudaDeviceProp prop;
    static const int sm = (cudaGetDeviceProperties(&prop, 0), prop.multiProcessorCount);
    k_poison<<<2 * sm, 256, POISON * 4>>>();
    CK(cudaDeviceSynchronize());
}
// mode 0-3: the scans of ncx_gdp_prefill.cuh, which overwrite their input (so a copy); NEW: this path
static void run(int mode, const Layer& l, State& s, const bf16* rows, bf16* out, int T, cudaStream_t st = nullptr) {
    if (mode == NEW) {
        if (g_poison) poison();
        c2::launch_gdp_prefill(rows, s.q, s.k, s.v, l.conv, l.A, l.dt, s.s, l.norm, out, T, H, LOWEST, EPS, st);
    } else {
        on_card(g_work, rows, (size_t)T * ROW * 2);
        former::launch(mode, g_work, s.q, s.k, s.v, l.conv, l.A, l.dt, s.s, l.norm, g_o, out, g_wy, WY_BYTES, T, H, LOWEST, EPS, st);
    }
    CK(cudaGetLastError());
}
// The reference over T tokens from the double state S and the conv state of s, which moves on.  Outputs in g_dout.  exact = false: only the
// recurrence in double, after the FP32 conv of ncx_gdp_prefill.cuh
static void run_ref(const Layer& l, State& s, double* S, const bf16* rows, int T, bool exact) {
    if (exact) k_ref_conv<<<(ROW + 127) / 128, 128>>>(rows, l.conv, s.q, s.k, s.v, g_ref, T);
    CK(cudaDeviceSynchronize());
    on_card(g_work, rows, (size_t)T * ROW * 2);
    former::launch_conv(g_work, s.q, s.k, s.v, l.conv, T, nullptr);
    const bf16* c = exact ? g_ref : g_work;
    for (int t = 0; t < T; t += 1024)
        k_ref_scan<<<dim3(H, 16), 128>>>(c + (size_t)t * ROW, l.A, l.dt, S, g_do + (size_t)t * OUT, std::min(1024, T - t), LOWEST);
    k_ref_norm<<<dim3(T, H), 32>>>(g_do, rows, l.norm, g_dout, EPS);
    CK(cudaDeviceSynchronize());
}

// ------------------------------------------------------------------------------------------------ comparisons
struct Err { double all = 0, head = 0; };  // ||a - ref|| / ||ref||, over the layer and for the worst head
static Err state_err(const std::vector<float>& a, const std::vector<double>& ref) {
    Err e;
    double n = 0, d = 0;
    for (int h = 0; h < H; ++h) {
        double nh = 0, dh = 0;
        for (int i = h * 8192; i < (h + 1) * 8192; ++i) { nh += ref[i] * ref[i]; dh += (a[i] - ref[i]) * (a[i] - ref[i]); }
        n += nh; d += dh;
        if (nh > 0) e.head = std::max(e.head, std::sqrt(dh / nh));
        if (!(dh == dh)) e.head = NAN;
    }
    e.all = std::sqrt(d / std::max(n, 1e-300));
    return e;
}
struct Out { double rel = 0, floor = 0, other = 0, far = 0; };  // relative error, that of the rounded reference, share of other BF16 numbers, share more than one step away
static Out out_err(const bf16* a, const double* ref, size_t n) {
    double nn = 0, d = 0, f = 0;
    size_t other = 0, far = 0;
    for (size_t i = 0; i < n; ++i) {
        const bf16 r = to_bf(ref[i]);
        const double x = __bfloat162float(a[i]), y = __bfloat162float(r);
        nn += ref[i] * ref[i]; d += (x - ref[i]) * (x - ref[i]); f += (y - ref[i]) * (y - ref[i]);
        if (bits(a[i]) != bits(r) && x != y) { ++other; far += std::abs((int)bits(a[i]) - (int)bits(r)) > 1; }
        if (!(x == x)) { ++other; ++far; }
    }
    Out o;
    o.rel = std::sqrt(d / std::max(nn, 1e-300)); o.floor = std::sqrt(f / std::max(nn, 1e-300));
    o.other = 100.0 * other / n; o.far = 100.0 * far / n;
    return o;
}
// The reference again, on the processor, from g_work (q, k, v after the conv) and the state s; outputs before gate and norm
static void cpu_ref(const bf16* c, const float* A_log, const float* dt_bias, std::vector<double>& s, std::vector<double>& o, int T) {
    const auto f = [](bf16 x) { return (double)__bfloat162float(x); };
    o.assign((size_t)T * OUT, 0.0);
    double k[128];
    for (int t = 0; t < T; ++t) {
        const bf16* row = c + (size_t)t * ROW;
        for (int h = 0; h < H; ++h) {
            double* S = &s[(size_t)h * 8192];
            const double g = std::exp(-std::exp((double)A_log[h]) * std::log1p(std::exp(f(row[18432 + h]) + dt_bias[h])));
            for (int i = 0; i < 8192; ++i) S[i] *= g;
            for (int u = 0; u < 4; ++u) {  // k0, k1, k2, then q
                const bf16* p = u < 3 ? row + 3072 + (h * 3 + u) * 128 : row + h * 128;
                double n = 1e-6;
                for (int i = 0; i < 128; ++i) k[i] = f(p[i]), n += k[i] * k[i];
                n = 1.0 / std::sqrt(u < 3 ? n : n * 128.0);
                for (int i = 0; i < 128; ++i) k[i] *= n;
                const double beta = u < 3 ? 1.0 / (1.0 + std::exp(-f(row[18456 + h * 3 + u]))) : 0.0;
                for (int d = 0; d < 64; ++d) {
                    double x = 0;
                    for (int i = 0; i < 128; ++i) x += S[d * 128 + i] * k[i];
                    if (u == 3) { o[((size_t)t * H + h) * 64 + d] = x; continue; }
                    x = beta * (f(row[12288 + (h * 3 + u) * 64 + d]) - x);
                    for (int i = 0; i < 128; ++i) S[d * 128 + i] += x * k[i];
                }
            }
        }
    }
}
static double far(const std::vector<double>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) n += b[i] * b[i], d += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(d / std::max(n, 1e-300));
}
static const char* name(int mode) {
    static const char* n[] = {"scan 0  WY BF16", "scan 1  FP32 one by one", "scan 2  slices FP32", "scan 3  slices TF32"};
    return mode == NEW ? "this path" : n[mode];
}

static void checks(const std::string& dir, const std::vector<int>& ids, int tokens) {
    std::printf("\n== against the scalar recurrence in double, passes of %d tokens ==\n", g_pass);
    std::printf("   state: |S - ref| / |ref| (worst head); output: relative error (that of the rounded reference), %% of other BF16 numbers, %% more than one step away\n");
    bf16* raw = card<bf16>((size_t)tokens * ROW);
    State s; s.make();
    double* S = card<double>(STATE);
    for (int id : ids) {
        const Layer& l = layer(id);
        const int n = load_rows(dir, id, raw, tokens), np = n / g_pass;
        if (!np) { std::printf("layer %d: no rows\n", id); continue; }
        std::vector<double> ref((size_t)np * g_pass * OUT);
        std::vector<std::vector<double>> rs(np);
        for (int exact = 1; exact >= 0; --exact) {
            s.zero();
            CK(cudaMemset(S, 0, STATE * 8));
            Err e;
            Out o;
            for (int p = 0; p < np; ++p) {
                run_ref(l, s, S, raw + (size_t)p * g_pass * ROW, g_pass, exact != 0);
                const std::vector<double> x = to_host(S, STATE), y = to_host(g_dout, (size_t)g_pass * OUT);
                if (exact) {
                    rs[p] = x;
                    std::memcpy(&ref[(size_t)p * g_pass * OUT], y.data(), y.size() * 8);
                } else if (p == np - 1) {
                    std::vector<float> f(x.size());
                    for (size_t i = 0; i < x.size(); ++i) f[i] = (float)x[i];
                    std::vector<bf16> b(y.size());
                    for (size_t i = 0; i < y.size(); ++i) b[i] = to_bf(y[i]);
                    e = state_err(f, rs[p]);
                    o = out_err(b.data(), &ref[(size_t)p * g_pass * OUT], b.size());
                }
            }
            if (!exact) std::printf("layer %2d  %-24s after %d tokens: state %.1e (%.1e)  output %.3e (%.3e)  %6.3f %%  %6.3f %%\n", id, "FP32 conv, rest double", np * g_pass, e.all, e.head, o.rel, o.floor, o.other, o.far);
        }
        for (int mode : g_modes) {
            s.zero();
            std::printf("layer %2d  %-24s", id, name(mode));
            for (int p = 0; p < np; ++p) {
                run(mode, l, s, raw + (size_t)p * g_pass * ROW, g_out, g_pass);
                const Err e = state_err(to_host(s.s, STATE), rs[p]);
                const std::vector<bf16> y = to_host(g_out, (size_t)g_pass * OUT);
                const Out o = out_err(y.data(), &ref[(size_t)p * g_pass * OUT], y.size());
                std::printf("%s state %.1e (%.1e)  output %.3e (%.3e)  %6.3f %%  %6.3f %%", p ? "  |" : "", e.all, e.head, o.rel, o.floor, o.other, o.far);
            }
            std::printf("\n");
        }
        std::fflush(stdout);
    }
    CK(cudaFree(raw)); CK(cudaFree(S));
}

static void lengths(const std::string& dir, int id) {
    std::printf("\n== passes of any length, layer %d, from the state after 4,096 tokens ==\n", id);
    const Layer& l = layer(id);
    const int cap = 8192;
    bf16* raw = card<bf16>((size_t)cap * ROW);
    if (load_rows(dir, id, raw, cap) < cap) { std::printf("not enough rows\n"); return; }
    State a, s, z; a.make(); s.make(); z.make();
    double* S = card<double>(STATE);
    run(NEW, l, a, raw, g_out, 4096);
    const std::vector<float> s0 = to_host(a.s, STATE);
    const std::vector<double> d0(s0.begin(), s0.end());
    const bf16* rows = raw + (size_t)4096 * ROW;
    {
        z.from(a);
        to_card(S, d0.data(), STATE * 8);
        run_ref(l, z, S, rows, 64, false);
        const std::vector<double> sg = to_host(S, STATE), og = to_host(g_do, (size_t)64 * OUT);
        const std::vector<bf16> c = to_host(g_work, (size_t)64 * ROW);
        const std::vector<float> A = to_host(l.A, H), dt = to_host(l.dt, H);
        std::vector<double> sc = d0, oc;
        cpu_ref(c.data(), A.data(), dt.data(), sc, oc, 64);
        std::printf("the reference on the card against the same sums on the processor, 64 tokens: state %.1e, outputs %.1e\n", far(sg, sc), far(og, oc));
    }
    const size_t guard = 65536;
    bf16* wide = card<bf16>((size_t)4096 * OUT + 2 * guard);
    const std::vector<bf16> before = to_host(rows, (size_t)64 * ROW);
    for (int T : {1, 2, 3, 4, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 500, 1500, 4096}) {
        s.from(a); z.from(a);
        to_card(S, d0.data(), STATE * 8);
        run_ref(l, z, S, rows, T, true);
        const std::vector<double> rs = to_host(S, STATE), ro = to_host(g_dout, (size_t)T * OUT);
        CK(cudaMemset(wide, 0xA5, ((size_t)4096 * OUT + 2 * guard) * 2));
        run(NEW, l, s, rows, wide + guard, T);
        const std::vector<bf16> y = to_host(wide, (size_t)4096 * OUT + 2 * guard);
        size_t touched = 0;
        for (size_t i = 0; i < y.size(); ++i) if (i < guard || i >= guard + (size_t)T * OUT) touched += bits(y[i]) != 0xA5A5;
        const Err e = state_err(to_host(s.s, STATE), rs);
        const Out o = out_err(y.data() + guard, ro.data(), (size_t)T * OUT);
        const std::vector<bf16> q0 = to_host(s.q, 9216), q1 = to_host(z.q, 9216), k0 = to_host(s.k, 27648), k1 = to_host(z.k, 27648), v0 = to_host(s.v, 13824), v1 = to_host(z.v, 13824);
        const bool conv = !std::memcmp(q0.data(), q1.data(), q0.size() * 2) && !std::memcmp(k0.data(), k1.data(), k0.size() * 2) && !std::memcmp(v0.data(), v1.data(), v0.size() * 2);
        std::printf("T %4d  state %.1e (%.1e)  output %.3e (%.3e)  %6.3f %%  %6.3f %%  conv state %s  written outside: %zu\n", T, e.all, e.head, o.rel, o.floor, o.other, o.far, conv ? "same bits" : "DIFFERENT", touched);
    }
    // one pass or several, twice the same
    s.from(a);
    run(NEW, l, s, rows, g_out, 4096);
    const std::vector<float> one = to_host(s.s, STATE);
    const std::vector<bf16> yone = to_host(g_out, (size_t)4096 * OUT);
    s.from(a);
    run(NEW, l, s, rows, g_out, 4096);
    const std::vector<float> two = to_host(s.s, STATE);
    const std::vector<bf16> ytwo = to_host(g_out, (size_t)4096 * OUT);
    std::printf("same run twice: state %s, output %s\n", std::memcmp(one.data(), two.data(), STATE * 4) ? "DIFFERENT" : "same bits", std::memcmp(yone.data(), ytwo.data(), yone.size() * 2) ? "DIFFERENT" : "same bits");
    s.from(a);
    int t = 0;
    for (int T : {1500, 9, 31, 2, 17, 33, 1, 64, 500, 3, 1936}) {
        run(NEW, l, s, rows + (size_t)t * ROW, g_out + (size_t)t * OUT, T);
        t += T;
    }
    const std::vector<float> cut = to_host(s.s, STATE);
    const std::vector<bf16> ycut = to_host(g_out, (size_t)4096 * OUT);
    size_t other = 0;
    for (size_t i = 0; i < ycut.size(); ++i) other += bits(ycut[i]) != bits(yone[i]);
    const Err e = state_err(cut, std::vector<double>(one.begin(), one.end()));
    std::printf("%d tokens in 11 passes instead of one: state %.1e (%.1e), %.3f %% of other BF16 numbers\n", t, e.all, e.head, 100.0 * other / ycut.size());
    const std::vector<bf16> after = to_host(rows, (size_t)64 * ROW);
    std::printf("input rows %s\n", std::memcmp(before.data(), after.data(), before.size() * 2) ? "MODIFIED" : "untouched");
    // null vectors: everything null, then null projections in the middle of real ones
    s.zero();
    CK(cudaMemset(g_ref, 0, (size_t)100 * ROW * 2));
    run(NEW, l, s, g_ref, g_out, 100);
    size_t bad = 0, set = 0;
    for (float x : to_host(s.s, STATE)) { bad += !std::isfinite(x); set += x != 0; }
    for (bf16 x : to_host(g_out, (size_t)100 * OUT)) { bad += !std::isfinite(__bfloat162float(x)); set += __bfloat162float(x) != 0; }
    std::printf("null projections, null state: %zu numbers not finite, %zu not null\n", bad, set);
    bf16* holes = card<bf16>((size_t)100 * ROW);
    on_card(holes, rows, (size_t)100 * ROW * 2);
    for (int r : {0, 7, 8, 9, 10, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 99}) CK(cudaMemset(holes + (size_t)r * ROW, 0, QKV * 2));
    s.from(a); z.from(a);
    to_card(S, d0.data(), STATE * 8);
    run_ref(l, z, S, holes, 100, true);
    const std::vector<double> rs = to_host(S, STATE), ro = to_host(g_dout, (size_t)100 * OUT);
    run(NEW, l, s, holes, g_out, 100);
    const Err eh = state_err(to_host(s.s, STATE), rs);
    const std::vector<bf16> yh = to_host(g_out, (size_t)100 * OUT);
    const Out oh = out_err(yh.data(), ro.data(), yh.size());
    std::printf("null q, k, v in 31 rows out of 100: state %.1e (%.1e)  output %.3e (%.3e)  %.3f %%  %.3f %%\n", eh.all, eh.head, oh.rel, oh.floor, oh.other, oh.far);
    CK(cudaFree(raw)); CK(cudaFree(S)); CK(cudaFree(wide)); CK(cudaFree(holes));
}

static void speed(const std::string& dir, int repeat) {
    std::printf("\n== the %zu layers one after the other, us per token (median of %d) ==\n", g_layers.size(), repeat);
    bf16* raw = card<bf16>((size_t)4096 * ROW);
    if (load_rows(dir, 10, raw, 4096) < 4096) { std::printf("not enough rows\n"); return; }
    std::vector<State> st(g_layers.size());
    for (State& s : st) s.make();
    cudaStream_t q;
    CK(cudaStreamCreate(&q));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    std::printf("%-26s", "");
    for (int T : g_sizes) std::printf("   T %4d            ", T);
    std::printf("\n");
    for (int mode : g_modes) {
        std::printf("%-26s", name(mode));
        for (int T : g_sizes) {
            std::vector<double> us;
            for (int r = 0; r < repeat + 1; ++r) {
                on_card(g_work, raw, (size_t)T * ROW * 2);
                CK(cudaEventRecord(e0, q));
                for (size_t i = 0; i < g_layers.size(); ++i) {
                    const Layer& l = g_layers[i];
                    State& s = st[i];
                    if (mode == NEW) c2::launch_gdp_prefill(g_work, s.q, s.k, s.v, l.conv, l.A, l.dt, s.s, l.norm, g_out, T, H, LOWEST, EPS, q);
                    else former::launch(mode, g_work, s.q, s.k, s.v, l.conv, l.A, l.dt, s.s, l.norm, g_o, g_out, g_wy, WY_BYTES, T, H, LOWEST, EPS, q);
                }
                CK(cudaEventRecord(e1, q));
                CK(cudaStreamSynchronize(q));
                CK(cudaGetLastError());
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r) us.push_back(ms * 1e3 / T);
            }
            std::sort(us.begin(), us.end());
            std::printf("  %7.2f (%.2f-%.2f)", us[us.size() / 2], us.front(), us.back());
            std::fflush(stdout);
        }
        std::printf("\n");
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx_c2_gdp_pp_test <folder> [checks] [lengths] [speed] [--layers 0,1,2] [--tokens 8192] [--pass 4096] [--repeat 5] [--modes 9,1,2,3,0] [--sizes 64,512,1500,4096]\n"); return 1; }
    const std::string dir = argv[1];
    bool c = false, l = false, v = false;
    std::vector<int> ids = {0, 1, 2, 10, 19, 30, 39};
    int tokens = 8192, repeat = 5;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "checks") c = true;
        else if (a == "lengths") l = true;
        else if (a == "speed") v = true;
        else if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
        else if (a == "--pass" && i + 1 < argc) g_pass = std::min(4096, std::atoi(argv[++i]));
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else if ((a == "--layers" || a == "--modes" || a == "--sizes") && i + 1 < argc) {
            std::vector<int>& v = a == "--layers" ? ids : a == "--modes" ? g_modes : g_sizes;
            v.clear();
            for (const char* p = argv[++i]; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; }
        } else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (!c && !l && !v) c = l = v = true;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, %d SM\n", prop.name, prop.multiProcessorCount);
    const double t0 = now_us();
    load_weights(dir);
    if (!former::reserve(4096)) return 2;
    g_work = card<bf16>((size_t)4096 * ROW); g_ref = card<bf16>((size_t)4096 * ROW);
    g_o = card<bf16>((size_t)4096 * OUT); g_out = card<bf16>((size_t)4096 * OUT);
    g_wy = card<uint8_t>(WY_BYTES);
    g_do = card<double>((size_t)4096 * OUT); g_dout = card<double>((size_t)4096 * OUT);
    if (v) speed(dir, repeat);
    if (l) lengths(dir, ids.size() > 3 ? ids[3] : ids[0]);
    if (c) checks(dir, ids, tokens);
    std::printf("%.1f s\n", (now_us() - t0) * 1e-6);
    return 0;
}

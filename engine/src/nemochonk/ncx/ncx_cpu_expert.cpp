// ncx_cpu_expert.cpp - thread pool, decode tables, scalar kernels and runtime ISA dispatch for the CPU expert path.
// See ncx_cpu_expert.hpp. The SIMD row kernels live in ncx_cpu_expert_avx2.cpp / ncx_cpu_expert_avx512.cpp, which
// are the only TUs compiled with AVX flags (selected at runtime).
#include "ncx_cpu_expert.hpp"

#include "ncx_cpu_expert_c2.hpp"
#include "ncx_cpu_expert_impl.hpp"
#include "ncx_iq_codec.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define NCX_CPU_PAUSE() _mm_pause()
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__)
#include <cpuid.h>
#endif
#else
#define NCX_CPU_PAUSE() std::this_thread::yield()
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace ncx {
// sp-itl: bounded spin -> yield -> short sleeps (POSIX). The pool's waits (phase-1 -> phase-2 of a unit, the caller waiting for the last item) used to spin on
// _mm_pause forever: when other processes use the cores the thread that owns the awaited item can be descheduled while 15 spinners burn the cores
// (near-livelock seen on boxia). Uncontended waits last a few microseconds and never leave the first stage.
// On Windows (#11072), sleep_for(30 us) rounds up to the ~10-15.6 ms system clock tick and stalls CPU-expert decode nearly 2x: spin briefly, then yield without
// entering the OS timer sleep so ready workers run immediately without multi-millisecond stalls.
static inline void wait_backoff(unsigned& n) {
    ++n;
#if defined(_WIN32)
    if (n < 4096) NCX_CPU_PAUSE();
    else std::this_thread::yield();
#else
    if (n < 256) NCX_CPU_PAUSE();
    else if (n < 1024) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(30));
#endif
}
}  // namespace ncx

namespace ncx::cpux {

void Tables::build(const uint8_t* e8p) {
    std::memcpy(e8p_raw, e8p, sizeof(e8p_raw));
    for (int i = 0; i < 256; ++i) {
        for (int k = 0; k < 8; ++k) {
            e8p_mag[i][k] = (float)e8p[i * 8 + k];
            sign8[i][k] = ((i >> k) & 1) ? 0x80000000u : 0u;
            s3_hi[i][k] = ((i >> k) & 1) ? 4.0f : 0.0f;
        }
        for (int k = 0; k < 4; ++k) s3_lo[i][k] = (float)((i >> (2 * k)) & 3) - 3.5f;
        mx_one[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 127);
        mx_half[i] = i == 255 ? 0.0f : std::ldexp(1.0f, i - 128);
    }
}

static const float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// weight t (0..255) of one 256-weight superblock (port of sb_dec in ncx_codec.cuh)
static inline float sb_dec(const Tables& T, int code, const uint8_t* sb, int t) {
    const float D = ld_half_le(sb);
    const float eff = D * ((float)sb[2 + (t >> 6)] * (1.0f / 255.0f));
    switch (code) {
        case DC_S8: return eff * (float)(int8_t)sb[6 + t];
        case DC_S6: {
            const int q = ((sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF) | (((sb[134 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
            return eff * ((float)q - 31.5f);
        }
        case DC_S4: {
            const int q = (sb[6 + (t >> 1)] >> (4 * (t & 1))) & 0xF;
            return eff * ((float)q - 7.5f);
        }
        case DC_S3: {
            const int q = ((sb[6 + (t >> 2)] >> (2 * (t & 3))) & 3) | (((sb[70 + (t >> 3)] >> (t & 7)) & 1) << 2);
            return eff * ((float)q - 3.5f);
        }
        case DC_E8P: {
            const int b = t >> 3, k = t & 7;
            const uint8_t idx = sb[6 + 2 * b], sg = sb[7 + 2 * b];
            const float mag = (float)T.e8p_raw[idx * 8 + k];
            if (mag == 0.f) return 0.f;
            return eff * (((sg >> k) & 1) ? -mag : mag);
        }
        default: return 0.f;
    }
}

void rows_dot_scalar(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                     float* out) {
    for (int i = 0; i < nrows; ++i) {
        const int r = r0 + i;
        float acc = 0.f;
        if (code == DC_MX) {
            const uint8_t* w = base + (size_t)r * (size_t)(K >> 1);
            const uint8_t* s = base + (size_t)rows * (size_t)(K >> 1) + (size_t)r * (size_t)(K >> 5);
            for (int b = 0; b < (K >> 5); ++b) {
                float blk = 0.f;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t byte = w[b * 16 + j];
                    blk += kE2M1[byte & 15] * x[b * 32 + 2 * j] + kE2M1[byte >> 4] * x[b * 32 + 2 * j + 1];
                }
                acc += blk * T.mx_one[s[b]];
            }
        } else if (is_gguf_iq_code(code)) {
            const int sbb = iq_sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int s = 0; s < (K >> 8); ++s) {
                acc += iq_dot_sb_host(code, rowp + (size_t)s * (size_t)sbb, x + s * 256);
            }
        } else {
            const int sbb = sb_bytes(code);
            const uint8_t* rowp = base + (size_t)r * (size_t)(K >> 8) * (size_t)sbb;
            for (int s = 0; s < (K >> 8); ++s) {
                const uint8_t* sb = rowp + (size_t)s * sbb;
                for (int t = 0; t < 256; ++t) acc += sb_dec(T, code, sb, t) * x[s * 256 + t];
            }
        }
        out[i] = acc;
    }
}

// normalised 128-point Walsh-Hadamard transform in place (same butterfly order as fwht128_smem)
static inline void fwht128(float* s) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float a = s[j], b = s[j + len];
                s[j] = a + b;
                s[j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) s[i] *= 0.08838834764831845f;
}

void post128_scalar(float* h, int mode) {
    if (mode & 1)
        for (int i = 0; i < 128; ++i) {
            const float v = h[i];
            float r = 0.f;
            if (v > 0.f) r = 16.0f * std::tanh(v * (1.0f / 16.0f));
            h[i] = r * r;
        }
    if (mode & 2) fwht128(h);
}

}  // namespace ncx::cpux

namespace ncx {
using namespace ncx::cpux;

namespace {
constexpr int W1_ROWS = 4096, W1_COLS = 768, W2_ROWS = 768, W2_COLS = 4096;
constexpr int P1_BLK = 128;                // W1 rows per item (one FWHT block of h)
constexpr int P1_ITEMS = W1_ROWS / P1_BLK;  // 32
constexpr int P2_BLK = 16;                 // W2 rows per item
constexpr int P2_ITEMS = W2_ROWS / P2_BLK;  // 48
constexpr int C2_BLK = 256;                // W1 rows that make one int8 activation block of W2
constexpr int C2_NB1 = W1_COLS / 256, C2_NB2 = W2_COLS / 256;  // activation blocks per row: 3 and 16

bool cpu_has(const char* what) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // MSVC and clang-cl: cpuid + xgetbv (no __builtin_cpu_supports runtime there)
    int r1[4], r7[4];
    __cpuid(r1, 1);
    __cpuidex(r7, 7, 0);
    const bool osxsave = (r1[2] >> 27) & 1;
    if (!osxsave) return false;
    const unsigned long long xcr0 = _xgetbv(0);
    const bool ymm = (xcr0 & 6) == 6, zmm = (xcr0 & 0xE6) == 0xE6;
    const bool avx2 = ymm && ((r7[1] >> 5) & 1) && ((r1[2] >> 12) & 1) && ((r1[2] >> 29) & 1);
    if (!std::strcmp(what, "avx1")) return ymm && ((r1[2] >> 28) & 1) && ((r1[2] >> 20) & 1) && ((r1[2] >> 9) & 1);
    if (!std::strcmp(what, "avx2")) return avx2;
    if (!std::strcmp(what, "avx512"))  // F, BW, VL, DQ + BMI2 (pext)
        return avx2 && zmm && ((r7[1] >> 16) & 1) && ((r7[1] >> 30) & 1) && ((r7[1] >> 31) & 1) && ((r7[1] >> 17) & 1) &&
               ((r7[1] >> 8) & 1);
    if (!std::strcmp(what, "avx512vnni")) return cpu_has("avx512") && ((r7[2] >> 11) & 1) && ((r7[2] >> 1) & 1);
    if (!std::strcmp(what, "bmi1")) return (r7[1] >> 3) & 1;
    if (!std::strcmp(what, "monitorx")) {
        int e[4];
        __cpuid(e, (int)0x80000000u);
        if ((unsigned)e[0] < 0x80000001u) return false;
        __cpuid(e, (int)0x80000001u);
        return (e[2] >> 29) & 1;
    }
    return false;
#elif defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (!std::strcmp(what, "avx1"))
        return __builtin_cpu_supports("avx") && __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("ssse3");
    if (!std::strcmp(what, "avx2")) return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512"))
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    if (!std::strcmp(what, "avx512vnni"))
        return cpu_has("avx512") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi");
    if (!std::strcmp(what, "bmi1")) return __builtin_cpu_supports("bmi");
    if (!std::strcmp(what, "monitorx")) {
        unsigned int a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(0x80000000u, &a, &b, &c, &d) || a < 0x80000001u) return false;
        if (!__get_cpuid(0x80000001u, &a, &b, &c, &d)) return false;
        return ((c >> 29) & 1u) != 0u;
    }
    return false;
#else
    (void)what;
    return false;
#endif
}

// A code without a kernel must stop the program: the kernels would return zeros, or leave the output unwritten.
bool has_kernel(int code) {
    switch (code) {
        case DC_S3: case DC_S4: case DC_S6: case DC_E8P: case DC_S8: case DC_MX: return true;
        case DC_IQ1_M: case DC_IQ2_XXS: case DC_IQ2_XS: case DC_IQ2_S: case DC_IQ3_XXS: case DC_IQ3_S: case DC_IQ4_XS:
        case DC_Q4_K: case DC_Q8_0: case DC_IQ1_S: case DC_Q2_K: case DC_Q5_K: case DC_Q6_K: return true;
        default: return false;
    }
}
[[noreturn]] void no_kernel(const NcxCpuExpertJob& j) {
    std::fprintf(stderr, "[ncx] CPU experts: no kernel for codecs %d (up) / %d (down)\n", (int)j.c1, (int)j.c2);
    std::exit(2);
}

// Waits for a write to a (or 50 us) with the core at rest. False where there is no such instruction for user code.
bool rest_until_write(const std::atomic<uint32_t>& a, uint32_t seen) {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
    _mm_monitorx(&a, 0, 0);
    if (a.load(std::memory_order_acquire) == seen) _mm_mwaitx(2, 0, 170000);  // C1, with the timer
    return true;
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    // AMD Zen user-space MONITORX/MWAITX (CPUID 0x80000001 ECX bit 29, verified at startup by cpu_has("monitorx")).
    // Encoded with raw opcodes so this TU compiles without requiring -mmwaitx globally.
    asm volatile(".byte 0x0f, 0x01, 0xfa" :: "a"(&a), "c"(0u), "d"(0u) : "memory");
    if (a.load(std::memory_order_acquire) == seen) {
        asm volatile(".byte 0x0f, 0x01, 0xfb" :: "a"(0u), "b"(170000u), "c"(2u) : "memory");  // C1 + timer (~50 us)
    }
    return true;
#else
    (void)a; (void)seen;
    return false;
#endif
}

#if defined(_WIN32)
// The physical cores, or nothing when pinning would be a bad idea: several kinds of cores, several processor groups, or an
// affinity already set for the process.
std::vector<GROUP_AFFINITY> physical_cores() {
    std::vector<GROUP_AFFINITY> v;
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    std::vector<char> b(n);
    if (!n || !GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)b.data(), &n)) return v;
    DWORD_PTR mine = 0, all = 0;
    GetProcessAffinityMask(GetCurrentProcess(), &mine, &all);
    BYTE kind = 0;
    for (DWORD o = 0; o < n;) {
        const auto* p = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(b.data() + o);
        const GROUP_AFFINITY& g = p->Processor.GroupMask[0];
        if (g.Group != 0 || (g.Mask & ~mine) || (!v.empty() && p->Processor.EfficiencyClass != kind)) return {};
        kind = p->Processor.EfficiencyClass;
        v.push_back(g);
        o += p->Size;
    }
    return v;
}
#elif defined(__linux__)
// Linux: pick one logical CPU per physical core (package_id, core_id) within the process's current affinity mask.
// Keeps Ryzen 7 5700X (8C/16T) workers strictly on distinct physical cores with zero SMT contention.
std::vector<int> physical_cores_linux() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return {};
    std::vector<std::pair<std::pair<int, int>, int>> seen;
    const long ncpu = sysconf(_SC_NPROCESSORS_CONF);
    const int lim = (int)std::min<long>(ncpu > 0 ? ncpu : CPU_SETSIZE, CPU_SETSIZE);
    for (int cpu = 0; cpu < lim; ++cpu) {
        if (!CPU_ISSET(cpu, &mask)) continue;
        int pkg = 0, core = cpu;
        {
            std::ifstream fp("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
            if (fp) fp >> pkg;
        }
        {
            std::ifstream fc("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
            if (fc) fc >> core;
        }
        const std::pair<int, int> key{pkg, core};
        bool dup = false;
        for (const auto& kv : seen) if (kv.first == key) { dup = true; break; }
        if (!dup) seen.push_back({key, cpu});
    }
    std::vector<int> out;
    out.reserve(seen.size());
    for (const auto& kv : seen) out.push_back(kv.second);
    return out;
}
#endif
}  // namespace

struct NcxCpuExpertPool::Impl {
    Tables T;
    RowsDotFn dot = rows_dot_scalar;
    const char* isa_name = "scalar";
    int nthreads = 1;
    std::atomic<int> spin_us{200};          // how long a worker stays awake after a batch (env NCX_CPU_SPIN_US)
    std::atomic<bool> rest{false};          // awake but at rest (rest_until_write) instead of PAUSE
    bool spin_env = false;
    int items_per_thread = 4;  // row-split layout: target items per thread per phase (env NCX_CPU_ITEMS)
    std::vector<std::thread> workers;

    // unclaimed items of the open batch; CLOSED (negative) between batches (see work())
    static constexpr int64_t CLOSED = -((int64_t)1 << 40);
    alignas(64) std::atomic<int64_t> ctr{CLOSED};
    int total_items = 0;
    alignas(64) std::atomic<uint32_t> wake_gen{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> done{0};

    // batch (stable while its generation runs)
    const NcxCpuExpertJob* jobs = nullptr;
    int n = 0;
    std::vector<float> zh_buf;                     // [n][768] when a job has no zh
    std::vector<const float*> x1;                  // W1 input per job
    std::vector<float> a_buf;                      // [n][4096]
    std::unique_ptr<std::atomic<int>[]> p1_left;   // per job
    int p1_cap = 0;

    // int8 activation mode (S2_E8P / S3_K kernels that take QAct)
    RowsDotQFn qdot = nullptr;
    bool use_q = false;
    uint8_t s3perm[64] = {};     // S3_K activation order of the active int8 kernels
    struct QBuf {
        std::vector<int8_t> qn, qs, qm;
        std::vector<float> d, s;
        void resize(size_t n) { qn.resize(n); qs.resize(n); qm.resize(n); d.resize(n / 64); s.resize(n / 64); }
        QAct at(size_t off) const { return QAct{qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64}; }
        void quant(const float* x, int n, size_t off, const uint8_t* perm) {
            quant_act(x, n, perm, qn.data() + off, qs.data() + off, qm.data() + off, d.data() + off / 64, s.data() + off / 64);
        }
    };
    QBuf q1, q2;                 // q1: [n][768] W1 inputs, q2: [n][4096] W2 inputs
    std::vector<int> q1idx;      // job -> row of q1


    // Units: jobs on the same slab (several tokens routed to one expert) are grouped, up to UMAX per unit, and run
    // through the multi-RHS kernels (weights decoded once). The int8 mode keeps one job per unit.
    static constexpr int UMAX = 8, C2_UMAX = 32;
    RowsDotMFn dotm = rows_dot_m_scalar;
    Post128Fn post = post128_scalar;
    bool group = true;
    int nu = 0;
    std::vector<int> mem, ustart, ulen;          // job indices in unit order; per unit: start in mem, size
    std::vector<std::pair<const uint8_t*, int>> sortbuf;

    // item layout of the current batch: whole-unit items (many units) or row-split W1/W2 items (few units)
    bool whole = false;
    int m1 = 1, m2 = 1;          // FWHT blocks per W1 item, 16-row groups per W2 item
    int i1 = P1_ITEMS, i2 = P2_ITEMS;  // items per unit in each phase

    // ---- GGUF codes with kernels on shared int8 activations (ncx_cpu_expert_c2.hpp; NCX_C2_CPU=0: the path above) ----
    // submit() quantises each latent once, and the item that computes 256 rows of W1 quantises that block of activations.
    // Items are row ranges, every W1 before every W2, shorter and shorter at the end. A thread claims its next item before
    // it runs the current one, except for the last ones: the kernel then prefetches the next range while it finishes this one.
    struct C2Item { int unit, w2, r0, nr; };
    struct alignas(64) C2Left { std::atomic<int> v{0}; };
    static constexpr int C2_W2_MAX = 6;            // groups of 16 rows in the longest W2 item
    static constexpr int C2_PLANS = 16;            // layouts kept, by number of units
    bool c2_env = true, c2_on = false;             // allowed; usable with the selected ISA
    bool c2_ready = false;                         // c2_start() done
    bool c2 = false;                               // layout of the current batch
    std::vector<C2Act> cz, ca;                     // [latents][3] and [n][16]
    std::vector<const float*> czp;                 // the latents quantised in cz
    std::vector<int> czi;                          // job -> row of cz
    std::unique_ptr<C2Left[]> c2_left;             // per unit: W1 items left
    int c2_cap = 0;
    std::vector<C2Item> plans[C2_PLANS + 1];       // [0]: rebuilt at each batch of more units
    const C2Item* plan = nullptr;

    // Decoding comes back every 0.3 to 0.6 ms: the workers stay awake between two calls, and every thread has its own physical
    // core, the caller too: left free, Windows runs it next to a worker in three calls out of four, with a core idle elsewhere.
    // Set at the first batch of these codes, so that the other formats keep their settings.
#if defined(_WIN32)
    std::vector<GROUP_AFFINITY> cores;             // [0]: the caller's, then one per worker; empty when the threads are left free
    DWORD caller_id = 0;                           // the thread held on cores[0]
    HANDLE caller = nullptr;
    GROUP_AFFINITY caller_was{};                   // its affinity before
    void hold_caller() {
        free_caller();
        const HANDLE me = GetCurrentProcess();
        if (!DuplicateHandle(me, GetCurrentThread(), me, &caller, 0, FALSE, DUPLICATE_SAME_ACCESS)) { caller = nullptr; return; }
        SetThreadGroupAffinity(caller, &cores[0], &caller_was);
        caller_id = GetCurrentThreadId();
    }
    void free_caller() {
        if (!caller) return;
        SetThreadGroupAffinity(caller, &caller_was, nullptr);
        CloseHandle(caller);
        caller = nullptr;
        caller_id = 0;
    }
#elif defined(__linux__)
    std::vector<int> cores;                        // [0]: the caller's physical core, [1..]: one physical core per worker
    pthread_t caller_tid{};
    bool caller_held = false;
    cpu_set_t caller_was{};
    void hold_caller() {
        free_caller();
        if (cores.empty()) return;
        caller_tid = pthread_self();
        if (pthread_getaffinity_np(caller_tid, sizeof(caller_was), &caller_was) != 0) return;
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(cores[0], &s);
        if (pthread_setaffinity_np(caller_tid, sizeof(s), &s) == 0) caller_held = true;
    }
    void free_caller() {
        if (!caller_held) return;
        (void)pthread_setaffinity_np(caller_tid, sizeof(caller_was), &caller_was);
        caller_held = false;
    }
#endif
    void c2_start() {
        c2_ready = true;
        if (!spin_env) spin_us.store(2000, std::memory_order_relaxed);
        const char* m = std::getenv("NCX_CPU_REST");
        rest.store(!(m && std::atoi(m) == 0) && cpu_has("monitorx"), std::memory_order_relaxed);
        const char* p = std::getenv("NCX_CPU_PIN");
        if (p && std::atoi(p) == 0) return;
#if defined(_WIN32)
        cores = physical_cores();
        if (nthreads < 2 || nthreads > (int)cores.size()) { cores.clear(); return; }
        for (size_t i = 0; i < workers.size(); ++i) SetThreadGroupAffinity(workers[i].native_handle(), &cores[i + 1], nullptr);
#elif defined(__linux__)
        cores = physical_cores_linux();
        if (nthreads < 2 || nthreads > (int)cores.size()) { cores.clear(); return; }
        for (size_t i = 0; i < workers.size(); ++i) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cores[i + 1], &s);
            (void)pthread_setaffinity_np(workers[i].native_handle(), sizeof(s), &s);
        }
#endif
    }
    int c2_w1_blocks(int units) const { return std::clamp(units * C2_NB2 / (8 * nthreads), 1, 4); }  // blocks of 256 rows per W1 item
    const std::vector<C2Item>& c2_plan(int units) {
        std::vector<C2Item>& p = plans[units <= C2_PLANS ? units : 0];
        if (units <= C2_PLANS && !p.empty()) return p;
        p.clear();
        const int nb = c2_w1_blocks(units);
        for (int u = 0; u < units; ++u)
            for (int b = 0; b < C2_NB2; b += nb) p.push_back({u, 0, b * C2_BLK, std::min(nb, C2_NB2 - b) * C2_BLK});
        int left = units * P2_ITEMS;
        for (int u = 0; u < units; ++u)
            for (int g = 0; g < P2_ITEMS;) {
                const int k = std::min(std::clamp(left / (4 * nthreads), 1, C2_W2_MAX), P2_ITEMS - g);
                p.push_back({u, 1, g * P2_BLK, k * P2_BLK});
                g += k;
                left -= k;
            }
        return p;
    }
    static const uint8_t* w2_of(const NcxCpuExpertJob& j) { return j.w2_ptr ? j.w2_ptr : j.slab + j.w2off; }
    const uint8_t* c2_addr(const C2Item& t) const {
        const NcxCpuExpertJob& j = jobs[mem[(size_t)ustart[(size_t)t.unit]]];
        return t.w2 ? w2_of(j) + (size_t)t.r0 * C2_NB2 * (size_t)iq_sb_bytes(j.c2) : j.slab + (size_t)t.r0 * C2_NB1 * (size_t)iq_sb_bytes(j.c1);
    }
    void c2_run(const C2Item& t, const uint8_t* next) {
        const int M = ulen[(size_t)t.unit];
        const int* mj = mem.data() + ustart[(size_t)t.unit];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        const C2Act* xs[C2_MMAX];
        float* outs[C2_MMAX];
        if (!t.w2) {
            for (int r = t.r0; r < t.r0 + t.nr; r += C2_BLK) {
                const uint8_t* nx = r + C2_BLK < t.r0 + t.nr ? j0.slab + (size_t)(r + C2_BLK) * C2_NB1 * (size_t)iq_sb_bytes(j0.c1) : next;
                for (int m0 = 0; m0 < M; m0 += C2_MMAX) {
                    const int mc = std::min(C2_MMAX, M - m0);
                    alignas(64) float h[C2_MMAX][C2_BLK];
                    for (int m = 0; m < mc; ++m) { xs[m] = cz.data() + (size_t)czi[(size_t)mj[m0 + m]] * C2_NB1; outs[m] = h[m]; }
                    c2_rows_dot(j0.c1, j0.slab, W1_COLS, r, C2_BLK, xs, mc, outs, nx);
                    for (int m = 0; m < mc; ++m) {
                        for (int b = 0; b < C2_BLK; b += P1_BLK) post(h[m] + b, 1);
                        c2_quantize(h[m], 1, ca.data() + (size_t)mj[m0 + m] * C2_NB2 + (size_t)(r / C2_BLK));
                    }
                }
            }
            c2_left[(size_t)t.unit].v.fetch_sub(1, std::memory_order_release);
            return;
        }
        for (unsigned w = 0; c2_left[(size_t)t.unit].v.load(std::memory_order_acquire) != 0;) wait_backoff(w);
        for (int m0 = 0; m0 < M; m0 += C2_MMAX) {
            const int mc = std::min(C2_MMAX, M - m0);
            for (int m = 0; m < mc; ++m) { xs[m] = ca.data() + (size_t)mj[m0 + m] * C2_NB2; outs[m] = jobs[mj[m0 + m]].y + t.r0; }
            c2_rows_dot(j0.c2, w2_of(j0), W2_COLS, t.r0, t.nr, xs, mc, outs, next);
        }
    }
    // it: an item already claimed. `done` is only raised at the end, after the last access to the batch.
    void c2_work(int it) {
        int ran = 0;
        const auto claim = [this] {
            const int64_t v = ctr.fetch_sub(1, std::memory_order_acq_rel);
            return v <= 0 ? -1 : total_items - (int)v;
        };
        c2_prefetch(c2_addr(plan[it]));
        while (it >= 0) {
            int nx = -1;
            if (it + 2 * nthreads < total_items) {
                nx = claim();
                c2_run(plan[it], nx < 0 ? nullptr : c2_addr(plan[nx]));
            } else {  // the last items go to the first thread that is free
                c2_run(plan[it], nullptr);
                nx = claim();
                if (nx >= 0) c2_prefetch(c2_addr(plan[nx]));
            }
            ++ran;
            it = nx;
        }
        done.fetch_add(ran, std::memory_order_release);
    }
    int c2_setup(const NcxCpuExpertJob* js, int count) {
        if (!c2_ready) c2_start();
#if defined(_WIN32)
        if (!cores.empty() && caller_id != GetCurrentThreadId()) hold_caller();
#elif defined(__linux__)
        if (!cores.empty() && (!caller_held || !pthread_equal(caller_tid, pthread_self()))) hold_caller();
#endif
        // each latent once: jobs of the same token share theirs
        czp.clear();
        czi.resize((size_t)count);
        for (int j = 0; j < count; ++j) {
            const int d = (int)czp.size(), lo = std::max(0, d - 64);
            int k = d - 1;
            while (k >= lo && czp[(size_t)k] != js[j].z) --k;
            if (k < lo) { k = d; czp.push_back(js[j].z); }
            czi[(size_t)j] = k;
        }
        if (cz.size() < czp.size() * C2_NB1) cz.resize(czp.size() * C2_NB1);
        for (size_t k = 0; k < czp.size(); ++k) c2_quantize(czp[k], C2_NB1, cz.data() + k * C2_NB1);
        if (ca.size() < (size_t)count * C2_NB2) ca.resize((size_t)count * C2_NB2);
        if (c2_cap < nu) { c2_left.reset(new C2Left[(size_t)nu]); c2_cap = nu; }
        const int nb = c2_w1_blocks(nu);
        for (int u = 0; u < nu; ++u) c2_left[(size_t)u].v.store((C2_NB2 + nb - 1) / nb, std::memory_order_relaxed);
        const std::vector<C2Item>& p = c2_plan(nu);
        plan = p.data();
        return (int)p.size();
    }

    // W1 rows [b*128, (b+nb)*128) of unit u -> act -> FWHT -> a (and its int8 copy)
    void w1_blocks(int u, int b, int nb) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        // W1 inputs; a null x1 (whole-unit layout) means: H z is computed here, in the worker
        alignas(64) float zl[UMAX][W1_COLS];
        const float* xs[UMAX];
        for (int m = 0; m < M; ++m) {
            xs[m] = x1[(size_t)mj[m]];
            if (!xs[m]) {
                std::memcpy(zl[m], jobs[mj[m]].z, sizeof(float) * W1_COLS);
                for (int c = 0; c < W1_COLS; c += 128) post(zl[m] + c, 2);
                xs[m] = zl[m];
            }
        }
        const int pmode = 1 | ((j0.flags & 2) ? 2 : 0);
        for (int bb = b; bb < b + nb; ++bb) {
            alignas(64) float h[UMAX][P1_BLK];
            if (M == 1) {
                const int j = mj[0];
                if (use_q && !is_gguf_iq_code(j0.c1)) qdot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], q1.at((size_t)q1idx[(size_t)j] * W1_COLS), h[0]);
                else dot(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs[0], h[0]);
            } else {
                float* outs[UMAX];
                for (int m = 0; m < M; ++m) outs[m] = h[m];
                dotm(T, j0.c1, j0.slab, W1_ROWS, W1_COLS, bb * P1_BLK, P1_BLK, xs, M, outs);
            }
            for (int m = 0; m < M; ++m) {
                float* hm = h[m];
                post(hm, pmode);
                const size_t off = (size_t)mj[m] * W1_ROWS + (size_t)bb * P1_BLK;
                std::memcpy(a_buf.data() + off, hm, sizeof(float) * P1_BLK);
                if (use_q) q2.quant(hm, P1_BLK, off, s3perm);
            }
        }
    }
    void w2_rows(int u, int r0, int nr) {
        const int M = ulen[(size_t)u];
        const int* mj = mem.data() + ustart[(size_t)u];
        const NcxCpuExpertJob& j0 = jobs[mj[0]];
        const uint8_t* w2_base = j0.w2_ptr ? j0.w2_ptr : (j0.slab + j0.w2off);
        if (M == 1) {
            const int j = mj[0];
            if (use_q && !is_gguf_iq_code(j0.c2))
                qdot(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS,
                     q2.at((size_t)j * W1_ROWS), j0.y + r0);
            else
                dot(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, a_buf.data() + (size_t)j * W1_ROWS, j0.y + r0);
            return;
        }
        const float* xs[UMAX];
        float* outs[UMAX];
        for (int m = 0; m < M; ++m) { xs[m] = a_buf.data() + (size_t)mj[m] * W1_ROWS; outs[m] = jobs[mj[m]].y + r0; }
        dotm(T, j0.c2, w2_base, W2_ROWS, W2_COLS, r0, nr, xs, M, outs);
    }

    void do_item(int it) {
        if (whole) {
            w1_blocks(it, 0, P1_ITEMS);
            w2_rows(it, 0, W2_ROWS);
            return;
        }
        const int n1 = nu * i1;
        if (it < n1) {
            const int u = it / i1, b = it % i1;
            w1_blocks(u, b * m1, m1);
            p1_left[u].fetch_sub(1, std::memory_order_release);
        } else {
            const int k = it - n1;
            const int u = k / i2, b = k % i2;
            for (unsigned w = 0; p1_left[u].load(std::memory_order_acquire) != 0;) wait_backoff(w);
            w2_rows(u, b * P2_BLK * m2, P2_BLK * m2);
        }
    }

    // Claim and run items until none are left. The counter holds the number of unclaimed items of the open batch; it
    // is set (release) only after the batch fields are written and is CLOSED (negative) between batches. A worker
    // reads the batch fields only while it holds a claimed, unfinished item, so the caller cannot be rewriting them.
    void work() {
        for (;;) {
            const int64_t v = ctr.fetch_sub(1, std::memory_order_acq_rel);
            if (v <= 0) return;
            if (c2) { c2_work(total_items - (int)v); return; }
            do_item(total_items - (int)v);  // claim order = item order (phase-1 items first)
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void worker_main() {
        uint32_t seen = wake_gen.load(std::memory_order_acquire);
        for (;;) {
            // stay awake for a while, then sleep on wake_gen
            auto t0 = std::chrono::steady_clock::now();
            uint32_t g = seen;
            bool rested = false;
            for (int it = 0;; ++it) {
                if (stop.load(std::memory_order_acquire)) return;
                g = wake_gen.load(std::memory_order_acquire);
                if (g != seen) break;
                if ((rested || (it & 63) == 63) &&
                    std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us.load(std::memory_order_relaxed))) {
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    if (wake_gen.load(std::memory_order_seq_cst) == seen && !stop.load(std::memory_order_seq_cst))
                        wake_gen.wait(seen, std::memory_order_seq_cst);
                    sleepers.fetch_sub(1, std::memory_order_seq_cst);
                    t0 = std::chrono::steady_clock::now();
                    it = 0;
                }
                rested = rest.load(std::memory_order_relaxed) && rest_until_write(wake_gen, seen);
                if (!rested) NCX_CPU_PAUSE();
            }
            seen = g;
            work();
        }
    }

    void open(int total) {
        done.store(0, std::memory_order_relaxed);
        total_items = total;
        pending = true;
        ctr.store(total, std::memory_order_release);
        wake_gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) > 0) wake_gen.notify_all();
    }

    bool pending = false;  // a submitted batch not yet waited for
    void finish() {
        work();
        for (unsigned w = 0; done.load(std::memory_order_acquire) != total_items;) wait_backoff(w);
        ctr.store(CLOSED, std::memory_order_relaxed);
        pending = false;
    }
};

NcxCpuExpertPool::NcxCpuExpertPool(int threads, const uint8_t* e8p) : p_(new Impl) {
    Impl& I = *p_;
    I.T.build(e8p);
    I.nthreads = std::max(1, threads);
    if (const char* s = std::getenv("NCX_C2_CPU")) I.c2_env = std::atoi(s) != 0;
    if (const char* s = std::getenv("NCX_CPU_SPIN_US")) { I.spin_us.store(std::max(0, std::atoi(s))); I.spin_env = true; }
    if (const char* s = std::getenv("NCX_CPU_ITEMS")) I.items_per_thread = std::max(1, std::atoi(s));
    const char* force = std::getenv("NCX_CPU_ISA");
    if (!(force && force_isa(force))) {
        if (!force_isa("avx512") && !force_isa("avx2") && !force_isa("avx1")) force_isa("scalar");
    }
    if (const char* s = std::getenv("NCX_CPU_INT8")) set_int8(std::atoi(s) != 0);
    if (const char* s = std::getenv("NCX_CPU_GROUP")) I.group = std::atoi(s) != 0;
    for (int i = 1; i < I.nthreads; ++i) I.workers.emplace_back([&I] { I.worker_main(); });
}

NcxCpuExpertPool::~NcxCpuExpertPool() {
    Impl& I = *p_;
    if (I.pending) I.finish();
    I.stop.store(true, std::memory_order_seq_cst);
    I.wake_gen.fetch_add(1, std::memory_order_seq_cst);
    I.wake_gen.notify_all();
    for (auto& t : I.workers) t.join();
#if defined(_WIN32) || defined(__linux__)
    I.free_caller();
#endif
}

int NcxCpuExpertPool::threads() const { return p_->nthreads; }
const char* NcxCpuExpertPool::isa() const { return p_->isa_name; }

bool NcxCpuExpertPool::force_isa(const char* name) {
    Impl& I = *p_;
    I.c2_on = false;
    if (!std::strcmp(name, "scalar")) { I.dot = rows_dot_scalar; I.dotm = rows_dot_m_scalar; I.post = post128_scalar; I.isa_name = "scalar"; I.use_q = false; return true; }
#if defined(NCX_CPUX_HAVE_X86)
    if (!std::strcmp(name, "avx2") && cpu_has("avx2")) {
        I.dot = rows_dot_avx2; I.dotm = rows_dot_m_avx2; I.post = post128_avx2; I.isa_name = "avx2"; I.use_q = false;
        I.c2_on = I.c2_env && cpu_has("bmi1");
        return true;
    }
    if (!std::strcmp(name, "avx512") && cpu_has("avx512")) {
        I.dot = rows_dot_avx512; I.dotm = rows_dot_m_avx512; I.post = post128_avx512; I.isa_name = "avx512"; return true;
    }
    if ((!std::strcmp(name, "avx1") || !std::strcmp(name, "avx")) && cpu_has("avx1")) {
        I.dot = rows_dot_avx1; I.dotm = rows_dot_m_avx1; I.post = post128_avx1; I.isa_name = "avx1"; I.use_q = false; return true;
    }
#endif
    return false;
}

bool NcxCpuExpertPool::set_int8(bool on) {
    Impl& I = *p_;
    I.use_q = false;
#if defined(NCX_CPUX_HAVE_X86)
    if (on && I.dot == rows_dot_avx512 && cpu_has("avx512vnni")) {
        I.qdot = rows_dot_q_avx512vnni;
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem(p);
        I.use_q = true;
    } else if (on && I.dot == rows_dot_avx2) {
        I.qdot = rows_dot_q_avx2;
        for (int p = 0; p < 64; ++p) I.s3perm[p] = (uint8_t)s3_perm_elem_avx2(p);
        I.use_q = true;
    }
#endif
    (void)on;
    return I.use_q;
}
bool NcxCpuExpertPool::int8() const { return p_->use_q; }
void NcxCpuExpertPool::set_grouping(bool on) { p_->group = on; }

void NcxCpuExpertPool::submit(const NcxCpuExpertJob* jobs, int n) {
    Impl& I = *p_;
    if (I.pending) I.finish();
    if (n <= 0) return;
    if (n > (1 << 20)) {  // keep item indices small; run the head synchronously
        run(jobs, 1 << 20);
        submit(jobs + (1 << 20), n - (1 << 20));
        return;
    }
    I.c2 = I.c2_on;
    for (int j = 0; j < n; ++j) {
        const NcxCpuExpertJob& jb = jobs[j];
        if (!has_kernel(jb.c1) || !has_kernel(jb.c2)) no_kernel(jb);
        I.c2 = I.c2 && c2_code(jb.c1) && c2_code(jb.c2) && !(jb.flags & 3);
    }
    // Units: group jobs on the same slab (stable by job order), at most UMAX per unit (C2_UMAX: the kernels take 4 at a time, and
    // read each range once from RAM)
    I.mem.clear();
    I.ustart.clear();
    I.ulen.clear();
    if (I.group && (I.c2 || !I.use_q) && n > 1) {
        I.sortbuf.resize((size_t)n);
        for (int j = 0; j < n; ++j) I.sortbuf[(size_t)j] = {jobs[j].slab, j};
        std::sort(I.sortbuf.begin(), I.sortbuf.end());
        const int umax = I.c2 ? Impl::C2_UMAX : Impl::UMAX;
        for (int j = 0; j < n; ++j) {
            const bool same = j > 0 && I.sortbuf[(size_t)j].first == I.sortbuf[(size_t)j - 1].first && I.ulen.back() < umax;
            if (!same) { I.ustart.push_back(j); I.ulen.push_back(0); }
            I.mem.push_back(I.sortbuf[(size_t)j].second);
            ++I.ulen.back();
        }
    } else {
        for (int j = 0; j < n; ++j) { I.mem.push_back(j); I.ustart.push_back(j); I.ulen.push_back(1); }
    }
    const int nu = (int)I.ulen.size();
    I.nu = nu;
    if (I.c2) {
        I.jobs = jobs;
        I.n = n;
        I.open(I.c2_setup(jobs, n));
        return;
    }
    // Item layout. Many units: one item = one whole unit (long sequential slab streams, no phase wait). Few units:
    // row-split items, sized for ~4 items per thread in each phase.
    const int nt = I.nthreads;
    I.whole = (nt == 1) || (nu >= 2 * nt);
    I.m1 = 1;
    I.m2 = 1;
    if (!I.whole) {
        const int want = I.items_per_thread * nt;
        while (I.m1 < 8 && nu * (P1_ITEMS / (I.m1 * 2)) >= want) I.m1 *= 2;
        for (int c : {2, 3, 4, 6, 8, 12})
            if (nu * (P2_ITEMS / c) >= want) I.m2 = c;
    }
    I.i1 = P1_ITEMS / I.m1;
    I.i2 = P2_ITEMS / I.m2;
    const int total = I.whole ? nu : nu * (I.i1 + I.i2);
    I.jobs = jobs;
    I.n = n;
    I.x1.resize((size_t)n);
    I.a_buf.resize((size_t)n * W1_ROWS);
    if (I.p1_cap < nu) {
        I.p1_left.reset(new std::atomic<int>[(size_t)nu]);
        I.p1_cap = nu;
    }
    for (int u = 0; u < nu; ++u) I.p1_left[u].store(I.i1, std::memory_order_relaxed);
    size_t need_zh = 0;
    for (int j = 0; j < n; ++j) if ((jobs[j].flags & 1) && !jobs[j].zh) ++need_zh;
    I.zh_buf.resize(need_zh * W1_COLS);
    size_t zi = 0;
    // whole-unit layout: H z is computed by the worker that runs the unit (keeps this serial setup short)
    const bool lazy_zh = I.whole && !I.use_q;
    for (int j = 0; j < n; ++j) {
        const NcxCpuExpertJob& jb = jobs[j];
        if (!(jb.flags & 1)) { I.x1[(size_t)j] = jb.z; continue; }
        if (jb.zh) { I.x1[(size_t)j] = jb.zh; continue; }
        if (lazy_zh) { I.x1[(size_t)j] = nullptr; continue; }
        // jobs sharing the same z (same token, adjacent in the list) share one transform
        const float* found = nullptr;
        for (int k = std::max(0, j - 16); k < j; ++k)
            if (jobs[k].z == jb.z && (jobs[k].flags & 1)) { found = I.x1[(size_t)k]; break; }
        if (found) { I.x1[(size_t)j] = found; continue; }
        float* d = I.zh_buf.data() + zi * W1_COLS;
        ++zi;
        std::memcpy(d, jb.z, W1_COLS * sizeof(float));
        for (int b = 0; b < W1_COLS; b += 128) I.post(d + b, 2);
        I.x1[(size_t)j] = d;
    }
    if (I.use_q) {
        // quantise each distinct W1 input once
        I.q1idx.resize((size_t)n);
        I.q1.resize((size_t)n * W1_COLS);
        I.q2.resize((size_t)n * W1_ROWS);
        int nq = 0;
        for (int j = 0; j < n; ++j) {
            int found = -1;
            for (int k = std::max(0, j - 16); k < j; ++k)
                if (I.x1[(size_t)k] == I.x1[(size_t)j]) { found = I.q1idx[(size_t)k]; break; }
            if (found < 0) {
                found = nq++;
                const size_t off = (size_t)found * W1_COLS;
                I.q1.quant(I.x1[(size_t)j], W1_COLS, off, I.s3perm);
            }
            I.q1idx[(size_t)j] = found;
        }
    }
    I.open(total);
}

void NcxCpuExpertPool::wait() {
    if (p_->pending) p_->finish();
}

void NcxCpuExpertPool::run(const NcxCpuExpertJob* jobs, int n) {
    submit(jobs, n);
    wait();
}

}  // namespace ncx

#if defined(NCX_CPUX_HAVE_X86)
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx,sse4.2,ssse3")
#elif defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx,sse4.2,ssse3"))), apply_to = function)
#endif
#include "ncx_cpu_expert_avx1.inc"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma clang attribute pop
#endif
#endif

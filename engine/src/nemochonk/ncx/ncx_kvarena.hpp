// ncx_kvarena.hpp - elastic KV cache: virtual address range reserved for the whole context, physical memory mapped as the
// context grows (2 MiB granules, CUDA VMM) and given back when it shrinks (nc-spark lane; NCX_ELASTIC_KV=1).
//
// The DSA layers keep K, V and the indexer key per token (bf16: 512 + 512 + 256 B x 8 layers = 10 KiB per token). A 1M-token
// context is 10 GiB, a 4K one 40 MiB: the arena maps only what the positions in use need, so the footprint follows the
// context in both directions (the shrink happens in reset()). The kernels see one contiguous pointer per tensor.
#pragma once
#if defined(STRATA_USE_HIP)
// AMD HIP VMM implementation of KvArena and PoolArena (hipMemAddressReserve / hipMemCreate / hipMemMap).
// Self-tested via ElasticBuf::supported(dev) so broken runtimes (e.g. Windows WDDM chunk-aliasing builds)
// safely report unavailable and fall back to plain hipMalloc buffers. On Linux KFD (including Navi 10 gfx1010),
// this enables full 256K elastic Q8_0 KV cache + dynamic hot-expert pool trimming/restoration.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "ncx_elastic_hip.hpp"

namespace ncx {

inline size_t hip_vmm_granularity(int dev) {
    // Only allow HIP VMM when explicitly enabled or on non-Windows discrete GPUs where the aliasing self-test passes.
    const char* ek = std::getenv("NCX_ELASTIC_KV");
    const int ek_val = ek ? std::atoi(ek) : -1;
    if (ek_val == 0) return 0;
#if defined(_WIN32)
    if (ek_val < 2) return 0;
#else
    int integrated = 0;
    if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess && integrated && ek_val < 2) return 0;
#endif
    if (!ElasticBuf::supported(dev)) return 0;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    size_t gran = 0;
    if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0) return 0;
    const size_t want = ElasticBuf::chunk_size();
    return (want >= gran && (want % gran) == 0) ? want : gran;
}

class KvArena {
public:
    struct Region {
        uint8_t* va = nullptr;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { hipMemGenericAllocationHandle_t h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    ~KvArena() {
        for (auto& r : regions_) {
            for (auto& c : r.chunks) {
                hipMemUnmap(r.va + c.off, c.size);
                hipMemRelease(c.h);
            }
            if (r.va) hipMemAddressFree(r.va, r.reserved);
        }
        regions_.clear();
    }

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = hip_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    void* add(size_t bytes_per_token) {
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, r.reserved, gran_, nullptr, 0) != hipSuccess) return nullptr;
        r.va = static_cast<uint8_t*>(p);
        regions_.push_back(std::move(r));
        return p;
    }

    bool ensure(size_t tokens) {
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            const size_t add = target - r.mapped;
            hipMemAllocationProp prop{};
            prop.type = hipMemAllocationTypePinned;
            prop.location.type = hipMemLocationTypeDevice;
            prop.location.id = dev_;
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, add, &prop, 0) != hipSuccess) return false;
            if (hipMemMap(r.va + r.mapped, add, 0, h, 0) != hipSuccess) { hipMemRelease(h); return false; }
            hipMemAccessDesc d{};
            d.location = prop.location;
            d.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(r.va + r.mapped, add, &d, 1) != hipSuccess) {
                hipMemUnmap(r.va + r.mapped, add);
                hipMemRelease(h);
                return false;
            }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target;
        }
        return true;
    }

    void shrink(size_t tokens) {
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                hipMemUnmap(r.va + c.off, c.size);
                hipMemRelease(c.h);
                r.mapped = c.off;
            }
        }
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            const size_t target = round_up(std::min(r.reserved, std::max<size_t>(need, r.mapped + step)));
            total += target - r.mapped;
        }
        return total;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return gran_ ? (n + gran_ - 1) / gran_ * gran_ : n; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = hip_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, reserved_, gran_, nullptr, 0) != hipSuccess) { va_ = nullptr; reserved_ = 0; return false; }
        va_ = static_cast<uint8_t*>(p);
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    bool reserve_only(int dev, size_t bytes, size_t chunk_hint) {
        release_all();
        dev_ = dev;
        gran_ = hip_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        void* p = nullptr;
        if (hipMemAddressReserve(&p, reserved_, gran_, nullptr, 0) != hipSuccess) { va_ = nullptr; reserved_ = 0; return false; }
        va_ = static_cast<uint8_t*>(p);
        return true;
    }
    uint8_t* base() const { return va_; }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            hipMemUnmap(va_ + c.off, c.size);
            hipMemRelease(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            hipMemAllocationProp prop{};
            prop.type = hipMemAllocationTypePinned;
            prop.location.type = hipMemLocationTypeDevice;
            prop.location.id = dev_;
            hipMemGenericAllocationHandle_t h = nullptr;
            if (hipMemCreate(&h, add, &prop, 0) != hipSuccess) break;
            if (hipMemMap(va_ + mapped_, add, 0, h, 0) != hipSuccess) { hipMemRelease(h); break; }
            hipMemAccessDesc d{};
            d.location = prop.location;
            d.flags = hipMemAccessFlagsProtReadWrite;
            if (hipMemSetAccess(va_ + mapped_, add, &d, 1) != hipSuccess) {
                hipMemUnmap(va_ + mapped_, add);
                hipMemRelease(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        hipMemAddressFree(va_, reserved_);
        va_ = nullptr;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { hipMemGenericAllocationHandle_t h; size_t off, size; };
    size_t round_up(size_t n) const { return gran_ ? (n + gran_ - 1) / gran_ * gran_ : n; }
    int dev_ = 0;
    uint8_t* va_ = nullptr;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#else
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "nc_elastic.hpp"  // NcVmmApi (driver entry points resolved at run time, no -lcuda)

namespace ncx {

class KvArena {
public:
    struct Region {
        CUdeviceptr va = 0;
        size_t bytes_per_token = 0;
        size_t reserved = 0;
        size_t mapped = 0;
        struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
        std::vector<Chunk> chunks;
    };

    bool init(int dev, size_t max_tokens) {
        dev_ = dev;
        max_tokens_ = max_tokens;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        return gran_ != 0;
    }
    size_t granule() const { return gran_; }

    // reserve VA for one tensor of max_tokens x bytes_per_token; returns the device pointer (nothing mapped yet) or null
    void* add(size_t bytes_per_token) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        Region r;
        r.bytes_per_token = bytes_per_token;
        r.reserved = round_up(max_tokens_ * bytes_per_token);
        if (a.reserve(&r.va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) return nullptr;
        regions_.push_back(r);
        return (void*)r.va;
    }

    // map physical memory so that the first `tokens` rows of every tensor are backed; false when the GPU is out of memory
    bool ensure(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            // grow in steps of one granule (2 MiB) initially so 8-12 GB cards do not over-map 192 MiB at 4K context,
            // then 4 MiB steps once mapped to keep driver calls low at long context
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            size_t target = std::min(r.reserved, std::max<size_t>(need, r.mapped + step));
            target = round_up(target);
            const size_t add = target - r.mapped;
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
            if (a.map(r.va + r.mapped, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); return false; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(r.va + r.mapped, add, &d, 1) != CUDA_SUCCESS) { a.unmap(r.va + r.mapped, add); a.release(h); return false; }
            r.chunks.push_back({h, r.mapped, add});
            r.mapped = target;
        }
        return true;
    }

    // give back every chunk that lies wholly beyond the first `tokens` rows
    void shrink(size_t tokens) {
        const auto& a = strata::nemochonk::NcVmmApi::get();
        for (auto& r : regions_) {
            const size_t keep = round_up(tokens * r.bytes_per_token);
            while (!r.chunks.empty() && r.chunks.back().off >= keep) {
                const auto c = r.chunks.back();
                r.chunks.pop_back();
                a.unmap(r.va + c.off, c.size);
                a.release(c.h);
                r.mapped = c.off;
            }
        }
    }

    size_t mapped_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.mapped;
        return t;
    }
    size_t reserved_bytes() const {
        size_t t = 0;
        for (const auto& r : regions_) t += r.reserved;
        return t;
    }
    // bytes the arena needs for `tokens` tokens (what ensure(tokens) would have mapped)
    size_t bytes_for(size_t tokens) const {
        size_t t = 0;
        for (const auto& r : regions_) t += round_up(tokens * r.bytes_per_token);
        return t;
    }
    // additional bytes ensure(tokens) must map across regions (0 when every region already covers `tokens` rows).
    // Checking per region prevents skipping ensure() when one region overshot due to the 4 MiB growth step while another needs growth.
    size_t bytes_needed(size_t tokens) const {
        size_t total = 0;
        for (const auto& r : regions_) {
            const size_t need = round_up(tokens * r.bytes_per_token);
            if (need <= r.mapped) continue;
            const size_t step = r.mapped == 0 ? gran_ : std::max<size_t>(gran_, (size_t)4 << 20);
            const size_t target = round_up(std::min(r.reserved, std::max<size_t>(need, r.mapped + step)));
            total += target - r.mapped;
        }
        return total;
    }
    size_t tokens_max() const { return max_tokens_; }

private:
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    size_t max_tokens_ = 0, gran_ = 0;
    std::vector<Region> regions_;
};

// Elastic VMM backing for the expert pool: reserves one contiguous VA range and maps physical
// VRAM in chunk_gran (default 16 MiB) steps so tail hot slots can be unmapped to feed elastic KV
// growth at 128K-512K-1M context without OOM, then re-mapped on reset().
class PoolArena {
public:
    ~PoolArena() { release_all(); }
    bool init(int dev, size_t bytes, size_t chunk_hint = 16ull << 20) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        if (grow_to(reserved_) < bytes) { release_all(); return false; }
        return true;
    }
    // reserve the addresses only: grow_to() maps memory as the caller needs it
    bool reserve_only(int dev, size_t bytes, size_t chunk_hint) {
        release_all();
        dev_ = dev;
        gran_ = (size_t)strata::nemochonk::nc_vmm_granularity(dev);
        if (gran_ == 0 || bytes == 0) return false;
        chunk_ = round_up(std::max(gran_, chunk_hint));
        reserved_ = round_up(bytes);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        if (a.reserve(&va_, reserved_, gran_, 0, 0) != CUDA_SUCCESS) { va_ = 0; reserved_ = 0; return false; }
        return true;
    }
    uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
    size_t mapped_bytes() const { return mapped_; }
    size_t reserved_bytes() const { return reserved_; }
    size_t granule() const { return gran_; }

    size_t trim_to(size_t keep_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t keep = round_up(keep_bytes);
        size_t freed = 0;
        while (!chunks_.empty() && chunks_.back().off >= keep) {
            const Chunk c = chunks_.back();
            chunks_.pop_back();
            a.unmap(va_ + c.off, c.size);
            a.release(c.h);
            mapped_ = c.off;
            freed += c.size;
        }
        return freed;
    }

    size_t grow_to(size_t target_bytes) {
        if (!va_) return 0;
        const auto& a = strata::nemochonk::NcVmmApi::get();
        const size_t target = std::min(reserved_, round_up(target_bytes));
        while (mapped_ < target) {
            const size_t add = std::min(chunk_, target - mapped_);
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = dev_;
            CUmemGenericAllocationHandle h;
            if (a.create(&h, add, &prop, 0) != CUDA_SUCCESS) break;
            if (a.map(va_ + mapped_, add, 0, h, 0) != CUDA_SUCCESS) { a.release(h); break; }
            CUmemAccessDesc d{};
            d.location = prop.location;
            d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if (a.access(va_ + mapped_, add, &d, 1) != CUDA_SUCCESS) {
                a.unmap(va_ + mapped_, add);
                a.release(h);
                break;
            }
            chunks_.push_back({h, mapped_, add});
            mapped_ += add;
        }
        return mapped_;
    }

    void release_all() {
        if (!va_) return;
        trim_to(0);
        const auto& a = strata::nemochonk::NcVmmApi::get();
        a.free_va(va_, reserved_);
        va_ = 0;
        reserved_ = 0;
        mapped_ = 0;
    }

private:
    struct Chunk { CUmemGenericAllocationHandle h; size_t off, size; };
    size_t round_up(size_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    int dev_ = 0;
    CUdeviceptr va_ = 0;
    size_t gran_ = 0, chunk_ = 0, reserved_ = 0, mapped_ = 0;
    std::vector<Chunk> chunks_;
};

}  // namespace ncx
#endif  // STRATA_USE_HIP

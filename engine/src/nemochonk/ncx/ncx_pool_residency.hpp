#pragma once
// engine/src/nemochonk/ncx/ncx_pool_residency.hpp
// Shared elastic hot-pool residency invariants for ncx_main.cu, ncx_c2_step.inc, and nc_unit_test.cpp.
// Ensures that shrinking tier.nhot_active and unmapping tail VMM chunks in PoolArena can never leave
// tier.res, c2_land(), c2_places(), or run_moe_pool() referencing an unmapped hot slot (>= nhot_active).

#include <cstddef>
#include <vector>

namespace ncx {

inline bool hot_slot_live(int slot, int nhot_active) {
    return slot >= 0 && slot < nhot_active;
}

// Safely land a completed async C2 promotion (g -> s) without ever resurrecting a trimmed/unmapped hot slot.
// Returns true if the expert is now live in slot s, false if s was trimmed or reassigned.
inline bool land_c2_promo_slot(int g, int s, int nhot_active, std::vector<int>& res, const std::vector<int>& slot_g) {
    if (g < 0 || static_cast<size_t>(g) >= res.size()) return false;
    if (hot_slot_live(s, nhot_active) && static_cast<size_t>(s) < slot_g.size() && slot_g[static_cast<size_t>(s)] == g) {
        res[static_cast<size_t>(g)] = s;
        return true;
    }
    if (res[static_cast<size_t>(g)] == s) {
        res[static_cast<size_t>(g)] = -1;
    }
    return false;
}

// Clear any hot-slot residency pointing into the trimmed range [nhot_active, nhot) and mark affected layers dirty.
// Scratch slots (>= nhot) are outside the trimmed hot range and untouched.
inline int sanitize_trimmed_hot_res(int nhot_active, int nhot, std::vector<int>& res, std::vector<char>& tab_dirty, int nexp) {
    int cleared = 0;
    for (size_t g = 0; g < res.size(); ++g) {
        const int r = res[g];
        if (r >= nhot_active && r < nhot) {
            res[g] = -1;
            const size_t sl = (nexp > 0) ? (g / static_cast<size_t>(nexp)) : 0;
            if (sl < tab_dirty.size()) tab_dirty[sl] = 1;
            ++cleared;
        }
    }
    return cleared;
}

}  // namespace ncx

// ncx_c2_gdp_former.cu - see ncx_c2_gdp_former.hpp.  Same launches as launch_gdp_prefill_fused_impl.
// In a program without ncx_kernels.cu, which holds the same kernels.
#include "ncx_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ncx_gdp_prefill.cuh"

#include "ncx_c2_gdp_former.hpp"

namespace former {
using namespace ncx::gdppp;

bool reserve(int T) { return reserve_gdp_halo(T); }

void launch_conv(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv, const __nv_bfloat16* conv_w, int T, cudaStream_t st) {
    const int n_tiles = gdp_halo_tiles(T);
    __nv_bfloat16* halo = gdp_halo_use_small(T) ? g_gdp_halo_small[0] : g_gdp_halo[0];
    k_gdp_save_halos<<<(QKV_C + 255) / 256, 256, 0, st>>>(d_fused, T, n_tiles, q_conv, k_conv, v_conv, halo);
    k_gdp_conv1d_silu_tiled_inplace<<<dim3((QKV_C + 127) / 128, n_tiles), 128, 0, st>>>(d_fused, conv_w, halo, T);
}

void launch(int mode, __nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv, const __nv_bfloat16* conv_w,
            const float* A_log, const float* dt_bias, float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
            void* wy_ws, size_t wy_ws_bytes, int T, int H, float lb, float eps, cudaStream_t st) {
    launch_conv(d_fused, q_conv, k_conv, v_conv, conv_w, T, st);
    const size_t per_ch_all_h = (size_t)H * WY_CHUNK_BYTES;
    const int max_sub_ch = wy_ws ? (int)(wy_ws_bytes / per_ch_all_h) : 0;
    if (mode == 0 && T >= 32 && max_sub_ch >= 4) {
        const int n_chunks = (T + 15) / 16;
        for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
            const int sc = std::min(max_sub_ch, n_chunks - ch0);
            k_gdp_wy_prep_c16<<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, reinterpret_cast<uint8_t*>(wy_ws), ch0 * 16, T, H, lb);
            k_gdp_wy_scan_c16<<<dim3(H, 8), 128, 0, st>>>(reinterpret_cast<const uint8_t*>(wy_ws), ssm, d_o, ch0 * 16, T, sc, H);
        }
    } else if (mode == 0 || mode == 3) {
        k_gdp_scan_tc<<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, lb);
    } else if (mode == 1) {
        k_gdp_scan_strided<<<dim3(H, 32), 32, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, lb);
    } else {
        k_gdp_scan_prompt<<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, lb);
    }
    k_gdp_onorm_gated_strided<<<(T * H + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, T * H, H, eps);
}
}  // namespace former

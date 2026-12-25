// ncx_c2_gdp_former.hpp - the former reading path of the GDP layers (ncx_gdp_prefill.cuh, untouched), with the scan chosen by the caller
// instead of NCX_GDP_SCAN.  For ncx_c2_gdp_pp_test only, never linked into the engine.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace former {
// mode: 0 WY factors in BF16, 1 sequential FP32, 2 slices of 8 in FP32, 3 slices of 8 on TF32 cores.  Halo buffers: reserve(T) once
bool reserve(int T);
void launch(int mode, __nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv, const __nv_bfloat16* conv_w,
            const float* A_log, const float* dt_bias, float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
            void* wy_ws, size_t wy_ws_bytes, int T, int H, float decay_lower_bound, float eps, cudaStream_t st);
// halos + conv alone, in place
void launch_conv(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv, const __nv_bfloat16* conv_w, int T, cudaStream_t st);
}  // namespace former

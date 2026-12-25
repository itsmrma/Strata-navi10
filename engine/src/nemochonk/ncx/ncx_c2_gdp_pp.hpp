// ncx_c2_gdp_pp.hpp - the recurrent (GDP) layers of Contour C2-Lite while it reads, for the NVIDIA cards of compute capability 9.0
// and later.  Causal conv1d and SiLU, recurrence, gated norm: one launch per layer, no workspace.  Kernel in ncx_c2_gdp_pp.cu,
// checks and timings in ncx_c2_gdp_pp_test.cu.  NCX_C2_GDP=0 gives the former path back: launch_gdp_prefill_fused, ncx_gdp_prefill.cuh.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ncx::c2 {

// NCX_C2_GDP=0 gives the former path back (the caller tests it, see run_gdp)
bool gdp_pp_on();

// Same tensors as ncx::launch_gdp_prefill_fused, any T >= 1:
//   d_fused [T][18528]           projections of the layer, before the conv: q, k, v, gate, decay, beta (only read)
//   q_conv, k_conv, v_conv       the last three inputs of each channel [C][3], oldest first (read, then updated)
//   conv_w [16896][4], A_log [H], dt_bias [H], o_norm_w [H][64]
//   ssm [H][64][128]             state (read, then updated)
//   d_onorm [T][H][64]           normed and gated output
void launch_gdp_prefill(const __nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                        const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias, float* ssm,
                        const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_onorm, int T, int H, float decay_lower_bound, float eps,
                        cudaStream_t st);

}  // namespace ncx::c2

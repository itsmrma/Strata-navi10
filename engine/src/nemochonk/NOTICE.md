# NemoChonk engine: third-party notices

## alesha-pro (MIT)

The sm_86 work of the fork branch `mistral5-nano-sm86` (https://github.com/alesha-pro/Strata/tree/mistral5-nano-sm86, commit
347f7427e6 "Add sm_86 CUDA rewrite for Mistral 5 Nano 95B-A7B (1x to 4x RTX 3090)", Copyright (c) 2026 alesha-pro) showed which
techniques fit the Ampere class. `ncx/ncx_sm86_experts.cuh` uses their MXFP4 decode idea (a PRMT lookup that turns four E2M1
nibbles into four packed int8 values for dp4a, `nc_mxfp4_decode_sm86.cuh`) and their int8-activation dp4a expert scheme; the
constants were re-derived and are checked against the float kernels (`ncx kbench`). No source file of the fork is copied. The
fork's hot-expert profile, live-cache swap budget and split-early CPU policies (its `SM86_OFFLOAD.md`) were studied but are not used:
the ncx pool seeds from the pack's STRP prior, admits by LRU and has its own copy overlap and CPU experts.

## Basalt (MIT)

The prefill design of `ncx/ncx_expert_bw_big.inc` (one expert-grouped block-scaled FP8 GEMM tile per CTA over many rows of an expert, in place of one tile per 16 rows) follows the public design of Basalt v0.9.0 (https://github.com/jesdga95/basalt, `src/prefill/moe_mxfp8.cu`). No Basalt file is copied; the kernel is written for this pack layout and checked against the ggml gates (`tools/check_no_ggml.py`, `tools/check_no_mmq.py`, `tools/ggml_similarity.py`). Basalt is itself a fork of Strata. Its licence:

    MIT License
    
    Copyright (c) 2026 Jesús Gulfo
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## llama.cpp (MIT)

The Contour C2-Lite work (`ncx/ncx_c2_*`, `ncx/ncx_cpu_expert_c2.*`, and the GGUF formats IQ1_S, Q2_K, Q5_K and Q6_K in the other files
of `ncx/`) was written with the sources of llama.cpp (https://github.com/ggml-org/llama.cpp, release b13665) read as documentation of three
things: the layout of the tensors in a GGUF file, the graph of the model, and how activations are rounded before a product. All of it is
written again for this engine, no source file is copied; the same tools check it. The codebooks of IQ1_S are those Strata already had in
`engine/include/strata/quant/strata-quant-common.h`, which carries the notice of ggml. The processor kernels add in the same order as the
`vec_dot` functions of ggml on purpose, so that the results can be compared bit for bit.

The released binaries of llama.cpp are the reference of the checks. `ncx_c2_test` loads `ggml-base` and `ggml-cpu-haswell`,
`c2-lite/verify/llama_logits.py` loads `llama.dll` and the `ggml` libraries next to it, all at run time, and both declare the few structures
they need for the calls. The engine itself neither links nor loads any of them, and none is distributed here.

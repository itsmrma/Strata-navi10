// ncx_c2_step.inc - one written token of a pooled GGUF model as a list of replayed CUDA graphs. Included by ncx_main.cu, kernels in ncx_c2_step.cu.
//
// The token is cut where the host has something to say, once per MoE layer:
//   graph m   end of MoE layer m-1 (sum of its ten experts, projection, residual write), the layers without experts in between, then MoE layer m: router, latent, publication to the
//             host, the experts the card holds, mixer, shared expert
//   host      waits for the publication of layer m, computes the absent experts on the CPU, writes where each of the ten results is, launches graph m+1
//   last      end of the last MoE layer, dense layers, final norm, LM head
// While the CPU works on the absent experts of layer m the card runs the experts it holds, the mixer and the shared expert of the same layer.
//
// A window (record_hist, 2 to 8 rows) is one token to write followed by proposed ones: same graphs with more rows, one list of graphs per number of rows. The mixers with a state only read
// it (launch_gdp_verify_ro); the caller then keeps the rows it accepts with launch_gdp_commit and sets pos.
//
// Residency: the expert table of the card changes only at the start of a token (the first kernel applies the list of changes), so the host knows for the whole token what each layer finds
// on the card. Promotions are chosen at the end of a token, copied on the copy stream into the slot of an expert this token did not use, and enter the table when their copy is done.
//
//   NCX_C2_STEP=0     the former path (one launch per kernel)
//   NCX_C2_BUDGET=n   promotions per token (default 8; NCX_PROMO_BUDGET=0 stops them on both paths)
//   NCX_C2_TIME=1     where the time of a token goes, every 256 tokens or 64 windows; 2: the time of each graph alone on the card (slows the tokens down)
struct Engine::C2Step {
    ncx::c2::In* in = nullptr;
    ncx::c2::Src* src = nullptr;
    ncx::c2::Pub* pub = nullptr;
    float* y = nullptr;                       // [ROWS * TOPK, LAT] results of the CPU
    ncx::c2::In* d_in = nullptr;              // the same memory as the card sees it
    ncx::c2::Src* d_src = nullptr;
    ncx::c2::Pub* d_pub = nullptr;
    float* d_y = nullptr;
    ncx::c2::Dev* dev = nullptr;
    ncx::c2::ExpertWork xw;                   // empty with NCX_C2_XW=0: the former expert kernels
    std::vector<int> moe;                     // layers with experts, in order
    std::vector<cudaGraphExec_t> graphs[ncx::c2::ROWS + 1][2];  // [rows][1]: the attention reads the DSA_TOPK best rows (context longer than that), [0]: every row
    bool seen[ncx::c2::ROWS + 1] = {};        // a window of that many rows has been through the former path
    int rows = 0;                             // rows of d_logits filled by the last graph
    uint32_t seq = 0;
    // residency
    std::vector<char> on;                     // per expert: in the table of the card for the token being written
    std::vector<char> busy;                   // per slot: a copy is on its way into it
    std::vector<char> inflight;               // per expert: it is being copied into a slot
    std::vector<int> changed;                 // experts whose table entry must be sent with the next token
    struct Batch { cudaEvent_t ev; std::vector<std::pair<int, int>> mv; };  // (expert, slot)
    std::deque<Batch> batches;
    std::vector<cudaEvent_t> ev_free;
    std::vector<int> missed;                  // absent experts of this token
    bool synced = false;                      // `on` and the table of the card agree with tier.res
    int budget = 8;
    ncx::NcxCpuExpertJob jobs[ncx::c2::ROWS * TOPK];
    // NCX_C2_TIME
    bool timing = false, slices = false;
    std::vector<double> s_pre, s_post;        // per graph: up to its publication, after it
    struct Times { double begin = 0, ids = 0, cpu = 0, launch = 0, end = 0; long n = 0, wait = 0, jobs = 0; } t[ncx::c2::ROWS + 1];  // by number of rows
};

bool Engine::c2_ready(int M) {
    static const bool wanted = !std::getenv("NCX_C2_STEP") || std::atoi(std::getenv("NCX_C2_STEP")) != 0;
    if (!wanted || !pack.is_gguf || tier.full || tier.direct_pin || peer || !cpool || !cpu_experts_on || !early_on || !d_tab_all || !stc || tier.nhot_active <= 0) return false;
    if (pp_on || img_active || prof || record_hist != (M > 1) || route_trace || tap_cb || sub_cb || !taps_dir.empty()) return false;
    if (M < 1 || M > ncx::c2::ROWS || M > Tmax || M > logit_rows || idx_scores_elems < (size_t)M * (((size_t)max_ctx + 3) & ~(size_t)3)) return false;
    if ((kv_type != NcKvType::BF16 && kv_type != NcKvType::Q8_0) || (emb_row_bytes & 15) || (size_t)M * emb_row_bytes > (size_t)ncx::c2::EMB_MAX || split_slots_cap < (size_t)M * 32 || !d_split_o || !d_split_ml || !d_idx_scores)
        return false;
    if (M > 1 && !(pos + 1 > DSA_TOPK || pos + M <= DSA_TOPK)) return false;  // every row of a window reads the cache in the same way
    if (c2) {
        if (c2->seen[M]) return true;
        c2->seen[M] = true;
        return false;
    }
    // the first token of the program goes through the former path: it makes the buffers the kernels allocate on first use
    auto* c = new C2Step;
    for (size_t i = 0; i < L.size(); ++i) if (L[i].ffn == 2) c->moe.push_back((int)i);
    const size_t nm = c->moe.size();
    auto host = [&](auto*& h, auto*& d, size_t n) {
        void* p = nullptr;
        CK(cudaHostAlloc(&p, n * sizeof(*h), cudaHostAllocMapped));
        std::memset(p, 0, n * sizeof(*h));
        h = reinterpret_cast<std::remove_reference_t<decltype(h)>>(p);
        CK(cudaHostGetDevicePointer(&p, p, 0));
        d = reinterpret_cast<std::remove_reference_t<decltype(d)>>(p);
    };
    host(c->in, c->d_in, 1);
    host(c->src, c->d_src, nm);
    host(c->pub, c->d_pub, nm);
    host(c->y, c->d_y, (size_t)ncx::c2::ROWS * TOPK * LAT);
    CK(cudaMalloc(&c->dev, ncx::c2::ROWS * sizeof(ncx::c2::Dev)));
    if (ncx::c2::experts_on()) ncx::c2::experts_init(c->xw);
    c->on.assign(tier.res.size(), 0);
    c->busy.assign((size_t)tier.nslots, 0);
    c->inflight.assign(tier.res.size(), 0);
    if (const char* v = std::getenv("NCX_C2_BUDGET")) c->budget = std::max(0, std::atoi(v));
    if (!async_promo || promo_budget <= 0) c->budget = 0;
    c->timing = std::getenv("NCX_C2_TIME") && std::atoi(std::getenv("NCX_C2_TIME")) != 0;
    c->slices = c->timing && std::atoi(std::getenv("NCX_C2_TIME")) == 2;
    c->s_pre.assign(nm + 1, 0.0);
    c->s_post.assign(nm + 1, 0.0);
    c->seen[M] = true;
    c2 = c;
    return false;
}

int Engine::c2_rows() const { return c2 ? c2->rows : 0; }

// ---------------------------------------------------------------------------------------------- the graphs
void Engine::c2_mixer(Layer& l, bool sel, int M) {
    nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, M, H, R, EPS, st, pack.is_gguf, nullptr);
    if (l.mixer == 1) {
        run_gdp(l, M, true);
        qlin_write(l.gdp.wo, d_gdp_onorm, M, false, l.a_write, l.a_ret, d_mixer, nullptr);
        return;
    }
    Dsa& d = l.dsa;
    const ncx::c2::Dev* dev = c2->dev;
    dsa_in(d, M);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, M, IDX_HD, DSA_EPS, st);
    ncx::c2::launch_dsa_append(d_dsa_k, d_dsa_v, d_idx_kn, d.kc, d.vc, d.ikc, dev, M, kv_type, st);
    if (sel) {
        const size_t stride = ((size_t)max_ctx + 3) & ~(size_t)3;
        bf16_linear(d_normed, d.idx_wp, d_idx_w, M, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, M, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, M, IDX_HEADS * IDX_HD, H);
        ncx::c2::launch_dsa_scores(d_idx_q, d_idx_w, d.ikc, d_idx_scores, stride, dev, IDX_HEADS, M, st);
        ncx::c2::launch_dsa_topk(d_idx_scores, stride, d_idx_topk, dev, DSA_TOPK, M, st);
    }
    ncx::c2::launch_dsa_attention(d_dsa_q, d.kc, d.vc, sel ? d_idx_topk : nullptr, DSA_TOPK, d_dsa_o, d_split_o, d_split_ml, dev, M, kv_type, st);
    qlin_write(d.wo, d_dsa_o, M, false, l.a_write, l.a_ret, d_mixer, nullptr);
}

// The kernels of graph m for M rows, launched on st (captured by the caller). Same kernels and same order of the arithmetic as forward() with that many rows.
void Engine::c2_slice(int m, bool sel, int M) {
    C2Step& c = *c2;
    const int nm = (int)c.moe.size();
    if (m == 0) {
        const bool raw = embed_t->code == ncx::C_BF16;
        ncx::c2::launch_begin(c.d_in, c.dev, raw ? (uint8_t*)d_emb : d_emb_raw, d_tab_all, M, st);
        if (!raw) ncx::launch_decode_bf16(embed_t->code, d_emb_raw, M, H, embed_t->fwht, d_e8p, d_emb, st);
        nc_embed_to_wide_streams(d_emb, d_streams, M, H, R, st);
    } else {
        Layer& p = L[(size_t)c.moe[(size_t)m - 1]];
        ncx::c2::launch_sum(c.d_src + (m - 1), xs.y, c.d_y, d_topk_wts, d_zroute, M, st);
        nc_rmsnorm_bf16(d_zroute, p.latent_norm, d_znorm, M, LAT, EPS, st);
        qlin_write(p.up, d_znorm, M, false, p.f_write, p.f_ret, d_routed_out, d_shared_out);
    }
    const int from = m ? c.moe[(size_t)m - 1] + 1 : 0, to = m < nm ? c.moe[(size_t)m] : (int)L.size();
    for (int i = from; i < to; ++i) {
        Layer& l = L[(size_t)i];
        if (l.mixer) c2_mixer(l, sel, M);
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, M, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, M, d_dense_inter);
            const bool fuse = !l.d_w2.bf;
            if (!fuse) nc_clamped_relu2_inplace(d_dense_inter, (int64_t)M * 12288, CLAMP, st);
            qlin_write(l.d_w2, d_dense_inter, M, fuse, l.f_write, l.f_ret, d_ffn_out, nullptr);
        }
    }
    if (m == nm) {
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, M, H, R, EPS, st, pack.is_gguf, nullptr);
        qlin_f32(lm_head, d_final_h, M, d_logits);
        return;
    }
    Layer& l = L[(size_t)c.moe[(size_t)m]];
    nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, M, H, R, EPS, st, pack.is_gguf, nullptr);
    bf16_linear(d_shortcut, l.gate, d_router, M, NEXP, H);
    nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, M, NEXP, TOPK, ROUTED_SCALE, true, st);
    bf16_linear(d_shortcut, l.down, d_latent, M, LAT, H);
    ncx::c2::launch_publish(d_topk_ids, d_latent, c.dev, c.d_pub + m, M, st);
    const size_t g0 = (size_t)l.moe_slot * NEXP;  // a GGUF tensor has one format: that of its first expert
    if (c.xw.a && ncx::c2::experts_supported(h_tab_meta[g0].c1, h_tab_meta[g0].c2)) {
        ncx::c2::launch_experts(d_tab_all + g0, d_topk_ids, d_latent, M, TOPK, h_tab_meta[g0].c1, h_tab_meta[g0].c2, CLAMP, true, c.xw, xs.y, st);
    } else {
#if defined(STRATA_USE_HIP)
        if (pack.is_gguf) ncx::set_gguf_iq_layer_codes(h_tab_meta[g0].c1, h_tab_meta[g0].c2);
#endif
        ncx::launch_expert_prep(d_latent, M, xs, st);
        ncx::set_expert_rows(M);
        ncx::launch_expert_pairs(d_tab_all + g0, d_topk_ids, nullptr, M * TOPK, TOPK, CLAMP, d_e8p, xs, st);
    }
    if (l.mixer) c2_mixer(l, sel, M);
    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, M, H, R, EPS, st, pack.is_gguf, nullptr);
    qlin(l.sh_w1, d_ffn_in, M, d_shared_inter);
    qlin_act(l.sh_w2, d_shared_inter, M, d_shared_out);
}

void Engine::c2_capture(bool sel, int M) {
    C2Step& c = *c2;
    const double t0 = now_s();
    size_t nodes = 0, free0 = 0, free1 = 0, tot = 0;
    ncx_mem_info(&free0, &tot);
    auto& gs = c.graphs[M][sel];
    CK(cudaStreamSynchronize(st));
    for (int m = 0; m <= (int)c.moe.size(); ++m) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        size_t n = 0;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        c2_slice(m, sel, M);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGetLastError());  // a launch the card refuses says so only here
        CK(cudaGraphGetNodes(gr, nullptr, &n));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphDestroy(gr));
        gs.push_back(ge);
        nodes += n;
    }
    ncx_mem_info(&free1, &tot);
    std::fprintf(stderr, "[c2] %s run as %zu graphs, %zu kernels (%s), captured in %.0f ms, %.1f MiB of VRAM\n", M == 1 ? "written tokens" : ("windows of " + std::to_string(M) + " tokens").c_str(), gs.size(), nodes,
                 sel ? "attention on the best rows" : "attention on every row", 1e3 * (now_s() - t0), ((double)free0 - (double)free1) / 1048576.0);
}

// the graphs of a context longer than DSA_TOPK, for 1 to top rows, before they are needed (capturing runs nothing)
void Engine::c2_capture_long(int top) {
    if (!c2 || max_ctx <= DSA_TOPK) return;
    for (int M = 1; M <= top; ++M) {
        if (!c2->seen[M] || !c2->graphs[M][1].empty()) continue;
        record_hist = M > 1;
        c2_capture(true, M);
    }
    record_hist = false;
}

// ---------------------------------------------------------------------------------------------- residency
// the promotions whose copy is done become usable
void Engine::c2_land(bool all) {
    C2Step& c = *c2;
    while (!c.batches.empty()) {
        C2Step::Batch& b = c.batches.front();
        if (all) CK(cudaEventSynchronize(b.ev));
        else {
            const cudaError_t q = cudaEventQuery(b.ev);
            if (q == cudaErrorNotReady) return;
            CK(q);
        }
        for (auto& [g, s] : b.mv) {
            c.busy[(size_t)s] = 0;
            c.inflight[(size_t)g] = 0;
            ncx::land_c2_promo_slot(g, s, tier.nhot_active, tier.res, tier.slot_g);
            c.changed.push_back(g);
        }
        c.ev_free.push_back(b.ev);
        c.batches.pop_front();
    }
}

// before anything else than c2_forward uses or moves the experts: nothing in flight, the layers it changed marked for the per-layer table copies of the former path
void Engine::c2_settle() {
    if (!c2) return;
    c2_logits = false;
    c2_land(true);
    for (int g : c2->changed) tab_dirty[(size_t)(g / NEXP)] = 1;
    c2->changed.clear();
    c2->synced = false;
}

void Engine::c2_places() {
    C2Step& c = *c2;
    if (!c.synced) {
        // the former path enters an expert in tier.res as soon as its copy is queued: the table may only name it once the copy is done
        CK(cudaStreamSynchronize(stc));
        std::fill(promo_pending.begin(), promo_pending.end(), 0);
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl) tab_flush((int)sl);
        for (size_t g = 0; g < c.on.size(); ++g) c.on[g] = tier.res[g] >= 0 && tier.res[g] < tier.nhot_active;
        c.busy.assign((size_t)tier.nslots, 0);
        c.inflight.assign(tier.res.size(), 0);
        c.synced = true;
    }
    c2_land(false);
    int n = 0;
    std::sort(c.changed.begin(), c.changed.end());
    c.changed.erase(std::unique(c.changed.begin(), c.changed.end()), c.changed.end());
    if (c.changed.size() > (size_t)ncx::c2::DELTAS) { std::fprintf(stderr, "[c2] too many expert moves in one token\n"); std::exit(7); }
    for (int g : c.changed) {
        const int r = tier.res[(size_t)g];
        const bool live = ncx::hot_slot_live(r, tier.nhot_active);
        c.on[(size_t)g] = live;
        c.in->delta[n++] = ncx::c2::Delta{g, 0, live ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr};
    }
    c.in->n_delta = n;
    c.changed.clear();
}

// After the last expert of a token: the most used of the absent experts replace the least used of the same size, when they are used clearly more (admit_margin).
void Engine::c2_promote(uint64_t clock0) {
    C2Step& c = *c2;
    if (c.budget <= 0 || c.missed.empty() || c.batches.size() >= 4) return;
    const C2Use* const u = use;
    auto worth = [&](int g) { return u ? c2_score(g) : tier.heat[(size_t)g]; };
    auto uses = [&](int g) { return u ? (float)(u->fast[(size_t)g] / u->wf[(size_t)(g / NEXP)]) : tier.heat[(size_t)g]; };
    auto density = [&](int g) { return worth(g) / (float)pack.experts[(size_t)g].bytes; };
    auto& cand = c.missed;
    cand.erase(std::remove_if(cand.begin(), cand.end(), [&](int g) { return uses(g) < 1.5f || c.inflight[(size_t)g] || tier.res[(size_t)g] >= 0; }), cand.end());  // absent for this token, yet already on its way
    const size_t k = std::min<size_t>(cand.size(), (size_t)c.budget);
    std::partial_sort(cand.begin(), cand.begin() + (std::ptrdiff_t)k, cand.end(), [&](int a, int b) { return density(a) > density(b); });
    C2Step::Batch b{};
    for (size_t i = 0; i < k; ++i) {
        const int g = cand[i];
        const uint32_t need = pack.experts[(size_t)g].bytes;
        int best = -1;
        float hb = 1e30f;
        uint64_t lb = ~0ull;
        for (int s = 0; s < tier.nhot_active; ++s) {
            if (tier.slot_cap[(size_t)s] != need || c.busy[(size_t)s] || tier.last[(size_t)s] >= clock0) continue;  // read by a kernel of this token
            const int gv = tier.slot_g[(size_t)s];
            const float h = gv < 0 ? -1.f : worth(gv);
            if (h < hb || (h == hb && tier.last[(size_t)s] < lb)) { hb = h; lb = tier.last[(size_t)s]; best = s; }
        }
        if (best < 0 || worth(g) <= hb * admit_margin) continue;
        const int gv = tier.slot_g[(size_t)best];
        if (gv >= 0) { tier.res[(size_t)gv] = -1; c.changed.push_back(gv); }
        fetch_expert(g, best, stc);
        if (warmer) {
            if (gv >= 0 && homeless(gv)) warmer->push(gv, true);
            if (in_file_ram(g) && source_home(g) == HOME_PACK) { tier.file_ready[(size_t)g] = 0; warmer->push(g, false); }
        }
        tier.slot_g[(size_t)best] = g;
        tier.last[(size_t)best] = tier.clock++;
        c.busy[(size_t)best] = 1;
        c.inflight[(size_t)g] = 1;
        b.mv.push_back({g, best});
    }
    if (b.mv.empty()) return;
    if (c.ev_free.empty()) { CK(cudaEventCreateWithFlags(&b.ev, cudaEventDisableTiming)); }
    else { b.ev = c.ev_free.back(); c.ev_free.pop_back(); }
    CK(cudaEventRecord(b.ev, stc));
    const cudaError_t q = cudaStreamQuery(stc);  // Windows: hands the copies to the card now
    if (q != cudaErrorNotReady) CK(q);
    c.batches.push_back(std::move(b));
}

// ---------------------------------------------------------------------------------------------- one token
void Engine::c2_wait(const volatile uint32_t* flag, uint32_t seq) {
    for (uint32_t n = 1; *flag != seq; ++n) {
        _mm_pause();
        if (n & 0x3FFFF) continue;
        const cudaError_t e = cudaStreamQuery(st);
        if (e == cudaErrorNotReady) continue;
        if (e == cudaSuccess && *flag == seq) break;
        std::fprintf(stderr, "CUDA error while waiting for a layer: %s\n", e == cudaSuccess ? "the card finished without publishing it" : cudaGetErrorString(e));
        std::exit(5);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

void Engine::c2_forward(const int* ids, int M) {
    C2Step& c = *c2;
    if (pos + M > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits\n", M, pos); std::exit(4); }
    const double t0 = c.timing ? now_s() : 0;
    if (kv_elastic && kv_arena.bytes_needed((size_t)(pos + M)) > 0) {
        c2_settle();
        if (!ensure_kv_for(pos + M)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M); std::exit(5); }
    }
    ++promo_gen;
    const bool sel = pos + 1 > DSA_TOPK;
    auto& gs = c.graphs[M][sel];
    if (gs.empty()) c2_capture(sel, M);
    c2_places();
    const uint32_t seq = ++c.seq;
    c.in->pos = pos;
    c.in->seq = seq;
    c.in->emb_bytes = (int32_t)(emb_row_bytes * (size_t)M);
    for (int r = 0; r < M; ++r) std::memcpy(c.in->emb + (size_t)r * emb_row_bytes, emb_table + (size_t)ids[r] * emb_row_bytes, emb_row_bytes);
    if ((heat_rows += M) >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
    c.missed.clear();
    C2Use* const u = c2_use();
    const uint64_t clock0 = tier.clock;
    const int nm = (int)c.moe.size(), np = M * TOPK;
    C2Step::Times& tt = c.t[M];
    double ta = c.timing ? now_s() : 0;
    tt.begin += ta - t0;
    for (int m = 0; m < nm; ++m) {
        _mm_sfence();
        CK(cudaGraphLaunch(gs[(size_t)m], st));
        (void)cudaStreamQuery(st);  // Windows: hands the work to the card now
        const double tb = c.timing ? now_s() : 0;
        const ncx::c2::Pub& pub = c.pub[m];
        c2_wait(&pub.flag, seq);
        const double tc = c.timing ? now_s() : 0;
        if (c.slices) { CK(cudaStreamSynchronize(st)); c.s_pre[(size_t)m] += tc - ta; c.s_post[(size_t)m] += now_s() - tc; }
        const int slot = L[(size_t)c.moe[(size_t)m]].moe_slot, base_g = slot * NEXP;
        float wf = 0, ws = 0;
        int32_t* row = c.src[m].row;
        int nj = 0;
        const size_t first_missed = c.missed.size();
        for (int p = 0; p < np; ++p) {
            const int g = base_g + pub.ids[p];
            if (u) {
                if (p % TOPK == 0) { c2_use_step(slot); wf = (float)u->wf[(size_t)slot]; ws = (float)u->ws[(size_t)slot]; }
                u->fast[(size_t)g] += wf;
                u->slow[(size_t)g] += ws;
            }
            tier.heat[(size_t)g] += 1.0f;
            if (c.on[(size_t)g]) {
                row[p] = -1;
                tier.last[(size_t)tier.res[(size_t)g]] = tier.clock++;
                ++tier.hits;
                continue;
            }
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            if (home == HOME_PACK && !in_file_ram(g)) {
                ++tier.ssd_reads;
                ncx_prefetch_mmap(pack.map + x.off, x.w1_raw_bytes);
                ncx_prefetch_mmap(pack.map + x.w2_file_off, x.w2_raw_bytes);
                if (!tier.file_ready.empty()) tier.file_ready[(size_t)g] = 1;
            }
            ncx::NcxCpuExpertJob& j = c.jobs[nj];
            j.slab = home == HOME_PINNED ? tier.h_pin + tier.pin_off[(size_t)g] : home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g] : pack.map + x.off;
            j.w2_ptr = home == HOME_PACK ? pack.map + x.w2_file_off : nullptr;
            j.w2off = h_tab_meta[(size_t)g].w2off;
            j.c1 = h_tab_meta[(size_t)g].c1;
            j.c2 = h_tab_meta[(size_t)g].c2;
            j.flags = h_tab_meta[(size_t)g].flags;
            j.z = pub.z + (size_t)(p / TOPK) * LAT;
            j.zh = nullptr;
            j.y = c.y + (size_t)nj * LAT;
            row[p] = nj++;
            if (M == 1 || std::find(c.missed.begin() + (std::ptrdiff_t)first_missed, c.missed.end(), g) == c.missed.end()) c.missed.push_back(g);
        }
        tier.misses += (uint64_t)nj;
        tier.cpu_expert_calls += (uint64_t)nj;
        if (nj) { cpool->submit(c.jobs, nj); cpool->wait(); }
        if (c.timing) {
            const double td = now_s();
            tt.launch += tb - ta;
            tt.ids += tc - tb;
            tt.cpu += td - tc;
            tt.wait += nj > 0;
            tt.jobs += nj;
            ta = td;
        }
    }
    _mm_sfence();
    CK(cudaGraphLaunch(gs[(size_t)nm], st));
    (void)cudaStreamQuery(st);
    if (c.slices) { CK(cudaStreamSynchronize(st)); c.s_pre[(size_t)nm] += now_s() - ta; }
    c2_promote(clock0);
    pos += M;
    c.rows = M;
    c2_logits = true;
    if (c.timing) {
        tt.end += now_s() - ta;
        const int every = c.slices || M == 1 ? 256 : 64;
        if (++tt.n % every == 0) {
            const double k = 1e3 / every;
            std::fprintf(stderr, "[c2] %d row%s, ms per pass: start %.3f, launches %.3f, waiting for the card %.3f, CPU experts %.3f (%.1f layers, %.1f results), end %.3f\n", M, M > 1 ? "s" : "",
                         k * tt.begin, k * tt.launch, k * tt.ids, k * tt.cpu, (double)tt.wait / every, (double)tt.jobs / every, k * tt.end);
            tt = C2Step::Times{};
            if (c.slices) {
                double a = 0, b = 0;
                for (int m = 0; m <= nm; ++m) {
                    a += c.s_pre[(size_t)m];
                    b += c.s_post[(size_t)m];
                    std::fprintf(stderr, "[c2] graph %2d (up to layer %2d): %4.0f us before the experts are known, %4.0f us after\n", m, m < nm ? c.moe[(size_t)m] : (int)L.size() - 1,
                                 1e6 * c.s_pre[(size_t)m] / 256, 1e6 * c.s_post[(size_t)m] / 256);
                    c.s_pre[(size_t)m] = c.s_post[(size_t)m] = 0;
                }
                std::fprintf(stderr, "[c2] the card alone: %.2f + %.2f = %.2f ms per pass\n", 1e3 * a / 256, 1e3 * b / 256, 1e3 * (a + b) / 256);
            }
        }
    }
}

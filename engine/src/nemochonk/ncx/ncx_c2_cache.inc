// ncx_c2_cache.inc - which experts the pool of VRAM holds, for a pooled GGUF model. Included by ncx_main.cu before ncx_c2_step.inc.
//
// Two memories of the use of every expert: one that halves every 64 tokens (the passage at hand) and one that halves every 600 (the conversation). The score of an expert is the number of
// uses the next token is expected to make of it: fast rate + weight x slow rate. The tokens that are read count like the tokens that are written.
//
//   after a read    every slot gets the best experts of its size (c2_refill), instead of those that were there before the read
//   while writing   the best of the absent experts replace the worst of the same size (c2_promote in ncx_c2_step.inc)
//
//   NCX_C2_CACHE=0     the former policy: slots put back as they were after a read, promotions from tier.heat
//   NCX_C2_HALF=a,b    the two half-lives (64,600)
//   NCX_C2_W2=x        weight of the slow memory (0.5)
//   NCX_C2_REFILL=x    after a read, an expert takes the slot of another one when its score is x times higher (1.15)
struct Engine::C2Use {
    static constexpr int TAIL = 4096;   // rows of a long read that are counted: the last ones
    double h1 = 64, h2 = 600;
    double g1 = 1, g2 = 1;              // growth of the weight of one use, per token
    float r1 = 0, r2 = 0;               // one use in every token -> rate 1
    float w2 = 0.5f, refill = 1.15f;
    std::vector<float> fast, slow;      // [experts] weighted uses
    std::vector<double> wf, ws;         // [layers] the weight of one use by the last token counted
    std::vector<float> d1, d2;          // [TAIL] the weight of a use j rows before the last one
    int32_t* h_ids = nullptr;           // [layers][TAIL][TOPK] the rows of the last prefill_super()
    bool pinned = false;                // h_ids is pinned memory
    int rows = 0;                       // rows it holds that are not counted yet
    int read = 0;                       // tokens those rows stand for
};

// nullptr: the former policy
Engine::C2Use* Engine::c2_use() {
    if (c2_use_state) return c2_use_state > 0 ? use : nullptr;
    const char* v = std::getenv("NCX_C2_CACHE");
    const char* s = std::getenv("NCX_C2_STEP");
    if ((v && std::atoi(v) == 0) || (s && std::atoi(s) == 0) || !pack.is_gguf || tier.full || tier.direct_pin || peer || !stc || !async_promo || promo_budget <= 0 || tier.nhot_active <= 0) {
        c2_use_state = -1;
        return nullptr;
    }
    auto* u = new C2Use;
    if (const char* h = std::getenv("NCX_C2_HALF")) { double a = 0, b = 0; if (std::sscanf(h, "%lf,%lf", &a, &b) == 2 && a >= 1 && b >= a && b <= 1e6) { u->h1 = a; u->h2 = b; } }
    if (const char* w = std::getenv("NCX_C2_W2")) u->w2 = (float)std::atof(w);
    if (const char* w = std::getenv("NCX_C2_REFILL")) u->refill = (float)std::max(1.0, std::atof(w));
    u->g1 = std::exp2(1.0 / u->h1);
    u->g2 = std::exp2(1.0 / u->h2);
    u->r1 = (float)(1.0 - 1.0 / u->g1);
    u->r2 = (float)(1.0 - 1.0 / u->g2);
    u->fast.assign(tier.res.size(), 0.f);
    u->slow.assign(tier.res.size(), 0.f);
    for (size_t g = 0; g < u->slow.size(); ++g) u->slow[g] = pack.experts[g].p_hit / u->r2;  // the usage profile of the model stands for the conversation before the first token
    u->wf.assign(tier.res.size() / NEXP, 1.0);
    u->ws.assign(tier.res.size() / NEXP, 1.0);
    u->d1.resize(C2Use::TAIL);
    u->d2.resize(C2Use::TAIL);
    for (int j = 0; j < C2Use::TAIL; ++j) { u->d1[(size_t)j] = (float)std::exp2(-(double)j / u->h1); u->d2[(size_t)j] = (float)std::exp2(-(double)j / u->h2); }
    const size_t b = u->wf.size() * (size_t)C2Use::TAIL * TOPK * sizeof(int32_t);
    ncx_launched("the memory of the expert choices");
    u->pinned = cudaMallocHost(&u->h_ids, b) == cudaSuccess;
    if (!u->pinned) { (void)cudaGetLastError(); u->h_ids = (int32_t*)std::malloc(b); }
    ncx::c2::to_host_preload();
    use = u;
    c2_use_state = 1;
    return use;
}

float Engine::c2_score(int g) const {
    const size_t i = (size_t)g, l = i / NEXP;
    return use->r1 * (float)(use->fast[i] / use->wf[l]) + use->w2 * use->r2 * (float)(use->slow[i] / use->ws[l]);
}

// T tokens went through a layer; ids: the experts of the last `rows` of them, in order
void Engine::c2_use_rows(int layer, const int32_t* ids, int rows, int T) {
    C2Use& u = *use;
    const int n = std::min(rows, (int)C2Use::TAIL);
    float *f = u.fast.data() + (size_t)layer * NEXP, *s = u.slow.data() + (size_t)layer * NEXP;
    const float kf = (float)(std::exp2(-(double)T / u.h1) / u.wf[(size_t)layer]), ks = (float)(std::exp2(-(double)T / u.h2) / u.ws[(size_t)layer]);
    for (int e = 0; e < NEXP; ++e) { f[e] *= kf; s[e] *= ks; }
    u.wf[(size_t)layer] = u.ws[(size_t)layer] = 1.0;
    const int32_t* p = ids + (size_t)(rows - n) * TOPK;
    for (int r = n - 1; r >= 0; --r, p += TOPK) {
        const float a = u.d1[(size_t)r], b = u.d2[(size_t)r];
        for (int k = 0; k < TOPK; ++k) { f[p[k]] += a; s[p[k]] += b; }
    }
}

// one written token starts in this layer: what one use adds from now on
void Engine::c2_use_step(int layer) {
    C2Use& u = *use;
    double &a = u.wf[(size_t)layer], &b = u.ws[(size_t)layer];
    a *= u.g1;
    b *= u.g2;
    if (a > 1e9) { float* f = u.fast.data() + (size_t)layer * NEXP; for (int e = 0; e < NEXP; ++e) f[e] = (float)(f[e] / a); a = 1.0; }
    if (b > 1e9) { float* s = u.slow.data() + (size_t)layer * NEXP; for (int e = 0; e < NEXP; ++e) s[e] = (float)(s[e] / b); b = 1.0; }
}

// prefill_super: the experts chosen by the last rows of a pass leave the card with the pass
void Engine::c2_use_tail(int layer, const int32_t* d_ids, int M) {
    C2Use* u = c2_use();
    if (!u) return;
    const int n = std::min(M, (int)C2Use::TAIL);
    int32_t* const to = u->h_ids + (size_t)layer * C2Use::TAIL * TOPK;
    const int32_t* const from = d_ids + (size_t)(M - n) * TOPK;
    const size_t bytes = (size_t)n * TOPK * sizeof(int32_t);
    if (u->pinned) ncx::c2::launch_to_host(to, from, bytes, st);
    else CK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, st));
    u->rows = n;
    u->read = M;
}

// counts them; the compute stream has finished the pass
void Engine::c2_use_collect() {
    if (!use || !use->rows) return;
    CK(cudaStreamSynchronize(st));
    for (size_t l = 0; l < use->wf.size(); ++l) c2_use_rows((int)l, use->h_ids + l * C2Use::TAIL * TOPK, use->rows, use->read);
    use->rows = 0;
}

// The absent experts of a layer go up in groups. Those outside pinned RAM need a host copy first: every group gets its share of them, in front, so that their reads run beside the copies of the
// others. No result of forward() depends on this order (every pair is computed alone, the sum follows the top-k order).
void Engine::c2_spread(std::vector<int>& list, int base_g, int group) const {
    std::vector<int> slow, fast;
    for (int e : list) (source_home(base_g + e) == HOME_PINNED ? fast : slow).push_back(e);
    if (slow.empty() || fast.empty()) return;
    const size_t n = list.size(), g = (size_t)std::max(1, group);
    size_t is = 0, jf = 0;
    list.clear();
    for (size_t o = 0; o < n; o += g) {
        const size_t end = std::min(n, o + g), room = end - o;
        const size_t want = slow.size() * end / n - is;
        const size_t nf = std::min(fast.size() - jf, room - std::min(room, want));
        const size_t ns = room - nf;
        list.insert(list.end(), slow.begin() + (std::ptrdiff_t)is, slow.begin() + (std::ptrdiff_t)(is + ns));
        list.insert(list.end(), fast.begin() + (std::ptrdiff_t)jf, fast.begin() + (std::ptrdiff_t)(jf + nf));
        is += ns;
        jf += nf;
    }
}

// The first read after a load also pays for what is set up on first use: kernels, cuBLAS, the staging ring, the graphs of the written tokens. The server pays it before the first message.
// Neither the context nor the counts of use keep a trace of it.
// windows: the longest window of proposed tokens (0: no draft). Without this the first window of every size is timed with the making of its graphs, and the policy believes it is dear.
void Engine::c2_warm(int tmax, int windows) {
    if (!c2_use() || max_ctx < 1024) return;
    const double t0 = now_s();
    const C2Use keep = *use;
    auto back = [&]() { *use = keep; };
    std::vector<int> ids(600);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 1000 + (int)(i * 7919 % 100000);
    const int n = std::min((int)ids.size(), pp_begin((int)ids.size(), tmax, false));
    forward(ids.data(), n);
    logits(n - 1, 1);
    back();
    for (int i = 0; i < 4; ++i) { forward(ids.data() + i, 1); logits(0, 1); }
    auto window = [&](int M) {
        const int at = pos;
        record_hist = true;
        forward(ids.data(), M);
        record_hist = false;
        logits(0, M);
        pos = at;  // nothing of it is kept: the layers with a state only read it
    };
    const int top = mtp.d_gdp_commit ? std::min({windows, Tmax, logit_rows, (int)ncx::c2::ROWS}) : 0;
    for (int M = 2; M <= top; ++M) { window(M); window(M); }  // the first goes through the former path
    if (top && mtp.loaded) {
        mtp.reset_ring(0);
        for (int k : {0, 1, 2, 3}) mtp_draft_step(k == 1 ? nullptr : ids.data(), k > 1 ? k - 1 : 0, k);
        mtp.reset_ring(0);
    }
    c2_capture_long(std::max(1, top));
    if (max_ctx > DSA_TOPK && ncx::c2::dpp_on()) ncx::c2::dsa_preload();
    CK(cudaStreamSynchronize(st));
    reset();
    back();
    std::fprintf(stderr, "[ncx] serve: warmed up on %d tokens in %.1f s\n", n, now_s() - t0);
}

// Slabs into slots, on the copy stream. Those outside pinned RAM are read by several threads into the staging ring, ahead of their turn.
void Engine::c2_fetch(const std::vector<std::pair<int, int>>& mv) {
    PPReadPool::Job jobs[Tier::NSTAGE];
    int head = 0, tail = 0, out = 0;
    auto finish = [&]() {
        PPReadPool::Job& j = jobs[head];
        if (!pp_read_pool->wait(&j)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
        head = (head + 1) % Tier::NSTAGE;
        --out;
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)j.slot], j.dst, j.bytes, cudaMemcpyHostToDevice, stc));
        CK(cudaEventRecord(tier.stage_ev[j.stage], stc));
        tier.stage_used[j.stage] = true;
        tier.fetch_bytes += j.bytes;
    };
    for (const auto& [g, s] : mv) {
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED || !ensure_stage()) { fetch_expert(g, s, stc); continue; }
        if (out == Tier::NSTAGE) finish();
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = home;
        j.slot = s;
        j.stage = si;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) { j.pack = &pack; j.exp = &x; j.off = x.off; j.mapped = in_file_ram(g); if (!j.mapped) ++tier.ssd_reads; }
        else j.src = tier.h_pageable.data() + tier.pageable_off[(size_t)g];
        if (!pp_read_pool) pp_read_pool.reset(new PPReadPool);
        pp_read_pool->submit(&j);
        ++out;
    }
    while (out) finish();
}

// After a read: every slot gets the best experts of its size. Nothing runs on either stream. The caller marks the tables and orders the copies before the next kernels. Returns the copies made.
int Engine::c2_refill() {
    std::unordered_map<uint32_t, std::pair<std::vector<int>, std::vector<int>>> cls;  // size -> its slots, the experts of that size that are not on the card
    for (int s = 0; s < tier.nhot_active; ++s) cls[tier.slot_cap[(size_t)s]].first.push_back(s);
    std::vector<float> sc(tier.res.size());
    for (size_t g = 0; g < sc.size(); ++g) {
        sc[g] = c2_score((int)g);
        if (tier.res[g] >= 0) continue;
        const auto it = cls.find(pack.experts[g].bytes);
        if (it != cls.end()) it->second.second.push_back((int)g);
    }
    std::vector<std::pair<int, int>> mv;
    std::vector<int> gone;
    for (auto& [bytes, c] : cls) {
        auto& [slots, abs] = c;
        auto held = [&](int s) { const int g = tier.slot_g[(size_t)s]; return g < 0 ? -1.f : sc[(size_t)g]; };
        std::sort(slots.begin(), slots.end(), [&](int a, int b) { const float x = held(a), y = held(b); return x != y ? x < y : a < b; });
        const size_t n = std::min(slots.size(), abs.size());
        std::partial_sort(abs.begin(), abs.begin() + (std::ptrdiff_t)n, abs.end(), [&](int a, int b) { return sc[(size_t)a] != sc[(size_t)b] ? sc[(size_t)a] > sc[(size_t)b] : a % NEXP < b % NEXP; });
        for (size_t i = 0; i < n; ++i) {
            const int s = slots[i], g = abs[i], old = tier.slot_g[(size_t)s];
            if (old >= 0) {
                if (sc[(size_t)g] <= sc[(size_t)old] * use->refill || sc[(size_t)g] <= 0.f) break;
                tier.res[(size_t)old] = -1;
                gone.push_back(old);
            }
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            mv.push_back({g, s});
        }
    }
    std::sort(mv.begin(), mv.end());
    c2_fetch(mv);
    if (warmer) {  // the file pages of those that came in are not needed any more; those that left and are nowhere else in RAM come back from the disk in the background
        for (const auto& [g, sl] : mv) if (source_home(g) == HOME_PACK && in_file_ram(g)) { tier.file_ready[(size_t)g] = 0; warmer->push(g, false); }
        for (int g : gone) if (homeless(g)) warmer->push(g, true);
    }
    return (int)mv.size();
}

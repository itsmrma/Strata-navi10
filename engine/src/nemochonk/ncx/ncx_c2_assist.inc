// ncx_c2_assist.inc - short reads of a pooled GGUF model: the processor computes a part of the absent experts, from RAM, while the others come up through the link. Included by ncx_main.cu
// after ncx_c2_cache.inc.
//
// A read of 9 to ~4,000 tokens is held by the link: most absent experts are asked for by at least one token, and each costs 1.7 MB of PCIe whatever the number of tokens that ask for
// it. An expert asked for by one or two tokens usually takes the processor less time than that (NCX_C2_ASSIST_R). So the experts with the fewest rows go to the processor, as many as it can compute while the link
// brings the rest. Same arithmetic as the experts it computes for the written tokens.
//
//   NCX_C2_ASSIST=0        off: every absent expert goes up
//   NCX_C2_ASSIST_T=n      longest pass that is shared (4096 rows)
//   NCX_C2_ASSIST_R=x      time of the processor for one byte of an expert asked for by one row, over the time of the link for one byte: the first value, then it follows what is measured (0.45)
struct Engine::C2Assist {
    static constexpr int PAIRS = 1536;  // rows of results in one layer
    static constexpr int KMAX = 8;      // rows of one expert
    int max_t = 4096;
    double r = 0.45;                    // see NCX_C2_ASSIST_R
    bool follow = true;
    uint16_t* h_lat = nullptr;          // [max_t][LAT] pinned: the latents of the pass
    std::vector<float> z;               // [max_t][LAT] those of the rows the processor needs, as float
    std::vector<char> has;              // [max_t] row of z filled
    float *h_y = nullptr, *d_y = nullptr;   // [PAIRS][LAT] pinned, read by the card in place
    int *h_ix = nullptr, *d_ix = nullptr;   // [PAIRS] the pair of each row of h_y
    std::vector<ncx::NcxCpuExpertJob> jobs;
    cudaEvent_t link_done = nullptr;    // after the last copy of the layer
    long n_layers = 0, n_cpu = 0, n_link = 0, n_late = 0;  // statistics, printed by ncx replay (NCX_REPLAY_READS)
};

// true when a pass of T rows is shared
bool Engine::c2_assist_on(int T) {
    if (T <= 8 || assist_state < 0) return false;
    if (!assist_state) {
        const char* v = std::getenv("NCX_C2_ASSIST");
        assist_state = -1;
        if ((v && std::atoi(v) == 0) || !c2_use() || !cpool || !cpu_experts_on || peer || prof) return false;
        auto* a = new C2Assist;
        if (const char* s = std::getenv("NCX_C2_ASSIST_T")) a->max_t = std::max(9, std::min(8192, std::atoi(s)));
        if (const char* s = std::getenv("NCX_C2_ASSIST_R")) { a->r = std::max(0.01, std::fabs(std::atof(s))); a->follow = std::atof(s) > 0; }  // < 0: kept as it is
        const size_t nl = (size_t)a->max_t * LAT;
        ncx_launched("the memory of the processor's share");
        if (cudaMallocHost(&a->h_lat, nl * 2) != cudaSuccess ||
            cudaHostAlloc((void**)&a->h_y, (size_t)C2Assist::PAIRS * LAT * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&a->d_y, a->h_y, 0) != cudaSuccess ||
            cudaHostAlloc((void**)&a->h_ix, (size_t)C2Assist::PAIRS * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&a->d_ix, a->h_ix, 0) != cudaSuccess ||
            cudaEventCreate(&a->link_done) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[c2] short reads: no pinned memory left for the processor's share, every absent expert goes up\n");
            for (void* p : {(void*)a->h_lat, (void*)a->h_y, (void*)a->h_ix}) if (p) cudaFreeHost(p);
            if (a->link_done) cudaEventDestroy(a->link_done);
            (void)cudaGetLastError();
            delete a;
            return false;
        }
        a->z.resize(nl);
        a->has.resize((size_t)a->max_t);
        assist = a;
        assist_state = 1;
    }
    return T <= assist->max_t;
}

// queues the copy of the latents of the pass; the host reads them once it has the experts of the pass (same stream, before the event it waits for)
void Engine::c2_assist_latents(int T) { CK(cudaMemcpyAsync(assist->h_lat, d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st)); }

// takes the processor's share out of `missing` (the experts of this layer that are not on the card)
void Engine::c2_assist_pick(const std::vector<std::vector<int>>& by_e, int base_g, std::vector<int>& missing, std::vector<int>& mine) {
    mine.clear();
    C2Assist& a = *assist;
    struct Cand { int e, k, pin; double w; };
    std::vector<Cand> c;
    double link = 0;  // bytes left to the link
    for (int e : missing) {
        const int g = base_g + e;
        const double b = pack.experts[(size_t)g].bytes;
        link += b;
        const int k = (int)by_e[(size_t)e].size();
        if (k > C2Assist::KMAX || homeless(g)) continue;  // many rows: the card is better at it; only on the disk: the read-ahead threads fetch it
        // one row: the time to read the expert; from two rows on the products count more than the reads
        c.push_back({e, k, source_home(g) == HOME_PINNED ? 1 : 0, b * std::max(1.0, 0.55 * k)});
    }
    std::sort(c.begin(), c.end(), [](const Cand& x, const Cand& y) { return x.k != y.k ? x.k < y.k : (x.pin != y.pin ? x.pin < y.pin : x.e < y.e); });
    double cpu = 0;
    int pairs = 0;
    std::vector<char> out((size_t)NEXP, 0);
    for (const Cand& x : c) {
        const double b = pack.experts[(size_t)(base_g + x.e)].bytes;
        if ((cpu + x.w) * a.r > link - b || pairs + x.k > C2Assist::PAIRS) break;
        cpu += x.w;
        link -= b;
        pairs += x.k;
        mine.push_back(x.e);
        out[(size_t)x.e] = 1;
    }
    if (mine.empty()) return;
    missing.erase(std::remove_if(missing.begin(), missing.end(), [&](int e) { return out[(size_t)e] != 0; }), missing.end());
    ++a.n_layers;
    a.n_cpu += (long)mine.size();
    a.n_link += (long)missing.size();
}

// starts the processor on them; h_lat holds the latents of the pass
void Engine::c2_assist_start(const std::vector<std::vector<int>>& by_e, int base_g, const std::vector<int>& mine, int T) {
    C2Assist& a = *assist;
    std::fill(a.has.begin(), a.has.begin() + T, 0);
    a.jobs.clear();
    for (int e : mine) {
        const int g = base_g + e;
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        const uint8_t* slab = home == HOME_PINNED ? tier.h_pin + tier.pin_off[(size_t)g] : home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g] : pack.map + x.off;
        for (int p : by_e[(size_t)e]) {
            const size_t t = (size_t)(p / TOPK);
            if (!a.has[t]) {
                a.has[t] = 1;
                const uint16_t* s = a.h_lat + t * LAT;
                float* d = a.z.data() + t * LAT;
                for (int i = 0; i < LAT; ++i) d[i] = bf2f_host(s[i]);
            }
            ncx::NcxCpuExpertJob j;
            j.slab = slab;
            j.w2_ptr = home == HOME_PACK ? pack.map + x.w2_file_off : nullptr;
            j.w2off = h_tab_meta[(size_t)g].w2off;
            j.c1 = h_tab_meta[(size_t)g].c1;
            j.c2 = h_tab_meta[(size_t)g].c2;
            j.flags = h_tab_meta[(size_t)g].flags;
            j.z = a.z.data() + t * LAT;
            j.zh = nullptr;
            j.y = a.h_y + a.jobs.size() * LAT;
            a.h_ix[a.jobs.size()] = p;
            a.jobs.push_back(j);
        }
        ++tier.cpu_expert_calls;
        ++tier.misses;
    }
    cpool->submit(a.jobs.data(), (int)a.jobs.size());
}

// waits for the processor and puts its rows with those of the card; link: copies were made for this layer (the last one is on stc)
void Engine::c2_assist_finish(bool link) {
    C2Assist& a = *assist;
    if (link) CK(cudaEventRecord(a.link_done, stc));
    cpool->wait();
    if (link && a.follow) {  // the share follows the one that ends last
        const cudaError_t q = cudaEventQuery(a.link_done);
        if (q != cudaErrorNotReady) CK(q);
        const bool late = q == cudaSuccess;  // the link was done before the processor
        a.r = std::min(3.0, std::max(0.05, a.r * (late ? 1.04 : 0.97)));
        a.n_late += late;
    }
    ncx::launch_scatter_rows(a.d_y, a.d_ix, (int)a.jobs.size(), xs.y, st);
}

void Engine::c2_assist_print() const {
    if (!assist || !assist->n_layers) return;
    const C2Assist& a = *assist;
    const double n = (double)a.n_layers;
    std::fprintf(stderr, "[c2] short reads: per layer %.1f absent experts on the processor, %.1f through the link; the processor ended last %.0f %% of the time; time ratio %.2f\n", (double)a.n_cpu / n, (double)a.n_link / n, 100.0 * (double)a.n_late / n, a.r);
}

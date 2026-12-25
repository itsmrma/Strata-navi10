// ncx_c2_replay.inc - the command `ncx replay`: speed on recorded text. Included by ncx_main.cu.
//   ncx replay --model M.gguf --prompts P.json --first-prompt I --ids PREFILL[,PREFILL2...] --gen G [--ctx C] [--out J.json]
// For each PREFILL: reads the first PREFILL tokens of prompt I, then feeds the next G recorded tokens one by one (teacher forcing: the engine's own choice is computed, then
// ignored). Every run therefore does the same work on the same experts, so two builds or two settings can be compared.
// P.json: [{"id": "a name", "ids": [token ids]}, ...], I counts from 0.
//   NCX_REPLAY_BLOCK=256  tokens per printed block
//   NCX_REPLAY_NLL=1      also the mean loss on the recorded next token (reads every logits row back: the times are no longer representative)
//   NCX_REPLAY_READS=50,300,1000  instead: the time of a short read in the middle of the text, by size, until G tokens are done
//   NCX_REPLAY_WIN=1,2,4  instead: the time of a pass by number of rows (the recorded tokens are the proposed ones), in turns of 32 passes until G tokens are done
// With --teacher-dir REF (written by llama_logits.py) --out is a folder: the probabilities after the read and after each fed token go to <name>.bin there, as `golden` writes them. The read is
// the one of the server (passes of several chunks), and the tokens then go one by one through the writing kernels. One length in --ids, and --gen must reach the end of the text.
static int cmd_replay(Engine& e, const std::string& prompts, int first, const std::vector<int>& sizes, int gen, int tmax, const std::string& out, const std::string& teacher_dir) {
    std::ifstream f(prompts, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string txt = ss.str();
    ncx::Json j;
    std::string err;
    if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
    if (first < 0 || (size_t)first >= j.arr.size()) { std::fprintf(stderr, "replay: no prompt %d\n", first); return 1; }
    std::vector<int> ids;
    for (auto& v : j.arr[(size_t)first].get("ids")->arr) ids.push_back((int)v.i64());
    const std::string name = j.arr[(size_t)first].get("id") ? j.arr[(size_t)first].get("id")->str : std::to_string(first);
    const int block = std::max(1, std::getenv("NCX_REPLAY_BLOCK") ? std::atoi(std::getenv("NCX_REPLAY_BLOCK")) : 256);
    const bool nll = std::getenv("NCX_REPLAY_NLL") && std::atoi(std::getenv("NCX_REPLAY_NLL")) != 0;
    std::vector<int> teach;  // the 64 best ids of the reference at each position
    std::FILE* bin = nullptr;
    if (!teacher_dir.empty()) {
        if (out.empty()) { std::fprintf(stderr, "replay: --teacher-dir needs --out, the folder to write in\n"); return 1; }
        int tn = 0;
        std::vector<int> t_ids;
        std::FILE* ft = std::fopen((teacher_dir + "/" + name + ".tids.bin").c_str(), "rb");
        bool ok = ft && std::fread(&tn, 4, 1, ft) == 1 && (size_t)tn == ids.size();
        if (ok) {
            t_ids.resize(ids.size());
            teach.resize(ids.size() * 64);
            ok = std::fread(t_ids.data(), 4, t_ids.size(), ft) == t_ids.size() && std::fread(teach.data(), 4, teach.size(), ft) == teach.size() && t_ids == ids;
        }
        if (ft) std::fclose(ft);
        if (!ok) { std::fprintf(stderr, "replay: %s has no reference for the tokens of %s\n", teacher_dir.c_str(), name.c_str()); return 1; }
        if (sizes.size() != 1 || sizes[0] < 1 || (size_t)sizes[0] >= ids.size() || (size_t)sizes[0] + (size_t)gen < ids.size() || std::getenv("NCX_REPLAY_WIN") || std::getenv("NCX_REPLAY_READS")) {
            std::fprintf(stderr, "replay: with --teacher-dir, give one length in --ids and a --gen that reaches the end of the text (%zu tokens), without NCX_REPLAY_WIN or NCX_REPLAY_READS\n", ids.size());
            return 1;
        }
        std::error_code ec;
        std::filesystem::create_directories(out, ec);
        bin = std::fopen((out + "/" + name + ".bin").c_str(), "wb");
        if (!bin) { std::fprintf(stderr, "replay: cannot write in %s\n", out.c_str()); return 1; }
        const int rows = (int)ids.size() - sizes[0] + 1;
        std::fwrite(&rows, 4, 1, bin);
    }
    std::vector<float> row(nll || bin ? (size_t)VOCAB : 0);
    auto keep = [&](int p) {  // one row of the file, from the logits after the token at position p
        CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
        int best[64];
        float value[64], at[64], lse = 0;
        top64(row.data(), best, value, &lse);
        for (int k = 0; k < 64; ++k) at[k] = row[(size_t)teach[(size_t)p * 64 + (size_t)k]];
        std::fwrite(&lse, 4, 1, bin);
        std::fwrite(best, 4, 64, bin);
        std::fwrite(value, 4, 64, bin);
        std::fwrite(at, 4, 64, bin);
    };
    std::string res = "[";
    char buf[640];
    for (int sz : sizes) {
        const int G = std::min(gen, (int)ids.size() - sz - (bin ? 0 : 1));  // the last token has no next one: its row is in the file, not in the loss
        if (sz < 1 || G < 1) { std::fprintf(stderr, "[replay] %s has %zu tokens: cannot replay %d + %d\n", name.c_str(), ids.size(), sz, gen); continue; }
        e.reset();
        e.tier.hits = e.tier.misses = e.tier.fetch_bytes = e.tier.ssd_reads = e.tier.scratch_fetch = e.tier.cpu_expert_calls = 0;
        e.pacc.clear();
        CK(cudaDeviceSynchronize());
        const double p0 = now_s();
        e.prefill_prompt(ids.data(), sz, tmax, true);
        e.pp_end();
        CK(cudaDeviceSynchronize());
        const double pdt = now_s() - p0;
        std::fprintf(stderr, "[replay] %s: read %d tokens in %.2fs = %.1f tok/s (fetched %.2f GiB, SSD reads %llu)\n", name.c_str(), sz, pdt, sz / pdt, e.tier.fetch_bytes / 1073741824.0,
                     (unsigned long long)e.tier.ssd_reads);
        if (bin) keep(sz - 1);
        if (e.prof) { e.pflush(); e.pprint(sz); }
        e.pacc.clear();
        e.hp_sync = e.hp_logic = 0;
        e.tier.hits = e.tier.misses = e.tier.fetch_bytes = e.tier.ssd_reads = e.tier.scratch_fetch = e.tier.cpu_expert_calls = 0;
        std::vector<double> tt;
        tt.reserve((size_t)G);
        uint64_t h0 = 0, m0 = 0, c0 = 0, f0 = 0, s0 = 0;
        double loss = 0;
        long same = 0, known = 0;  // known: the fed tokens that have a next one in the text
        if (const char* wv = std::getenv("NCX_REPLAY_WIN")) {
            std::vector<int> ms;
            for (const char* p = wv; *p;) { ms.push_back(std::min(8, std::max(1, std::atoi(p)))); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
            gdp_hist_setup(e);
            struct W { std::vector<double> t; uint64_t hit = 0, miss = 0, cpu = 0, bytes = 0; } w[9];
            for (int g = 0, turn = 0; g < G; ++turn) {
                const int M = ms[(size_t)turn % ms.size()];
                W& x = w[M];
                const uint64_t h = e.tier.hits, m = e.tier.misses, c = e.tier.cpu_expert_calls, b = e.tier.fetch_bytes;
                for (int i = 0; i < 32 && g + M <= G; ++i, g += M) {
                    const int p0w = e.pos, K = p0w + 1 <= DSA_TOPK && p0w + M > DSA_TOPK ? 1 : M;
                    const double t = now_s();
                    e.record_hist = K > 1;
                    e.forward(&ids[(size_t)(sz + g)], K);
                    e.record_hist = false;
                    e.logits(0, K);
                    int am[8];
                    if (K > 1) { e.argmax_rows(K, am); ncx::launch_gdp_commit(e.mtp.d_gdp_commit, e.mtp.n_gdp_commit, K, GDP_HEADS, -1e30f, e.st); }
                    else (void)e.argmax_row0();
                    if (K < M) { g -= M - K; continue; }
                    if (i) x.t.push_back(now_s() - t);
                }
                x.hit += e.tier.hits - h; x.miss += e.tier.misses - m; x.cpu += e.tier.cpu_expert_calls - c; x.bytes += e.tier.fetch_bytes - b;
                if (g + M > G) break;
            }
            for (int M = 1; M <= 8; ++M) {
                std::vector<double>& t = w[M].t;
                if (t.empty()) continue;
                double sum = 0;
                for (double x : t) sum += x;
                std::sort(t.begin(), t.end());
                const double n = (double)t.size();
                std::fprintf(stderr, "[replay] window of %d: %4zu passes, ms mean %6.2f p50 %6.2f p95 %6.2f | on GPU %5.1f %% | CPU results %6.1f | copied %5.1f MiB per pass\n", M, t.size(), 1e3 * sum / n,
                             1e3 * t[t.size() / 2], 1e3 * t[t.size() * 95 / 100], 100.0 * w[M].hit / std::max<double>(1.0, (double)(w[M].hit + w[M].miss)), w[M].cpu / n, w[M].bytes / 1048576.0 / n);
            }
            continue;
        }
        if (const char* rv = std::getenv("NCX_REPLAY_READS")) {
            // short reads in the middle of a conversation: n tokens at once up to the choice of the next one, then 16 written tokens; each size in turn, with and without the processor's share
            std::vector<int> ns;
            for (const char* p = rv; *p;) { ns.push_back(std::max(9, std::atoi(p))); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
            std::vector<std::vector<double>> t[2];
            t[0].resize(ns.size());
            t[1].resize(ns.size());
            const int state = e.c2_assist_on(9) ? 1 : -1;
            int o = sz;
            for (int round = 0;; ++round) {
                bool full = false;
                for (size_t i = 0; i < ns.size() && !full; ++i)
                    for (int ab = 0; ab < (state > 0 ? 2 : 1) && !full; ++ab) {
                        const int n = ns[i], off = (ab + round) & 1;
                        if (o + n + 17 > sz + G) { full = true; break; }
                        e.assist_state = state > 0 && !off ? 1 : -1;
                        const double t0 = now_s();
                        const int C = std::max(1, std::min(n, e.pp_begin(n, tmax, false)));
                        for (int r = 0; r < n; r += C) { const int T = std::min(C, n - r); e.forward(&ids[(size_t)(o + r)], T); if (r + T == n) e.logits(T - 1, 1); }
                        (void)e.argmax_row0();
                        const double dt = now_s() - t0;
                        if (round) t[state > 0 ? off : 1][i].push_back(dt);  // the first round is not counted
                        o += n;
                        for (int g = 0; g < 16; ++g, ++o) { e.forward(&ids[(size_t)o], 1); e.logits(0, 1); (void)e.argmax_row0(); }
                    }
                if (full) break;
            }
            e.assist_state = state;
            for (size_t i = 0; i < ns.size(); ++i) {
                double m[2] = {0, 0};
                for (int k = 0; k < 2; ++k) { for (double x : t[k][i]) m[k] += x; m[k] /= (double)std::max<size_t>(1, t[k][i].size()); }
                std::fprintf(stderr, "[replay] read of %4d tokens: %7.1f ms with the processor's share (%zu reads), %7.1f ms without (%zu)\n", ns[i], 1e3 * m[0], t[0][i].size(), 1e3 * m[1], t[1][i].size());
            }
            e.c2_assist_print();
            continue;
        }
        double t_prev = now_s();
        for (int g = 0; g < G; ++g) {
            e.forward(&ids[(size_t)(sz + g)], 1);
            e.logits(0, 1);
            const int a = e.argmax_row0();
            if (bin) keep(sz + g);
            const bool next = (size_t)(sz + g + 1) < ids.size();
            known += next;
            same += next && a == ids[(size_t)(sz + g + 1)];
            if (nll && next) {
                CK(cudaMemcpy(row.data(), e.d_logits, (size_t)VOCAB * 4, cudaMemcpyDeviceToHost));
                const float mx = *std::max_element(row.begin(), row.end());
                double z = 0;
                for (float x : row) z += std::exp((double)(x - mx));
                loss += std::log(z) + (double)(mx - row[(size_t)ids[(size_t)(sz + g + 1)]]);
            }
            const double t = now_s();
            tt.push_back(t - t_prev);
            t_prev = t;
            if ((g + 1) % block == 0 || g + 1 == G) {
                const int n = (g % block) + 1;
                std::vector<double> b(tt.end() - n, tt.end());
                double sum = 0;
                for (double x : b) sum += x;
                std::sort(b.begin(), b.end());
                const Tier& r = e.tier;
                const double hits = (double)(r.hits - h0), miss = (double)(r.misses - m0);
                std::fprintf(stderr, "[replay] pos %6d: %3d tokens %7.2f tok/s | ms p50 %6.2f p95 %6.2f max %6.2f | on GPU %5.1f %% | CPU experts %6.1f/tok | copied %6.1f MiB/tok | SSD %5.1f/tok\n",
                             e.pos, n, n / sum, 1e3 * b[(size_t)(n / 2)], 1e3 * b[(size_t)std::min(n - 1, n * 95 / 100)], 1e3 * b.back(), 100.0 * hits / std::max(1.0, hits + miss),
                             (double)(r.cpu_expert_calls - c0) / n, (double)(r.fetch_bytes - f0) / 1048576.0 / n, (double)(r.ssd_reads - s0) / n);
                h0 = r.hits; m0 = r.misses; c0 = r.cpu_expert_calls; f0 = r.fetch_bytes; s0 = r.ssd_reads;
            }
        }
        double sum = 0;
        for (double x : tt) sum += x;
        const Tier& r = e.tier;
        const double hit = (double)r.hits / (double)std::max<uint64_t>(1, r.hits + r.misses);
        std::vector<double> b = tt;
        std::sort(b.begin(), b.end());
        std::fprintf(stderr, "[replay] %s from %d: %d tokens %.2f tok/s (p50 %.2f ms), experts on GPU %.1f %%, same next token %.1f %%\n", name.c_str(), sz, G, G / sum, 1e3 * b[(size_t)(G / 2)],
                     100.0 * hit, 100.0 * same / std::max(1l, known));
        loss /= (double)std::max(1l, known);
        if (nll) std::fprintf(stderr, "[replay] mean loss on the recorded text: %.5f\n", loss);
        if (e.prof) { e.pflush(); e.pprint(G); }
        std::snprintf(buf, sizeof buf,
                      "%s{\"prompt\":\"%s\",\"prefill\":%d,\"prefill_tok_s\":%.1f,\"gen\":%d,\"decode_tok_s\":%.2f,\"p50_ms\":%.3f,\"p95_ms\":%.3f,\"gpu_hit\":%.4f,\"cpu_experts_per_tok\":%.2f,"
                      "\"copied_mib_per_tok\":%.2f,\"ssd_reads\":%llu,\"loss\":%.5f}",
                      res.size() > 1 ? "," : "", name.c_str(), sz, sz / pdt, G, G / sum, 1e3 * b[(size_t)(G / 2)], 1e3 * b[(size_t)std::min(G - 1, G * 95 / 100)], hit, (double)r.cpu_expert_calls / G,
                      (double)r.fetch_bytes / 1048576.0 / G, (unsigned long long)r.ssd_reads, nll ? loss : -1.0);
        res += buf;
    }
    res += "]";
    std::printf("%s\n", res.c_str());
    if (bin) {
        const bool bad = std::ferror(bin) != 0;
        if (std::fclose(bin) != 0 || bad) { std::fprintf(stderr, "replay: the file of probabilities is not complete\n"); return 1; }
        return 0;
    }
    if (!out.empty()) { std::ofstream o(out); o << res << "\n"; }
    return 0;
}

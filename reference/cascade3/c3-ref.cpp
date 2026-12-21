// c3-ref: llama.cpp (6afa9a3, built with CUDA: build.sh) as the reference for Nemotron-Labs-Cascade-3 on the nemotronh
// engine. One load, then:
//   c3-ref MODEL PROMPT_IDS SCORE_IDS OUT [N_GEN]
//     PROMPT_IDS, SCORE_IDS  comma-separated token ids (nextcuda's `llm generate --prompt-ids-out`; the scored text's ids)
//     OUT.f32   the logits that predict each scored token: the prompt's last row, then every scored row but the last -
//               the rows `nextcuda llm generate --score-ids SCORE --ref OUT.f32` compares with (KL, top-1, perplexity)
//     OUT.gen   with N_GEN > 0: the greedy continuation of the prompt alone (ids, comma-separated)
//   env C3_NGL (99: every layer on the GPUs), C3_UBATCH (512), C3_DEV (the CUDA devices, e.g. "CUDA0,CUDA1": unset all)
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<llama_token> ids(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    std::vector<llama_token> v;
    std::string tok;
    for (char c : s.str() + ",") {
        if (c == ',' || c == ' ' || c == '\n') {
            if (!tok.empty()) v.push_back(std::stoi(tok));
            tok.clear();
        } else {
            tok += c;
        }
    }
    return v;
}

// t fed from position pos; the rows asked for (out[i]) have their logits kept
static bool feed(llama_context* ctx, const std::vector<llama_token>& t, int pos, const std::vector<bool>& out, int ub) {
    for (size_t at = 0; at < t.size(); at += ub) {
        const int n = (int) std::min<size_t>(ub, t.size() - at);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = t[at + i];
            b.pos[i] = pos + (int) (at + i);
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = out[at + i];
        }
        b.n_tokens = n;
        const int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        if (rc != 0) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "c3-ref MODEL PROMPT_IDS SCORE_IDS OUT [N_GEN]\n");
        return 2;
    }
    const int n_gen = argc > 5 ? atoi(argv[5]) : 0;
    const int ub = getenv("C3_UBATCH") ? atoi(getenv("C3_UBATCH")) : 512;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("C3_NGL") ? atoi(getenv("C3_NGL")) : 99;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto prompt = ids(argv[2]);
    const auto score = ids(argv[3]);
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) (prompt.size() + score.size() + n_gen + 16);
    cp.n_batch = ub;
    cp.n_ubatch = ub;
    cp.no_perf = false;
    // every row's logits kept within a ubatch: the batch is the ubatch
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const std::string out = argv[4];
    if (!score.empty()) {
        std::vector<llama_token> all = prompt;
        all.insert(all.end(), score.begin(), score.end() - 1);
        std::vector<bool> want(all.size(), false);
        for (size_t i = prompt.size() - 1; i < all.size(); ++i) want[i] = true;
        // the logits are read after each ubatch: feed it in ubatch steps
        std::ofstream f(out + ".f32", std::ios::binary);
        for (size_t at = 0; at < all.size(); at += ub) {
            const size_t n = std::min<size_t>(ub, all.size() - at);
            std::vector<llama_token> part(all.begin() + at, all.begin() + at + n);
            std::vector<bool> w(want.begin() + at, want.begin() + at + n);
            if (!feed(ctx, part, (int) at, w, ub)) return 1;
            for (size_t i = 0; i < n; ++i)
                if (w[i]) f.write((const char*) llama_get_logits_ith(ctx, (int) i), nv * 4);
        }
        fprintf(stderr, "c3-ref: %zu rows of %d logits into %s.f32\n", all.size() - prompt.size() + 1, nv, out.c_str());
        llama_memory_clear(llama_get_memory(ctx), true);
    }
    if (n_gen > 0) {
        std::vector<bool> w(prompt.size(), false);
        w.back() = true;
        if (!feed(ctx, prompt, 0, w, ub)) return 1;
        std::ofstream g(out + ".gen");
        int pos = (int) prompt.size();
        for (int i = 0; i < n_gen; ++i) {
            const float* l = llama_get_logits_ith(ctx, -1);
            int best = 0;
            for (int j = 1; j < nv; ++j)
                if (l[j] > l[best]) best = j;
            g << (i ? "," : "") << best;
            if (!feed(ctx, {best}, pos++, {true}, ub)) return 1;
        }
        fprintf(stderr, "c3-ref: %d greedy tokens into %s.gen\n", n_gen, out.c_str());
    }
    llama_perf_context_print(ctx);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

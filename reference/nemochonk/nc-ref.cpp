// nc-ref: llama.cpp c6d7b7c1b (PR #35025 on #35028; its own image's libraries, build.sh) as the nemochonk engine's reference; reference/deepseek41/ds41-ref.cpp with
// NC_ names. One load of the model, then for each line
// "name<TAB>text file<TAB>tokens to generate<TAB>logits" of the file NC_LIST, into NC_OUT/<name>/:
//   tokens.i32   the text's ids, then the greedy continuation (a text file *.i32 is ids already)
//   gen.tsv      generated id, its logit, the gap to the second
//   logits.f32   with logits = 1: [text rows][vocab], for every row of the text; logits = L > 1: its last L rows
//   <tensor>.f32 the graph's tensors whose name matches NC_RE, the rows of the text (l_out-3: [rows][3][3072]); int32
//                tensors (ffn_moe_topk-3) as <tensor>.i32. Those matching NC_GEN_RE go on through the generated tokens
// NC_STRINGS=<json list of strings>: their ids into NC_OUT/tokenizer.json.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

struct taps {
    std::regex re, gen;
    bool generating = false;
    bool on = false;
    std::string dir;
};

static bool cb(ggml_tensor* t, bool ask, void* user) {
    auto* g = (taps*) user;
    const bool want = g->on && std::regex_match(t->name, g->generating ? g->gen : g->re);
    if (ask || !want) return want || !ask;
    const bool ints = t->type == GGML_TYPE_I32;
    if (!ints && t->type != GGML_TYPE_F32) return true;
    std::ofstream f(g->dir + "/" + t->name + (ints ? ".i32" : ".f32"), std::ios::binary | std::ios::app); // a pass's parts in order
    std::vector<char> row(t->ne[0] * 4);
    for (int64_t k = 0; k < t->ne[3]; ++k)
        for (int64_t j = 0; j < t->ne[2]; ++j)
            for (int64_t i = 0; i < t->ne[1]; ++i) {
                ggml_backend_tensor_get(t, row.data(), k * t->nb[3] + j * t->nb[2] + i * t->nb[1], row.size());
                f.write(row.data(), row.size());
            }
    return true;
}

static bool feed(llama_context* ctx, const std::vector<llama_token>& t, int pos, bool all, int from = 0) {
    auto* b = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < t.size(); ++i) {
        const int k = llama_batch_ext_add_token(b, 0, t[i]);
        const llama_pos p = pos + (int) i;
        llama_batch_ext_set_pos(b, k, &p);
        llama_batch_ext_set_output_logits(b, k, (all && (int) i >= from) || i + 1 == t.size());
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    llama_batch_ext_free(b);
    if (rc) fprintf(stderr, "decode: %d\n", rc);
    return rc == 0;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    common_init();
    const char *list = getenv("NC_LIST"), *out = getenv("NC_OUT"), *re = getenv("NC_RE");
    if (!list || !out) { fprintf(stderr, "NC_LIST and NC_OUT\n"); return 1; }
    llama_backend_init();
    taps g;
    g.re = std::regex(re && *re ? re : "-");
    const char* gre = getenv("NC_GEN_RE");
    g.gen = std::regex(gre && *gre ? gre : "-");
    params.cb_eval = cb;
    params.cb_eval_user_data = &g;
    params.warmup = false;
    params.n_outputs_max = params.n_outputs_max_per_seq = params.n_batch;
    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    if (const char* sf = getenv("NC_STRINGS")) {
        std::ifstream f(sf);
        nlohmann::json o = nlohmann::json::array();
        for (auto& t : nlohmann::json::parse(f)) {
            const std::string text = t;
            o.push_back({{"text", text}, {"ids", common_tokenize(vocab, text, false, true)}});
        }
        std::ofstream(std::string(out) + "/tokenizer.json") << o.dump(1) << "\n";
    }

    std::ifstream lf(list);
    std::string line;
    while (std::getline(lf, line)) {
        std::istringstream ls(line);
        std::string name, file, gens, logits;
        if (!std::getline(ls, name, '\t') || !std::getline(ls, file, '\t') || !std::getline(ls, gens, '\t')) continue;
        std::getline(ls, logits, '\t');
        const int n_gen = atoi(gens.c_str());
        std::ifstream pf(file, std::ios::binary);
        std::stringstream ss;
        ss << pf.rdbuf();
        std::vector<llama_token> toks;
        if (file.size() > 4 && file.substr(file.size() - 4) == ".i32") {
            const std::string b = ss.str();
            toks.resize(b.size() / 4);
            memcpy(toks.data(), b.data(), toks.size() * 4);
        } else {
            toks = common_tokenize(vocab, ss.str(), false, true);
        }
        const int np = (int) toks.size();
        if (!np) { fprintf(stderr, "%s: no text\n", file.c_str()); return 1; }
        g.dir = std::string(out) + "/" + name;
        (void) !system(("rm -rf '" + g.dir + "' && mkdir -p '" + g.dir + "'").c_str());
        fprintf(stderr, "== %s: %d tokens of text, %d to generate\n", name.c_str(), np, n_gen);

        llama_memory_clear(llama_get_memory(ctx), true);
        g.on = re && *re;
        g.generating = false;
        double t0 = now();
        // logits: 1 every row of the text, L > 1 its last L rows
        const int lrows = atoi(logits.c_str()) == 1 ? np : std::min(np, atoi(logits.c_str()));
        if (!feed(ctx, toks, 0, lrows > 0, np - lrows)) return 1;
        const double t_text = now() - t0;
        g.generating = true;
        g.on = gre && *gre;
        if (atoi(logits.c_str())) {
            std::ofstream f(g.dir + "/logits.f32", std::ios::binary);
            for (int i = np - lrows; i < np; ++i) f.write((const char*) llama_get_logits_ith(ctx, i), nv * 4);
        }
        FILE* gf = fopen((g.dir + "/gen.tsv").c_str(), "w");
        std::vector<llama_token> all = toks;
        t0 = now();
        int made = 0;
        for (; made < n_gen; ++made) {
            const float* l = llama_get_logits_ith(ctx, -1);
            int a = 0, b = -1;
            for (int i = 1; i < nv; ++i) {
                if (l[i] > l[a]) { b = a; a = i; } else if (b < 0 || l[i] > l[b]) { b = i; }
            }
            fprintf(gf, "%d\t%.5f\t%.5f\n", a, l[a], l[a] - l[b]);
            fflush(gf);
            all.push_back(a);
            if (llama_vocab_is_eog(vocab, a) || made + 1 == n_gen) { ++made; break; }
            if (!feed(ctx, {a}, (int) all.size() - 1, false)) return 1;
        }
        fclose(gf);
        std::ofstream(g.dir + "/tokens.i32", std::ios::binary).write((const char*) all.data(), all.size() * 4);
        fprintf(stderr, "   text %.1f s, %d generated in %.1f s\n%s\n", t_text, made, now() - t0,
                common_detokenize(vocab, std::vector<llama_token>(all.begin() + np, all.end()), true).c_str());
    }
    return 0;
}

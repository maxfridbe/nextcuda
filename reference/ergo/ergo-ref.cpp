// ergo-ref: llama.cpp (pinned, see README.md) as the Ergo engine's reference. One load of the model, then for each
// line "name<TAB>prompt file<TAB>tokens to generate<TAB>full[<TAB>from]" of the file ERGO_LIST, into ERGO_OUT/<name>/:
//   tokens.i32   prompt ids, then the greedy continuation
//   route.u8     [rows][MoE layers][8] expert ids in the router's order, a row for each token passed (prompt + gen - 1)
//   taps.f32     [rows][5][8192] the drafter's features: the stream going INTO layers 2, 17, 32, 47, 62
//   ahead.u16, ahead.f32   with ERGO_AHEAD=1: [rows][MoE layers L][3][16]: the 16 best experts, best first, and their scores
//                (sigmoid + selection bias) that the routers of layers L+1, L+2, L+3 give layer L's ffn_inp (each through
//                its own ffn_norm); 65535 and 0 past the last layer
//   gen.tsv      generated id, top-1 logit, gap to the second
//   argmax.i32, last_logits.f32   the prompt pass: the top token after every prompt position, the last one's logits
//   l_out-<n>.f32, logits.f32   with full >= 1: [prompt rows][8192] each, [prompt rows][vocab], the prompt pass
//   <tensor>-<n>.f32   with full = 2 also attn_norm, ffn_inp, ffn_moe_out, ffn_shexp_out, ffn_out [rows][8192],
//                ffn_moe_weights_scaled [rows][8] (with route.u8's order), result_norm [rows][8192]
//                with full = 3 only ffn_inp-<n>.f32
//   index.json   the shapes of all of them
//   draft.bin    with ERGO_DRAFT=<dspark gguf>: for every position p of the trajectory where a draft could start (the
//                features of 0..p-1 known, token p the anchor): i32 p, i32 x 8 greedy draft ids, f32 x 8 confidences
//   meta.txt     counts and times
// ERGO_STRINGS=<json list of strings>: their ids into ERGO_OUT/tokenizer.json.
// The prompt files are read as they are, special tokens parsed, none added; a *.i32 file is token ids.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static const int TAPS[5] = {2, 17, 32, 47, 62};

struct router {
    int n = 0;
    std::vector<float> w, norm, bias; // [n][n_embd], [n_embd], [n]
};
static std::vector<router> routers; // by layer, when looking ahead

static std::vector<router> read_routers(const std::string& first, int nl, int ne) {
    std::vector<router> out(nl);
    char prefix[1024], path[1024];
    int n_files = 1;
    const size_t at = first.find("-00001-of-");
    if (at != std::string::npos) n_files = atoi(first.c_str() + at + 10);
    for (int i = 0; i < n_files; ++i) {
        std::string p = first;
        if (n_files > 1) {
            llama_split_prefix(prefix, sizeof prefix, first.c_str(), 0, n_files);
            llama_split_path(path, sizeof path, prefix, i, n_files);
            p = path;
        }
        ggml_context* gc = nullptr;
        gguf_context* gg = gguf_init_from_file(p.c_str(), {true, &gc});
        GGML_ASSERT(gg);
        FILE* f = fopen(p.c_str(), "rb");
        const auto get = [&](const std::string& name, std::vector<float>& v) {
            const int64_t id = gguf_find_tensor(gg, name.c_str());
            if (id < 0) return;
            const ggml_tensor* t = ggml_get_tensor(gc, name.c_str());
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            v.resize(ggml_nelements(t));
            fseeko(f, gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, id), SEEK_SET);
            GGML_ASSERT(fread(v.data(), 4, v.size(), f) == v.size());
        };
        for (int l = 0; l < nl; ++l) {
            const std::string b = "blk." + std::to_string(l);
            get(b + ".ffn_gate_inp.weight", out[l].w);
            get(b + ".ffn_norm.weight", out[l].norm);
            get(b + ".exp_probs_b.bias", out[l].bias);
            out[l].n = (int) (out[l].w.size() / ne);
        }
        fclose(f);
        gguf_free(gg);
        ggml_free(gc);
    }
    return out;
}

struct grab {
    std::map<int, std::vector<uint16_t>> ahead_id; // by the layer whose input was used: [rows][3][16]
    std::map<int, std::vector<float>> ahead_s;
    std::map<int, std::vector<float>> l_out; // by layer, rows appended
    std::map<int, std::vector<uint8_t>> route;
    std::map<std::string, std::vector<float>> more; // full = 2
    int full = 0;
};

static const char* MORE[] = {"attn_norm", "ffn_inp", "ffn_moe_out", "ffn_shexp_out", "ffn_out", "ffn_moe_weights_scaled"};

static int layer_of(const char* name, const char* stem) {
    const size_t n = strlen(stem);
    if (strncmp(name, stem, n) != 0 || name[n] != '-') return -1;
    char* end;
    const long l = strtol(name + n + 1, &end, 10);
    return *end ? -1 : (int) l; // "l_out-3 (view)" is another tensor
}

static void look_ahead(grab* g, int il, const std::vector<float>& x, int ne) {
    const int rows = (int) (x.size() / ne);
    auto& ids = g->ahead_id[il];
    auto& sc = g->ahead_s[il];
    const size_t at = ids.size();
    ids.resize(at + (size_t) rows * 48, 65535);
    sc.resize(at + (size_t) rows * 48, 0.0f);
    const auto work = [&](int from, int to) {
        std::vector<float> h(ne);
        std::vector<std::pair<float, int>> p;
        for (int r = from; r < to; ++r) {
            const float* v = &x[(size_t) r * ne];
            double ss = 0;
            for (int c = 0; c < ne; ++c) ss += (double) v[c] * v[c];
            const float k = (float) (1.0 / sqrt(ss / ne + 1e-12));
            for (int a = 0; a < 3 && il + 1 + a < (int) routers.size(); ++a) {
                const router& q = routers[il + 1 + a];
                for (int c = 0; c < ne; ++c) h[c] = v[c] * k * q.norm[c];
                p.resize(q.n);
                for (int e = 0; e < q.n; ++e) {
                    const float* w = &q.w[(size_t) e * ne];
                    float lane[16] = {};
                    for (int c = 0; c < ne; c += 16) for (int j = 0; j < 16; ++j) lane[j] += w[c + j] * h[c + j];
                    float d = 0;
                    for (float y : lane) d += y;
                    p[e] = {-(1.0f / (1.0f + expf(-d)) + q.bias[e]), e};
                }
                std::partial_sort(p.begin(), p.begin() + 16, p.end());
                for (int j = 0; j < 16; ++j) {
                    ids[at + ((size_t) r * 3 + a) * 16 + j] = (uint16_t) p[j].second;
                    sc[at + ((size_t) r * 3 + a) * 16 + j] = -p[j].first;
                }
            }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 7; ++i) th.emplace_back(work, rows * i / 7, rows * (i + 1) / 7);
    for (auto& t : th) t.join();
}

static bool tap_of(int il) {
    for (int t : TAPS) if (il == t - 1) return true;
    return false;
}

static bool cb(struct ggml_tensor* t, bool ask, void* user) {
    auto* g = (grab*) user;
    const int lo = layer_of(t->name, "l_out"), rt = layer_of(t->name, "ffn_moe_topk");
    bool extra = false;
    if (g->full == 2) {
        extra = strcmp(t->name, "result_norm") == 0;
        for (const char* m : MORE) extra |= layer_of(t->name, m) >= 0;
    }
    if (g->full == 3) extra = layer_of(t->name, "ffn_inp") >= 0;
    const int fi = routers.empty() ? -1 : layer_of(t->name, "ffn_inp");
    const bool ahead = fi >= 1;
    const bool want = ahead || extra || rt >= 0 || (lo >= 0 && (g->full == 1 || g->full == 2 || tap_of(lo)));
    if (ask || !want) return want || !ask;
    if (ahead) {
        std::vector<float> x(ggml_nelements(t));
        ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
        look_ahead(g, fi, x, (int) t->ne[0]);
    }
    if (lo >= 0 || extra) {
        GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
        auto& v = extra ? g->more[t->name] : g->l_out[lo];
        const size_t at = v.size();
        v.resize(at + ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data() + at, 0, ggml_nbytes(t));
    } else if (rt >= 0) {
        GGML_ASSERT(t->type == GGML_TYPE_I32);
        std::vector<int32_t> row(t->ne[0]);
        for (int64_t i = 0; i < t->ne[1]; ++i) { // a view of the argsort: row by row
            ggml_backend_tensor_get(t, row.data(), i * t->nb[1], row.size() * 4);
            for (int32_t e : row) g->route[rt].push_back((uint8_t) e);
        }
    }
    return true;
}

// ERGO_DRAFT_DEBUG=<passes>: the drafter's tensors' largest values and NaNs, for its first passes
static int debug_passes = 0;
static bool debug_cb(struct ggml_tensor* t, bool ask, void*) {
    if (debug_passes <= 0 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return !ask;
    if (ask) return true;
    std::vector<float> f(ggml_nelements(t));
    ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
    float mx = 0;
    size_t bad = 0;
    for (float x : f) {
        if (!std::isfinite(x)) ++bad;
        else mx = std::max(mx, std::fabs(x));
    }
    fprintf(stderr, "%-28s %-12s [%lld %lld %lld] max %.4g bad %zu\n", t->name, ggml_op_name(t->op), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], mx, bad);
    return true;
}

template <class T> static void save(const std::string& path, const T* p, size_t n) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char*) p, n * sizeof(T));
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(1); }
}

static bool feed(llama_context* ctx, const std::vector<llama_token>& t, int pos, bool all) {
    auto* b = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < t.size(); ++i) {
        const int k = llama_batch_ext_add_token(b, 0, t[i]);
        const llama_pos p = pos + (int) i;
        llama_batch_ext_set_pos(b, k, &p);
        llama_batch_ext_set_output_logits(b, k, all || i + 1 == t.size());
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
    llama_batch_ext_free(b);
    if (rc) fprintf(stderr, "decode: %d\n", rc);
    return rc == 0;
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Drafts at every position of a trajectory from `start` on, into draft.bin: how many, and the seconds they took
static int draft_all(llama_context* dc, const std::vector<llama_token>& all, std::vector<float>& taps, int rows, int start, int nv, const std::string& dir, double& t_draft) {
    const size_t ne = taps.size() / rows / 5;
    int drafts = 0;
    double t0 = now();
    auto* mem = llama_get_memory(dc);
    llama_memory_clear(mem, true);
    FILE* df = fopen((dir + "/draft.bin").c_str(), "wb");
    auto* b = llama_batch_ext_init(dc);
    const auto inject = [&](int from, int to) {
        for (int at = from; at < to; at += 512) {
            const int n = std::min(512, to - at);
            llama_batch_ext_clear(b);
            for (int i = 0; i < n; ++i) {
                const int k = llama_batch_ext_add_embd(b, 0, {&taps[(size_t) (at + i) * 5 * ne], 1, (size_t) 5 * ne});
                GGML_ASSERT(k >= 0);
                const llama_pos p = at + i;
                llama_batch_ext_set_pos(b, k, &p);
            }
            GGML_ASSERT(llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        }
    };

    const int first = std::max(1, start);
    inject(0, first);
    t0 = now();
    for (int p = first; p + 1 < (int) all.size(); ++p) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < 8; ++i) {
            const int k = llama_batch_ext_add_token(b, 0, i ? 4 : all[p]); // 4: the mask token
            const llama_pos q = p + i;
            llama_batch_ext_set_pos(b, k, &q);
            llama_batch_ext_set_output_logits(b, k, true);
        }
        GGML_ASSERT(llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
        --debug_passes;
        int32_t ids[8];
        float conf[8];
        const float* c = llama_get_embeddings_nextn(dc);
        for (int i = 0; i < 8; ++i) {
            const float* l = llama_get_logits_ith(dc, i);
            int a = 0;
            for (int j = 1; j < nv; ++j) if (l[j] > l[a]) a = j;
            ids[i] = a;
            conf[i] = c ? c[(size_t) i * ne] : -1.0f;
        }
        const int32_t p32 = p;
        fwrite(&p32, 4, 1, df);
        fwrite(ids, 4, 8, df);
        fwrite(conf, 4, 8, df);
        llama_memory_seq_rm(mem, 0, p, -1);
        if (p < rows) inject(p, p + 1);
        ++drafts;
    }
    t_draft = now() - t0;
    llama_batch_ext_free(b);
    fclose(df);
    return drafts;
}

int main(int argc, char** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    common_init();
    const char *list = getenv("ERGO_LIST"), *out = getenv("ERGO_OUT"), *dft = getenv("ERGO_DRAFT");
    if (!list || !out) { fprintf(stderr, "ERGO_LIST and ERGO_OUT\n"); return 1; }

    llama_backend_init();
    grab g;
    params.cb_eval = cb;
    params.cb_eval_user_data = &g;
    params.warmup = false;
    params.n_outputs_max = params.n_batch;
    params.n_outputs_max_per_seq = params.n_batch;
    params.swa_full = true;
    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (!model || !ctx) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab), ne = llama_model_n_embd(model), nl = llama_model_n_layer(model);

    if (getenv("ERGO_AHEAD")) routers = read_routers(params.model.path, nl, ne);

    llama_model* dm = nullptr;
    llama_context* dc = nullptr;
    if (dft) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        dm = llama_model_load_from_file(dft, mp);
        auto cp = llama_context_default_params();
        cp.n_ctx = params.n_ctx;
        cp.n_batch = cp.n_ubatch = 512;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 8;
        cp.n_threads = params.cpuparams.n_threads;
        cp.n_threads_batch = params.cpuparams.n_threads;
        cp.ctx_other = ctx;
        cp.swa_full = true;
        if (const char* v = getenv("ERGO_DRAFT_DEBUG")) {
            debug_passes = atoi(v);
            cp.cb_eval = debug_cb;
        }
        // layers 3 and 4 have values up to 1.9e5: a half cache overflows, and ggml-cpu's flash attention makes NaN of them even from a float32 one
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        dc = dm ? llama_init_from_model(dm, cp) : nullptr;
        if (!dc) return 1;
        llama_set_embeddings_nextn(dc, true, true);
        llama_set_causal_attn(dc, false);
    }

    if (const char* sf = getenv("ERGO_STRINGS")) {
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
        std::string name, file, gens, full;
        if (!std::getline(ls, name, '\t') || !std::getline(ls, file, '\t') || !std::getline(ls, gens, '\t')) continue;
        std::getline(ls, full, '\t');
        std::string from; // a text whose first `from` tokens are the prompt, the rest an answer: drafts start there
        std::getline(ls, from, '\t');
        const int n_gen = atoi(gens.c_str());
        std::ifstream pf(file, std::ios::binary);
        std::stringstream ss;
        ss << pf.rdbuf();
        std::vector<llama_token> toks;
        if (file.size() > 4 && file.substr(file.size() - 4) == ".i32") { // ids, another run's tokens.i32
            const std::string b = ss.str();
            toks.resize(b.size() / 4);
            memcpy(toks.data(), b.data(), toks.size() * 4);
        } else {
            toks = common_tokenize(vocab, ss.str(), false, true);
        }
        const int np = (int) toks.size();
        const std::string dir = std::string(out) + "/" + name;
        (void) !system(("mkdir -p '" + dir + "'").c_str());
        fprintf(stderr, "== %s: %d prompt tokens, %d to generate\n", name.c_str(), np, n_gen);

        if (atoi(full.c_str()) == 4) { // drafts only: the prompt file is another run's tokens.i32, its taps.f32 beside it
            std::ifstream tf(file.substr(0, file.rfind('/') + 1) + "taps.f32", std::ios::binary | std::ios::ate);
            std::vector<float> taps((size_t) tf.tellg() / 4);
            tf.seekg(0);
            tf.read((char*) taps.data(), taps.size() * 4);
            double t = 0;
            const int rows = (int) (taps.size() / 5 / ne), n = draft_all(dc, toks, taps, rows, from.empty() ? 1 : atoi(from.c_str()), nv, dir, t);
            save(dir + "/tokens.i32", toks.data(), toks.size());
            fprintf(stderr, "   %d drafts %.1f s\n", n, t);
            continue;
        }

        g = grab{};
        g.full = atoi(full.c_str());
        llama_memory_clear(llama_get_memory(ctx), true);
        double t0 = now();
        if (!np || !feed(ctx, toks, 0, true)) return 1;
        const double t_prompt = now() - t0;
        nlohmann::json index;
        std::vector<int32_t> top(np);
        for (int i = 0; i < np; ++i) {
            const float* l = llama_get_logits_ith(ctx, i);
            for (int j = 1; j < nv; ++j) if (l[j] > l[top[i]]) top[i] = j;
        }
        save(dir + "/argmax.i32", top.data(), top.size());
        save(dir + "/last_logits.f32", llama_get_logits_ith(ctx, np - 1), nv);
        index["argmax.i32"] = {np};
        index["last_logits.f32"] = {nv};
        for (auto& [k, v] : g.more) {
            save(dir + "/" + k + ".f32", v.data(), v.size());
            index[k + ".f32"] = {np, v.size() / np};
        }
        g.more.clear();
        if (g.full == 1 || g.full == 2) {
            index["logits.f32"] = {np, nv};
            for (auto& [il, v] : g.l_out) index["l_out-" + std::to_string(il) + ".f32"] = {np, ne};
            for (auto& [il, v] : g.l_out) save(dir + "/l_out-" + std::to_string(il) + ".f32", v.data(), v.size());
            std::ofstream f(dir + "/logits.f32", std::ios::binary);
            for (int i = 0; i < np; ++i) f.write((const char*) llama_get_logits_ith(ctx, i), nv * 4);
            for (int il = 0; il < nl; ++il) if (!tap_of(il)) g.l_out.erase(il);
        }
        g.full = 0;
        FILE* gf = fopen((dir + "/gen.tsv").c_str(), "w");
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
        const double t_gen = now() - t0;

        const int rows = (int) g.route.begin()->second.size() / 8, nm = (int) g.route.size();
        std::vector<uint8_t> r((size_t) rows * nm * 8);
        int m = 0;
        for (auto& [il, v] : g.route) {
            GGML_ASSERT((int) v.size() == rows * 8);
            for (int i = 0; i < rows; ++i) memcpy(&r[((size_t) i * nm + m) * 8], &v[i * 8], 8);
            ++m;
        }
        std::vector<float> taps((size_t) rows * 5 * ne);
        for (int k = 0; k < 5; ++k) {
            auto& v = g.l_out[TAPS[k] - 1];
            if (v.size() != (size_t) rows * ne) {
                fprintf(stderr, "l_out-%d: %zu rows, %d routed\n", TAPS[k] - 1, v.size() / ne, rows);
                return 1;
            }
            for (int i = 0; i < rows; ++i) memcpy(&taps[((size_t) i * 5 + k) * ne], &v[(size_t) i * ne], ne * 4);
        }
        if (!routers.empty()) {
            std::vector<uint16_t> ai((size_t) rows * nm * 48);
            std::vector<float> as(ai.size());
            for (int l = 0; l < nm; ++l) {
                auto& v = g.ahead_id[l + nl - nm];
                auto& w = g.ahead_s[l + nl - nm];
                GGML_ASSERT(v.size() == (size_t) rows * 48);
                for (int i = 0; i < rows; ++i) {
                    memcpy(&ai[((size_t) i * nm + l) * 48], &v[(size_t) i * 48], 96);
                    memcpy(&as[((size_t) i * nm + l) * 48], &w[(size_t) i * 48], 192);
                }
            }
            save(dir + "/ahead.u16", ai.data(), ai.size());
            save(dir + "/ahead.f32", as.data(), as.size());
            index["ahead.u16"] = index["ahead.f32"] = {rows, nm, 3, 16};
        }
        save(dir + "/tokens.i32", all.data(), all.size());
        save(dir + "/route.u8", r.data(), r.size());
        save(dir + "/taps.f32", taps.data(), taps.size());

        index["tokens.i32"] = {all.size()};
        index["route.u8"] = {rows, nm, 8};
        index["taps.f32"] = {rows, 5, ne};
        std::ofstream(dir + "/index.json") << index.dump(1) << "\n";

        const int start = from.empty() ? np - 1 : atoi(from.c_str());
        double t_draft = 0;
        const int drafts = dc ? draft_all(dc, all, taps, rows, start, nv, dir, t_draft) : 0;

        FILE* mf = fopen((dir + "/meta.txt").c_str(), "w");
        fprintf(mf, "prompt %d\ngenerated %d\nrows %d\nmoe_layers %d\nprompt_s %.3f\ngen_s %.3f\ngen_tok_s %.3f\ndrafts %d\ndraft_s %.3f\n",
                from.empty() ? np : atoi(from.c_str()), made, rows, nm, t_prompt, t_gen, made > 1 ? (made - 1) / t_gen : 0.0, drafts, t_draft);
        fclose(mf);
        fprintf(stderr, "   %d made, %.2f s prompt, %.3f tok/s, %d drafts %.1f s\n", made, t_prompt, made > 1 ? (made - 1) / t_gen : 0.0, drafts, t_draft);
    }
    if (dc) llama_free(dc);
    if (dm) llama_model_free(dm);
    return 0;
}

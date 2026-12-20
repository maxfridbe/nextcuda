// nc-vis-ref: llama.cpp's mtmd (pixtral: NemoChonk's mmproj) as the parity reference of the nemochonk engine's vision tower. Only the
// model's vocabulary and settings are read (vocab_only): the pictures go through mtmd's preprocessing, the ViT and the
// aligner on the CPU, and these float32 files are written to NC_OUT for each picture k (argument order):
//   image-<k>.f32          the picture's block [n][n_embd]: (rows of the merger and projector, [IMG_BREAK]) x h, the last
//                          row's break left out ([IMG_END] follows as text)
//   image-<k>.txt          n
//   image-<k>.pixels.f32   the ViT's input picture [3][h][w] (inp_raw, read where the patch product's im2col takes it)
//   image-<k>.unfold.f32   the patch merger's input [rows][2048 * 4] (the second im2col)
//   image-<k>.vit.f32      the ViT's output [n_patches][2048] (the last block's "layer_out")
//   image-<k>.shapes.txt   each captured tensor's ggml shape
//
//   build.sh builds it beside ds41-ref; run it in the llama.cpp image, the model's and the pictures' folders mounted:
//   nc-vis-ref MODEL.gguf MMPROJ.gguf PIC...
// For a float32 reference the projector's BF16 tensors are made F32 first (llama.cpp's CPU products round the
// activations to a BF16 weight's type): the engine's tower is float32 throughout.
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

struct Cap {
    std::string pre;
    int im2col = 0;
    bool vit = false;
    std::ofstream shapes;
};

static void write_tensor(Cap* c, ggml_tensor* t, const std::string& what) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        std::fprintf(stderr, "nc-vis-ref: %s (%s) is not contiguous float32, not written\n", what.c_str(), t->name);
        return;
    }
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    std::ofstream(c->pre + "." + what + ".f32", std::ios::binary).write((const char*) v.data(), v.size() * sizeof(float));
    c->shapes << what << " " << t->name << " " << t->ne[0] << " " << t->ne[1] << " " << t->ne[2] << " " << t->ne[3] << "\n";
}

static bool on_tensor(ggml_tensor* t, bool ask, void* ud) {
    auto* c = (Cap*) ud;
    const bool im2col = t->op == GGML_OP_IM2COL;
    // the last block's output (pixtral has no post norm: the ViT's output is block 29's layer_out)
    const bool vit = std::strcmp(t->name, "layer_out-29") == 0;
    if (ask) return im2col || vit;
    if (im2col) {
        // the first: the patch product's (its input: the picture); the second: the merger's 2 x 2 unfold
        if (c->im2col == 0) write_tensor(c, t->src[1], "pixels");
        else write_tensor(c, t, "unfold");
        c->im2col++;
    } else if (vit && !c->vit) {
        write_tensor(c, t, "vit");
        c->vit = true;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "nc-vis-ref MODEL.gguf MMPROJ.gguf PIC...\n");
        return 2;
    }
    const std::string out = std::getenv("NC_OUT") ? std::getenv("NC_OUT") : ".";
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        std::fprintf(stderr, "nc-vis-ref: %s does not load\n", argv[1]);
        return 1;
    }
    Cap cap;
    mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = false;
    p.n_threads = (int) std::thread::hardware_concurrency();
    p.warmup = false;
    // mtmd's own cap (46 x 46 x 4 patches: 2,116 merged positions) unless NC_MAX_TOKENS
    if (std::getenv("NC_MAX_TOKENS")) p.image_max_tokens = std::atoi(std::getenv("NC_MAX_TOKENS"));
    // plain attention (the CPU's flash attention keeps K and V in half precision)
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.cb_eval = on_tensor;
    p.cb_eval_user_data = &cap;
    mtmd_context* ctx = mtmd_init_from_file(argv[2], model, p);
    if (!ctx) {
        std::fprintf(stderr, "nc-vis-ref: %s does not load\n", argv[2]);
        return 1;
    }
    // (the vocabulary alone: the width from the environment, NemoChonk's by default)
    const int n_embd = std::getenv("NC_EMBD") ? std::atoi(std::getenv("NC_EMBD")) : 3072;
    for (int k = 0; k + 3 < argc; ++k) {
        auto w = mtmd_helper_bitmap_init_from_file(ctx, argv[3 + k], false, mtmd_helper_init_opt_default());
        if (!w.bitmap) {
            std::fprintf(stderr, "nc-vis-ref: %s does not read\n", argv[3 + k]);
            return 1;
        }
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text text{prompt.c_str(), prompt.size(), false, false};
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const mtmd_bitmap* bm = w.bitmap;
        if (mtmd_tokenize(ctx, chunks, &text, &bm, 1) != 0) {
            std::fprintf(stderr, "nc-vis-ref: tokenize failed\n");
            return 1;
        }
        cap.pre = out + "/image-" + std::to_string(k);
        cap.im2col = 0;
        cap.vit = false;
        cap.shapes = std::ofstream(cap.pre + ".shapes.txt");
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            const size_t n = mtmd_input_chunk_get_n_tokens(c);
            if (mtmd_encode_chunk(ctx, c) != 0) {
                std::fprintf(stderr, "nc-vis-ref: encode failed\n");
                return 1;
            }
            const float* e = mtmd_get_output_embd(ctx);
            std::ofstream(cap.pre + ".f32", std::ios::binary).write((const char*) e, n * n_embd * sizeof(float));
            std::ofstream(cap.pre + ".txt") << n << "\n";
            std::fprintf(stderr, "nc-vis-ref: %s: %zu positions\n", argv[3 + k], n);
        }
        cap.shapes.close();
        mtmd_input_chunks_free(chunks);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

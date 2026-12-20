// ns_cublas_lazy.cu: cuBLAS opened when first called, not linked. Every kernel library calls the cuBLAS functions below
// (their exported names: cublasCreate is cublasCreate_v2 ...); these definitions stand in for them and forward to the real
// library, opened on first use by its name (libcublas.so.N / cublas64_N.dll, N the toolkit's major version; the copy a
// packaged program brings beside it is already loaded by then, nextcuda-sys's preload). So a library loads where cuBLAS is
// not installed, and only a path that calls it needs it: a single-model program ships without cuBLAS's 600 MB.
//
// No cuBLAS header here: the parameters as the C ABI passes them (handles and descriptors are pointers, the enums int,
// sizes 64-bit), so no prototype has to match the headers' spelling. A function the library lacks, or a library that is
// not there, answers CUBLAS_STATUS_NOT_INITIALIZED (1) and says why once on stderr.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

constexpr int kNotInitialized = 1;
constexpr int kMajor = CUDA_VERSION / 1000;

void* open_lib(bool lt) {
    // NS_NO_CUBLAS=1: as if it were not installed (what a program packed without it meets)
    if (const char* e = std::getenv("NS_NO_CUBLAS"); e && e[0] == '1') return nullptr;
    char name[64];
#ifdef _WIN32
    std::snprintf(name, sizeof name, lt ? "cublasLt64_%d.dll" : "cublas64_%d.dll", kMajor);
    return (void*) LoadLibraryA(name);
#else
    std::snprintf(name, sizeof name, lt ? "libcublasLt.so.%d" : "libcublas.so.%d", kMajor);
    void* h = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen(lt ? "libcublasLt.so" : "libcublas.so", RTLD_NOW | RTLD_GLOBAL);
    return h;
#endif
}

void* sym(bool lt, const char* fn) {
    static std::once_flag once[2];
    static void* lib[2] = {nullptr, nullptr};
    std::call_once(once[lt], [lt] {
        lib[lt] = open_lib(lt);
        if (!lib[lt])
            std::fprintf(stderr, "[nextcuda: cuBLAS%s %d not found - install the CUDA toolkit's, or put it in cuda/ beside the program]\n",
                         lt ? "Lt" : "", kMajor);
    });
    if (!lib[lt]) return nullptr;
#ifdef _WIN32
    void* p = (void*) GetProcAddress((HMODULE) lib[lt], fn);
#else
    void* p = dlsym(lib[lt], fn);
#endif
    if (!p) std::fprintf(stderr, "[nextcuda: cuBLAS has no %s]\n", fn);
    return p;
}

}  // namespace

typedef void* H;     // a handle or descriptor
typedef int E;       // an enum
typedef int64_t I64;
typedef uint64_t U64;

// each stand-in: the real function looked up once, the call forwarded
#define NS_FWD(LT, NAME, PARAMS, ARGS)                                                   \
    extern "C" int NAME PARAMS {                                                        \
        typedef int(*F) PARAMS;                                                         \
        static F f = (F) sym(LT, #NAME);                                                \
        return f ? f ARGS : kNotInitialized;                                            \
    }

NS_FWD(false, cublasCreate_v2, (H* h), (h))
NS_FWD(false, cublasDestroy_v2, (H h), (h))
NS_FWD(false, cublasSetStream_v2, (H h, cudaStream_t s), (h, s))
NS_FWD(false, cublasSetMathMode, (H h, E m), (h, m))
NS_FWD(false, cublasSetWorkspace_v2, (H h, void* w, size_t n), (h, w, n))
NS_FWD(false, cublasSgemm_v2,
       (H h, E ta, E tb, int m, int n, int k, const float* al, const float* A, int lda, const float* B, int ldb, const float* be, float* C, int ldc),
       (h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc))
NS_FWD(false, cublasGemmEx,
       (H h, E ta, E tb, int m, int n, int k, const void* al, const void* A, E at, int lda, const void* B, E bt, int ldb, const void* be, void* C, E ct,
        int ldc, E comp, E algo),
       (h, ta, tb, m, n, k, al, A, at, lda, B, bt, ldb, be, C, ct, ldc, comp, algo))
NS_FWD(false, cublasGemmStridedBatchedEx,
       (H h, E ta, E tb, int m, int n, int k, const void* al, const void* A, E at, int lda, long long sa, const void* B, E bt, int ldb, long long sb,
        const void* be, void* C, E ct, int ldc, long long sc, int batch, E comp, E algo),
       (h, ta, tb, m, n, k, al, A, at, lda, sa, B, bt, ldb, sb, be, C, ct, ldc, sc, batch, comp, algo))

NS_FWD(true, cublasLtCreate, (H* h), (h))
NS_FWD(true, cublasLtDestroy, (H h), (h))
NS_FWD(true, cublasLtMatmulDescCreate, (H* d, E comp, E scale), (d, comp, scale))
NS_FWD(true, cublasLtMatmulDescDestroy, (H d), (d))
NS_FWD(true, cublasLtMatmulDescSetAttribute, (H d, E attr, const void* buf, size_t n), (d, attr, buf, n))
NS_FWD(true, cublasLtMatrixLayoutCreate, (H* l, E type, U64 rows, U64 cols, I64 ld), (l, type, rows, cols, ld))
NS_FWD(true, cublasLtMatrixLayoutDestroy, (H l), (l))
NS_FWD(true, cublasLtMatmulPreferenceCreate, (H* p), (p))
NS_FWD(true, cublasLtMatmulPreferenceDestroy, (H p), (p))
NS_FWD(true, cublasLtMatmulPreferenceSetAttribute, (H p, E attr, const void* buf, size_t n), (p, attr, buf, n))
NS_FWD(true, cublasLtMatmulAlgoGetHeuristic,
       (H h, H op, H a, H b, H c, H d, H pref, int want, void* results, int* got), (h, op, a, b, c, d, pref, want, results, got))
NS_FWD(true, cublasLtMatmul,
       (H h, H op, const void* al, const void* A, H ad, const void* B, H bd, const void* be, const void* C, H cd, void* D, H dd, const void* algo, void* ws,
        size_t wss, cudaStream_t s),
       (h, op, al, A, ad, B, bd, be, C, cd, D, dd, algo, ws, wss, s))

// ns.cu: the devices, memory and copies of the C ABI (ns.h) on CUDA. Kernels are called through their own wrappers
// (kernels/<kind>/<arch>/*.cu), each taking the ns_gpu's stream.
#include "ns.h"
#include "ns_internal.hpp"

#include <cuda.h>
#include <algorithm>
#include <map>
#include <string>
#include <mutex>
#include <vector>
#include <unordered_map>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {
thread_local std::string g_err;

int count() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

// make GPU g current for this thread (every call: threads are not tied to a GPU)
inline cudaError_t use(ns_gpu* g) { return cudaSetDevice(g->dev); }
}  // namespace

int ns_fail(const std::string& what) {
    g_err = what;
    return -1;
}

int ns_cuda(cudaError_t e, const char* what) {
    return ns_fail(std::string(what) + ": " + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
}

extern "C" {

const char* ns_last_error(void) { return g_err.c_str(); }
const char* ns_version(void) { return "nextcuda 0.1"; }

int ns_gpu_count(void) { return count(); }

int ns_gpu_name(int index, char* buf, size_t len) {
    cudaDeviceProp p;
    NS_CU(cudaGetDeviceProperties(&p, index));
    std::snprintf(buf, len, "%s", p.name);
    return 0;
}

// GPU `index`'s multiprocessors and their clock (MHz): how much it computes
int ns_gpu_units(int index, int* units, int* mhz) {
    int sm = 0, khz = 0;
    NS_CU(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, index));
    NS_CU(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, index));
    *units = sm;
    *mhz = khz / 1000;
    return 0;
}

// GPU `index`'s compute capability, major * 10 + minor (86, 120)
int ns_gpu_cc(int index, int* cc) {
    int major = 0, minor = 0;
    NS_CU(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, index));
    NS_CU(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, index));
    *cc = major * 10 + minor;
    return 0;
}

// GPU `index`'s memory in all and its compute capability, with no context opened (cudaGetDeviceProperties): what a
// silo variant's match rule reads, and the card's size a memory plan starts from
int ns_gpu_props(int index, uint64_t* total_bytes, int* cc) {
    cudaDeviceProp p;
    NS_CU(cudaGetDeviceProperties(&p, index));
    *total_bytes = (uint64_t) p.totalGlobalMem;
    *cc = p.major * 10 + p.minor;
    return 0;
}

// the PCI address of GPU `index` ("0000:09:00.0") into buf
int ns_gpu_pci(int index, char* buf, size_t len) {
    char id[32] = {0};
    NS_CU(cudaDeviceGetPCIBusId(id, (int) sizeof id, index));
    std::string a(id);
    for (auto& c : a) c = (char) std::tolower((unsigned char) c);
    // "00000000:09:00.0" -> "0000:09:00.0"
    const auto colon = a.find(':');
    if (colon != std::string::npos && colon > 4) a = a.substr(colon - 4);
    std::snprintf(buf, len, "%s", a.c_str());
    return 0;
}

int ns_gpu_open(int index, ns_gpu** out) {
    NS_TRY
    const int n = count();
    if (index < 0 || index >= n) return ns_fail("no GPU " + std::to_string(index) + " (" + std::to_string(n) + " found)");
    NS_CU(cudaSetDevice(index));
    auto* g = new ns_gpu();
    g->dev = index;
    const char* pf = getenv("NS_PROFILE");
    g->stamps = pf && std::string(pf) == "gpu";
    if (cudaStreamCreateWithFlags(&g->q, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&g->cq, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&g->cq2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&g->aux, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&g->aux_fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&g->aux_join, cudaEventDisableTiming) != cudaSuccess) {
        delete g;
        return ns_fail("creating the GPU's streams failed");
    }
    // tickets are events kept in a ring (the host never waits on one: the device orders by them)
    g->ev.resize(1 << 12);
    for (auto& e : g->ev) cudaEventCreateWithFlags(&e, g->stamps ? cudaEventDefault : cudaEventDisableTiming);
    *out = g;
    return 0;
    NS_CATCH
}

void ns_gpu_close(ns_gpu* g) {
    if (!g) return;
    cudaSetDevice(g->dev);
    cudaStreamSynchronize(g->q);
    cudaStreamSynchronize(g->cq);
    cudaStreamSynchronize(g->cq2);
    cudaStreamSynchronize(g->aux);
    for (auto e : g->ev) cudaEventDestroy(e);
    cudaEventDestroy(g->aux_fork);
    cudaEventDestroy(g->aux_join);
    cudaStreamDestroy(g->q);
    cudaStreamDestroy(g->cq);
    cudaStreamDestroy(g->cq2);
    cudaStreamDestroy(g->aux);
    delete g;
}

void* ns_gpu_queue(ns_gpu* g) { return (void*) g->q; }

int ns_gpu_memory(ns_gpu* g, uint64_t* total, int64_t* free_bytes) {
    NS_CU(use(g));
    size_t f = 0, t = 0;
    NS_CU(cudaMemGetInfo(&f, &t));
    *total = t;
    *free_bytes = (int64_t) f;
    return 0;
}

int ns_alloc(ns_gpu* g, size_t bytes, void** out) {
    NS_CU(use(g));
    cudaError_t e = cudaMalloc(out, bytes ? bytes : 1);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return ns_fail("device allocation of " + std::to_string(bytes) + " bytes failed: " + cudaGetErrorString(e));
    }
    return 0;
}

int ns_free(ns_gpu* g, void* p) {
    NS_CU(use(g));
    // the stream is in order: work queued on p runs first
    NS_CU(cudaStreamSynchronize(g->q));
    NS_CU(cudaFree(p));
    return 0;
}

int ns_alloc_host(ns_gpu* g, size_t bytes, void** out) {
    NS_CU(use(g));
    cudaError_t e = cudaMallocHost(out, bytes ? bytes : 1);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return ns_fail("pinned host allocation of " + std::to_string(bytes) + " bytes failed: " + cudaGetErrorString(e));
    }
    return 0;
}

int ns_free_host(ns_gpu* g, void* p) {
    NS_CU(use(g));
    NS_CU(cudaStreamSynchronize(g->q));
    NS_CU(cudaFreeHost(p));
    return 0;
}

// queued on the GPU's stream (in order); a pageable host source is staged by the driver before the call returns
int ns_copy_to(ns_gpu* g, void* dst, const void* src, size_t bytes) {
    NS_CU(use(g));
    NS_CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g->q));
    return 0;
}

int ns_copy_from(ns_gpu* g, void* dst, const void* src, size_t bytes) {
    NS_CU(use(g));
    NS_CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g->q));
    return 0;
}

int ns_copy_dev(ns_gpu* g, void* dst, const void* src, size_t bytes) {
    NS_CU(use(g));
    // (cudaMemcpyDefault: either side may be pinned host memory's device address - an upload slot - as well as VRAM)
    NS_CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, g->q));
    return 0;
}

int ns_copy_2d(ns_gpu* g, void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height) {
    NS_CU(use(g));
    NS_CU(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, g->q));
    return 0;
}

// Copies beside the GPU's work. The order between the streams is kept on the device (events, cudaStreamWaitEvent):
// the host never waits on an event.
static int64_t keep(ns_gpu* g, cudaStream_t s) {
    const int64_t t = g->next_ev++;
    cudaEventRecord(g->ev[t % g->ev.size()], s);
    return t;
}

// a ticket for everything submitted to the GPU's stream so far
int ns_mark(ns_gpu* g, int64_t* ticket) {
    NS_CU(use(g));
    *ticket = keep(g, g->q);
    return 0;
}

// bytes from src to dst on copy lane `lane` (0 or 1), after the `ndeps` tickets `after`; its own ticket
int ns_stream_copy(ns_gpu* g, void* dst, const void* src, size_t bytes, const int64_t* after, int ndeps, int lane, int64_t* ticket) {
    NS_CU(use(g));
    cudaStream_t s = lane ? g->cq2 : g->cq;
    for (int i = 0; i < ndeps; ++i) NS_CU(cudaStreamWaitEvent(s, g->ev[after[i] % g->ev.size()], 0));
    NS_CU(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s));
    *ticket = keep(g, s);
    return 0;
}

// `n` copies (dsts[i] <- srcs[i], sizes[i] bytes) in one call on copy lane `lane`, after the tickets `after`; one ticket
// after them all (cudaMemcpyBatchAsync: the driver's work for many small copies done once)
int ns_stream_copy_batch(ns_gpu* g, void* const* dsts, const void* const* srcs, const size_t* sizes, size_t n, const int64_t* after, int ndeps, int lane, int64_t* ticket) {
    NS_CU(use(g));
    cudaStream_t s = lane ? g->cq2 : g->cq;
    for (int i = 0; i < ndeps; ++i) NS_CU(cudaStreamWaitEvent(s, g->ev[after[i] % g->ev.size()], 0));
    if (n > 0) {
        cudaMemcpyAttributes a = {};
        a.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t idx = 0;
        NS_CU(cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &a, &idx, 1, s));
    }
    *ticket = keep(g, s);
    return 0;
}

// a timestamp: an event on the GPU's stream (its time is when the work before it ended); its ticket
int ns_stamp(ns_gpu* g, int64_t* ticket) {
    NS_CU(use(g));
    // inside a capture: an external event record node (a real timestamp each time the graph runs)
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (g->stamps && cudaStreamIsCapturing(g->q, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusActive) {
        const int64_t t = g->next_ev++;
        NS_CU(cudaEventRecordWithFlags(g->ev[t % g->ev.size()], g->q, cudaEventRecordExternal));
        *ticket = t;
        return 0;
    }
    *ticket = keep(g, g->q);
    return 0;
}

// nanoseconds between tickets t0 and t1 (stamps; waits for them - profiling only, with NS_PROFILE=gpu)
int ns_elapsed(ns_gpu* g, int64_t t0, int64_t t1, double* ns) {
    NS_CU(use(g));
    if (!g->stamps) return ns_fail("ns_elapsed needs NS_PROFILE=gpu");
    float ms = 0;
    NS_CU(cudaEventSynchronize(g->ev[t1 % g->ev.size()]));
    NS_CU(cudaEventElapsedTime(&ms, g->ev[t0 % g->ev.size()], g->ev[t1 % g->ev.size()]));
    *ns = (double) ms * 1e6;
    return 0;
}

// Graphs: the work queued on the GPU's stream between ns_capture_begin and ns_capture_launch recorded (not run), then
// launched as one graph - a thousand kernels one entry in the stream's queue, so the host never waits on a full queue
// and queues the other GPU's work. Nothing between them may allocate or wait (the capture is the thread's own).
// independent work on a second stream (llamAmpere's aux stream: the shared expert beside the routed ones). ns_aux_begin:
// the work so far ordered before it, then every launch (they all go to g->q) lands on the aux stream; ns_aux_end: back
// to the work stream, not waiting; ns_aux_wait: the work stream waits for what the aux stream was given. Inside a graph
// capture the aux stream joins the capture by the event, so the graph gets two branches. Not nested.
int ns_aux_begin(ns_gpu* g) {
    NS_CU(use(g));
    if (g->main_q) return ns_fail("ns_aux_begin: already on the aux stream");
    NS_CU(cudaEventRecord(g->aux_fork, g->q));
    NS_CU(cudaStreamWaitEvent(g->aux, g->aux_fork, 0));
    g->main_q = g->q;
    g->q = g->aux;
    return 0;
}

int ns_aux_end(ns_gpu* g) {
    NS_CU(use(g));
    if (!g->main_q) return ns_fail("ns_aux_end: not on the aux stream");
    NS_CU(cudaEventRecord(g->aux_join, g->aux));
    g->q = g->main_q;
    g->main_q = nullptr;
    return 0;
}

int ns_aux_wait(ns_gpu* g) {
    NS_CU(use(g));
    NS_CU(cudaStreamWaitEvent(g->q, g->aux_join, 0));
    return 0;
}

int ns_capture_begin(ns_gpu* g) {
    NS_CU(use(g));
    NS_CU(cudaStreamBeginCapture(g->q, cudaStreamCaptureModeThreadLocal));
    return 0;
}

int ns_capture_launch(ns_gpu* g) {
    NS_CU(use(g));
    cudaGraph_t graph = nullptr;
    NS_CU(cudaStreamEndCapture(g->q, &graph));
    cudaGraphExec_t exec = nullptr;
    const cudaError_t e = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess) return ns_cuda(e, "cudaGraphInstantiate");
    const cudaError_t l = cudaGraphLaunch(exec, g->q);
    // (freed once it has run)
    cudaGraphExecDestroy(exec);
    if (l != cudaSuccess) return ns_cuda(l, "cudaGraphLaunch");
    return 0;
}

// as ns_capture_launch, the instantiated graph kept in *exec for the next capture of the same shape: that one only
// updates its arguments (cudaGraphExecUpdate, a few microseconds) instead of instantiating again. A per-token decode
// pass is the same kernels with new positions each time (llamAmpere / llama.cpp's CUDA graphs). *exec 0 at first;
// ns_capture_drop frees it.
// NS_GRAPH_FP=1 (a debugging aid): each captured graph's nodes fingerprinted against the last capture of the same exec
// slot; the kernels whose launch (grid, block, shared memory, an argument's bytes) or copies (pointers, sizes) differ are
// counted and listed every 64 captures - what keeps a pass from being replayed as it is
typedef CUresult (*fn_param_info)(CUfunction, size_t, size_t*, size_t*);
struct FpNode { std::string what; std::vector<uint64_t> parts; };
static std::map<void*, std::vector<FpNode>> g_fp_last;
static std::map<std::string, long> g_fp_diff;
static long g_fp_n = 0;
static uint64_t fp_mix(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= ((const unsigned char*) p)[i]; h *= 1099511628211ull; }
    return h;
}
static void fp_graph(void* key, cudaGraph_t graph) {
    static fn_param_info pinfo = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        cudaDriverEntryPointQueryResult q;
        void* f = nullptr;
        if (cudaGetDriverEntryPointByVersion("cuFuncGetParamInfo", &f, 12040, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess) pinfo = (fn_param_info) f;
    }
    size_t n = 0;
    cudaGraphGetNodes(graph, nullptr, &n);
    std::vector<cudaGraphNode_t> nodes(n);
    cudaGraphGetNodes(graph, nodes.data(), &n);
    std::vector<FpNode> cur;
    for (auto nd : nodes) {
        cudaGraphNodeType ty;
        cudaGraphNodeGetType(nd, &ty);
        FpNode f;
        if (ty == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams kp;
            cudaGraphKernelNodeGetParams(nd, &kp);
            const char* name = nullptr;
            cudaFuncGetName(&name, kp.func);
            f.what = name ? name : "?";
            uint64_t launch[7] = {kp.gridDim.x, kp.gridDim.y, kp.gridDim.z, kp.blockDim.x, kp.blockDim.y, kp.blockDim.z, kp.sharedMemBytes};
            f.parts.push_back(fp_mix(launch, sizeof launch));
            cudaFunction_t cf = nullptr;
            if (pinfo && cudaGetFuncBySymbol(&cf, kp.func) == cudaSuccess) {
                for (size_t i = 0; i < 64; ++i) {
                    size_t off = 0, sz = 0;
                    if (pinfo((CUfunction) cf, i, &off, &sz) != CUDA_SUCCESS) break;
                    f.parts.push_back(fp_mix(kp.kernelParams[i], sz));
                }
            }
        } else if (ty == cudaGraphNodeTypeMemcpy) {
            cudaMemcpy3DParms mp;
            cudaGraphMemcpyNodeGetParams(nd, &mp);
            f.what = "memcpy";
            uint64_t v[5] = {(uint64_t) mp.srcPtr.ptr, (uint64_t) mp.dstPtr.ptr, mp.extent.width, mp.extent.height, (uint64_t) mp.kind};
            f.parts.push_back(fp_mix(&v[0], 8)); f.parts.push_back(fp_mix(&v[1], 8)); f.parts.push_back(fp_mix(&v[2], 24));
        } else if (ty == cudaGraphNodeTypeMemset) {
            cudaMemsetParams mp;
            cudaGraphMemsetNodeGetParams(nd, &mp);
            f.what = "memset";
            uint64_t v[4] = {(uint64_t) mp.dst, mp.value, mp.width, mp.height};
            f.parts.push_back(fp_mix(v, sizeof v));
        } else {
            f.what = "node" + std::to_string((int) ty);
        }
        cur.push_back(f);
    }
    auto it = g_fp_last.find(key);
    if (it != g_fp_last.end()) {
        const auto& last = it->second;
        if (last.size() != cur.size()) {
            g_fp_diff["(node count " + std::to_string(last.size()) + " -> " + std::to_string(cur.size()) + ")"]++;
        } else {
            for (size_t i = 0; i < cur.size(); ++i) {
                if (last[i].what != cur[i].what) { g_fp_diff["(order differs at " + cur[i].what + ")"]++; break; }
                for (size_t j = 0; j < cur[i].parts.size() && j < last[i].parts.size(); ++j)
                    if (cur[i].parts[j] != last[i].parts[j]) g_fp_diff[cur[i].what + (j == 0 ? " [launch]" : " [arg " + std::to_string(j - 1) + "]")]++;
            }
        }
    }
    g_fp_last[key] = cur;
    if (++g_fp_n % 64 == 0) {
        fprintf(stderr, "[graph fp] %ld captures; differing since the last of each slot (%zu nodes):\n", g_fp_n, cur.size());
        for (auto& kv : g_fp_diff) fprintf(stderr, "  %6ld  %s\n", kv.second, kv.first.c_str());
        g_fp_diff.clear();
    }
}

// as ns_capture_launch_keep, another kept exec (`drop`, or 0) destroyed once the capture has ended and before this one
// is instantiated: a cache's eviction (cudaGraphExecDestroy during the capture invalidates it; after the instantiation,
// both execs' memory is wanted at once - out of memory where the context took the card's room)
static int capture_launch_keep(ns_gpu* g, void** exec, void* drop);
int ns_capture_launch_keep(ns_gpu* g, void** exec) {
    return capture_launch_keep(g, exec, nullptr);
}
int ns_capture_launch_keep_drop(ns_gpu* g, void** exec, void* drop) {
    return capture_launch_keep(g, exec, drop);
}
static int capture_launch_keep(ns_gpu* g, void** exec, void* drop) {
    NS_CU(use(g));
    cudaGraph_t graph = nullptr;
    const cudaError_t ec = cudaStreamEndCapture(g->q, &graph);
    if (drop) cudaGraphExecDestroy((cudaGraphExec_t) drop);
    NS_CU(ec);
    static const bool fp = getenv("NS_GRAPH_FP") && getenv("NS_GRAPH_FP")[0] == '1';
    if (fp) fp_graph(*exec, graph);
    // NS_GRAPH_COUNT=1: each captured graph's node count, by kind (stderr; the first 12 graphs)
    static const bool cnt = getenv("NS_GRAPH_COUNT") && getenv("NS_GRAPH_COUNT")[0] == '1';
    if (cnt) {
        static int shown = 0;
        size_t n = 0;
        cudaGraphGetNodes(graph, nullptr, &n);
        if (shown++ < 12 && n > 0) {
            cudaGraphNode_t* nodes = (cudaGraphNode_t*) malloc(n * sizeof(cudaGraphNode_t));
            cudaGraphGetNodes(graph, nodes, &n);
            int kinds[16] = {0};
            std::map<std::string, int> names;
            for (size_t i = 0; i < n; ++i) {
                cudaGraphNodeType ty;
                cudaGraphNodeGetType(nodes[i], &ty);
                if ((int) ty < 16) kinds[(int) ty]++;
                if (ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeParams kp;
                    const char* nm = nullptr;
                    if (cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess && cudaFuncGetName(&nm, kp.func) == cudaSuccess && nm) names[nm]++;
                    else { cudaGetLastError(); names["?"]++; }
                }
            }
            if (getenv("NS_GRAPH_COUNT")[1] == 'n') {
                std::vector<std::pair<int, std::string>> v;
                for (auto& kv : names) v.push_back({kv.second, kv.first});
                std::sort(v.rbegin(), v.rend());
                for (auto& x : v) fprintf(stderr, "[graph kernels] %5d %.110s\n", x.first, x.second.c_str());
            }
            free(nodes);
            fprintf(stderr, "[graph count] %zu nodes: kernel %d, memcpy %d, memset %d, other %zu\n", n, kinds[cudaGraphNodeTypeKernel], kinds[cudaGraphNodeTypeMemcpy],
                    kinds[cudaGraphNodeTypeMemset], n - kinds[cudaGraphNodeTypeKernel] - kinds[cudaGraphNodeTypeMemcpy] - kinds[cudaGraphNodeTypeMemset]);
        }
    }
    cudaGraphExec_t ex = (cudaGraphExec_t) *exec;
    if (ex) {
        cudaGraphExecUpdateResultInfo info;
        if (cudaGraphExecUpdate(ex, graph, &info) != cudaSuccess) {
            cudaGetLastError();
            cudaGraphExecDestroy(ex);
            ex = nullptr;
        }
    }
    if (!ex) {
        const cudaError_t e = cudaGraphInstantiate(&ex, graph, 0);
        if (e != cudaSuccess) {
            cudaGraphDestroy(graph);
            *exec = nullptr;
            return ns_cuda(e, "cudaGraphInstantiate");
        }
    }
    cudaGraphDestroy(graph);
    *exec = (void*) ex;
    NS_CU(cudaGraphLaunch(ex, g->q));
    return 0;
}

// a kept graph launched again as it is (its kernels' arguments as captured: what changes lives in device memory)
int ns_graph_launch(ns_gpu* g, void* exec) {
    NS_CU(use(g));
    if (!exec) return ns_fail("ns_graph_launch: no graph");
    NS_CU(cudaGraphLaunch((cudaGraphExec_t) exec, g->q));
    return 0;
}

int ns_capture_drop(ns_gpu* g, void* exec) {
    NS_CU(use(g));
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t) exec);
    return 0;
}

// the stream's capture state: 0 none, 1 capturing, 2 invalidated (a debugging aid)
int ns_capture_status(ns_gpu* g) {
    if (use(g) != cudaSuccess) return -1;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(g->q, &st);
    return st == cudaStreamCaptureStatusActive ? 1 : st == cudaStreamCaptureStatusInvalidated ? 2 : 0;
}

// a capture that failed part way: ended, its work dropped (the stream usable again)
int ns_capture_abort(ns_gpu* g) {
    NS_CU(use(g));
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(g->q, &st);
    if (st != cudaStreamCaptureStatusNone) {
        cudaGraph_t graph = nullptr;
        cudaStreamEndCapture(g->q, &graph);
        if (graph) cudaGraphDestroy(graph);
    }
    cudaGetLastError();
    return 0;
}

// the host waits for ticket t (a buffer the work before it read may be written again)
int ns_ticket_wait(ns_gpu* g, int64_t t) {
    NS_CU(use(g));
    NS_CU(cudaEventSynchronize(g->ev[t % g->ev.size()]));
    return 0;
}

// the GPU's stream waits (on the device) for ticket t
int ns_await(ns_gpu* g, int64_t t) {
    NS_CU(use(g));
    NS_CU(cudaStreamWaitEvent(g->q, g->ev[t % g->ev.size()], 0));
    return 0;
}

int ns_fill(ns_gpu* g, void* dst, uint8_t value, size_t bytes) {
    NS_CU(use(g));
    NS_CU(cudaMemsetAsync(dst, value, bytes, g->q));
    return 0;
}

int ns_sync(ns_gpu* g) {
    NS_CU(use(g));
    NS_CU(cudaStreamSynchronize(g->q));
    // a kernel's asynchronous error surfaces here
    NS_CU(cudaGetLastError());
    return 0;
}

int ns_copy_peer(ns_gpu* to, void* dst, ns_gpu* from, const void* src, size_t bytes, void* staging) {
    NS_CU(use(from));
    NS_CU(cudaMemcpyAsync(staging, src, bytes, cudaMemcpyDeviceToHost, from->q));
    NS_CU(cudaStreamSynchronize(from->q));
    NS_CU(use(to));
    NS_CU(cudaMemcpyAsync(dst, staging, bytes, cudaMemcpyHostToDevice, to->q));
    NS_CU(cudaStreamSynchronize(to->q));
    return 0;
}

// The same through pinned `staging`, ordered on the devices only (the host does not wait): the read after the work
// queued on `from` so far, the write after the work queued on `to` so far (dst may be what that work reads); later work
// on `to` after the write, on `from` after the read (src may then be reused); a staging area's next read after its
// last write. Two GPUs then run side by side: `from` on the next rows while `to` is on these.
int ns_copy_peer_async(ns_gpu* to, void* dst, ns_gpu* from, const void* src, size_t bytes, void* staging) {
    static std::mutex mu;
    static std::unordered_map<void*, std::pair<ns_gpu*, int64_t>> last;   // staging -> its last write's (GPU, ticket)
    std::lock_guard<std::mutex> lk(mu);
    NS_CU(use(from));
    const int64_t ready = keep(from, from->q);
    NS_CU(cudaStreamWaitEvent(from->cq, from->ev[ready % from->ev.size()], 0));
    auto it = last.find(staging);
    if (it != last.end()) NS_CU(cudaStreamWaitEvent(from->cq, it->second.first->ev[it->second.second % it->second.first->ev.size()], 0));
    NS_CU(cudaMemcpyAsync(staging, src, bytes, cudaMemcpyDeviceToHost, from->cq));
    const int64_t read = keep(from, from->cq);
    NS_CU(cudaStreamWaitEvent(from->q, from->ev[read % from->ev.size()], 0));
    NS_CU(use(to));
    const int64_t free_ = keep(to, to->q);
    NS_CU(cudaStreamWaitEvent(to->cq, to->ev[free_ % to->ev.size()], 0));
    NS_CU(cudaStreamWaitEvent(to->cq, from->ev[read % from->ev.size()], 0));
    NS_CU(cudaMemcpyAsync(dst, staging, bytes, cudaMemcpyHostToDevice, to->cq));
    const int64_t wrote = keep(to, to->cq);
    NS_CU(cudaStreamWaitEvent(to->q, to->ev[wrote % to->ev.size()], 0));
    last[staging] = {to, wrote};
    return 0;
}

}  // extern "C"

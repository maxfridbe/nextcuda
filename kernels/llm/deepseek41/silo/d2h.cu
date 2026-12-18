// d2h.cu: a decode step's router readback (silo.h: ns_ds41s_read_wait). The engine's DevBuf::to_f32 copies into a pageable
// vector and then waits with cudaStreamSynchronize, which under the default scheduling spins the calling thread for
// the whole wait (the card's attention and router of a layer, ~0.5 ms, 40 times a token). Here: into pinned memory,
// then an event recorded after the copy, made with cudaEventBlockingSync, so that the thread sleeps until it is done.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <mutex>
#include <unordered_map>

namespace {
std::mutex g_mu;
std::unordered_map<ns_gpu*, cudaEvent_t> g_ev;  // one per GPU, made when first wanted, kept for the process
}  // namespace

extern "C" int ns_ds41s_read_wait(ns_gpu* g, void* dst_pinned, const void* src, size_t bytes, int blocking) {
    NS_CU(cudaSetDevice(g->dev));
    NS_CU(cudaMemcpyAsync(dst_pinned, src, bytes, cudaMemcpyDeviceToHost, g->q));
    if (!blocking) {
        NS_CU(cudaStreamSynchronize(g->q));
        return 0;
    }
    cudaEvent_t ev;
    {
        std::lock_guard<std::mutex> l(g_mu);
        auto it = g_ev.find(g);
        if (it == g_ev.end()) {
            NS_CU(cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming));
            g_ev.emplace(g, ev);
        } else {
            ev = it->second;
        }
    }
    NS_CU(cudaEventRecord(ev, g->q));
    NS_CU(cudaEventSynchronize(ev));
    return 0;
}

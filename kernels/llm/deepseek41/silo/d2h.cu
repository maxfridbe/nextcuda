// d2h.cu: a decode step's router readback (silo.h: ns_ds41s_read_wait). The engine's DevBuf::to_f32 copies into a pageable
// vector and then waits with cudaStreamSynchronize, which under the default scheduling spins the calling thread for
// the whole wait (the card's attention and router of a layer, ~0.5 ms, 40 times a token). Here: into pinned memory,
// then an event recorded after the copy, made with cudaEventBlockingSync, so that the thread sleeps until it is done.
#include "ns.h"
#include "ns_internal.hpp"
#include "silo.h"

#include <cerrno>
#include <mutex>
#include <sys/prctl.h>
#include <time.h>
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

// The hybrid wait (silo.h): the copy and an event (spinning, not BlockingSync: one a GPU, kept) queued, then a sleep of
// sleep_ns from the call's start unless the event is done already, then cudaEventSynchronize, which spins the rest
extern "C" int ns_ds41s_read_hybrid(ns_gpu* g, void* dst_pinned, const void* src, size_t bytes, int64_t sleep_ns) {
    static std::unordered_map<ns_gpu*, cudaEvent_t> evs;
    thread_local bool slack = false;
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (!slack) {
        // the timer's slack (50 us by default) would come on top of every sleep: 1 ns for this thread
        prctl(PR_SET_TIMERSLACK, 1UL, 0, 0, 0);
        slack = true;
    }
    NS_CU(cudaSetDevice(g->dev));
    NS_CU(cudaMemcpyAsync(dst_pinned, src, bytes, cudaMemcpyDeviceToHost, g->q));
    cudaEvent_t ev;
    {
        std::lock_guard<std::mutex> l(g_mu);
        auto it = evs.find(g);
        if (it == evs.end()) {
            NS_CU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            evs.emplace(g, ev);
        } else {
            ev = it->second;
        }
    }
    NS_CU(cudaEventRecord(ev, g->q));
    if (sleep_ns > 0) {
        cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) {
            long ns = t0.tv_nsec + (long) sleep_ns;
            struct timespec until = {t0.tv_sec + ns / 1000000000L, ns % 1000000000L};
            while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &until, nullptr) == EINTR) {
            }
        } else if (q != cudaSuccess) {
            return ns_cuda(q, "cudaEventQuery");
        }
    }
    NS_CU(cudaEventSynchronize(ev));
    return 0;
}

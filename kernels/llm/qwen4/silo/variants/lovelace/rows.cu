// rows.cu (the lovelace variant): the n-gram table's rows read from the file, every reader thread through a handle of
// its own.
//
// The engine reads a pass's rows (16 a token, 72 bytes each as IQ4_NL, mostly not in the page cache: the table is 11.5 GB
// beside 17 GiB of pinned experts) on its reader threads through the one handle the file was opened with. Windows
// serializes a synchronous handle's reads whatever their offsets, so 16 threads take 16 reads' time: a 1,024-row prompt
// pass's 16,384 reads cost 1.1 s, a third of the prompt's time on the RTX 3500 Ada Laptop. Here the threads are this
// library's own, asleep between calls, each with its own handle opened for random access (no read-ahead); POSIX pread
// never waited, and gets the same pool over one descriptor. The engine takes this op when the variant has it
// (llm/qwen4: ple::gather) and reads as before when it fails.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace {

constexpr int kThreads = 16;      // readers beside the caller
constexpr int64_t kBatch = 32;    // rows a thread takes at a time

struct Handle {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    bool open(const std::string& path) {
        close();
        const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        if (n <= 0) return false;
        std::wstring w((size_t) n, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], n);
        h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        return h != INVALID_HANDLE_VALUE;
    }
    bool read(uint8_t* dst, uint64_t n, uint64_t at) const {
        while (n > 0) {
            OVERLAPPED o;
            memset(&o, 0, sizeof o);
            o.Offset = (DWORD) (at & 0xFFFFFFFFu);
            o.OffsetHigh = (DWORD) (at >> 32);
            DWORD got = 0;
            if (!ReadFile(h, dst, (DWORD) (n > (1u << 30) ? (1u << 30) : n), &got, &o) || got == 0) return false;
            dst += got; at += got; n -= got;
        }
        return true;
    }
    void close() {
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    }
#else
    int h = -1;
    bool open(const std::string& path) {
        close();
        h = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        return h >= 0;
    }
    bool read(uint8_t* dst, uint64_t n, uint64_t at) const {
        while (n > 0) {
            const ssize_t got = pread(h, dst, n, (off_t) at);
            if (got <= 0) return false;
            dst += got; at += (uint64_t) got; n -= (uint64_t) got;
        }
        return true;
    }
    void close() {
        if (h >= 0) ::close(h);
        h = -1;
    }
#endif
};

// one job at a time (the engine's passes are one after another; a second caller waits its turn)
struct Readers {
    std::mutex call;                 // a call at a time
    std::mutex m;
    std::condition_variable wake, done;
    std::vector<std::thread> threads;
    uint64_t gen = 0;                // the job's number: a thread runs each once
    int busy = 0;
    // the job
    std::string path;
    uint64_t base = 0, row_bytes = 0;
    const uint64_t* ids = nullptr;
    int64_t n = 0;
    uint8_t* dst = nullptr;
    std::atomic<int64_t> next{0};
    std::atomic<bool> failed{false};

    // rows until none are left, through `h` (opened for the job's file when it is another's)
    void work(Handle& h, std::string& have) {
        if (have != path) {
            if (!h.open(path)) { failed.store(true); return; }
            have = path;
        }
        for (;;) {
            const int64_t i0 = next.fetch_add(kBatch);
            if (i0 >= n || failed.load(std::memory_order_relaxed)) return;
            const int64_t i1 = i0 + kBatch < n ? i0 + kBatch : n;
            for (int64_t i = i0; i < i1; ++i) {
                if (!h.read(dst + (uint64_t) i * row_bytes, row_bytes, base + ids[i] * row_bytes)) { failed.store(true); return; }
            }
        }
    }

    void loop() {
        Handle h;
        std::string have;
        uint64_t seen = 0;
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            wake.wait(l, [&] { return gen != seen; });
            seen = gen;
            l.unlock();
            work(h, have);
            l.lock();
            if (--busy == 0) done.notify_all();
        }
    }

    bool run(const char* p, uint64_t b, uint64_t rb, const uint64_t* id, int64_t count, uint8_t* out) {
        static thread_local Handle mine;
        static thread_local std::string mine_path;
        std::lock_guard<std::mutex> one(call);
        {
            std::lock_guard<std::mutex> l(m);
            if (threads.empty()) {
                for (int i = 0; i < kThreads; ++i) threads.emplace_back([this] { loop(); });
                for (auto& t : threads) t.detach();
            }
            path = p; base = b; row_bytes = rb; ids = id; n = count; dst = out;
            next.store(0); failed.store(false);
            // (a few rows: as many threads as there are batches)
            ++gen;
            busy = kThreads;
        }
        wake.notify_all();
        work(mine, mine_path);
        std::unique_lock<std::mutex> l(m);
        done.wait(l, [&] { return busy == 0; });
        return !failed.load();
    }
};

Readers* readers() {
    static Readers* r = new Readers();   // (never freed: its threads outlive the last call)
    return r;
}

}  // namespace

extern "C" {

// The variant's marker (variant.yml): Ada Lovelace, compute capability 8.9
int ns_qw4s_variant_lovelace(void) { return 89; }

// Rows ids[0..n) of a table of `row_bytes`-byte rows that starts at byte `base` of the file `path` (UTF-8), into
// dst [n][row_bytes]. 0: read; 1: not read (the caller reads them its own way).
int ns_qw4s_rows_read(const char* path, uint64_t base, uint64_t row_bytes, const uint64_t* ids, int64_t n, uint8_t* dst) {
    if (!path || !ids || !dst || n < 0 || row_bytes == 0) return 1;
    if (n == 0) return 0;
    try {
        return readers()->run(path, base, row_bytes, ids, n, dst) ? 0 : 1;
    } catch (...) {
        return 1;
    }
}

}  // extern "C"

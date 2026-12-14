#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pih3 {

// Tela-inspired async double/triple-buffered RingFeeder for layer-by-layer streaming:
// While the compute thread executes layer L, the background I/O thread prefetches layer L+1
// into the next ring slot (from UFS flash via pread/mmap + optional OpenCL buffer upload),
// and immediately evicts layer L-1 pages after release so peak RAM stays flat (< 2.5 GB).
class RingFeeder {
public:
    using LoadFn = std::function<void(int piece, int slot)>;
    using EvictFn = std::function<void(int piece, int slot)>;

    RingFeeder(int count, int slots, LoadFn load_fn, EvictFn evict_fn = {});
    ~RingFeeder() noexcept;

    RingFeeder(const RingFeeder&) = delete;
    RingFeeder& operator=(const RingFeeder&) = delete;

    // Kick off asynchronous prefetching of the first `slots` layers
    void start();

    // Block until `piece` is loaded into `slot_of(piece)` and return its slot index
    int acquire(int piece);

    // Mark `piece` as done so the background thread can reuse its slot for `piece + slots`
    void release(int piece);

    int slot_of(int piece) const noexcept { return piece % slots_; }
    void stop() noexcept;

private:
    void worker_loop() noexcept;

    int count_ = 0;
    int slots_ = 2;
    LoadFn load_fn_;
    EvictFn evict_fn_;

    std::mutex mu_;
    std::condition_variable cv_worker_;
    std::condition_variable cv_main_;
    int issued_ = 0;
    int completed_ = 0;
    int released_ = 0;
    bool active_ = false;
    bool stop_ = false;
    std::exception_ptr error_;
    std::thread thread_;
};

} // namespace pih3

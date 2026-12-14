#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pih3 {

class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    // Execute fn(tid, start, end) across [0, total) split into chunks
    void parallel_for(int total, const std::function<void(int, int, int)>& fn);

    static ThreadPool& global();

private:
    void worker_loop(int tid);

    int num_threads_ = 1;
    std::vector<std::thread> workers_;

    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;

    const std::function<void(int, int, int)>* current_fn_ = nullptr;
    int total_ = 0;
    std::uint64_t generation_ = 0;
    int active_workers_ = 0;
    bool stop_ = false;
};

} // namespace pih3

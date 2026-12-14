#include "pih3/thread_pool.h"

#include <algorithm>

namespace pih3 {

ThreadPool::ThreadPool(int num_threads) {
    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    // On Snapdragon 8 Gen 2 (1x X3 + 4x A715 + 3x A510), 6 threads saturates big/mid cores cleanly
    num_threads_ = (num_threads > 0) ? num_threads : std::min(hw, 6);
    workers_.reserve(static_cast<std::size_t>(std::max(0, num_threads_ - 1)));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t] { worker_loop(t); });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

ThreadPool& ThreadPool::global() {
    static ThreadPool pool(0);
    return pool;
}

void ThreadPool::parallel_for(int total, const std::function<void(int, int, int)>& fn) {
    if (total <= 0) return;
    if (num_threads_ <= 1 || total == 1) {
        fn(0, 0, total);
        return;
    }
    const int n_workers = static_cast<int>(workers_.size());
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_fn_ = &fn;
        total_ = total;
        active_workers_ = n_workers;
        ++generation_;
    }
    cv_work_.notify_all();

    // Main thread executes chunk 0
    const int chunk = (total + num_threads_ - 1) / num_threads_;
    const int start0 = 0;
    const int end0 = std::min(total, chunk);
    if (start0 < end0) {
        fn(0, start0, end0);
    }

    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return active_workers_ == 0; });
    current_fn_ = nullptr;
}

void ThreadPool::worker_loop(int tid) {
    std::uint64_t seen_gen = 0;
    while (true) {
        const std::function<void(int, int, int)>* fn = nullptr;
        int total = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_work_.wait(lk, [&] { return stop_ || generation_ != seen_gen; });
            if (stop_) return;
            seen_gen = generation_;
            fn = current_fn_;
            total = total_;
        }
        const int chunk = (total + num_threads_ - 1) / num_threads_;
        const int start = tid * chunk;
        const int end = std::min(total, start + chunk);
        if (start < end && fn) {
            (*fn)(tid, start, end);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

} // namespace pih3

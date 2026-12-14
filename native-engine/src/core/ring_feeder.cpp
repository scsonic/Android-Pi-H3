#include "pih3/ring_feeder.h"

#include <algorithm>
#include <stdexcept>

namespace pih3 {

RingFeeder::RingFeeder(int count, int slots, LoadFn load_fn, EvictFn evict_fn)
    : count_(count),
      slots_(std::max(1, slots)),
      load_fn_(std::move(load_fn)),
      evict_fn_(std::move(evict_fn)) {
    thread_ = std::thread([this] { worker_loop(); });
}

RingFeeder::~RingFeeder() noexcept { stop(); }

void RingFeeder::start() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_ = true;
    }
    cv_worker_.notify_one();
}

int RingFeeder::acquire(int piece) {
    if (piece < 0 || piece >= count_) {
        throw std::out_of_range("RingFeeder::acquire out of range");
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (!active_) {
        active_ = true;
        cv_worker_.notify_one();
    }
    cv_main_.wait(lk, [&] { return completed_ > piece || error_ != nullptr || stop_; });
    if (error_) std::rethrow_exception(error_);
    return slot_of(piece);
}

void RingFeeder::release(int piece) {
    if (evict_fn_) {
        evict_fn_(piece, slot_of(piece));
    }
    std::exception_ptr err;
    {
        std::lock_guard<std::mutex> lk(mu_);
        released_ = std::max(released_, piece + 1);
        err = error_;
    }
    cv_worker_.notify_one();
    if (err) std::rethrow_exception(err);
}

void RingFeeder::stop() noexcept {
    if (!thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_worker_.notify_all();
    cv_main_.notify_all();
    thread_.join();
}

void RingFeeder::worker_loop() noexcept {
    try {
        while (true) {
            int next_piece = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_worker_.wait(lk, [&] {
                    return stop_ || (active_ && issued_ < count_ && issued_ < released_ + slots_);
                });
                if (stop_) return;
                next_piece = issued_++;
            }
            if (load_fn_) {
                load_fn_(next_piece, slot_of(next_piece));
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                completed_ = next_piece + 1;
            }
            cv_main_.notify_all();
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            error_ = std::current_exception();
        }
        cv_main_.notify_all();
    }
}

} // namespace pih3

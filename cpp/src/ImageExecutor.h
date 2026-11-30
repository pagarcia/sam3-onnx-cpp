#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include <utility>

namespace sam2_detail {

inline thread_local bool inside_image_executor = false;

// One synchronous batch at a time, with a fixed set of sleeping workers. The
// caller participates; there is no unbounded task queue or per-image thread team.
class ImageExecutor {
public:
    static unsigned defaultConcurrency() {
        const unsigned hardware = std::thread::hardware_concurrency();
        return std::min(8u, hardware > 2 ? hardware - 1 : 1u);
    }

    ImageExecutor() = default;
    ~ImageExecutor() { shutdown(); }

    // Call from the host's normal shutdown hook, after stopping producers.
    // In a Windows plug-in, never defer joins to DLL static destruction under
    // the loader lock. Late callers remain safe and execute on their own thread.
    void shutdown() {
        std::lock_guard<std::mutex> batch(batch_mutex_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        for (auto& thread : workers_) thread.join();
        workers_.clear();
    }

    ImageExecutor(const ImageExecutor&) = delete;
    ImageExecutor& operator=(const ImageExecutor&) = delete;

    void run(std::size_t begin, std::size_t end,
             const std::function<void(std::size_t)>& fn, unsigned requested) {
        std::lock_guard<std::mutex> batch(batch_mutex_);
        // Construct the callable before publishing a generation. If allocation
        // fails, no worker can retain a reference to the caller's stack.
        auto work = fn;
        if (!stopping_ && !workers_started_) startWorkers();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fn_ = std::move(work);
            begin_ = begin;
            end_ = end;
            participants_ = std::max(1u, std::min(requested, static_cast<unsigned>(workers_.size() + 1)));
            const auto total = end - begin;
            chunk_ = total / participants_ + (total % participants_ != 0);
            failure_ = nullptr;
            failed_.store(false, std::memory_order_relaxed);
            pending_ = workers_.size();
            ++generation_;
        }
        ready_.notify_all();
        invoke(0);
        std::exception_ptr failure;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [this] { return pending_ == 0; });
            failure = failure_;
            fn_ = {};
        }
        // All participants have stopped touching fn and its captured buffers.
        if (failure) std::rethrow_exception(failure);
    }

private:
    void startWorkers() {
        const unsigned extra = defaultConcurrency() - 1;
        workers_.reserve(extra);
        for (unsigned i = 0; i < extra; ++i) {
            try {
                workers_.emplace_back([this, i] { worker(i + 1); });
            } catch (...) {
                // Retain only successfully started workers; no joinable thread
                // is abandoned if the system cannot create the full team.
                break;
            }
        }
        workers_started_ = true;
    }

    void invoke(unsigned participant) noexcept {
        if (participant >= participants_) return;
        const auto offset = std::size_t(participant) * chunk_;
        if (offset >= end_ - begin_) return;
        const auto first = begin_ + offset;
        const auto last = first + std::min(chunk_, end_ - first);
        const bool previous = inside_image_executor;
        inside_image_executor = true;
        try {
            for (auto i = first; i < last && !failed_.load(std::memory_order_relaxed); ++i)
                fn_(i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!failure_) failure_ = std::current_exception();
            failed_.store(true, std::memory_order_relaxed);
        }
        inside_image_executor = previous;
    }

    void worker(unsigned participant) {
        std::uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            ready_.wait(lock, [&] { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
            lock.unlock();
            invoke(participant);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::mutex batch_mutex_, mutex_;
    std::condition_variable ready_, done_;
    std::vector<std::thread> workers_;
    std::function<void(std::size_t)> fn_;
    std::exception_ptr failure_;
    std::atomic<bool> failed_{false};
    std::size_t begin_ = 0, end_ = 0, chunk_ = 0, pending_ = 0;
    unsigned participants_ = 1;
    std::uint64_t generation_ = 0;
    bool stopping_ = false;
    bool workers_started_ = false;
};

inline ImageExecutor& image_executor() {
    static ImageExecutor executor;
    return executor;
}

inline void shutdown_image_executor() { image_executor().shutdown(); }

template <class F>
inline void parallel_for(std::size_t begin, std::size_t end, F&& fn, unsigned nthreads = 0) {
    if (end <= begin) return;
    if (nthreads == 0) nthreads = ImageExecutor::defaultConcurrency();
    if (nthreads <= 1 || end - begin < 64 || inside_image_executor) {
        for (auto i = begin; i < end; ++i) fn(i);
        return;
    }
    // Capture by reference to retain support for noncopyable function objects.
    // Nested calls run serially, so a worker cannot wait for its own batch.
    image_executor().run(begin, end, [&](std::size_t i) { fn(i); }, nthreads);
}

} // namespace sam2_detail

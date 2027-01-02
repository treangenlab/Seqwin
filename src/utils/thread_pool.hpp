#pragma once

#include <algorithm>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace seqwin::utils {

/**
 * @brief Fixed-size worker pool for parallel item and range processing.
 *
 * A pool with `size() == 1` runs callbacks on the calling thread. Larger pools
 * reuse their worker threads across submissions and join them on destruction.
 *
 * Both methods borrow the supplied callable until all callbacks have finished.
 * With multiple workers, the callable must support concurrent invocation.
 *
 * Calls that submit work to the same pool must not overlap, and callbacks must
 * not recursively submit work to the same pool.
 */
class ThreadPool {
public:
    /**
     * @brief Set the pool size and start worker threads for parallel execution.
     *
     * A pool of size one starts no threads. If startup fails, any threads already
     * started are stopped and joined before the exception propagates.
     *
     * @param n_workers Requested pool size. Zero is treated as one.
     * @throws std::system_error If a worker thread cannot be started.
     */
    explicit ThreadPool(std::size_t n_workers)
        : n_workers_(std::max<std::size_t>(1, n_workers))
    {
        if (n_workers_ == 1) {
            return;
        }
        workers_.reserve(n_workers_);
        try {
            for (std::size_t i = 0; i < n_workers_; ++i) {
                workers_.emplace_back([this]() {
                    worker_loop();
                });
            }
        } catch (...) {
            stop_workers();
            throw;
        }
    }

    ~ThreadPool() {
        if (n_workers_ > 1) {
            stop_workers();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return n_workers_; }

    /**
     * @brief Run a function for every item in `[0, n_items)`.
     *
     * Work is divided into contiguous chunks, but the callable is invoked for each
     * item and receives either `(item_index)` or `(item_index, chunk_id)`. The
     * `chunk_id` identifies the logical partition assigned by the scheduler, not
     * necessarily the physical thread executing it. Multiple item callbacks can
     * therefore share the same `chunk_id`. Chunk IDs are contiguous from zero and
     * always less than `size()`.
     *
     * With `size() == 1`, items are processed in index order on the calling
     * thread with chunk ID zero, and exceptions propagate directly. With more
     * workers, exceptions are captured and rethrown on the calling thread.
     *
     * @tparam Fn Callable type invoked as an lvalue.
     * @param n_items Number of items in the range.
     * @param fn Function invoked once for each item.
     * @throws std::bad_function_call If `fn` is a null function pointer and the
     * range is non-empty.
     */
    template <typename Fn>
        requires (std::invocable<Fn&, std::size_t> ||
                  std::invocable<Fn&, std::size_t, std::size_t>)
    void parallel_for(
        std::size_t n_items,
        Fn&& fn
    ) {
        // MSVC fails to compile without static (happened before migrating to C++20)
        static constexpr bool with_chunk_id = std::invocable<Fn&, std::size_t, std::size_t>;
        if constexpr (std::is_pointer_v<std::remove_reference_t<Fn>>) {
            if (n_items != 0 && fn == nullptr) {
                throw std::bad_function_call();
            }
        }

        parallel_for_chunks(n_items, [&](
            std::size_t start, std::size_t stop, std::size_t chunk_id
        ) {
            for (std::size_t i = start; i < stop; ++i) {
                if constexpr (with_chunk_id) {
                    std::invoke(fn, std::size_t{i}, std::size_t{chunk_id});
                } else {
                    std::invoke(fn, std::size_t{i});
                }
            }
        });
    }

    /**
     * @brief Run a function over contiguous chunks of `[0, n_items)`.
     *
     * The callable receives `(start, stop, chunk_id)`, where `[start, stop)` is a
     * non-empty contiguous partition. The `chunk_id` identifies that logical
     * scheduler partition and is not guaranteed to identify the physical thread
     * executing it. Chunk IDs are contiguous from zero and always less than
     * `size()`.
     *
     * With `size() == 1`, a non-empty range is passed as a single chunk with ID
     * zero on the calling thread, and exceptions propagate directly. With more
     * workers, exceptions are captured and rethrown on the calling thread.
     *
     * @tparam Fn Callable type invoked as an lvalue.
     * @param n_items Number of items in the range.
     * @param fn Function invoked once for each non-empty chunk.
     * @throws std::bad_function_call If `fn` is a null function pointer and the
     * range is non-empty.
     */
    template <typename Fn>
        requires std::invocable<Fn&, std::size_t, std::size_t, std::size_t>
    void parallel_for_chunks(
        std::size_t n_items,
        Fn&& fn
    ) {
        if (n_items == 0) {
            return;
        }
        if constexpr (std::is_pointer_v<std::remove_reference_t<Fn>>) {
            if (fn == nullptr) {
                throw std::bad_function_call();
            }
        }

        auto chunk_fn = [&](std::size_t start, std::size_t stop, std::size_t chunk_id) {
            std::invoke(fn, std::move(start), std::move(stop), std::move(chunk_id));
        };

        if (n_workers_ == 1) {
            chunk_fn(0, n_items, 0);
            return;
        }

        run_chunks(n_items, chunk_fn);
    }

private:
    struct Callback {
        void* context;
        void (*invoke)(void*, std::size_t, std::size_t, std::size_t);
    };

    struct Job {
        Callback callback;
        std::size_t base;
        std::size_t remainder;
        std::size_t unclaimed;
        std::size_t unfinished;
        std::exception_ptr exception;
    };

    template <typename Fn>
    void run_chunks(std::size_t n_items, Fn& fn) {
        const std::size_t n_chunks = std::min(n_workers_, n_items);
        Job job{
            .callback = {
                std::addressof(fn),
                [](void* context, std::size_t start, std::size_t stop, std::size_t chunk_id) {
                    (*static_cast<Fn*>(context))(start, stop, chunk_id);
                }
            },
            .base = n_items / n_chunks,
            .remainder = n_items % n_chunks,
            .unclaimed = n_chunks,
            .unfinished = n_chunks,
            .exception = {}
        };

        // The submitting thread keeps both the job and callable alive. Clearing
        // job_ under the mutex after completion ends all worker access to them.
        std::unique_lock<std::mutex> lock(mutex_);
        job_ = &job;
        cv_job_.notify_all();
        cv_done_.wait(lock, [&job]() { return job.unfinished == 0; });
        job_ = nullptr;
        if (job.exception) {
            std::rethrow_exception(job.exception);
        }
    }

    void stop_workers() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            cv_job_.notify_all();
        }
        for (auto& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    void worker_loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (true) {
            cv_job_.wait(lock, [this]() { return stopping_ || (job_ && job_->unclaimed != 0); });
            if (stopping_) {
                return;
            }

            Job& job = *job_;
            const std::size_t chunk_id = --job.unclaimed;
            lock.unlock();

            const std::size_t start = chunk_id * job.base + std::min(chunk_id, job.remainder);
            const std::size_t stop = start + job.base + (chunk_id < job.remainder ? 1 : 0);
            try {
                job.callback.invoke(job.callback.context, start, stop, chunk_id);
            } catch (...) {
                std::lock_guard<std::mutex> exception_lock(mutex_);
                if (!job.exception) {
                    job.exception = std::current_exception();
                }
            }

            lock.lock();
            if (--job.unfinished == 0) {
                cv_done_.notify_one();
            }
        }
    }

    std::size_t n_workers_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable cv_job_;
    std::condition_variable cv_done_;
    Job* job_ = nullptr; // Published and cleared under mutex_
    bool stopping_ = false;
};

} // namespace seqwin::utils

#include "core/thread_pool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <thread>
#include <vector>

#ifdef __APPLE__
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

namespace wxray {

void pin_current_thread_pcore_qos() {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

std::mutex& hardware_benchmark_mutex() {
    static std::mutex mu;
    return mu;
}

size_t default_hardware_threads() {
#ifdef __APPLE__
    int pcores = 0;
    size_t len = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &len, nullptr, 0) == 0 && pcores > 0) {
        return static_cast<size_t>(pcores);
    }
#endif
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? static_cast<size_t>(hc) : 4;
}

namespace {

thread_local bool g_in_pool_worker = false;

class PersistentThreadPool {
public:
    static PersistentThreadPool& instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void execute(size_t count, size_t num_threads, const std::function<void(size_t, size_t)>& fn) {
        std::unique_lock<std::mutex> dispatch_lock(dispatch_mu_);
        ensure_workers(num_threads > 0 ? (num_threads - 1) : 0);

        std::atomic<size_t> next_idx{0};
        std::mutex err_mu;
        std::exception_ptr first_err = nullptr;
        const size_t active_bg = num_threads - 1;

        auto run_loop = [&](size_t wid) {
            while (true) {
                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                try {
                    fn(idx, wid);
                } catch (...) {
                    std::lock_guard<std::mutex> el(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    next_idx.store(count, std::memory_order_relaxed);
                    break;
                }
            }
        };

        if (active_bg > 0) {
            {
                std::lock_guard<std::mutex> lock(mu_);
                active_workers_ = active_bg;
                remaining_workers_ = active_bg;
                task_fn_ = run_loop;
                ++generation_;
            }
            cv_work_.notify_all();
        }

        // Calling thread participates as worker 0 so 1..N threads incur zero idle wait
        pin_current_thread_pcore_qos();
        bool prev = g_in_pool_worker;
        g_in_pool_worker = true;
        run_loop(0);
        g_in_pool_worker = prev;

        if (active_bg > 0) {
            std::unique_lock<std::mutex> lock(mu_);
            cv_done_.wait(lock, [&]() { return remaining_workers_ == 0; });
            task_fn_ = nullptr;
            active_workers_ = 0;
        }

        if (first_err) {
            std::rethrow_exception(first_err);
        }
    }

private:
    PersistentThreadPool() = default;

    void ensure_workers(size_t needed) {
        std::lock_guard<std::mutex> lock(mu_);
        while (workers_.size() < needed) {
            size_t bg_id = workers_.size();  // worker_id = bg_id + 1
            uint64_t start_gen = generation_;
            workers_.emplace_back([this, bg_id, start_gen]() {
                pin_current_thread_pcore_qos();
                g_in_pool_worker = true;
                uint64_t seen_gen = start_gen;
                while (true) {
                    std::function<void(size_t)> local_fn;
                    bool participate = false;
                    {
                        std::unique_lock<std::mutex> wl(mu_);
                        cv_work_.wait(wl, [&]() { return stop_ || generation_ != seen_gen; });
                        if (stop_) return;
                        seen_gen = generation_;
                        if (bg_id < active_workers_) {
                            participate = true;
                            local_fn = task_fn_;
                        }
                    }
                    if (participate && local_fn) {
                        local_fn(bg_id + 1);
                        std::lock_guard<std::mutex> wl(mu_);
                        if (--remaining_workers_ == 0) {
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    std::mutex dispatch_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    std::function<void(size_t)> task_fn_;
    size_t active_workers_ = 0;
    size_t remaining_workers_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

}  // namespace

void parallel_for(size_t count, size_t num_threads, const std::function<void(size_t, size_t)>& fn) {
    if (count == 0) return;
    if (num_threads == 0) num_threads = default_hardware_threads();
    num_threads = std::min<size_t>(std::min(num_threads, count), 128);

    if (num_threads <= 1 || g_in_pool_worker) {
        pin_current_thread_pcore_qos();
        for (size_t i = 0; i < count; ++i) {
            fn(i, 0);
        }
        return;
    }

    PersistentThreadPool::instance().execute(count, num_threads, fn);
}

}  // namespace wxray

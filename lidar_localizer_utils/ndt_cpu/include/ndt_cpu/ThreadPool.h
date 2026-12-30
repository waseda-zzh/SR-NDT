#ifndef CPU_NDT_THREAD_POOL_H_
#define CPU_NDT_THREAD_POOL_H_

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cpu {

class ThreadPool {
public:
  static ThreadPool &instance() {
    static ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));
    return pool;
  }

  void run(int n_tasks, const std::function<void(int)> &fn) {
    if (n_tasks <= 0)
      return;
    if (n_tasks == 1) {
      fn(0);
      return;
    }
    std::unique_lock<std::mutex> lk(m_);
    fn_ = &fn;
    n_tasks_ = n_tasks;
    next_ = 0;
    pending_ = n_tasks;
    ++epoch_;
    cv_start_.notify_all();
    cv_done_.wait(lk, [this] { return pending_ == 0; });
    fn_ = nullptr;
  }

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
      ++epoch_;
    }
    cv_start_.notify_all();
    for (auto &t : workers_)
      t.join();
  }

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;

private:
  explicit ThreadPool(unsigned n) {
    workers_.reserve(n);
    for (unsigned i = 0; i < n; ++i)
      workers_.emplace_back([this] { loop(); });
  }

  void loop() {
    std::uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(m_);
      cv_start_.wait(lk, [&] { return stop_ || epoch_ != seen; });
      if (stop_)
        return;
      seen = epoch_;
      while (next_ < n_tasks_) {
        const int id = next_++;
        lk.unlock();
        (*fn_)(id);
        lk.lock();
        if (--pending_ == 0)
          cv_done_.notify_one();
      }
    }
  }

  std::mutex m_;
  std::condition_variable cv_start_, cv_done_;
  std::vector<std::thread> workers_;
  const std::function<void(int)> *fn_ = nullptr;
  int n_tasks_ = 0;
  int next_ = 0;
  int pending_ = 0;
  std::uint64_t epoch_ = 0;
  bool stop_ = false;
};

}

#endif

// A fork-join helper for the encoder's short parallel steps.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/profile.h"

namespace celv2 {

// --cpu-threads: the logical processors every pool sizes itself for (default: this machine's, 1 at least).
int hw_threads();
// Sets hw_threads() (1..1024) before the first ThreadPool::get(); throws after it, when the pool's size is fixed.
void set_hw_threads(int n);

// fn(k) for k in [0, n) on threads kept for the process (hw_threads() - 1 of them, started
// on first use) and this one, each k once, in no fixed pairing of k to thread, so the work must
// not rely on the k's running at the same time. Starting 48 threads
// several times a frame cost more than 1080p's filter searches themselves. It may be called from
// inside a task: the caller works through its own k's, and idle threads help. The first exception
// from fn is rethrown once every k has run.
class ThreadPool {
 public:
  static ThreadPool& get();
  template <class F>
  void run(int n, const F& fn) {
    if (n <= 0) return;
    if (n == 1) return fn(0);
    Job j;
    j.n = n;
    j.stage = current_stage();  // CELV2_PROFILE: the helpers' time counts as the caller's stage
    j.fn = [&fn](int k) { fn(k); };
    {
      std::lock_guard<std::mutex> lock(mu_);
      jobs_.push_back(&j);
    }
    // n - 1 helpers at most (the caller does the rest): a small run wakes only that many threads.
    if (static_cast<size_t>(n - 1) < threads_.size())
      for (int i = 1; i < n; i++) work_.notify_one();
    else
      work_.notify_all();
    work(j);
    std::unique_lock<std::mutex> lock(mu_);
    done_.wait(lock, [&] { return j.done == j.n && j.helpers == 0; });
    jobs_.erase(std::find(jobs_.begin(), jobs_.end(), &j));
    lock.unlock();
    if (j.err) std::rethrow_exception(j.err);
  }
  ~ThreadPool();

 private:
  struct Job;

 public:
  // W1b (exact speedups): fn() as one task an idle pool thread may take; join() runs it here if no thread has taken
  // it (so it never waits on a busy pool), else waits for it, and rethrows its exception. A Task destroyed before its
  // join() joins (and drops the exception).
  class Task;
  template <class F>
  void spawn(Task& t, F fn);
  void join(Task& t);

 private:
  struct Job {
    std::function<void(int)> fn;
    int n = 0;
    std::atomic<int> next{0}, done{0};
    int helpers = 0;  // pool threads inside work() on it (under mu_)
    Stage stage = Stage::None;
    std::exception_ptr err;
    std::mutex err_mu;
  };
  ThreadPool();
  void work(Job& j);
  void loop();
  std::mutex mu_;
  std::condition_variable work_, done_;
  std::vector<Job*> jobs_;
  std::vector<std::thread> threads_;
  bool stop_ = false;
};

class ThreadPool::Task {
 public:
  Task() = default;
  Task(const Task&) = delete;
  Task& operator=(const Task&) = delete;
  ~Task() {
    if (!spawned_) return;
    try {
      ThreadPool::get().join(*this);
    } catch (...) {
    }
  }

 private:
  friend class ThreadPool;
  Job j_;
  bool spawned_ = false;
};

template <class F>
void ThreadPool::spawn(Task& t, F fn) {
  if (t.spawned_) throw std::logic_error("ThreadPool::spawn: the Task is not joined yet");
  // A Task used again: its counts and exception start over (else next == n and the new fn never runs).
  t.j_.next = 0, t.j_.done = 0, t.j_.err = nullptr;
  t.j_.n = 1;
  t.j_.stage = current_stage();
  t.j_.fn = [fn = std::move(fn)](int) { fn(); };
  {
    std::lock_guard<std::mutex> lock(mu_);
    jobs_.push_back(&t.j_);
  }
  t.spawned_ = true;
  work_.notify_one();
}

inline void ThreadPool::join(Task& t) {
  if (!t.spawned_) return;
  t.spawned_ = false;
  work(t.j_);  // here, if no thread has taken it
  std::unique_lock<std::mutex> lock(mu_);
  done_.wait(lock, [&] { return t.j_.done == t.j_.n && t.j_.helpers == 0; });
  jobs_.erase(std::find(jobs_.begin(), jobs_.end(), &t.j_));
  lock.unlock();
  if (t.j_.err) std::rethrow_exception(t.j_.err);
}

template <class F>
void parallel(int n, const F& fn) {
  ThreadPool::get().run(n, fn);
}

}  // namespace celv2

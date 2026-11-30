#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "core/threads.h"

// Every k runs once, also when the tasks themselves call parallel() (nested, as the CCSO planes'
// searches do), and from several callers at once.
static int each_k_once_nested_and_concurrent() {
  std::vector<std::atomic<int>> hits(64 * 32);
  auto outer = [&](int a) {
    celv2::parallel(32, [&](int b) { hits[a * 32 + b]++; });
  };
  std::thread other([&] { celv2::parallel(32, outer); });
  celv2::parallel(32, [&](int a) { outer(a + 32); });
  other.join();
  for (auto& h : hits) CHECK_EQ(h.load(), 1);
  return 0;
}

// An exception from a task comes back to the caller once all tasks are done; the pool still works.
static int exception_reaches_the_caller() {
  std::atomic<int> ran{0};
  bool caught = false;
  try {
    celv2::parallel(100, [&](int k) {
      ran++;
      if (k == 37) throw std::runtime_error("task 37");
    });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught);
  CHECK_EQ(ran.load(), 100);
  std::atomic<int> after{0};
  celv2::parallel(10, [&](int) { after++; });
  CHECK_EQ(after.load(), 10);
  return 0;
}

// W1b: spawned tasks each run once (taken by the pool or at join(), also with the pool busy and nested in a parallel
// task), their exception comes back from join(), and a Task left unjoined is joined when destroyed.
static int spawn_join_runs_once() {
  std::atomic<int> runs[64] = {};
  celv2::parallel(8, [&](int g) {
    celv2::ThreadPool::Task t[8];
    for (int i = 0; i < 8; i++) celv2::ThreadPool::get().spawn(t[i], [&runs, g, i] { runs[g * 8 + i]++; });
    std::atomic<int> inner{0};
    celv2::parallel(4, [&](int) { inner++; });  // a nested job while the spawned ones wait
    for (int i = 0; i < 8; i += 2) celv2::ThreadPool::get().join(t[i]);
    if (inner != 4) throw std::logic_error("inner");
  });  // the odd ones joined by ~Task
  for (const auto& r : runs) CHECK_EQ(r.load(), 1);
  bool caught = false;
  celv2::ThreadPool::Task t;
  celv2::ThreadPool::get().spawn(t, [] { throw std::runtime_error("spawned"); });
  try {
    celv2::ThreadPool::get().join(t);
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught);
  celv2::ThreadPool::get().join(t);  // a second join does nothing
  return 0;
}

// A Task spawned again after its join runs the new function (its counts start over), and an exception of the first
// use does not come back from the second; spawning a Task not joined yet is refused.
static int task_reused_runs_again() {
  celv2::ThreadPool::Task t;
  int runs = 0;
  celv2::ThreadPool::get().spawn(t, [] { throw std::runtime_error("first"); });
  try {
    celv2::ThreadPool::get().join(t);
  } catch (const std::runtime_error&) {
  }
  for (int i = 0; i < 3; i++) {
    celv2::ThreadPool::get().spawn(t, [&runs] { runs++; });
    celv2::ThreadPool::get().join(t);  // threw "first" again, the new function not run, before the reset
    CHECK_EQ(runs, i + 1);
  }
  celv2::ThreadPool::get().spawn(t, [] {});
  bool refused = false;
  try {
    celv2::ThreadPool::get().spawn(t, [] {});
  } catch (const std::logic_error&) {
    refused = true;
  }
  CHECK(refused);
  celv2::ThreadPool::get().join(t);
  return 0;
}

// Small runs (fewer k's than pool threads, which wake only n - 1 helpers) run each k once, nested too.
static int small_runs_each_k_once() {
  for (int n = 2; n <= 8; n++)
    for (int rep = 0; rep < 200; rep++) {
      std::vector<std::atomic<int>> hits(n * n);
      celv2::parallel(n, [&](int a) { celv2::parallel(n, [&](int b) { hits[a * n + b]++; }); });
      for (auto& h : hits) CHECK_EQ(h.load(), 1);
    }
  return 0;
}

int main() {
  int fails = 0;
  fails += RUN(each_k_once_nested_and_concurrent);
  fails += RUN(exception_reaches_the_caller);
  fails += RUN(spawn_join_runs_once);
  fails += RUN(task_reused_runs_again);
  fails += RUN(small_runs_each_k_once);
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

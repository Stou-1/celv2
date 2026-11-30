#include "core/profile.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <intrin.h>

#include <windows.h>

namespace celv2 {

namespace {

constexpr int kStages = static_cast<int>(Stage::Count);

// Per thread (shared counters made the many threads' quantization calls fight over one cache line:
// 12% slower): thread cycles per stage, and HotScope's thread cycles ("ticks") spent in a stage and
// taken from the stage around it, and its calls (for its own cost). A thread's counts go to the totals
// when it ends; print_profile() adds the live threads'.
// under[h][s]: HotScope h's ticks spent while stage s was open (which caller the hot stages served).
struct Counts {
  uint64_t cycles[kStages] = {}, ticks[kStages] = {}, taken[kStages] = {}, calls[kStages] = {};
  uint64_t under[kStages][kStages] = {};
  void add_to(Counts& o) const {
    for (int s = 0; s < kStages; s++) {
      o.cycles[s] += cycles[s], o.ticks[s] += ticks[s], o.taken[s] += taken[s], o.calls[s] += calls[s];
      for (int e = 0; e < kStages; e++) o.under[s][e] += under[s][e];
    }
  }
};
std::mutex g_mu;
Counts g_done;               // of the threads that ended (and add_cycles())
std::set<Counts*> g_live;    // the running threads'

struct ThreadCounts {
  Counts c;
  ThreadCounts() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_live.insert(&c);
  }
  ~ThreadCounts() {
    std::lock_guard<std::mutex> lock(g_mu);
    c.add_to(g_done);
    g_live.erase(&c);
  }
};
Counts& mine() {
  thread_local ThreadCounts t;
  return t.c;
}

thread_local Stage t_stage = Stage::None;
thread_local uint64_t t_since = 0;
thread_local bool t_hot = false;

uint64_t now() {
  ULONG64 c = 0;
  QueryThreadCycleTime(GetCurrentThread(), &c);
  return c;
}

const char* name(Stage s) {
  static const char* const kNames[] = {"none",     "reading", "denoising",  "analysis",       "TPL",     "decision",
                                       "global motion", "RD pass", "coder", "transforms", "quantization", "entropy coding",
                                       "deblocking", "CDEF",    "CCSO",     "loop restoration", "CDEF search", "CCSO search", "LR fit",
                                       "alt i (64)", "alt r", "alt c", "alt w", "alt q", "alt l", "alt p", "trial_64", "chroma", "full_search"};
  return kNames[static_cast<int>(s)];
}

// Thread cycles and time-stamp counter ticks per second: a 50 ms busy loop timed three ways.
void rates(double& cycles_hz, double& ticks_hz) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint64_t c0 = now(), k0 = __rdtsc();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(50)) {
  }
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  cycles_hz = static_cast<double>(now() - c0) / secs;
  ticks_hz = static_cast<double>(__rdtsc() - k0) / secs;
}

}  // namespace

namespace {
bool env_on(const char* name) {
  const char* e = std::getenv(name);
  return e && *e && *e != '0';
}
}  // namespace
bool g_profiling = env_on("CELV2_PROFILE"), g_rd_times = env_on("CELV2_RD_TIMES"), g_rd_stats = env_on("CELV2_RD_STATS");

void set_profile(int level) {
  if (level >= 1) g_profiling = true;
  if (level >= 3) g_rd_times = g_rd_stats = true;
}

Stage current_stage() { return t_stage; }

void StageScope::open(Stage s) {
  on_ = true;
  const uint64_t t = now();
  if (t_stage != Stage::None) mine().cycles[static_cast<int>(t_stage)] += t - t_since;
  prev_ = t_stage;
  t_stage = s, t_since = t;
}

void StageScope::close() {
  const uint64_t t = now();
  if (t_stage != Stage::None) mine().cycles[static_cast<int>(t_stage)] += t - t_since;
  t_stage = prev_, t_since = t;
}

void HotScope::open(Stage s) {
  if (t_hot) return;
  t_hot = true;
  s_ = s;
  t0_ = now();
}

void HotScope::close() {
  const uint64_t d = now() - t0_;
  Counts& c = mine();
  c.calls[static_cast<int>(s_)]++;
  c.ticks[static_cast<int>(s_)] += d;
  c.under[static_cast<int>(s_)][static_cast<int>(t_stage)] += d;
  if (t_stage != Stage::None) c.taken[static_cast<int>(t_stage)] += d;
  t_hot = false;
}

uint64_t thread_cycles(void* thread_handle) {
  ULONG64 c = 0;
  if (thread_handle) QueryThreadCycleTime(static_cast<HANDLE>(thread_handle), &c);
  return c;
}

void add_cycles(Stage s, uint64_t cycles) { mine().cycles[static_cast<int>(s)] += cycles; }

namespace {
std::mutex g_wall_mu;
double g_launch_ms = 0, g_row0_ms = 0;
long long g_launches = 0;
}  // namespace

void add_engine_wall(double launch_ms, double to_row0_ms) {
  std::lock_guard<std::mutex> lock(g_wall_mu);
  g_launch_ms += launch_ms, g_row0_ms += to_row0_ms, g_launches++;
}

namespace {
constexpr int kWalls = static_cast<int>(Wall::Count);
double g_walls[kWalls] = {};
long long g_wall_n[kWalls] = {};
}  // namespace

void add_wall(Wall w, double ms) {
  if (!profiling()) return;
  std::lock_guard<std::mutex> lock(g_wall_mu);
  g_walls[static_cast<int>(w)] += ms, g_wall_n[static_cast<int>(w)]++;
}

WallScope::WallScope(Wall w) : w_(w) {
  if (profiling()) t0_ = std::chrono::steady_clock::now().time_since_epoch().count();
}

WallScope::~WallScope() {
  if (!profiling()) return;
  const long long t1 = std::chrono::steady_clock::now().time_since_epoch().count();
  add_wall(w_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::duration(t1 - t0_)).count());
}

namespace {
const std::chrono::steady_clock::time_point g_start = std::chrono::steady_clock::now();
}

bool frame_log() {
  static const bool on = profiling() || (std::getenv("CELV2_FRAME_LOG") && *std::getenv("CELV2_FRAME_LOG") == '1');
  return on;
}

double since_start_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_start).count(); }

double process_cpu_s() {
  FILETIME created, exited, kernel, user;
  GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
  auto secs = [](const FILETIME& f) { return (static_cast<double>(f.dwHighDateTime) * 4294967296.0 + f.dwLowDateTime) * 1e-7; };
  return secs(kernel) + secs(user);
}

namespace {
// Every thread's counts, the process's CPU seconds and cycles, and its thread cycles a second: the cycles over the CPU
// time (a busy loop timed by the clock read the loaded machine's preemption as fewer cycles a second).
struct Totals {
  Counts all;
  double process = 0, hz = 1;
  ULONG64 process_cycles = 0;
  Totals() {
    process = process_cpu_s();
    QueryProcessCycleTime(GetCurrentProcess(), &process_cycles);
    if (process > 0) hz = process_cycles / process;
    std::lock_guard<std::mutex> lock(g_mu);
    g_done.add_to(all);
    for (const Counts* c : g_live) c->add_to(all);
  }
  // Cycles as seconds; none where the process CPU read 0 (GetProcessTimes() counts in 15.6 ms steps), whose hz is no rate.
  double secs(double cycles) const { return process > 0 ? cycles / hz : 0.0; }
  // Stage s's own seconds: its cycles, with the hot stages' ticks counted where they are, not in the stage around them.
  double stage_secs(int s) const {
    return secs(static_cast<double>(all.cycles[s]) + static_cast<double>(all.ticks[s]) - static_cast<double>(all.taken[s]));
  }
};
}  // namespace

void print_profile(FILE* out, int frames) {
  if (!profiling()) return;
  const Totals t;
  const Counts& all = t.all;
  const double process = t.process, hz = t.hz;
  const ULONG64 process_cycles = t.process_cycles;
  // A HotScope's own cost: two now() calls, measured on this thread.
  const uint64_t q0 = now();
  for (int i = 0; i < 100000; i++) now();
  const double per_call = static_cast<double>(now() - q0) / 100000;
  auto stage_secs = [&](int s) { return t.stage_secs(s); };
  auto secs = [&](double cycles) { return t.secs(cycles); };
  double staged = 0;
  for (int s = 1; s < static_cast<int>(Stage::Count); s++) staged += stage_secs(s);
  std::fprintf(out, "celv2enc: profile: CPU %.1f s (%.1f ms a frame), %.1f s in the stages below\n", process,
               frames > 0 ? 1000 * process / frames : 0.0, staged);
  for (int s = 1; s < static_cast<int>(Stage::Count); s++) {
    const double t = stage_secs(s);
    if (t <= 0) continue;
    std::fprintf(out, "celv2enc: profile: %-16s %8.2f s %8.1f ms a frame %5.1f%%\n", name(static_cast<Stage>(s)), t,
                 frames > 0 ? 1000 * t / frames : 0.0, process > 0 ? 100 * t / process : 0.0);
  }
  // The hot stages by the stage open around them, and the RD pass with what it called.
  auto per_frame = [&](double t) { return frames > 0 ? 1000 * t / frames : 0.0; };
  for (const Stage h : {Stage::Transform, Stage::Quant, Stage::Chroma})
    for (int e = 0; e < kStages; e++) {
      const double t = secs(static_cast<double>(all.under[static_cast<int>(h)][e]));
      if (t > 0)
        std::fprintf(out, "celv2enc: profile:   %s under %s %8.2f s %8.1f ms a frame %5.1f%%\n", name(h),
                     name(static_cast<Stage>(e)), t, per_frame(t), process > 0 ? 100 * t / process : 0.0);
    }
  const int rd = static_cast<int>(Stage::RdPass);
  const double rd_all = stage_secs(rd) + secs(static_cast<double>(all.under[static_cast<int>(Stage::Transform)][rd] +
                                                                  all.under[static_cast<int>(Stage::Quant)][rd]));
  // Each stage with the hot stages run under it ("incl").
  for (int s = 1; s < static_cast<int>(Stage::Count); s++) {
    if (!all.cycles[s]) continue;
    const double t = secs(static_cast<double>(all.cycles[s]));
    std::fprintf(out, "celv2enc: profile: incl %-16s %8.2f s %8.1f ms a frame %5.1f%%\n", name(static_cast<Stage>(s)), t,
                 per_frame(t), process > 0 ? 100 * t / process : 0.0);
  }
  std::fprintf(out, "celv2enc: profile: process cycles %llu, %.3f GHz; now() %.0f cycles a call\n",
               static_cast<unsigned long long>(process_cycles), hz / 1e9, per_call);
  for (int s = 1; s < static_cast<int>(Stage::Count); s++)
    if (all.calls[s])
      std::fprintf(out, "celv2enc: profile: hot %-16s %llu calls, about %.2f s of it the timing's own (2 now() a call)\n",
                   name(static_cast<Stage>(s)), static_cast<unsigned long long>(all.calls[s]), secs(2 * per_call * all.calls[s]));
  std::fprintf(out, "celv2enc: profile: RD pass with its transforms and quantization %8.2f s %8.1f ms a frame %5.1f%%\n",
               rd_all, per_frame(rd_all), process > 0 ? 100 * rd_all / process : 0.0);
  std::lock_guard<std::mutex> lock(g_wall_mu);
  if (g_launches > 0)
    std::fprintf(out, "celv2enc: profile: engine wall: launch() %.2f ms, %.2f ms to row 0 (means of %lld launches)\n",
                 g_launch_ms / g_launches, g_row0_ms / g_launches, g_launches);
  auto mean = [](Wall w) {
    const int i = static_cast<int>(w);
    return g_wall_n[i] ? g_walls[i] / g_wall_n[i] : 0.0;
  };
  if (g_wall_n[static_cast<int>(Wall::Total)] > 0)
    std::fprintf(out, "celv2enc: profile: frame wall (means of %lld): begun %.1f ms, launched %.1f, RD pass done %.1f, coded %.1f,"
                 " total %.1f; coder (all frames): global motion %.1f ms, rows %.1f, filters %.1f, range coding %.1f, header %.1f\n",
                 g_wall_n[static_cast<int>(Wall::Total)], mean(Wall::Begin), mean(Wall::Launch), mean(Wall::RdDone),
                 mean(Wall::Coded), mean(Wall::Total), mean(Wall::Gm), mean(Wall::Rows), mean(Wall::Filters),
                 mean(Wall::Entropy), mean(Wall::Header));
  if (g_wall_n[static_cast<int>(Wall::FCopy)] > 0)
    std::fprintf(out, "celv2enc: profile: filter wall: deblocking %.1f ms, CCSO pad %.1f, CDEF search %.1f, CDEF %.1f, CCSO search %.1f,"
                 " CCSO %.1f, LR fit %.1f, LR %.1f, LR decide %.1f, copy %.1f\n",
                 mean(Wall::FDeblock), mean(Wall::FPad), mean(Wall::FCdefSearch), mean(Wall::FCdefApply), mean(Wall::FCcsoSearch),
                 mean(Wall::FCcsoApply), mean(Wall::FLrFit), mean(Wall::FLrApply), mean(Wall::FLrDecide), mean(Wall::FCopy));
  std::string gaps;
  const std::pair<Wall, const char*> gap[] = {{Wall::ShadowNew, "shadows made"}, {Wall::ShadowSync, "shadow syncs"},
      {Wall::ShadowSyncNew, "shadow syncs with a new one"}, {Wall::OtherSync, "sync from the other pipeline"}, {Wall::Tpl, "TPL"},
      {Wall::AnchorAq, "anchor AQ"}, {Wall::MidAq, "mid AQ"}, {Wall::LeafAq, "leaf AQ"}};
  for (const auto& [w, label] : gap) {
    char b[96];
    std::snprintf(b, sizeof b, "%s%s %.1f ms / %lld", gaps.empty() ? "" : ", ", label, g_walls[static_cast<int>(w)], g_wall_n[static_cast<int>(w)]);
    gaps += b;
  }
  std::fprintf(out, "celv2enc: profile: gap wall (total ms / times): %s\n", gaps.c_str());
}

CpuTotals cpu_totals() {
  const Totals t;
  CpuTotals c;
  c.process = t.process;
  c.stage_secs.resize(kStages);
  for (int s = 0; s < kStages; s++) c.stage_secs[s] = t.stage_secs(s);
  return c;
}

void print_summary(FILE* out, double wall_s, int frames, const CpuTotals& t, const std::vector<GpuTime>& gpu,
                   bool cpu_only) {
  std::fprintf(out, "celv2: profile begin\n");
  std::fprintf(out, "wall              %8.1f s   %d frames, %.0f ms a frame\n", wall_s, frames, frames > 0 ? 1000 * wall_s / frames : 0.0);
  std::fprintf(out, "process CPU       %8.1f s\n", t.process);
  std::fprintf(out, "CPU / wall        %8.1f cores busy\n", wall_s > 0 ? t.process / wall_s : 0.0);
  // The stages by their own CPU, the 8 largest of 1% and more; the rest (and untimed work) as other.
  std::vector<std::pair<double, int>> st;
  for (int s = 1; s < kStages && s < static_cast<int>(t.stage_secs.size()); s++)
    if (t.stage_secs[s] > 0) st.emplace_back(t.stage_secs[s], s);
  std::sort(st.rbegin(), st.rend());
  std::fprintf(out, "CPU by stage (%% of the process CPU)\n");
  double shown = 0;
  for (size_t i = 0; i < st.size() && i < 8 && t.process > 0 && st[i].first >= 0.01 * t.process; i++) {
    std::fprintf(out, "  %-16s %6.1f %%\n", name(static_cast<Stage>(st[i].second)), 100 * st[i].first / t.process);
    shown += st[i].first;
  }
  if (t.process > 0) std::fprintf(out, "  %-16s %6.1f %%\n", "other", std::max(0.0, 100 * (t.process - shown) / t.process));
  // GPU busy: each device's kernel ms by group (the name's first word: rd, fs, me, cost ...) over the run's wall.
  if (gpu.empty())
    std::fprintf(out, "GPU busy          %s\n", cpu_only ? "no GPU (--device cpu)" : "not measured (--profile 2 or 3)");
  std::map<std::string, std::map<std::string, double>> groups;
  for (const GpuTime& g : gpu) groups[g.device][g.kernel.substr(0, g.kernel.find(' '))] += g.ms;
  for (const auto& [device, by] : groups) {
    std::fprintf(out, "GPU busy (%% of the wall) %s\n", device.c_str());
    std::vector<std::pair<double, std::string>> v;
    double sum = 0;
    for (const auto& [g, ms] : by) v.emplace_back(ms, g), sum += ms;
    std::sort(v.rbegin(), v.rend());
    for (const auto& [ms, g] : v)
      std::fprintf(out, "  %-16s %6.1f %%\n", g.c_str(), wall_s > 0 ? ms / (10 * wall_s) : 0.0);
    std::fprintf(out, "  %-16s %6.1f %%\n", "all", wall_s > 0 ? sum / (10 * wall_s) : 0.0);
  }
  // The frame wall's parts, summed over the frames (frames in flight overlap, so the shares, not the sums, count): the
  // engine's launch(), then the coder's laps. Its rows and global motion include waiting for the RD pass's rows.
  std::lock_guard<std::mutex> lock(g_wall_mu);
  auto total = [](Wall w) { return g_walls[static_cast<int>(w)]; };
  const std::pair<const char*, double> part[] = {
      {"decision launch", g_launch_ms},
      {"global motion (waits for every RD row)", total(Wall::Gm)},
      {"coder rows (wait for the RD pass's rows)", total(Wall::Rows)},
      {"in-loop filters", total(Wall::Filters)},
      {"range coding and header", total(Wall::Entropy) + total(Wall::Header)}};
  double all = 0;
  const std::pair<const char*, double>* top = &part[0];
  for (const auto& p : part) {
    all += p.second;
    if (p.second > top->second) top = &p;
  }
  if (all > 0) std::fprintf(out, "top wait          %s, %.0f %% of the frame wall\n", top->first, 100 * top->second / all);
  std::fprintf(out, "celv2: profile end\n");
}

namespace {
std::atomic<uint64_t> g_counts[static_cast<int>(Count::Count)];
}  // namespace


void count(Count c, uint64_t n) { g_counts[static_cast<int>(c)].fetch_add(n, std::memory_order_relaxed); }

void count_tree(char tree, TreeCount f, uint64_t n) {
  const char* const at = tree ? std::strchr(kTrees, tree) : nullptr;
  if (!at) return;  // --alt r, c: not step 0a's
  const int t = static_cast<int>(at - kTrees);
  count(static_cast<Count>(static_cast<int>(Count::Tree) + t * static_cast<int>(TreeCount::N) + static_cast<int>(f)), n);
}

void count_max(Count c, uint64_t v) {
  std::atomic<uint64_t>& a = g_counts[static_cast<int>(c)];
  for (uint64_t o = a.load(); o < v && !a.compare_exchange_weak(o, v);) {
  }
}

void print_rd_stats(FILE* out) {
  if (!rd_stats()) return;
  auto v = [](Count c) { return static_cast<double>(g_counts[static_cast<int>(c)].load()); };
  auto pct = [](double a, double b) { return b > 0 ? 100 * a / b : 0.0; };
  std::fprintf(out, "celv2enc: rd-stats: tx_cost %.0f calls, %.1f%% repeats (%.1f%% of the samples), %.1f%% weighted"
               " (--psy-*: not counted as repeats)\n", v(Count::TxCalls), pct(v(Count::TxRepeats), v(Count::TxCalls)),
               pct(v(Count::TxRepeatSamples), v(Count::TxSamples)), pct(v(Count::TxWeighted), v(Count::TxCalls)));
  std::fprintf(out, "celv2enc: rd-stats: tx_cost 32x32 %.0f calls, %.1f%% repeats\n", v(Count::Tx32Calls),
               pct(v(Count::Tx32Repeats), v(Count::Tx32Calls)));
  std::fprintf(out, "celv2enc: rd-stats: inter_cost %.0f calls, %.1f%% repeats\n", v(Count::InterCalls),
               pct(v(Count::InterRepeats), v(Count::InterCalls)));
  std::fprintf(out, "celv2enc: rd-stats: coder NEWMV %.0f searches, %.1f rd_cost_ calls each, %.1f%% repeats\n",
               v(Count::NewmvBlocks), v(Count::NewmvBlocks) > 0 ? v(Count::NewmvCalls) / v(Count::NewmvBlocks) : 0.0,
               pct(v(Count::NewmvRepeats), v(Count::NewmvCalls)));
  std::fprintf(out, "celv2enc: rd-stats: intra64 %.0f blocks, %.1f%% outside SATD top 3, %.1f%% outside top 4\n",
               v(Count::Intra64Blocks), pct(v(Count::Intra64Miss3), v(Count::Intra64Blocks)),
               pct(v(Count::Intra64Miss4), v(Count::Intra64Blocks)));
  std::fprintf(out, "celv2enc: rd-stats: rd-intra %.0f blocks, %.1f%% outside SATD top 3, %.1f%% outside top 4\n",
               v(Count::RdIntraBlocks), pct(v(Count::RdIntraMiss3), v(Count::RdIntraBlocks)),
               pct(v(Count::RdIntraMiss4), v(Count::RdIntraBlocks)));
  std::fprintf(out, "celv2enc: rd-stats: intra64-alt %.0f 64x64s, %.1f%% with the alternative, %.0f alternatives coded\n",
               v(Count::Alt64Sbs), pct(v(Count::Alt64Added), v(Count::Alt64Sbs)), v(Count::Trial64Taken));
  if (v(Count::B128Sbs) > 0)
    std::fprintf(out, "celv2enc: rd-stats: block128 %.0f 128x128s, %.1f%% offered, %.1f%% taken\n", v(Count::B128Sbs),
                 pct(v(Count::B128Offered), v(Count::B128Sbs)), pct(v(Count::B128Taken), v(Count::B128Sbs)));
  for (int k = 0; k < 7; k++) {
    const double offered = v(static_cast<Count>(static_cast<int>(Count::AltOffered) + k));
    if (offered > 0)
      std::fprintf(out, "celv2enc: rd-stats: alt %c: %.0f 64x64s offered, %.0f coded with it\n", kAltKinds[k], offered,
                   v(static_cast<Count>(static_cast<int>(Count::AltTaken) + k)));
  }
  // Step 0a: per tree, per superblock of inter frames (tree k: per key-frame superblock), its trials and the share of
  // them whose key a main-tree trial holds ("main") or any earlier trial of the superblock ("seen").
  auto tv = [&](int t, TreeCount c) { return v(static_cast<Count>(static_cast<int>(Count::Tree) + t * static_cast<int>(TreeCount::N) + static_cast<int>(c))); };
  const double sbs = tv(0, TreeCount::Runs), ksbs = tv(1, TreeCount::Runs);
  for (int t = 0; t < 7; t++) {
    auto f = [&](TreeCount c) { return tv(t, c); };
    const double per = kTrees[t] == 'k' ? ksbs : sbs;
    if (per <= 0 || f(TreeCount::Runs) <= 0) continue;
    const double all = f(TreeCount::Intra) + f(TreeCount::Inter);
    std::fprintf(out, "celv2enc: rd-stats: tree %c: %.0f runs; per superblock intra %.1f (main %.1f%%, seen %.1f%%),"
                 " inter %.1f (main %.1f%%, seen %.1f%%), all %.1f (main %.1f%%, seen %.1f%%), chroma calls %.1f; new records %.1f, %.0f bytes\n",
                 kTrees[t], f(TreeCount::Runs), f(TreeCount::Intra) / per, pct(f(TreeCount::IntraMain), f(TreeCount::Intra)),
                 pct(f(TreeCount::IntraSeen), f(TreeCount::Intra)), f(TreeCount::Inter) / per, pct(f(TreeCount::InterMain), f(TreeCount::Inter)),
                 pct(f(TreeCount::InterSeen), f(TreeCount::Inter)), all / per, pct(f(TreeCount::IntraMain) + f(TreeCount::InterMain), all),
                 pct(f(TreeCount::IntraSeen) + f(TreeCount::InterSeen), all), f(TreeCount::Chroma) / per, f(TreeCount::Records) / per,
                 f(TreeCount::Bytes) / per);
  }
  if (sbs > 0)
    std::fprintf(out, "celv2enc: rd-stats: table (0e): inter superblock %.0f records, %.0f bytes; key superblock %.0f records, %.0f bytes;"
                 " largest %.0f bytes; p's own misses %.1f records, %.0f bytes a superblock\n",
                 v(Count::RecInter) / sbs, v(Count::BytesInter) / sbs, ksbs > 0 ? v(Count::RecIntra) / ksbs : 0.0,
                 ksbs > 0 ? v(Count::BytesIntra) / ksbs : 0.0, v(Count::BytesMax), v(Count::PRec) / sbs, v(Count::PBytes) / sbs);
  if (v(Count::KeepSbs) + v(Count::KeepNone) > 0) {
    const int pt = static_cast<int>(std::strchr(kTrees, 'p') - kTrees);
    const double ps = tv(pt, TreeCount::Intra) + tv(pt, TreeCount::Inter);
    std::fprintf(out, "celv2enc: rd-stats: p's table (R2): %.0f superblocks kept, %.0f not (budget); %.0f bytes a table, largest %.0f,"
                 " peak alive %.0f; p runs %.0f with a table, %.0f without; p's trials from it %.1f%%\n",
                 v(Count::KeepSbs), v(Count::KeepNone), v(Count::KeepSbs) > 0 ? v(Count::KeepBytes) / v(Count::KeepSbs) : 0.0,
                 v(Count::KeepMax), v(Count::KeepPeak), v(Count::PKept), v(Count::PNoKeep), pct(v(Count::PKeepHits), ps));
  }
  if (v(Count::BoundUv) + v(Count::BoundSkip) > 0)
    std::fprintf(out, "celv2enc: rd-stats: bound (T36): inter chroma computed %.0f, skipped %.0f (%.1f%%), completed later %.0f\n",
                 v(Count::BoundUv), v(Count::BoundSkip), pct(v(Count::BoundSkip), v(Count::BoundUv) + v(Count::BoundSkip)),
                 v(Count::BoundRedo));
  if (v(Count::I0Uv) + v(Count::I0Skip) > 0)
    std::fprintf(out, "celv2enc: rd-stats: I0: inter frames' intra chroma computed %.0f, skipped %.0f (%.1f%%)\n", v(Count::I0Uv),
                 v(Count::I0Skip), pct(v(Count::I0Skip), v(Count::I0Uv) + v(Count::I0Skip)));
  if (v(Count::PredRdCalls) > 0)
    std::fprintf(out, "celv2enc: rd-stats: coder pred_rd %.0f calls, %.0f hits (%.1f%%) from the block's memo\n",
                 v(Count::PredRdCalls), v(Count::PredRdHits), pct(v(Count::PredRdHits), v(Count::PredRdCalls)));
  if (v(Count::T64Sbs) > 0)
    std::fprintf(out, "celv2enc: rd-stats: trial_64: %.0f 64x64s, %.2f options coded each, %.2f per inter superblock\n", v(Count::T64Sbs),
                 v(Count::T64Options) / v(Count::T64Sbs), sbs > 0 ? v(Count::T64Options) / sbs : 0.0);
}

namespace {
constexpr int kParts = static_cast<int>(RdPart::Count);
std::mutex g_parts_mu;
uint64_t g_parts[kParts] = {}, g_part_calls[kParts] = {};
struct PartTicks;
std::set<const PartTicks*> g_parts_live;  // the running threads' (a pool's workers never end before the print)
// A thread's ticks, added to the totals when it ends (the RD pass's threads end every frame); print_rd_times() adds
// the live threads', as ThreadCounts.
struct PartTicks {
  uint64_t t[kParts] = {}, n[kParts] = {};
  PartTicks() {
    const std::lock_guard<std::mutex> lock(g_parts_mu);
    g_parts_live.insert(this);
  }
  ~PartTicks() {
    const std::lock_guard<std::mutex> lock(g_parts_mu);
    for (int p = 0; p < kParts; p++) g_parts[p] += t[p], g_part_calls[p] += n[p];
    g_parts_live.erase(this);
  }
};
// Built on a thread's first use, as mine(): a namespace-scope thread_local with this constructor runs at every thread's
// start (MSVC's TLS callback, under the loader lock) and hung the PGO-instrumented exe before main.
PartTicks& parts() {
  thread_local PartTicks t;
  return t;
}
}  // namespace


void RdTimer::open(RdPart p) {
  p_ = static_cast<int>(p);
  t0_ = __rdtsc();
}

void RdTimer::close() {
  PartTicks& t = parts();
  t.t[p_] += __rdtsc() - t0_;
  t.n[p_]++;
}

void print_rd_times(FILE* out, int frames) {
  if (!rd_times()) return;
  double hz, tick_hz;
  rates(hz, tick_hz);
  static const char* const kNames[] = {"rd_pass_sb",    "inter_cost", "  predict",    "  residual", "intra_cost",
                                       "  pred+res",    "psy_of etc", "tx_cost",      "  hash+look", "  uncached",
                                       "    fwd_dct",   "    quantize", "    sums",   "    dropped",
                                       "tcq prep",      "tcq viterbi", "tcq back",
                                       "split_chroma",  "uv_rec",      "  cfl fit",    "block"};
  const std::lock_guard<std::mutex> lock(g_parts_mu);
  for (int p = 0; p < kParts; p++) {
    uint64_t t = g_parts[p], n = g_part_calls[p];
    for (const PartTicks* l : g_parts_live) t += l->t[p], n += l->n[p];
    std::fprintf(out, "celv2enc: rd-times: %-14s %10.1f ms a frame %12llu calls %8.0f ns each\n", kNames[p],
                 frames > 0 ? 1000.0 * t / tick_hz / frames : 0.0, static_cast<unsigned long long>(n),
                 n ? 1e9 * t / tick_hz / n : 0.0);
  }
}

}  // namespace celv2

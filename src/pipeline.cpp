#include "pipeline.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/quant.h"
#include "core/wide.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <future>
#include <utility>
#include <vector>
#include <stdexcept>
#include <thread>

#include "bitstream/obu.h"
#include "core/profile.h"
#include "core/rd_int.h"
#include "core/rd_pass.h"
#include "core/threads.h"
#include "gpu/cpu_engine.h"
#ifdef CELV2_HAVE_VULKAN
#include "vk/vk_context.h"
#include "vk/vk_engine.h"
#endif
#ifdef CELV2_ORACLE
#include "oracle.h"
#endif
#ifdef CELV2_MVS_GATE
#include "core/mv_stack.h"
#endif

std::vector<std::pair<std::string, std::string>> list_devices() {
  std::vector<std::pair<std::string, std::string>> out;
#ifdef CELV2_HAVE_VULKAN
  const std::vector<std::string> vk = celv2::vk::Context::devices();
  for (size_t i = 0; i < vk.size() && i < 2; i++) out.emplace_back(i ? "vulkan2" : "vulkan", vk[i] + " (Vulkan)");
#endif
  out.emplace_back("cpu", "CPU");
  return out;
}

void set_rd_memory_limit(uint64_t bytes) {
#ifdef CELV2_HAVE_VULKAN
  set_rd_slot_limit(bytes);
#else
  (void)bytes;
#endif
}

void set_gpu_times(bool on) {
#ifdef CELV2_HAVE_VULKAN
  celv2::vk::Context::set_times(on ? 1 : 0);
#else
  (void)on;
#endif
}

std::vector<celv2::GpuTime> gpu_times() {
  std::vector<celv2::GpuTime> out;
#ifdef CELV2_HAVE_VULKAN
  celv2::vk::Context::print_times();
  for (const celv2::vk::Context::KernelTime& t : celv2::vk::Context::kernel_times()) out.push_back({t.device, t.kernel, t.ms});
#endif
  return out;
}

std::unique_ptr<DecisionEngine> make_engine(Device device, int width, int height, int tile_threads,
                                            std::string* description, int engines) {
  constexpr int kSbSize = 64;
#ifdef CELV2_ORACLE
  if (celv2::oracle::level() >= 2) device = Device::Cpu;  // ImportEngine never asks it
#endif
  if (device == Device::Cpu) {
    *description = "decisions on CPU (requested with --device cpu)";
  } else {
#ifdef CELV2_HAVE_VULKAN
    // Auto is still at startup: a GPU that fails to start (none, or out of memory on a busy one) falls
    // back to the CPU; an explicit device reports the error.
    try {
      auto e = std::make_unique<VulkanEngine>(width, height, kSbSize, device == Device::Vulkan2 ? 1 : 0, engines);
      *description = "decisions on Vulkan (" + e->device_name() + ")";
      return e;
    } catch (const std::exception& e) {
      if (device == Device::Gpu) throw std::runtime_error(std::string("no usable GPU: ") + e.what());
      if (device != Device::Auto) throw;
      *description = std::string("decisions on CPU (") + e.what() + ")";
    }
#else
    if (device != Device::Auto) throw std::runtime_error("this celv2enc was built without Vulkan");
    *description = "decisions on CPU (built without Vulkan)";
#endif
  }
  // The decision workers and the tile threads together fit in the cores.
  const int cores = celv2::hw_threads();
  return std::make_unique<CpuEngine>(width, height, kSbSize, decision_threads(cores, tile_threads));
}

Pipeline::Pipeline(const SeqConfig& c, Device device)
    : cfg_(c),
      enc_(c),
      engine_(make_engine(device, c.width, c.height, enc_.tile_threads(), &description_, c.engines)),
      rd_auto_([device]() -> RdAuto* {
        static RdAuto per_gpu[2];  // vulkan, vulkan2 (Auto and Gpu are the first)
        return &per_gpu[device == Device::Vulkan2];
      }()),
      fs_auto_([device]() -> RdAuto* {
        static RdAuto per_gpu[2];  // CELV2_FS_GPU=auto's, as rd_auto_'s
        return &per_gpu[device == Device::Vulkan2];
      }()),
      gpu2_(device == Device::Vulkan2) {
  // Every tile row starts coding as soon as its first superblock row is decided (16K with 4 tile
  // rows: the lower 12 of 16 tiles waited for the rows above them).
#ifdef CELV2_ORACLE
  if (celv2::oracle::level()) engine_ = celv2::oracle::import_engine(std::move(engine_));
#endif
  engine_->set_row_streams(enc_.tile_rows());
  enc_.set_par_deblock(par_on(c, 'c'));  // the chain's frames only; the shadows keep the serial search
}

namespace {

// A copy made on several threads (one took 0.04 s for a 16K frame). Above 8 bits, full_depth also
// copies the full-depth planes (the decisions need only the 8-bit ones).
Frame420 copy_frame(const Frame420& s, bool full_depth) {
  Frame420 d;
  d.width = s.width, d.height = s.height, d.pw = s.pw, d.ph = s.ph;
  d.bit_depth = full_depth ? s.bit_depth : 8;
  d.y.resize(s.y.size()), d.u.resize(s.u.size()), d.v.resize(s.v.size());
  if (d.bit_depth > 8) d.hy.resize(s.hy.size()), d.hu.resize(s.hu.size()), d.hv.resize(s.hv.size());
  const int n = std::max(1, std::min(16, static_cast<int>(s.y.size() >> 22)));  // 4 MB a thread at least
  auto part = [&](int k) {
    auto copy = [&](const auto& src, auto& dst) {
      const size_t a = src.size() * k / n, b = src.size() * (k + 1) / n;
      std::copy(src.begin() + a, src.begin() + b, dst.begin() + a);
    };
    copy(s.y, d.y), copy(s.u, d.u), copy(s.v, d.v);
    if (d.bit_depth > 8) copy(s.hy, d.hy), copy(s.hu, d.hu), copy(s.hv, d.hv);
  };
  celv2::parallel(n, part);
  return d;
}

// The RD pass prices side information from the frame's CDFs (docs/superpowers/specs/2026-11-12-sideinfo-cost-design.md);
// X_SIDE=0: the constants, as before (experiment).
bool side_on() {
  static const bool on = !std::getenv("X_SIDE") || std::atoi(std::getenv("X_SIDE")) != 0;
  return on;
}

// The pass's weight of a bit: with the side prices 0.03, else 0.025 (RdPassParams); X_RDW: another (experiment).
double rd_bit_weight(bool side) {
  const char* const e = std::getenv("X_RDW");
  return e ? std::atof(e) : side ? 0.03 : 0.025;
}

// C17 step 2d (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, section 4): CELV2_RD_SHARE=0..8, the
// superblock rows in eighths whose RD trials the GPU scores (0: the CPU); "auto" (-1): RdAuto's (step 2e); unset, the
// default since T1: 8 on the first GPU (R5 on the RTX 5090: CPU -21 to -24%, wall equal or better), 0 on the second
// (gpu2, --device vulkan2: the Intel B50 keeps the CPU until R6 measures its share 0). Every share gives the same bytes.
// CELV2_RD_VERIFY=1 (tests): the CPU checks each GPU trial and slot.
// G2 (the plan's G2 step 0, ruling 2): CELV2_RD_SHARE=yield, share 8 whose alt-kind trials yield to the CPU when the GPU
// is full (vk_engine.cpp's XItem); unset, the default on the first GPU since G2.
// preset: SeqConfig::rd_share (--preset fast: kRdHead, which behaves as CELV2_RD_SHARE=head); the env wins.
// Not on --device vulkan2, which keeps its 0 (R6's B50 rows: RD there is slower than on the CPU at any share).
// Part d (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 5): CELV2_RD_SHARE=head (preset
// SeqConfig::kRdHead), share 8 whose rows each go to the side that starts them first (vk_engine.cpp's MainSource).
int rd_share(bool gpu2, int preset) {
  static const int s = [] {
    const char* const e = std::getenv("CELV2_RD_SHARE");
    if (e && std::string(e) == "auto") return -1;
    if (e && (std::string(e) == "yield" || std::string(e) == "head")) return 8;
    return e && *e ? std::clamp(std::atoi(e), 0, 8) : -2;  // -2: unset
  }();
  return s != -2 ? s : gpu2 ? 0 : preset == SeqConfig::kRdHead ? 8 : preset != -2 ? preset : 8;
}
bool rd_yield(bool gpu2, int preset) {
  const char* const e = std::getenv("CELV2_RD_SHARE");
  return e && *e ? std::string(e) == "yield" : preset == -2 && !gpu2;
}
bool rd_head(bool gpu2, int preset) {
  const char* const e = std::getenv("CELV2_RD_SHARE");
  return e && *e ? std::string(e) == "head" : preset == SeqConfig::kRdHead && !gpu2;
}
// Where the GPU may score the pass's trials at all (launch()'s conditions).
bool rd_share_ok(const SeqConfig& c) {
#ifdef CELV2_ORACLE
  (void)c;
  return false;
#else
  const char* const wide = std::getenv("CELV2_WIDE");
  const char* const dump = std::getenv("CELV2_TX_DUMP");
  const char* const uvplain = std::getenv("X_UVPLAIN");
#ifdef CELV2_MVS_GATE
  const bool mvn = celv2::mvs::trials();  // the stack's trials have no GPU slot
#else
  constexpr bool mvn = false;
#endif
  return !mvn && c.rd_pass && c.tcq && c.psy_rd <= 0 && c.psy_trellis <= 0 && !(wide && *wide) && !c.intra64_inter &&
         !(c.rd_chroma && uvplain && *uvplain == '1') && !(dump && *dump) && !celv2::rd_stats() && !celv2::rd_times();
#endif
}
// G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): CELV2_RD_ALT, the alt kinds among q, w and i
// whose new trials the GPU scores beside the share's main-tree trials (unset: all three, the default since G2; "0":
// none). Each only where the run has it (--alt q, --alt w, --intra64-alt) and R1's table is on (the records go into
// it). The same bytes in all.
std::string rd_alt(const SeqConfig& c) {
  static const std::string env = [] {
    const char* const e = std::getenv("CELV2_RD_ALT");
    return std::string(!e || !*e ? "qwi" : *e != '0' ? e : "");
  }();
  const char* const reuse = std::getenv("CELV2_TRIAL_REUSE");
  std::string out;
  if (reuse && *reuse == '0') return out;
  for (const char k : std::string("qwi"))
    if (env.find(k) != std::string::npos && (k == 'i' ? c.intra64_alt > 0 : c.alt.find(k) != std::string::npos)) out += k;
  return out;
}
// Kind w's full search on the GPU (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md): CELV2_FS_GPU=1
// the GPU searches where it can (SbDecision::w_mv), 0 the CPU, auto or unset (-1, the default since 2026-11-23) the
// pipeline's fs_auto_ (gpu_turn()); the CPU wherever no Vulkan engine runs. The same bytes in all.
int fs_gpu() {
  static const int s = [] {
    const char* const e = std::getenv("CELV2_FS_GPU");
    return !e || !*e || std::string(e) == "auto" ? -1 : *e == '1' ? 1 : 0;
  }();
  return s;
}
bool rd_verify() {
  static const bool v = std::getenv("CELV2_RD_VERIFY") && *std::getenv("CELV2_RD_VERIFY") == '1';
  return v;
}

// F0's line for one frame (celv2::frame_log()): kind C a code() frame, L a code_group() leaf, K the group's last (it
// keeps the shown slot); times in ms from the process start, CPU in process seconds.
struct FrameTimes {
  double begin = 0, launched = 0, rd = 0, coded = 0, final = 0, cpu0 = 0, cpu1 = 0;
};
void print_frame(int display, char kind, int primary, const std::vector<int>& refs, const FrameTimes& t) {
  std::string r;
  for (int h : refs) r += (r.empty() ? "" : ",") + std::to_string(h);
  std::fprintf(stderr, "celv2: frame %d %c prim %d refs %s begin %.1f launched %.1f rd %.1f coded %.1f final %.1f cpu %.2f %.2f\n",
               display, kind, primary, r.empty() ? "-" : r.c_str(), t.begin, t.launched, t.rd, t.coded, t.final, t.cpu0, t.cpu1);
}

}  // namespace

std::string par_letters(const SeqConfig& c) {
  static constexpr char kPar[] = "acs";  // the known parts, in the printed order
  const char* const e = std::getenv("CELV2_PAR");
  const std::string v = e && *e ? e : c.par;
  if (v == "-" || v == "0") return "";
  for (const char k : v)
    if (!std::strchr(kPar, k)) throw std::invalid_argument(std::string("CELV2_PAR: unknown part '") + k + "' (known: " + kPar + ", or - / 0)");
  std::string out;
  for (const char k : std::string(kPar))
    if (v.find(k) != std::string::npos) out += k;
  return out;
}

bool par_on(const SeqConfig& c, char part) { return par_letters(c).find(part) != std::string::npos; }

std::string settings_line(const SeqConfig& c, Device device, bool gpu) {
  const bool gpu2 = device == Device::Vulkan2;
  const int s = rd_share(gpu2, c.rd_share);
  const std::string share = !gpu ? "cpu" : !rd_share_ok(c) ? "0" : s == -1 ? "auto" : s == 8 && rd_yield(gpu2, c.rd_share) ? "yield"
                                  : s == 8 && rd_head(gpu2, c.rd_share) ? "head" : std::to_string(s);
  const std::string par = par_letters(c);
  return "rd share " + share + ", par " + (par.empty() ? "-" : par) + ", near-opfl " + (c.c1b ? "on" : "off");
}

std::vector<uint8_t> Pipeline::encode(const Frame420& src, bool key) {
  std::vector<uint8_t> tu = make_obu(OBU_TEMPORAL_DELIMITER, {});
  const std::vector<uint8_t> obus = code(src, FrameSpec{key});
  tu.insert(tu.end(), obus.begin(), obus.end());
  return tu;
}

std::vector<uint8_t> Pipeline::code(const Frame420& src, const FrameSpec& given, const Frame420* next,
                                    int next_display) {
  const auto t0 = std::chrono::steady_clock::now();
  auto since = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  FrameSpec spec = given;
  spec.qindex_delta += qindex_offset_;
  snap_sb_dq(spec.sb_dq, cfg_.width, cfg_.height, enc_.sb_px());  // the RD pass decides at the coded qindex
  // The inter decision searches the reconstructions (what the decoder predicts from), so its cost
  // includes the references' coding error. launch() copies them.
  DecisionMap dm;
  RowGate gate;
  std::vector<const Frame420*> refs;
  std::vector<long long> keys;
#ifdef CELV2_MVS_GATE
  celv2::mvs::init(cfg_.qindex);
#endif
  const bool flog = celv2::frame_log();
  FrameTimes ft;
  if (flog) ft.begin = celv2::since_start_ms(), ft.cpu0 = celv2::process_cpu_s();
  const std::vector<int> hints = enc_.begin(spec);
  references(hints, refs, keys);
  celv2::add_wall(celv2::Wall::Begin, since());
  // Every exit between launch() and collect() gives the trial tickets back (a no-op once collect() has taken them);
  // declared before the collector, so it runs after a started collector has finished.
  struct GiveBack {
    Pipeline& p;
    ~GiveBack() { p.give_back_tickets(); }
  } give_back{*this};
  {
    celv2::StageScope prof(celv2::Stage::Decision);
    launch(src, refs, std::max(1, std::min(255, cfg_.qindex + spec.qindex_delta)), dm, keys, spec.display, spec.sb_dq);
    if (next && next_display >= 0) engine_->prepare(*next, next_display);
  }
  celv2::add_wall(celv2::Wall::Launch, since());
  if (flog) ft.launched = celv2::since_start_ms();
  // Tile threads code each superblock row as soon as the collector publishes it.
  std::future<void> collector;
  // The RD pass's side-information prices from the frame's starting CDFs (the coder runs meanwhile).
  SideCosts side;
  if (side_on()) enc_.side_costs(side);
  RdAltContext actx;  // --alt p in the coder: alive until the frame is coded
  priced_tree(src, refs, spec.sb_dq, actx, dm);
  try {
    collector = std::async(std::launch::async, [&] {
      collect(dm, gate, src, refs, std::max(1, std::min(255, cfg_.qindex + spec.qindex_delta)), spec.sb_dq, spec.map.get(), spec.screen, spec.ibc.get(),
              side_on() ? &side : nullptr, enc_.mvs_key(), dm.alt ? &actx : nullptr);
      celv2::add_wall(celv2::Wall::RdDone, since());
      if (flog) ft.rd = celv2::since_start_ms();
    });
  } catch (...) {
    // No collector thread: drain the launched work here (collect leaves none pending on failure).
    try {
      RowGate unused;
      engine_->collect(dm, unused);
    } catch (...) {
    }
    throw;
  }
  std::vector<uint8_t> tu;
  try {
    tu = enc_.code(src, dm, &gate);
    celv2::add_wall(celv2::Wall::Coded, since());
    if (flog) ft.coded = celv2::since_start_ms();
  } catch (...) {
    collector.wait();  // collect() uses dm and gate, and the next launch needs it finished
    throw;
  }
  collector.get();  // a decision error surfaces here
  keep(spec);
  celv2::add_wall(celv2::Wall::Total, since());
  if (flog) {
    ft.final = celv2::since_start_ms(), ft.cpu1 = celv2::process_cpu_s();
    print_frame(spec.display, spec.key || spec.reference ? 'C' : 'L', enc_.primary_display(), hints, ft);
  }
  return tu;
}

void Pipeline::launch(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex, DecisionMap& dm,
                      const std::vector<long long>& keys, long long display, const std::vector<int>& sb_dq) {
  const auto t0 = std::chrono::steady_clock::now();
  // The GPU scores the pass's trials only where the pass runs as its port: TCQ, no psy terms, no CELV2_WIDE switch
  // (W1-W6), none of the CPU's counts or dumps, not the oracle's builds (section 4, "On the CPU, whole frames"); not with
  // --intra64-inter either (its 64 intra trials in inter frames have no slots). G1: --rd-chroma's chroma too
  // (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 4), but not X_UVPLAIN=1's (the plain quantizer).
  RdScoring rd;
#ifndef CELV2_ORACLE
  const char* const wide = std::getenv("CELV2_WIDE");
  rd_ticket_ = -1, rd_t0_ = t0;
  int share = 0;
  const bool share_ok = rd_share_ok(cfg_);
  // Kind w on the GPU: --alt with w in inter frames, not under CELV2_WIDE (W2's own search) and not in the oracle's builds;
  // nothing of the scoring's conditions (section 3, "Its own gate").
  const bool fs_cap = cfg_.rd_pass && cfg_.alt.find('w') != std::string::npos && !(wide && *wide);
  fs_ticket_ = -1;
  const GpuTurn turn = gpu_turn(fs_gpu(), fs_cap, !refs.empty(), *fs_auto_, &fs_ticket_, rd_share(gpu2_, cfg_.rd_share), share_ok, *rd_auto_, &rd_ticket_);
  share = turn.share;
  if (share > 0) {
    rd.share = share;
    const size_t n = static_cast<size_t>((cfg_.width + 63) / 64) * ((cfg_.height + 63) / 64);
    rd.sb_qindex.assign(n, static_cast<uint8_t>(qindex));
    for (size_t i = 0; i < n && sb_dq.size() == n; i++) rd.sb_qindex[i] = static_cast<uint8_t>(std::max(1, std::min(255, qindex + sb_dq[i])));
    const double bw = rd_bit_weight(side_on());
    for (int q = 0; q < 256; q++) rd.lam[q] = celv2::rdi::lam_of(q, bw);
    for (int t = 0; t < 13; t++) {  // as collect()'s
      const int w = tx_size_wide[t], h = tx_size_high[t];
      if (w <= 2 * h && h <= 2 * w) rd.scale[t] = enc_.luma_scale(static_cast<TX_SIZE>(t));
    }
    rd.rd_zero = cfg_.rd_zero, rd.intra64 = cfg_.intra64, rd.rd_intra = cfg_.rd_intra, rd.verify = rd_verify();
    rd.uv = cfg_.rd_chroma;
    rd.alt = rd_alt(cfg_), rd.yield = rd_yield(gpu2_, cfg_.rd_share), rd.head = share == 8 && rd_head(gpu2_, cfg_.rd_share);
    engine_->set_rd(&rd);
  }
  engine_->set_fs(turn.fs);
#endif
  try {
    engine_->launch(src, refs, qindex, dm, keys, display);
  } catch (...) {
    engine_->set_rd(nullptr), engine_->set_fs(false);
    give_back_tickets();
    throw;
  }
  engine_->set_rd(nullptr), engine_->set_fs(false);
  launch_end_ = std::chrono::steady_clock::now();
  launch_ms_ = std::chrono::duration<double, std::milli>(launch_end_ - t0).count();
}

bool Pipeline::priced_tree(const Frame420& src, const std::vector<const Frame420*>& refs, const std::vector<int>& sb_dq,
                           RdAltContext& alt, DecisionMap& dm) const {
  bool on = cfg_.rd_pass && cfg_.alt.find('p') != std::string::npos && !refs.empty();
#ifdef CELV2_MVS_GATE
  on = on && !celv2::mvs::reading();  // X_MVS_IN: the gate's file form (rd_pass_sb()) instead
#endif
  if (!on) return false;
  alt.src = &src, alt.refs = refs, alt.sb_dq = sb_dq;
  dm.alt = &alt;
  return true;
}

void Pipeline::engine_collect(DecisionMap& dm, RowGate& gate) {
  engine_->collect(dm, gate);
  const auto row0 = gate.first_ready();
  if (celv2::profiling() && row0 != std::chrono::steady_clock::time_point{})
    celv2::add_engine_wall(launch_ms_, std::chrono::duration<double, std::milli>(row0 - launch_end_).count());
}

void Pipeline::collect(DecisionMap& dm, RowGate& gate, const Frame420& src, const std::vector<const Frame420*>& refs,
                       int qindex, const std::vector<int>& sb_dq, const celv2::AqMap* map, bool screen,
                       const celv2::IntrabcIndex* ibc, const SideCosts* side, uint64_t stack_key, RdAltContext* alt) try {
  if (!cfg_.rd_pass) {
    celv2::StageScope prof(celv2::Stage::Decision);
    return engine_collect(dm, gate);
  }
  RdPassParams p;
  p.qindex = qindex;
  p.tcq = cfg_.tcq;
  p.all_intra_modes = cfg_.rd_intra || celv2::wide('5');
  p.per_ref = celv2::wide('1'), p.full_search = celv2::wide('2'), p.chroma = celv2::wide('4'), p.all_pairs = celv2::wide('6');
  p.uv = cfg_.rd_chroma, p.chroma = p.chroma || p.uv;
  p.intra64 = cfg_.intra64;
  p.intra64_inter = cfg_.intra64_inter, p.intra64_alt = cfg_.intra64_alt;
  p.block128 = cfg_.block128 > 0;
  if (const char* e = std::getenv("X_I64C")) p.intra64_bits = std::atoi(e);  // part 1's sweep: the charge
  if (const char* e = std::getenv("X_I64S")) p.intra64_scale = *e != '0';    // ... and the x1.1 scale
  p.psy = cfg_.psy_rd, p.map = map, p.psy_lines = cfg_.psy_lines, p.trellis = cfg_.psy_trellis;
  p.screen = screen, p.ibc = ibc;
  // The side prices, and the weight of a bit swept with them (33 frames, 8 sources, BD-rate YUV / Y against
  // the constants at 0.025: 0.025 -0.70 / -0.43%, 0.03 -0.98 / -0.36%; 0.035 on 4 of them: anime E Y +1.42%). Re-swept
  // with 8x4 / 4x8 priced as coded (against a9d5670): 0.025 +0.35 / -0.02%, 0.03 -0.02 / -0.05%, 0.035 +0.28 / +0.39%.
  if (side) p.side = side;
  p.bit_weight = rd_bit_weight(side != nullptr);
#ifdef CELV2_MVS_GATE
  const std::unique_ptr<const celv2::mvs::Grid> mvs = refs.empty() ? nullptr : celv2::mvs::grid(stack_key);
  // --alt p: the stacks price the kind's own run; the first run is unpriced, as without X_MVS_IN.
  (cfg_.alt.find('p') != std::string::npos ? p.alt_mvs : p.mvs) = mvs.get();
  p.stack_trials = celv2::mvs::trials();
#endif
  if (const char* e = std::getenv("X_RDB")) p.block_bits = std::atof(e);
  // --rd-chroma's weights (X_UV=1 on t1/w4-chroma), swept with all parts (33 frames, 8 sources, BD-rate YUV / worst Y
  // against 44ad1d3): X_UVD 1
  // -0.52% / anime F +2.20%, 0.5 -0.67 / +1.32%, 0.35 -0.63 / +0.87% (120 frames -1.28 / anime E +0.39%), 2 +0.65 /
  // anime B +7.03%; the chroma bit weight 0.025 / 0.035 within 0.15% of the pass's own (docs/reports/2026-11-16-w4-chroma.md).
  // Merge step 3, 120 frames against step 2, YUV / Y / SSIMULACRA2: 0.35 -1.127 / -0.282 / -1.567%, 0.5 -1.318 / -0.315 /
  // -2.036% (taken), 0.35 with the pass's weight 0.025 -1.163 / -0.526 / -1.311%.
  p.uv_d = std::getenv("X_UVD") ? std::atof(std::getenv("X_UVD")) : 0.5;
  p.uv_bit_weight = std::getenv("X_UVRDW") ? std::atof(std::getenv("X_UVRDW")) : 0;  // 0: each run's bit_weight
  // W3 and --alt l: X_ALTS="weight:bits,weight:bits": the pass run again with these, each result an alternative.
  // Unset: W3's 0.0125:12,0.05:12,0.025:24; --alt l's 0.05:12,0.025:24 (33 frames, 8 sources, added to --alt wpq:
  // -0.491% YUV, SSIMULACRA2 -0.778%; with 0.0125:12 too -0.674% but SSIMULACRA2 +3.4% on crowd_run).
  auto parse = [](const char* s0) {
    std::vector<std::pair<double, double>> out;
    for (std::string s = s0; !s.empty();) {
      const size_t c = s.find(','), k = s.find(':');
      out.emplace_back(std::atof(s.c_str()), std::atof(s.c_str() + k + 1));
      s = c == std::string::npos ? "" : s.substr(c + 1);
    }
    return out;
  };
  const char* const x_alts = std::getenv("X_ALTS");
  std::vector<std::pair<double, double>> alts;
  if (celv2::wide('3')) alts = parse(x_alts ? x_alts : "0.0125:12,0.05:12,0.025:24");
  p.alt_kinds = cfg_.alt, p.alt_weights = parse(x_alts ? x_alts : "0.05:12,0.025:24");
  for (int t = 0; t < TX_SIZES_ALL; t++) {  // the pass's transforms: 4x8 to 64, at most 2:1
    const int w = tx_size_wide[t], h = tx_size_high[t];
#ifdef CELV2_ORACLE
    if (celv2::oracle::level() == 1) p.scale[t] = enc_.luma_scale(static_cast<TX_SIZE>(t));  // avmenc's 4:1 and 8:1 leaves
#endif
    if (w <= 2 * h && h <= 2 * w) p.scale[t] = enc_.luma_scale(static_cast<TX_SIZE>(t));
  }
  if (alt) {  // --alt p's second runs in the coder: the first run's parameters, unpriced until the coder's stacks
    alt->p = p;
    alt->p.mvs = nullptr, alt->p.alt_kinds.clear();
    alt->sb_cols = dm.sb_cols;
  }
  // Workers take superblocks in raster order as the engine's rows arrive (on `inner`, in any
  // order); a row goes on to `gate` once all of its superblocks are done.
  RowGate inner;
  const size_t cols = static_cast<size_t>(dm.sb_cols), n = cols * dm.sb_rows;
  if (!sb_dq.empty() && sb_dq.size() != n) throw std::invalid_argument("collect: one sb_dq offset per decision superblock");
  std::atomic<size_t> next{0};
  std::unique_ptr<std::atomic<int>[]> done(new std::atomic<int>[dm.sb_rows]());
  std::atomic<bool> stop{false};
  auto work = [&] {
    celv2::StageScope prof(celv2::Stage::RdPass);
    g_rd_zero = cfg_.rd_zero, g_uv_bit_weight = cfg_.uv_bit_weight;
    try {
      for (size_t i; !stop && (i = next++) < n;) {
        const int r = static_cast<int>(i / cols);
        inner.wait_row(r);
#ifdef CELV2_ORACLE
        dm.sbs[i].forced = engine_->forced(i);
#endif
        if (dm.sbs[i].rd_m) dm.sbs[i].rd_m->take(static_cast<int>(i), dm.sbs[i]);  // part d: the GPU's records, or none
        for (const auto& a : alts) {
          RdPassParams pa = p;
          pa.bit_weight = a.first, pa.block_bits = a.second, pa.intra64_alt = 0, pa.block128 = false;  // the intra alternative once, below
          pa.alt_kinds.clear();                                                    // and --alt's
          if (!sb_dq.empty()) pa.qindex = std::max(1, std::min(255, qindex + sb_dq[i]));
          rd_pass_sb(src, refs, static_cast<int>(i % cols) * dm.sb_size, r * dm.sb_size, pa, dm.sbs[i]);
          dm.sbs[i].alts.push_back({std::move(dm.sbs[i].tree), std::move(dm.sbs[i].blocks)});
        }
        if (sb_dq.empty()) {
          rd_pass_sb(src, refs, static_cast<int>(i % cols) * dm.sb_size, r * dm.sb_size, p, dm.sbs[i]);
        } else {  // the superblock's own qindex (FrameSpec::sb_dq)
          RdPassParams ps = p;
          ps.qindex = std::max(1, std::min(255, qindex + sb_dq[i]));
          rd_pass_sb(src, refs, static_cast<int>(i % cols) * dm.sb_size, r * dm.sb_size, ps, dm.sbs[i]);
        }
        if (++done[r] == static_cast<int>(cols)) gate.publish_one(r);
      }
    } catch (...) {
      stop = true;
      gate.fail(std::current_exception());
    }
  };
  std::vector<std::thread> pool;
  // Both hardware threads of a core are left to each tile thread: 1080p (2 tiles) with 44 workers
  // instead of 48 ran 4-6% faster, the tiles no longer sharing cores with the pass (the same bytes).
  const int hw = std::max(1, celv2::hw_threads());
  const int nt = std::max({1, hw / 2, hw - 2 * enc_.tile_threads()});  // one at least, or no row is ever published
  std::exception_ptr err;
  try {
    for (int t = 0; t < nt; t++) pool.emplace_back(work);
    celv2::StageScope prof(celv2::Stage::Decision);
    engine_collect(dm, inner);  // fails `inner` on error, which ends the workers
  } catch (...) {
    err = std::current_exception();
    stop = true;
    inner.fail(err);
  }
  for (std::thread& t : pool) t.join();
  if (err) {
    gate.fail(err);
    std::rethrow_exception(err);
  }
  if (fs_ticket_ >= 0 && fs_auto_->finish(std::exchange(fs_ticket_, -1), rd_t0_, RdAuto::Clock::now()) &&
      std::getenv("CELV2_FS_GPU"))  // the default (unset) picks quietly
    std::fprintf(stderr, "celv2: fs auto on %s: on, off, on, off: %.3f, %.3f, %.3f, %.3f launches a second: %s\n",
                 description_.c_str(), fs_auto_->rate(0), fs_auto_->rate(1), fs_auto_->rate(2), fs_auto_->rate(3),
                 fs_auto_->pick() ? "on" : "off");
  if (rd_ticket_ >= 0 && rd_auto_->finish(std::exchange(rd_ticket_, -1), rd_t0_, RdAuto::Clock::now()))
    std::fprintf(stderr, "celv2: rd auto on %s: share 8, 0, 8, 0: %.3f, %.3f, %.3f, %.3f launches a second: share %d\n",
                 description_.c_str(), rd_auto_->rate(0), rd_auto_->rate(1), rd_auto_->rate(2), rd_auto_->rate(3),
                 rd_auto_->pick());
} catch (...) {
  // Every failure ends the tile threads waiting on gate, also one before the workers ran (the setup's bad_alloc);
  // fail() keeps the first error, so where the workers or the engine failed it already this changes nothing.
  gate.fail(std::current_exception());
  give_back_tickets();
  throw;
}

// A failed launch or collect's trial tickets, else the autos would wait for them forever (no pick, share 0 on).
void Pipeline::give_back_tickets() {
  if (fs_ticket_ >= 0) fs_auto_->abort(std::exchange(fs_ticket_, -1));
  if (rd_ticket_ >= 0) rd_auto_->abort(std::exchange(rd_ticket_, -1));
}

GpuTurn gpu_turn(int fs, bool fs_cap, bool fs_frame, RdAuto& fs_auto, int* fs_ticket, int share, bool share_ok,
                 RdAuto& rd_auto, int* rd_ticket) {
  GpuTurn t;
  *fs_ticket = -1, *rd_ticket = -1;
  if (fs_cap && fs_frame) t.fs = fs > 0 || (fs < 0 && fs_auto.start(fs_ticket) != 0);
  const bool waits = fs < 0 && fs_cap && fs_auto.pick() < 0;  // the share's trials after the fs auto's pick
  if (share != 0 && share_ok) t.share = share > 0 ? share : waits ? 0 : rd_auto.start(rd_ticket);
  return t;
}

int RdAuto::start(int* ticket) {
  const std::lock_guard<std::mutex> lock(mu_);
  *ticket = -1;
  if (pick_ >= 0) return pick_;
  if (!again_.empty()) {
    *ticket = again_.back();
    again_.pop_back();
  } else if (started_ == kTrials) {
    return 0;
  } else {
    *ticket = started_++;
  }
  return *ticket / kPhase % 2 ? 0 : 8;
}

void RdAuto::abort(int ticket) {
  const std::lock_guard<std::mutex> lock(mu_);
  again_.push_back(ticket);
}

bool RdAuto::finish(int ticket, Clock::time_point t0, Clock::time_point t1) {
  const std::lock_guard<std::mutex> lock(mu_);
  const int p = ticket / kPhase;
  if (!seen_[p] || t0 < t0_[p]) t0_[p] = t0;
  if (!seen_[p] || t1 > t1_[p]) t1_[p] = t1;
  seen_[p] = true;
  if (++finished_ < kTrials) return false;
  for (int k = 0; k < 4; k++) rate_[k] = kPhase / std::max(1e-9, std::chrono::duration<double>(t1_[k] - t0_[k]).count());
  pick_ = decide(rate_);
  return true;
}

// Reference keys, unique in the process: pipelines that take each other's state (sync_from) share
// them, and an engine must never see one key for two pictures.
static std::atomic<long long> next_key{0};

void Pipeline::references(const std::vector<int>& hints, std::vector<const Frame420*>& refs,
                          std::vector<long long>& keys) const {
  for (int doh : hints) {
    const Recon* r = nullptr;
    if (last_shown_.doh == doh) r = &last_shown_;
    for (const Recon& c : recons_)
      if (c.doh == doh) r = &c;
    if (!r) throw std::logic_error("Pipeline: a reference's reconstruction is missing");
    refs.push_back(r->f.get());
    keys.push_back(r->key);
  }
}

void Pipeline::warm(size_t shadows, bool engine) {
  while (shadows_.size() < shadows) {
    shadows_.push_back(std::make_unique<Encoder>(cfg_));
    shadows_.back()->warm();
  }
#ifndef CELV2_ORACLE
  if (engine) {  // as launch() would ask
    const bool rd = rd_share_ok(cfg_) && rd_share(gpu2_, cfg_.rd_share) != 0;
    const char* const wide = std::getenv("CELV2_WIDE");
    const bool fs = cfg_.rd_pass && cfg_.alt.find('w') != std::string::npos && !(wide && *wide) && fs_gpu() != 0;
    engine_->warm(rd ? (cfg_.rd_intra ? 29 : 17) : 0, rd_verify(), cfg_.rd_chroma, fs);
  }
#else
  (void)engine;
#endif
}

void Pipeline::warm_async(size_t shadows) {
  if (warm_.valid()) warm_.get();  // the last one done first: two would race over shadows_ (and the old future's wait)
  if (shadows_.size() < shadows) warm_ = std::async(std::launch::async, [this, shadows] { warm(shadows, false); });
}

void Pipeline::fresh() {
  if (warm_.valid()) warm_.get();
  shadows_.clear();
  enc_.fresh();
  enc_.set_par_deblock(par_on(cfg_, 'c'));
  recons_.clear();
  last_shown_ = Recon{-1, -1, nullptr};
}

void Pipeline::sync_from(const Pipeline& o) {
  enc_.sync_from(o.enc_, par_on(cfg_, 's'));
  qindex_offset_ = o.qindex_offset_;
  recons_ = o.recons_;
  last_shown_ = o.last_shown_;
}

void Pipeline::keep(const FrameSpec& spec) {
  if (spec.key) recons_.clear(), last_shown_.doh = -1;
  if (spec.key || spec.reference) {
    recons_.push_back(Recon{enc_.display_order_hint(), next_key++, std::make_shared<const Frame420>(copy_frame(enc_.last_recon(), false))});
    if (static_cast<int>(recons_.size()) > cfg_.turns() + 8 && spec.refresh < 0) recons_.erase(recons_.begin());
  } else if (spec.shown && spec.keep_shown) {
    last_shown_ = Recon{enc_.display_order_hint(), next_key++, std::make_shared<const Frame420>(copy_frame(enc_.last_recon(), false))};
  }
}

std::vector<std::vector<uint8_t>> Pipeline::code_group(const std::vector<const Frame420*>& srcs,
                                                       const std::vector<FrameSpec>& given,
                                                       std::vector<Frame420>* recons,
                                                       const std::function<void()>& on_final) {
  if (warm_.valid()) warm_.get();  // CELV2_PAR's a: the shadows made ahead
  std::vector<FrameSpec> specs = given;
  for (FrameSpec& s : specs) s.qindex_delta += qindex_offset_, snap_sb_dq(s.sb_dq, cfg_.width, cfg_.height, enc_.sb_px());
  const size_t n = srcs.size();
  if (n == 0 || specs.size() != n) throw std::invalid_argument("code_group: one spec per frame");
  for (size_t i = 0; i + 1 < n; i++)
    if (specs[i].key || specs[i].reference || specs[i].keep_shown)
      throw std::invalid_argument("code_group: a frame other frames may depend on is not last");
  // W4e (--leaf-slot 0): the last keeps no slot either, so the state is final already: every frame is coded on a copy
  // (this state stays as it is, with or without on_final) and on_final is called before any is decided.
  const bool none_kept = !specs.back().key && !specs.back().reference && !specs.back().keep_shown;
  const size_t copies = none_kept ? n : n - 1;
  const bool made = shadows_.size() < copies;
  if (made) {
    celv2::WallScope w(celv2::Wall::ShadowNew);
    while (shadows_.size() < copies) shadows_.push_back(std::make_unique<Encoder>(cfg_));
  }
  {
    // CELV2_PAR's s (the parallel chain spec's b2): the copies synced at once, each reading enc_ and writing its own state.
    celv2::WallScope w(made ? celv2::Wall::ShadowSyncNew : celv2::Wall::ShadowSync);
    if (par_on(cfg_, 's'))
      celv2::parallel(static_cast<int>(copies), [&](int i) { shadows_[i]->sync_from(enc_, true); });
    else
      for (size_t i = 0; i < copies; i++) shadows_[i]->sync_from(enc_);
  }
  std::vector<Encoder*> encs;
  for (size_t i = 0; i < copies; i++) encs.push_back(shadows_[i].get());
  if (!none_kept) encs.push_back(&enc_);
  else if (on_final) on_final();
  std::vector<std::vector<const Frame420*>> refs(n);
  std::vector<std::vector<long long>> keys(n);
  const bool flog = celv2::frame_log();
  std::vector<FrameTimes> ft(n);
  std::vector<std::vector<int>> hints(n);
  if (flog) ft[0].begin = celv2::since_start_ms(), ft[0].cpu0 = celv2::process_cpu_s();
  for (size_t i = 0; i < n; i++) hints[i] = encs[i]->begin(specs[i]), references(hints[i], refs[i], keys[i]);
  // W3 (F1): with on_final, the last frame is decided and coded first; the others still read the shown slot's old
  // picture after its keep() replaces it, so it is held here.
  const bool last_first = on_final && !none_kept;
  const std::shared_ptr<const Frame420> held = last_shown_.f;
  std::vector<size_t> order;
  if (last_first) order.push_back(n - 1);
  for (size_t i = 0; i < n; i++)
    if (!last_first || i + 1 < n) order.push_back(i);
  // The engine decides one frame at a time; each frame's tiles are coded while the next is decided.
  std::vector<DecisionMap> dms(n);
  std::vector<std::unique_ptr<RowGate>> gates;
  for (size_t i = 0; i < n; i++) gates.push_back(std::make_unique<RowGate>());
  std::vector<RdAltContext> actxs(n);  // --alt p in the coder, per frame
  std::vector<SideCosts> sides(n);     // as code()'s; alive while the coders run (--alt p's second runs read them)
  std::vector<std::future<std::vector<uint8_t>>> coders(n);
  std::exception_ptr err;
  for (size_t j = 0; j < n && !err; j++) {
    const size_t i = order[j];
    try {
      celv2::StageScope prof(celv2::Stage::Decision);
      launch(*srcs[i], refs[i], std::max(1, std::min(255, cfg_.qindex + specs[i].qindex_delta)), dms[i], keys[i],
             specs[i].display, specs[i].sb_dq);
      if (j + 1 < n) engine_->prepare(*srcs[order[j + 1]], specs[order[j + 1]].display);
      if (flog) ft[i].launched = celv2::since_start_ms();
      if (side_on()) encs[i]->side_costs(sides[i]);
      priced_tree(*srcs[i], refs[i], specs[i].sb_dq, actxs[i], dms[i]);
      auto collector = std::async(std::launch::async, [&, i] {
        collect(dms[i], *gates[i], *srcs[i], refs[i], std::max(1, std::min(255, cfg_.qindex + specs[i].qindex_delta)),
                specs[i].sb_dq, specs[i].map.get(), specs[i].screen, specs[i].ibc.get(), side_on() ? &sides[i] : nullptr,
                encs[i]->mvs_key(), dms[i].alt ? &actxs[i] : nullptr);
        if (flog) ft[i].rd = celv2::since_start_ms();
      });
      coders[i] = std::async(std::launch::async, [&, i] {
        auto tu = encs[i]->code(*srcs[i], dms[i], gates[i].get());
        if (flog) ft[i].coded = celv2::since_start_ms();
        if (last_first && i + 1 == n) {  // F2: the state is final; the next frames may start elsewhere
          keep(specs[i]);
          if (flog) ft[i].final = celv2::since_start_ms(), ft[i].cpu1 = celv2::process_cpu_s();
          on_final();
        }
        return tu;
      });
      collector.get();  // a decision error surfaces here (and fails the gate the coder waits on)
    } catch (...) {
      err = std::current_exception();
      give_back_tickets();  // a throw after launch(); the collector, if started, has finished (its future's destructor waits)
    }
  }
  std::vector<std::vector<uint8_t>> out(n);
  for (size_t i = 0; i < n; i++) {  // every coder finishes before the locals it uses go
    if (!coders[i].valid()) continue;
    try {
      out[i] = coders[i].get();
    } catch (...) {
      if (!err) err = std::current_exception();
    }
  }
  if (err) std::rethrow_exception(err);
  if (recons) {
    recons->clear();
    for (Encoder* e : encs) recons->push_back(copy_frame(e->last_recon(), true));
  }
  if (!last_first) keep(specs.back());
  if (flog) {
    const double end = celv2::since_start_ms(), cpu = celv2::process_cpu_s();
    for (size_t i = 0; i < n; i++) {
      ft[i].begin = ft[0].begin, ft[i].cpu0 = ft[0].cpu0;
      if (!last_first || i + 1 < n) ft[i].final = end, ft[i].cpu1 = cpu;
      print_frame(specs[i].display, i + 1 < n ? 'L' : 'K', encs[i]->primary_display(), hints[i], ft[i]);
    }
  }
  return out;
}

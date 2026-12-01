// One encoding pipeline: a decision engine (GPU or CPU) + CPU encoder, frame by frame (used by
// celv2enc and tests).
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/encoder.h"
#include "core/profile.h"
#include "gpu/decision_engine.h"

// Vulkan / Vulkan2: the Vulkan engine on the first / second discrete GPU. Gpu: Vulkan under the name
// saved settings and scripts use.
enum class Device { Auto, Gpu, Cpu, Vulkan, Vulkan2 };

// Auto: the Vulkan engine on the first discrete GPU, else CpuEngine. Gpu: that engine, or
// std::runtime_error ("no usable GPU: <reason>"). Cpu: CpuEngine.
// description receives the one-line choice ("decisions on Vulkan / CPU (...)").
std::unique_ptr<DecisionEngine> make_engine(Device device, int width, int height, int tile_threads,
                                            std::string* description, int engines = 1);

// C17 step 2d: the host memory every Vulkan engine's RD slots together may take beyond the free-RAM rule
// (--memory-limit's remainder after the workers' estimate; UINT64_MAX, the default: no limit).
void set_rd_memory_limit(uint64_t bytes);

// --profile 2 and up: the Vulkan engines' GPU times (as CELV2_VK_TIMES=1), before any engine is made. gpu_times(): their
// totals, the "vk-times" lines printed first (once); empty without Vulkan or when nothing was timed.
void set_gpu_times(bool on);
std::vector<celv2::GpuTime> gpu_times();

// The parallel chain's parts (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 2.1): CELV2_PAR, letters
// of the parts on (a: the shadows and the second pipeline made ahead, c: the deblocking search's
// candidates at once, s: the shadows synced in parallel), "-" or "0" none;
// unset, SeqConfig::par (acs, all on since R7's Ruling 2). Returns the letters in a fixed order; std::invalid_argument on an unknown one.
// Every part gives the same bytes.
std::string par_letters(const SeqConfig& c);
bool par_on(const SeqConfig& c, char part);
// celv2enc's "celv2: settings:" line (section 2.1): "rd share <0..8|yield|head|auto|cpu>, par <letters|->, near-opfl
// <on|off>", the values in effect (gpu: the decisions run on a Vulkan engine).
std::string settings_line(const SeqConfig& c, Device device, bool gpu);

// C17 step 2e (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, "Share and auto"), CELV2_RD_SHARE=auto:
// one per process and GPU. Its first 48 launches run in four phases of 12 at share 8, 0, 8, 0; a phase's time is from
// its first launch to its last launch's last row published. Then share 8 if each share-8 phase's launches a second beat
// the share-0 phase after it by 3%, else 0. Every share gives the same bytes.
class RdAuto {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr int kPhase = 12, kTrials = 4 * kPhase;
  // The next launch's share; *ticket is its trial launch's number, or -1 (decided, or all trial launches started:
  // share 0 until the last of them is done).
  int start(int* ticket);
  // Trial launch ticket ran from t0 to t1. True when this was the last of them: pick() and rate() are set.
  bool finish(int ticket, Clock::time_point t0, Clock::time_point t1);
  // Trial launch ticket failed (its launch or collect threw): the next start() hands it out again.
  void abort(int ticket);
  int pick() const { return pick_.load(); }                // -1 until decided (read without mu_ by gpu_turn())
  double rate(int phase) const { return rate_[phase]; }  // launches a second
  static int decide(const double rate[4]) { return rate[0] > 1.03 * rate[1] && rate[2] > 1.03 * rate[3] ? 8 : 0; }

 private:
  std::mutex mu_;
  int started_ = 0, finished_ = 0;
  std::vector<int> again_;  // aborted tickets, handed out before new ones
  std::atomic<int> pick_{-1};  // one per process: other pipelines' threads read it while finish() sets it
  Clock::time_point t0_[4], t1_[4];
  bool seen_[4] = {};
  double rate_[4] = {};
};

// A launch's GPU choices (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md, section 3, "Auto"): kind w's
// search on the GPU (fs: CELV2_FS_GPU, 1 on, 0 off, -1 auto by fs_auto, a second RdAuto, on for its share 8) where it can
// run on this pipeline (fs_cap: --alt w, no CELV2_WIDE) and this frame (fs_frame: an inter frame); and the RD share
// (share: CELV2_RD_SHARE 0..8 or -1 auto by rd_auto, where share_ok). Both autos: the share's trials start once the fs
// auto has picked (share 0 until then, no ticket). Tickets as RdAuto::start()'s.
struct GpuTurn {
  bool fs = false;
  int share = 0;
};
GpuTurn gpu_turn(int fs, bool fs_cap, bool fs_frame, RdAuto& fs_auto, int* fs_ticket, int share, bool share_ok,
                 RdAuto& rd_auto, int* rd_ticket);

// The decision devices this machine can use, as (--device value, name): the first two Vulkan GPUs
// ("vulkan", "vulkan2", "<name> (Vulkan)") in a build with Vulkan, then ("cpu", "CPU").
std::vector<std::pair<std::string, std::string>> list_devices();

class Pipeline {
 public:
  explicit Pipeline(const SeqConfig& c, Device device = Device::Auto);
  // A temporal unit with one shown reference frame: a temporal delimiter and code(src, {key}).
  std::vector<uint8_t> encode(const Frame420& src, bool key);
  // Codes src as spec and returns its OBUs (no temporal delimiter). KEY frames use the intra
  // decision; others search the reconstructions of the references Encoder::begin() reports (what
  // the decoder predicts from), in AV2's ranking.
  // next (optional): the frame coded after this one (FrameSpec::display next_display); what of its
  // decision needs no references is made while this one is coded.
  std::vector<uint8_t> code(const Frame420& src, const FrameSpec& spec, const Frame420* next = nullptr,
                            int next_display = -1);
  // Codes frames that depend on none of each other, as code() would one after the other: all but
  // the last must be non-reference frames that keep no slot (FrameSpec::keep_shown false). The
  // last is coded on this pipeline's state, the others at the same time on copies of it
  // (Encoder::sync_from); the engine decides them in turn. Returns each frame's OBUs; recons, when
  // given, gets each frame's reconstruction.
  // on_final (W3, the frame-parallel spec's F1-F2): the last frame is decided first, and on_final is called (on another
  // thread) once it is coded and kept: from then on this pipeline's state is final (sync_from may take it) while the
  // others are still coded. Without it, the frames are decided in their order.
  std::vector<std::vector<uint8_t>> code_group(const std::vector<const Frame420*>& srcs,
                                               const std::vector<FrameSpec>& specs,
                                               std::vector<Frame420>* recons = nullptr,
                                               const std::function<void()>& on_final = nullptr);
  // The OBU that outputs the hidden frame with this display order hint.
  std::vector<uint8_t> show_existing(int display_order_hint) { return enc_.show_existing(display_order_hint); }
  // The display order hint of the last coded frame.
  int display_order_hint() const { return enc_.display_order_hint(); }
  const Frame420& last_recon() const { return enc_.last_recon(); }
  const std::string& engine_description() const { return description_; }
  // Takes o's state (the encoder's references and counters, the kept reconstructions): the next
  // frames coded here code as they would on o. Both must have the same SeqConfig.
  void sync_from(const Pipeline& o);
  // The RD weight of one bit in squared sample error at the sequence qindex (Encoder::sse_per_bit).
  double sse_per_bit() { return enc_.sse_per_bit(cfg_.coded_qindex(std::max(1, std::min(255, cfg_.qindex + qindex_offset_)))); }
  // Added to every frame's FrameSpec::qindex_delta from now on: codes as a Pipeline made at the
  // sequence qindex + d (--target-size moves it between mini-GOPs). sync_from takes it along.
  void set_qindex_offset(int d) { qindex_offset_ = d; }
  int qindex_offset() const { return qindex_offset_; }
  // The display order hint of the shown frame kept above the turns (FrameSpec::keep_shown), -1 none since the keyframe.
  int last_shown_display() const { return last_shown_.doh; }
  // CELV2_PAR's a (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 4): makes code_group()'s shadows
  // up to `shadows` with what their first sync and frame would make (Encoder::warm), and with engine what the engine's
  // first launches would (DecisionEngine::warm; not while this pipeline codes). The same bytes.
  void warm(size_t shadows, bool engine);
  // warm(shadows, false) on another thread while this pipeline codes; code_group() waits for it (and rethrows).
  void warm_async(size_t shadows);
  // The states a new Pipeline starts from (the engine kept): what is coded next comes out as on a new Pipeline.
  void fresh();

 private:
  SeqConfig cfg_;
  int qindex_offset_ = 0;
  Encoder enc_;
  std::string description_;  // before engine_: make_engine writes it
  std::unique_ptr<DecisionEngine> engine_;
  // A reconstruction by display order hint, with a key unique in this pipeline (the engine's
  // DecisionEngine::launch ref_keys).
  // f is shared (sync_from) and never changed: a group's frames still read a slot's old picture after keep() (W3).
  struct Recon {
    int doh;
    long long key;
    std::shared_ptr<const Frame420> f;
  };
  // Reconstructions of the reference frames since the keyframe (the newest 8 + cfg.turns(); the
  // slots hold at most the last cfg.turns()).
  std::vector<Recon> recons_;
  // The last shown frame that is not a reference (it holds the slots above the turns, see
  // CodecState::begin_frame); display order hint -1: none since the keyframe.
  Recon last_shown_{-1, -1, nullptr};
  std::vector<std::unique_ptr<Encoder>> shadows_;  // code_group's copies of enc_'s state
  // CELV2_PROFILE: the last launch()'s wall time and end, for collect()'s engine wall times.
  double launch_ms_ = 0;
  std::chrono::steady_clock::time_point launch_end_{};
  // CELV2_RD_SHARE=auto: this GPU's controller, and the last launch's trial number (-1: none) and start, which collect()
  // ends (a pipeline's launches and collects alternate).
  RdAuto* rd_auto_;
  int rd_ticket_ = -1;
  // CELV2_FS_GPU=auto: the same for kind w's search on the GPU (collect() ends its trial launches too).
  RdAuto* fs_auto_;
  int fs_ticket_ = -1;
  bool gpu2_;  // --device vulkan2: CELV2_RD_SHARE's default 0 there (8 on the first GPU)
  RdAuto::Clock::time_point rd_t0_{};
  // sb_dq: the frame's superblock offsets (FrameSpec::sb_dq), for the GPU's scoring of the RD pass (C17 step 2d).
  void launch(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex, DecisionMap& dm,
              const std::vector<long long>& keys, long long display, const std::vector<int>& sb_dq);
  void engine_collect(DecisionMap& dm, RowGate& gate);  // engine_->collect, timed
  void give_back_tickets();  // a failed launch's or collect's trial tickets: RdAuto::abort()

  // The reconstructions (and keys) of the references Encoder::begin() reported.
  void references(const std::vector<int>& hints, std::vector<const Frame420*>& refs, std::vector<long long>& keys) const;
  // Keeps the reconstruction of the frame just coded as spec where later frames may predict from it.
  void keep(const FrameSpec& spec);
  // engine_->collect(dm, gate), with the CPU RD pass (core/rd_pass.h) on every superblock before
  // its row reaches gate when cfg_.rd_pass is on, each superblock at qindex plus its sb_dq offset.
  // stack_key: the frame's Encoder::mvs_key() (X_MVS_IN); alt: --alt p's context, given the pass's parameters here.
  void collect(DecisionMap& dm, RowGate& gate, const Frame420& src, const std::vector<const Frame420*>& refs,
               int qindex, const std::vector<int>& sb_dq, const celv2::AqMap* map = nullptr, bool screen = false,
               const celv2::IntrabcIndex* ibc = nullptr, const SideCosts* side = nullptr, uint64_t stack_key = 0,
               RdAltContext* alt = nullptr);
  // --alt p in the coder (docs/superpowers/specs/2026-11-16-priced-tree-in-coder-design.md): whether this frame gets
  // it, and alt set up for it (dm.alt pointed at it); collect() adds the parameters.
  bool priced_tree(const Frame420& src, const std::vector<const Frame420*>& refs, const std::vector<int>& sb_dq,
                   RdAltContext& alt, DecisionMap& dm) const;
  // warm_async()'s; last, so it is waited for before the shadows and the engine go.
  std::future<void> warm_;
};

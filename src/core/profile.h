// CELV2_PROFILE=1: CPU time per encoding stage, printed at the end (docs/superpowers/specs/
// 2026-11-04-speed-budget-design.md). Each thread's CPU cycles (QueryThreadCycleTime: waiting costs
// none) go to the innermost stage open on it, so the stages add up without double counting; work a
// stage hands to the thread pool counts as that stage. Off (the default), nothing is timed.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace celv2 {

enum class Stage : int {
  None,
  Read,
  Denoise,
  Analysis,  // scene cuts, still share, the --paq map
  Tpl,
  Decision,  // the decision engine's CPU side (all of it with --device cpu)
  GlobalMotion,
  RdPass,
  Coder,  // the coder's own work, less the stages below
  Transform,
  Quant,
  Entropy,
  Deblock,
  Cdef,
  Ccso,
  Restoration,
  CdefSearch,  // the filters' searches, less their stages above
  CcsoSearch,
  LrFit,
  // The alternative trees' runs (docs/superpowers/specs/2026-11-18-speed-payback-design.md), each less the
  // stages nested in it:
  Alt64,    // --intra64-alt's run (Pass::intra64_alt())
  AltR, AltC, AltW, AltQ, AltL,  // rd_pass_sb()'s --alt runs, by kind
  AltP,     // rd_pass_alt() (kind p, in the coder, nested in Trial64)
  Trial64,  // TileCoder::trial_64(), less AltP
  Chroma,   // a HotScope: the RD pass's chroma scoring (inter_cost(), split_chroma(), intra_chroma())
  FullSearch,  // kind w's full_search() on the CPU, nested in AltW
  Count
};

// C7 (exact speedups): CELV2_PROFILE, CELV2_RD_TIMES and CELV2_RD_STATS, read once before main(), as plain flags, so
// the scopes below cost a load and a branch inline when off (they ran out of line, a call and a guard each).
// --profile N turns them on too (set_profile(), from main() before any pool or engine starts).
extern bool g_profiling, g_rd_times, g_rd_stats;
inline bool profiling() { return g_profiling; }  // CELV2_PROFILE set, or --profile 1 and up
// --profile: 1 the stages (CELV2_PROFILE), 3 the RD pass's parts and counts too (CELV2_RD_TIMES, CELV2_RD_STATS); 2's
// GPU times are the Vulkan context's. Only turns flags on (the environment's stay).
void set_profile(int level);
// --profile's summary at the end, between "celv2: profile begin" and "celv2: profile end": the run's wall and process
// CPU, CPU by stage, GPU busy by kernel group (gpu: the kernels' summed ms, empty when not timed), the frame wall's top
// part.
struct GpuTime {
  std::string device, kernel;
  double ms = 0;
};
// cpu: the process CPU and each stage's own seconds (by Stage), taken once where the encode ends: taken at exit they
// also counted the detailed lines' own timing loops and the teardown.
struct CpuTotals {
  double process = 0;
  std::vector<double> stage_secs;
};
CpuTotals cpu_totals();
// cpu_only: --device cpu (no GPU to measure).
void print_summary(FILE* out, double wall_s, int frames, const CpuTotals& cpu, const std::vector<GpuTime>& gpu,
                   bool cpu_only);
Stage current_stage();  // the innermost stage open on this thread

// Opens `s` on this thread until destroyed (nothing when not profiling).
class StageScope {
 public:
  explicit StageScope(Stage s) {
    if (g_profiling) open(s);
  }
  ~StageScope() {
    if (on_) close();
  }
  StageScope(const StageScope&) = delete;
  StageScope& operator=(const StageScope&) = delete;

 private:
  void open(Stage s);
  void close();
  bool on_ = false;
  Stage prev_ = Stage::None;
};

// For stages that never wait and run millions of times (quantization, transforms, chroma): timed by the
// thread's cycles like the stages (the time-stamp counter also counted the time the thread was preempted)
// and taken from the stage open on the thread. Only the outermost such scope on a thread counts.
class HotScope {
 public:
  explicit HotScope(Stage s) {
    if (g_profiling) open(s);
  }
  ~HotScope() {
    if (s_ != Stage::None) close();
  }
  HotScope(const HotScope&) = delete;
  HotScope& operator=(const HotScope&) = delete;

 private:
  void open(Stage s);
  void close();
  Stage s_ = Stage::None;
  uint64_t t0_ = 0;
};

// Adds the CPU cycles other threads (AVM's filter workers) spent since `before` (as from
// thread_cycles()) to a stage.
uint64_t thread_cycles(void* thread_handle);
void add_cycles(Stage s, uint64_t cycles);

// The decision engine's wall times for one launch (the Vulkan wait spec's V0): launch() itself, and
// the end of launch() to row 0 ready. Printed as means over the launches.
void add_engine_wall(double launch_ms, double to_row0_ms);

// One frame's wall times, ms (where the 48-thread fps cap sits): Pipeline::code() from its start to
// launch() done, to the RD pass done, and in all; Encoder::code() from its start to the rows coded,
// then the in-loop filters and the range coding. Printed as means.
enum class Wall : int { Begin, Launch, RdDone, Coded, Total, Gm, Rows, Filters, Entropy, Header,
  // the in-loop filters' parts (CodecState::end_frame())
  FDeblock, FPad, FCdefSearch, FCdefApply, FCcsoSearch, FCcsoApply, FLrFit, FLrApply, FLrDecide, FCopy,
  // the gaps between the chain's frames (the parallel chain spec's M1, M2; printed as totals): code_group()'s shadows
  // made, their syncs (where one was just made, apart), the chunk loop's sync_from(*other_), TPL, and with_aq() of the
  // anchor, the mids and the leaves
  ShadowNew, ShadowSync, ShadowSyncNew, OtherSync, Tpl, AnchorAq, MidAq, LeafAq, Count };
void add_wall(Wall w, double ms);

// Adds the wall time from construction to destruction to `w` (nothing when not profiling).
class WallScope {
 public:
  explicit WallScope(Wall w);
  ~WallScope();
  WallScope(const WallScope&) = delete;
  WallScope& operator=(const WallScope&) = delete;

 private:
  Wall w_;
  long long t0_ = 0;
};

// Step F0 of the frame-parallel spec (W3): CELV2_FRAME_LOG=1, or CELV2_PROFILE, prints a line per frame (Pipeline) with
// its wall times from the process start and the process's CPU seconds, to find the critical path and the idle CPUs.
bool frame_log();
double since_start_ms();
double process_cpu_s();

// The per-stage table, against the process's CPU time and the frames coded.
void print_profile(FILE* out, int frames);

// CELV2_RD_STATS=1 (the speed-first spec's step 0): repeated work in the RD pass and the coder's NEWMV search,
// and how often the 64-size intra mode the RD pass picks falls outside the SATD order's best 3 or 4. Printed
// at the end; off (the default), nothing is counted. Measurement only: it slows the encode.
enum class Count : int {
  TxCalls,           // tx_cost() calls of the RD pass (luma and chroma)
  TxRepeats,         // ... whose size and residual repeat an earlier call's in the same superblock
  TxSamples,         // samples transformed by them
  TxRepeatSamples,   // ... by the repeats
  TxWeighted,        // calls under --psy-rd / --psy-trellis (their cost reads more than the residual)
  Tx32Calls,         // 32x32 calls
  Tx32Repeats,       // ... repeating
  InterCalls,        // Pass::inter_cost() calls
  InterRepeats,      // ... with a block, references and MVs costed before in the same superblock
  NewmvBlocks,       // the coder's NEWMV searches with an RD cost
  NewmvCalls,        // their rd_cost_ calls
  NewmvRepeats,      // ... on an MV the same search costed before
  Intra64Blocks,     // the RD pass's 64-size intra blocks scoring all modes
  Intra64Miss3,      // ... whose pick is outside the SATD order's best 3
  Intra64Miss4,      // ... best 4
  RdIntraBlocks,     // the --rd-intra loop's blocks
  RdIntraMiss3,
  RdIntraMiss4,
  Alt64Sbs,          // --intra64-alt: inter frames' whole 64x64s scored for the alternative
  Alt64Added,        // ... that got it
  Trial64Taken,      // TileCoder::trial_64()'s 64x64s that coded an alternative
  B128Sbs,           // --block128: 128 superblocks wholly inside the frame, scored for the 128 intra block
  B128Offered,       // ... offered it (TileCoder::trial_128())
  B128Taken,         // ... coded with it
  AltOffered,        // --alt and --intra64-alt: per kind (kAltKinds' order), the 64x64s given its alternative ...
  AltTaken = AltOffered + 7,  // ... and those coded with it
  // The RD work design's step 0a / 0e (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md): per tree (kTrees' order),
  // TreeCount::N counts each; then the per-superblock trial tables' records and bytes (R's record sizes).
  Tree = AltTaken + 7,
  RecInter = Tree + 7 * 10,  // rd_pass_sb()'s table at its end, inter frames: records, bytes (summed over superblocks)
  BytesInter,
  RecIntra,                 // ... key frames
  BytesIntra,
  BytesMax,                 // ... the largest superblock's bytes
  PRec,                     // rd_pass_alt()'s own misses: records, bytes
  PBytes,
  T64Sbs,                   // TileCoder::trial_64()'s 64x64s that code options
  T64Options,               // ... the options coded
  KeepSbs,                  // R2: superblocks given p's table (SbDecision::keep) ...
  KeepNone,                 // ... and not, CELV2_TRIAL_KEEP_MB full
  KeepBytes,                // ... the tables' bytes, summed
  KeepMax,                  // ... the largest table
  KeepPeak,                 // ... the most bytes alive at once (process-wide)
  PKept,                    // rd_pass_alt() runs with a table ...
  PNoKeep,                  // ... and without
  PKeepHits,                // ... its trials taken from the table
  BoundUv,                  // T36 (CELV2_BOUND): inter trials' chroma computed (a trial each) ...
  BoundSkip,                // ... and skipped, the luma alone losing
  BoundRedo,                // ... skipped records another tree needed whole (their chroma computed then, in BoundUv)
  I0Uv,                     // I0 (CELV2_I0): inter frames' intra trials' chroma computed ...
  I0Skip,                   // ... and skipped, the luma and side bits alone losing to the inter and intra best
  PredRdCalls,              // U1: the coder's pred_rd() queries (TileCoder::pred_rd_memo()) ...
  PredRdHits,               // ... answered by the block's memo
  Count
};
// Step 0a's trees: m the main tree (inter frames), k the main tree (key frames), then --alt w, q, l (both weights), p
// and --intra64-alt's i.
constexpr char kTrees[] = "mkwqlpi";
enum class TreeCount : int {
  Runs,        // the tree's square() runs
  Intra,       // intra_cost() calls (trials)
  Inter,       // inter_cost() calls
  IntraMain,   // ... whose key (block, mode or the 5 decision fields) the main tree's trials hold
  InterMain,
  IntraSeen,   // ... whose key a trial of this superblock held before it (R's table with the misses added)
  InterSeen,
  Chroma,      // chroma residual_cost() calls (a plane each)
  Records,     // new keys: R's records this tree adds to the superblock's table
  Bytes,       // ... their bytes
  N
};
static_assert(static_cast<int>(TreeCount::N) == 10, "Count::RecInter's stride");
void count_tree(char tree, TreeCount f, uint64_t n = 1);
void count_max(Count c, uint64_t v);
// The alternative trees' kinds (SbDecision::Alt::kind; docs/superpowers/specs/2026-11-16-alt-trees-design.md): i is
// --intra64-alt's, the rest --alt's.
constexpr char kAltKinds[] = "ircwqpl";
inline bool rd_stats() { return g_rd_stats; }
void count(Count c, uint64_t n = 1);
void print_rd_stats(FILE* out);

// CELV2_RD_TIMES=1 (the speed-first spec's step 3): time-stamp ticks of the RD pass's parts, each inclusive (a part
// inside another counts in both), printed at the end as ms a frame. Off, nothing is timed.
enum class RdPart : int {
  Sb,          // rd_pass_sb(), all of it
  InterCost,   // Pass::inter_cost()
  InterPred,   //   its predict() calls
  InterRes,    //   its residual loops
  IntraCost,   // Pass::intra_cost()
  IntraPred,   //   its predictions and residuals
  PsyOf,       // psy_of() and trellis_of()
  TxCost,      // tx_cost(): the memo's lookup and what it calls
  TxHash,      //   the residual's hash and the lookup
  TxUncached,  //   tx_cost_uncached()
  Fdct,        //     its fwd_dct()
  Quant,       //     its quantize()
  Sums,        //     its error and bit sums
  Dropped,     //     its dropped_cost()
  TcqPrep,     // tcq_levels(), any caller: tcq_prep() and the fills
  TcqViterbi,  //   the Viterbi pass
  TcqBack,     //   the backtrack and the dequantization
  SplitChroma, // Pass::split_chroma() (exact-speedups step 0)
  UvRec,       // Pass::uv_rec(): an intra block's chroma candidates
  CflFit,      //   its CfL fit (luma average, alphas, CfL's prediction)
  Block,       // Pass::block(), all of it (less inter_cost / intra_cost: its scans and side prices)
  Count
};
inline bool rd_times() { return g_rd_times; }
class RdTimer {
 public:
  explicit RdTimer(RdPart p) {
    if (g_rd_times) open(p);
  }
  ~RdTimer() {
    if (p_ >= 0) close();
  }
  RdTimer(const RdTimer&) = delete;
  RdTimer& operator=(const RdTimer&) = delete;

 private:
  void open(RdPart p);
  void close();
  int p_ = -1;
  uint64_t t0_ = 0;
};
void print_rd_times(FILE* out, int frames);

}  // namespace celv2

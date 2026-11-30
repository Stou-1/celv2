// Boundary type between the GPU decision engine and the CPU encoder (no Vulkan or AVM dependency).
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef CELV2_ORACLE
struct OracleBlock;  // tools/oracle/oracle_format.h
namespace celv2::oracle {
struct Sb;
}
#endif

struct TrialKeep;  // core/rd_pass.cpp

enum class Part : uint8_t { None, Horz, Vert, Split };
// The AV2 luma intra modes celv2 decides (angle delta 0); the first four keep their old values.
enum class IntraMode : uint8_t { DC, V, H, Smooth, SmoothV, SmoothH, Paeth, D45, D67, D113, D135, D157, D203 };
constexpr int kIntraModes = 13;

struct BlockDecision {
  uint8_t w4 = 0, h4 = 0;  // block size in 4-pixel units
  bool inter = false;
  IntraMode intra = IntraMode::DC;
  int16_t mv_row = 0, mv_col = 0;  // 1/8 pel
  uint8_t ref = 0;                  // inter: reference index, 0 = the previous frame, 1 = the one before...
  // Compound (two-reference average) when ref2 != kSingleRef: the second reference and its MV.
  static constexpr uint8_t kSingleRef = 255;
  uint8_t ref2 = kSingleRef;
  int16_t mv2_row = 0, mv2_col = 0;
#ifdef CELV2_ORACLE
  const OracleBlock* imp = nullptr;  // L2: avmenc's block, coded as it chose it
  bool piece = false;                // a 128 block's 64x64 after its first
#endif
};

// An engine's best choices for one candidate block of a 64x64 superblock, both kinds, with their
// costs (SATD * 256 plus lambda-weighted bits; INT64_MAX where there is none: no reference, or an
// intra block above 32x32).
struct BlockCandidates {
  int64_t inter_cost = INT64_MAX, intra_cost = INT64_MAX;
  BlockDecision inter;  // the best inter choice (w4 / h4 the block's)
  IntraMode intra = IntraMode::DC;
  // Each reference's best single-reference MV (1/8 pel, as BlockDecision's) and its cost / 256
  // (saturated; UINT32_MAX where the reference has none: every MV repeated, or no such reference).
  static constexpr int kRefs = 7;  // AV2's INTER_REFS_PER_FRAME
  uint32_t ref_cost[kRefs] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
  int16_t ref_mv_col[kRefs] = {}, ref_mv_row[kRefs] = {};
};

// G1 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 4): the GPU's raw costs of an RD trial, the parts
// of R1's record that do not read lam (shaders/rd.slang's Rec, Parts, Uv). A Cost is (d, bits); flag 0: valid, else the
// CPU computes the trial.
struct RdRec {     // a trial: luma's largest transform; chroma U, V (inter: its prediction; intra: the luma direction's)
  int64_t d[3];
  int32_t bits[3], flag;
};
struct RdParts {   // a 64-wide or -high block's trial: its 32x32 parts summed
  int64_t d;
  int32_t bits, flag;
};
struct RdUv {      // an intra block's chroma: DC U, DC V, CfL U, CfL V; CfL's alphas (both 0: no CfL)
  int64_t d[4];
  int32_t bits[4], alpha[2], flag, pad;
};
static_assert(sizeof(RdRec) == 40 && sizeof(RdParts) == 16 && sizeof(RdUv) == 64);

// G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): an alt kind's new trial as the GPU scored it
// (shaders/rd.slang's XRec): RdRec's fields, its key (block | (intra mode + 1) << 9 | reference << 13; mode -1: inter,
// a single reference) and MV (col | row << 16, 1/8 pel), a 64-size block's parts (pflag 0: valid).
struct RdXRec {
  int64_t d[3];
  int32_t bits[3], flag;
  int32_t key, mv;
  int64_t pd;
  int32_t pbits, pflag;
};
static_assert(sizeof(RdXRec) == 64);
// A superblock's records of one kind: n of them, and kind i's blocks 0-4 chroma (null: none).
struct RdXSet {
  const RdXRec* recs = nullptr;
  int n = 0;
  const RdUv* uv = nullptr;
};
// Where an RD-pass worker gets them (vk_engine.cpp): kind 'q', 'w' or 'i' of frame superblock sb, waited for; false
// where the CPU scores them (not on the GPU, or taken by this call: the yielding share's rule).
class RdXSource {
 public:
  virtual bool take(char kind, int sb, RdXSet& out) = 0;

 protected:
  ~RdXSource() = default;
};
// Part d (CELV2_RD_SHARE=head, docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 5): the main tree's
// GPU records of frame superblock sb, set in d (SbDecision::rd_counts and the rest), waited for; d left without them
// where the CPU scores the superblock (its row taken by this call or another worker before the GPU started it).
struct SbDecision;
class RdMainSource {
 public:
  virtual void take(int sb, SbDecision& d) = 0;

 protected:
  ~RdMainSource() = default;
};

// The CPU encoder legalizes the tree: where AV2 forces or forbids a partition (frame edges),
// it substitutes the normative one and reuses the nearest block decision for missing leaves.
struct SbDecision {
  std::vector<Part> tree;             // preorder; SPLIT has 4 children, HORZ/VERT 2
  std::vector<BlockDecision> blocks;  // leaves in coding order
  // Every candidate block's choices (gpu/sb_blocks.h order, kSbBlocks), for the CPU RD pass; empty
  // where the decision does not come from an engine.
  std::vector<BlockCandidates> cands;
  // CELV2_WIDE W3, --intra64-alt and --alt: other trees and blocks of the RD pass, trial-coded against tree / blocks.
  struct Alt {
    std::vector<Part> tree;
    std::vector<BlockDecision> blocks;
    char kind = 0;  // its kind (core/profile.h's kAltKinds), for the counts; 0: CELV2_WIDE W3's
  };
  std::vector<Alt> alts;
  // T3t's gates (CELV2_T3; core/rd_pass.cpp's t3_skip()): the alt kinds not offered at this 64x64, a bit each.
  static constexpr uint8_t kT3Q = 1, kT3W = 2, kT3P = 4, kT3I = 8;
  uint8_t t3_skip = 0;
  // --block128: the RD pass's J of tree / blocks, each intra mode's J as one 64x64 from source edges without its mode's
  // bits (kIntraModes; empty: not scored, the superblock past the frame's edge or --block128 off), and its lambda.
  int64_t j = 0, lam = 0;
  std::vector<int64_t> i64_j;
  // CELV2_WIDE W2: per block and reference the full search's MV (col, row; 1/8 pel), kNoMv for none.
  static constexpr int16_t kNoMv = INT16_MIN;
  std::vector<int16_t> wide_mv;
  // --alt w on the GPU (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md): kind w's full search as
  // full_search() writes it (kSbBlocks x BlockCandidates::kRefs x 2, 1/8 pel, kNoMv for none), from the engine's host
  // buffer; null: the CPU searches.
  const int16_t* w_mv = nullptr;
  // C17 step 2d, G1: the GPU's raw costs of the RD pass's trials, each block's in block()'s call order: block b's
  // trial k is rd_recs[rd_first[b] + k] (at rd_cap or past it: none, the CPU computes it); a 64-size block's (b < 5)
  // parts rd_parts[b * rd_stride + k]; an intra block's chroma rd_uv[b] (null: no chroma on the GPU). rd_counts: each
  // block's count of trials; null: the CPU scores them all.
  static constexpr int kRdSlots = 29;  // 13 intra + 16 inter (its own, the pool's 9, 6 pairs)
  const uint8_t* rd_counts = nullptr;
  const int32_t* rd_first = nullptr;
  const RdRec* rd_recs = nullptr;
  const RdParts* rd_parts = nullptr;
  const RdUv* rd_uv = nullptr;
  int rd_cap = 0;
  int rd_stride = kRdSlots;  // slots a block (the frame's: 13, 17 or 29)
  // CELV2_RD_VERIFY: the GPU's trials, 4 ints a slot (mode or -1; ref | ref2 << 8; the MV, the second MV: col | row
  // << 16, 1/8 pel), checked against block()'s calls with each record against the CPU's own; null: not checked.
  const int32_t* rd_trials = nullptr;
  // G2: the alt kinds' new trials the GPU scores (rd_pass.cpp's seed_gpu()), this superblock's index (raster order) in
  // them; null: none.
  RdXSource* rd_x = nullptr;
  int rd_xi = 0;
  // Part d: where the main tree's records come from (null: rd_counts as collect() set them).
  RdMainSource* rd_m = nullptr;
  // CELV2_RD_STATS (the RD work design's step 0a): rd_pass_sb()'s trial keys, each with the tree that first tried it
  // (core/profile.h's kTrees), for rd_pass_alt()'s counts; null otherwise.
  std::shared_ptr<const std::unordered_map<uint64_t, char>> stats_keys;
  // R2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md): the main tree's trial costs for --alt p's run in the
  // coder (rd_pass_alt()); freed when TileCoder::trial_64() is done with the superblock; null: none (p computes them).
  std::shared_ptr<const TrialKeep> keep;
#ifdef CELV2_ORACLE
  const celv2::oracle::Sb* forced = nullptr;  // L1: the tree the RD pass keeps
#endif
};

struct RdAltContext;  // core/rd_pass.h

struct DecisionMap {
  int sb_size = 0;
  int sb_cols = 0, sb_rows = 0;
  std::vector<SbDecision> sbs;  // raster order
  // --alt p (docs/superpowers/specs/2026-11-16-priced-tree-in-coder-design.md): the pass's context for the coder's second
  // run of each inter 64x64 (TileCoder::trial_64()), which adds its tree to that superblock's alts; null: off.
  const RdAltContext* alt = nullptr;
};

// Every superblock NONE + DC intra.
DecisionMap uniform_decision(int width, int height, int sb_size);

// Hand-off from the GPU collector thread (producer) to tile threads (consumers): superblock
// rows become readable one at a time. A failure is recorded once and rethrown to every waiter.
// A row's contents are written before publish(row) and read only after wait_row(row) returns;
// the mutex orders the two.
class RowGate {
 public:
  RowGate() = default;
  RowGate(const RowGate&) = delete;
  RowGate& operator=(const RowGate&) = delete;

  void publish(int row);            // rows 0..row are ready (monotonic; smaller values ignored)
  void publish_one(int row);        // row is ready (rows may come in any order)
  void wait_row(int row) const;     // blocks until row is ready; rethrows the failure if any
  void fail(std::exception_ptr e);  // records e and wakes every waiter
  int ready_rows() const;           // number of rows published so far
  // When row 0 became ready (default-constructed until then): CELV2_PROFILE's engine wall times.
  std::chrono::steady_clock::time_point first_ready() const;

 private:
  mutable std::mutex m_;
  mutable std::condition_variable cv_;
  int ready_ = 0;
  std::vector<char> one_;  // publish_one rows
  std::exception_ptr error_;
  std::chrono::steady_clock::time_point first_ready_{};
};

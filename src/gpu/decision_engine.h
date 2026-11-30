// Common entry of the decision engines (VulkanEngine, CpuEngine). No AVM dependency.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/decision_map.h"
#include "io/y4m.h"

// C17 step 2d (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, section 4): what an engine needs to
// score the RD pass's trials of a frame on the GPU (DecisionEngine::set_rd()).
struct RdScoring {
  int share = 0;                   // superblock rows on the GPU, in eighths (CELV2_RD_SHARE)
  std::vector<uint8_t> sb_qindex;  // each superblock's qindex, raster order
  int64_t lam[256] = {};           // rdi::lam_of(qindex, bit_weight)
  double scale[13] = {};           // RdPassParams::scale of TX_4X4 .. TX_64X32
  bool rd_zero = false, intra64 = true, rd_intra = false;
  bool verify = false;             // CELV2_RD_VERIFY: the trials come back with the records
  bool uv = false;                 // G1, --rd-chroma: chroma scored too (RdPassParams::uv)
  // G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): the alt kinds whose new trials the GPU scores
  // too, among "qwi" (w only where the GPU searches it); yield: the share yields (CELV2_RD_SHARE=yield, vk_engine.cpp).
  std::string alt;
  bool yield = false;
  // Part d (CELV2_RD_SHARE=head, share 8): each main-tree row goes to whichever side starts it first (vk_engine.cpp).
  bool head = false;
};

class DecisionEngine {
 public:
  virtual ~DecisionEngine() = default;
  // The next launch's GPU scoring of the RD pass (VulkanEngine; null, the default: the CPU scores). Read by launch()
  // only, so rd may go once it returns.
  void set_rd(const RdScoring* rd) { rd_ = rd; }
  // The next launch's kind w full search on the GPU (VulkanEngine: SbDecision::w_mv; false, the default, or where the
  // engine cannot: the CPU searches). Read by launch() only.
  void set_fs(bool on) { fs_ = on; }
  // Queues (GPU) or starts (CPU) the decision of every superblock row; sizes dm. src and the
  // references may change once this returns. refs: nearest first (refs[r] is AV2 reference r, at
  // most celv2::kMaxRefs); empty: KEY frame (intra only). src_key: see prepare(). ref_keys (empty, or one per reference):
  // a reference with the key of one in an earlier launch is the same picture, so the engine may
  // reuse what it built from it (VulkanEngine: the upload, pyramid and quarter-pel phases).
  virtual void launch(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex,
                      DecisionMap& dm, const std::vector<long long>& ref_keys = {}, long long src_key = -1) = 0;
  // Starts on the next frame to be launched (with src_key key) what needs no references (the GPU:
  // its upload and intra costs), behind the work queued so far; next may change once this returns.
  // Call after a launch, before its collect. Nothing by default.
  virtual void prepare(const Frame420& next, long long key) { (void)next, (void)key; }
  // CELV2_PAR's a (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 4): makes before the first launch
  // what it would make (the GPU's RD kernels and buffers for slots a block, verify and uv as RdScoring's, 0 slots: none;
  // kind w's search where fs). Not while this engine launches. Nothing by default. The same bytes.
  virtual void warm(int slots, bool verify, bool uv, bool fs) { (void)slots, (void)verify, (void)uv, (void)fs; }
  // One reference, or none (ref == nullptr).
  void launch(const Frame420& src, const Frame420* ref, int qindex, DecisionMap& dm) {
    launch(src, ref ? std::vector<const Frame420*>{ref} : std::vector<const Frame420*>{}, qindex, dm);
  }
  // Publishes rows on gate as they complete; on failure calls gate.fail and rethrows. Returns
  // with no work pending. Must follow each launch.
  virtual void collect(DecisionMap& dm, RowGate& gate) = 0;
  // The frame's superblock rows fall into n equal runs (the tile rows), each coded by its own
  // threads: an engine may decide the runs' first rows first, then their second ones, and so on,
  // so every tile can start at once. 1 (the default): top to bottom.
  virtual void set_row_streams(int n) { (void)n; }
#ifdef CELV2_ORACLE
  // L1: the tree 64x64 superblock sb must keep (tools/oracle/oracle.h), nullptr for the RD pass's own.
  virtual const celv2::oracle::Sb* forced(size_t sb) const { (void)sb; return nullptr; }
#endif

  // A launch and its collect, for the tests.
  DecisionMap decide_inter(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex) {
    DecisionMap dm;
    RowGate gate;
    launch(src, refs, qindex, dm);
    collect(dm, gate);
    return dm;
  }
  DecisionMap decide_inter(const Frame420& src, const Frame420& prev, int qindex) {
    return decide_inter(src, std::vector<const Frame420*>{&prev}, qindex);
  }
  DecisionMap decide_intra(const Frame420& src, int qindex) { return decide_inter(src, std::vector<const Frame420*>{}, qindex); }

 protected:
  const RdScoring* rd_ = nullptr;
  bool fs_ = false;
};


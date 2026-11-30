// The CPU RD pass over a decision engine's candidates (docs/design/2026-10-28-cpu-rd-pass.md):
// every candidate block of a 64x64 superblock is re-scored with the encoder's luma estimate - the
// prediction, the DCT at its largest transform (or 32x32 parts of a 64-point one) quantized as the
// coder does, its squared error in steps plus a weight per bit of its levels and of rough mode,
// block and partition bits - and the partition is picked bottom-up.
// Superblocks are independent here, so callers run them on any number of threads.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "core/intrabc_index.h"
#include "core/perceptual_aq.h"
#include "gpu/decision_map.h"
#include "gpu/intra_common.h"
#include "core/mv_stack.h"
#include "io/y4m.h"

extern "C" {
#include "av2/common/enums.h"
}

// Side-information prices from the frame's starting CDFs, each symbol's bits averaged over its contexts, in 1/512
// bit (Encoder::side_costs(); docs/superpowers/specs/2026-11-12-sideinfo-cost-design.md).
struct SideCosts {
  // Squares 64, 32, 16, 8 (level 0-3): NONE, HORZ, VERT, SPLIT; their 2:1 halves (dir 0: of HORZ, 1: of VERT):
  // NONE, into their two squares. Not coded: 0; not allowed: a large price.
  int part_sq[4][4] = {}, part_half[4][2][2] = {};
  int inter_block = 0;  // an inter block's flags (skip_mode 0, is_inter 1, skip_txfm 0)
  int skip_txfm = 0;    // skip_txfm 0 alone: an 8x4 / 4x8 block's only flag (no skip_mode, is_inter or comp flag)
  int single = 0, compound = 0;  // the comp flag (0 / 1), where coded
  int ref[8] = {};      // a single reference's index
  int nearmv = 0, newmv = 0, new_new = 0;  // the mode with its first DRL bit: NEARMV, NEWMV, NEW_NEWMV
  // X_UV part 3, an intra block's chroma: uv_mode[ctx][i] the chroma mode list's index i (ctx 1: the luma mode is
  // directional) with the CfL flag 0; cfl_head the CfL flag 1, the MHCCP switch 0 and CFL_EXPLICIT; then cfl_sign[js]
  // and cfl_alpha[context][|alpha| - 1].
  int uv_mode[2][UV_INTRA_MODES - 1] = {}, cfl_head = 0, cfl_sign[CFL_JOINT_SIGNS] = {};
  int cfl_alpha[CFL_ALPHA_CONTEXTS][CFL_ALPHABET_SIZE] = {};
};

struct RdPassParams {
  int qindex = 0;
  bool tcq = false;
  int plane = 0;  // 1: chroma's costs by quantize() (22e, X_UVPLAIN=1, rd_pass_sb()'s copy with tcq off)
  double scale[TX_SIZES_ALL] = {};  // fwd_dct()'s scale per luma transform (Encoder::luma_scale())
  // Weight of a bit in squared quantizer steps, and the side information every coded block
  // carries (mode, MV, flags). On 30 frames of live action / anime (q100-190): 0.2 and 10 bits
  // gave +2.3 / -5.1% BD-rate, 0.1 -0.8 / -11.3%, 0.05 -5.5 / -14.8%, 0.03 -8.3 / -15.7%, 0.02 -8.3
  // / -15.0%; at 0.02-0.03, 10 to 20 bits within 1.3%. 0 bits at 0.05: +1.4 / -8.1%.
  double bit_weight = 0.025;
  double block_bits = 12;
  // Every intra mode on each intra block, not only the engine's best (--rd-intra; 120 frames 1080p
  // q100-190: -0.18% BD-rate on average, about 60% slower).
  bool all_intra_modes = false;
  // Intra frames also try 64x64, 64x32 and 32x64 intra blocks, every mode scored here (the engines
  // give no intra candidate above kMaxBlockSize).
  bool intra64 = true;
  // --intra64-inter (docs/superpowers/specs/2026-11-16-intra-in-inter-design.md, part 1): inter frames also score those
  // intra blocks, intra64_bits in place of kIntraInInterBits and the x1.1 scale only where intra64_scale.
  bool intra64_inter = false;
  int intra64_bits = 32;
  bool intra64_scale = true;
  // --intra64-alt M (part 2): in an inter frame the best 64-size intra choice, priced without the charge or the scale,
  // becomes an alternative of the 64x64 (SbDecision::alts, coded for real by the coder) where its J is at most M times
  // the chosen tree's. 0: off.
  double intra64_alt = 0;
  // --block128: each 64x64 wholly inside the frame keeps its tree's J and each mode's J as one 64x64 intra block
  // (SbDecision::j, i64_j), for TileCoder::trial_128()'s offer.
  bool block128 = false;
  // --psy-rd: the strength, the frame's importance map (null: off) and the rule (core/psy.h).
  double psy = 0;
  const celv2::AqMap* map = nullptr;
  bool psy_lines = false;
  double trellis = 0;  // --psy-trellis: the strength (the same map and rule)
  // --screen, on this frame: blocks of 2-8 source values (8x8 to 64x64) also try a palette, which
  // leaves no residual; it wins as an intra DC decision, where the coder's palette search runs.
  bool screen = false;
  // With screen: exact repeats of a block already coded in its window try a copy, also as an intra
  // DC decision, where the coder's IntraBC search runs.
  const celv2::IntrabcIndex* ibc = nullptr;
  // Side information priced from the frame's CDFs (Encoder::side_costs(); nullptr, or X_SIDE=0: the constants).
  const SideCosts* side = nullptr;
  // CELV2_WIDE (core/wide.h): W1, W2, W4, W6.
  bool per_ref = false, full_search = false, chroma = false, all_pairs = false;
  // --alt (docs/superpowers/specs/2026-11-16-alt-trees-design.md): in inter frames the pass decides the 64x64 again for
  // each kind (rcwqpl), on the CPU, and a tree that differs from the first and from the ones before becomes an
  // alternative (SbDecision::alts). Empty: off. alt_weights: kind l's (bit weight, block bits), X_ALTS's.
  std::string alt_kinds;
  std::vector<std::pair<double, double>> alt_weights;
  bool subpel = false;  // kind q: each single trial's MV also a quarter pel away on either axis or both
  // The MV price (core/mv_stack.h): single-reference trials' MVs priced against these stacks (null: today's side
  // bits); stack_trials: S_r[0], S_r[1] of each reference with an engine candidate also tried. Kind p's second run.
  const celv2::mvs::Grid* mvs = nullptr;
  bool stack_trials = false;
#ifdef CELV2_MVS_GATE
  const celv2::mvs::Grid* alt_mvs = nullptr;  // kind p's file form: X_MVS_IN's stacks (the first run then unpriced)
#endif
  // --rd-chroma (docs/superpowers/specs/2026-11-16-chroma-in-decisions-design.md): chroma in the decisions, the
  // coder's way (chroma is on with it); the CPU scores every trial. --alt's runs take it as the first run does.
  bool uv = false;
  // With uv: chroma distortion times uv_d (X_UVD), chroma bits at uv_bit_weight (X_UVRDW; 0, the default: the run's
  // own bit_weight, luma's; the coder's plain quantizer weighs chroma bits at core/quant.h's g_uv_bit_weight).
  double uv_d = 0.5, uv_bit_weight = 0;
};

// Re-picks the tree and blocks of the 64x64 superblock whose top left is (sb_x, sb_y) from
// sb.cands, predicting inter blocks from refs (the engine's references, in its order). A superblock
// without candidates is left as it is.
void rd_pass_sb(const Frame420& src, const std::vector<const Frame420*>& refs, int sb_x, int sb_y,
                const RdPassParams& p, SbDecision& sb);

// --alt p in the coder (docs/superpowers/specs/2026-11-16-priced-tree-in-coder-design.md): what the pass's second run
// reads, kept by the pipeline until the frame is coded (DecisionMap::alt).
struct RdAltContext {
  const Frame420* src = nullptr;
  std::vector<const Frame420*> refs;
  RdPassParams p;          // the frame's, its qindex the frame's
  std::vector<int> sb_dq;  // FrameSpec::sb_dq, per decision superblock (empty: none)
  int sb_cols = 0;
};
// Kind p's tree for the decision superblock at (sb_x, sb_y) (pixels), priced against grid, on the calling thread (no GPU
// slots). False where the pass gives none, or a tree equal to the first or to one of sb.alts.
// j (tests): the tree's J. W1a: the 64x64's quarters run as pool tasks (CELV2_P_SPLIT=1, the default), inline in order
// (2), or as one recursion (0); the same tree either way. g_p_split (tests; -1, the default: the environment) overrides.
bool rd_pass_alt(const RdAltContext& ctx, int sb_x, int sb_y, const SbDecision& sb, const celv2::mvs::Grid& grid,
                 SbDecision::Alt& out, int64_t* j = nullptr);
extern int g_p_split;
int p_split();
// T36 (exact speedup): an inter trial's chroma skipped where its luma alone already loses to the block's best so far
// (CELV2_BOUND=0 computes it); the same choices and bytes. g_bound (tests; -1, the default: the environment) overrides.
extern int g_bound;
bool bound_on();
// I0 (exact speedup, T3 spec): in an inter frame's block the inter trials are scored before the intra ones, and an
// intra trial's chroma is skipped where its luma and side bits alone cannot win or tie-win; the same choices and
// bytes. CELV2_I0=0 computes it as before (the default: on); g_i0 (tests; -1, the default: the environment) overrides.
extern int g_i0;
bool i0_on();

// What a 64-point transform of res leaves out, in squared coefficients (0 below 64), from fwd_dct()'s coeff: the RD
// pass's own, for the tests (tools/c17).
int64_t rd_dropped_energy(const int16_t* res, int stride, TX_SIZE t, double scale, const int32_t* coeff);

// C17 step 2c (tests): one luma scoring call of the pass, the block at (x, y) of the frame, w x h; intra mode `mode`,
// or -1: inter, from d's references and MVs.
struct RdTrial {
  int x = 0, y = 0, w = 0, h = 0, mode = -1;
  BlockDecision d;
};
// While set, rd_pass_sb() appends each inter_cost() / intra_cost() call here (tests only, one thread; null, the
// default: nothing is recorded).
extern std::vector<RdTrial>* g_rd_trials;
// R1, trial reuse across the trees (tests): 0 off, 1 on, 2 on with every hit checked; -1 (the default):
// CELV2_TRIAL_REUSE (0: off; else on) and CELV2_TRIAL_VERIFY (1: checked).
extern int g_trial_reuse;
uint64_t rd_trial_hits();  // the calling thread's trials taken from the table so far
// C1 (tests): an intra block's chroma DC and CfL once per block and pass: 0 off, 1 on, 2 on with every hit checked;
// -1 (the default): CELV2_UV_BLOCK (0 off, 2 checked, else on).
extern int g_uv_block;
uint64_t rd_uv_hits();  // the calling thread's intra chroma trials that took DC and CfL from their block's first
// R2: the calling thread's p trials (rd_pass_alt()) taken from SbDecision::keep so far (also in rd_trial_hits()).
// rd_pass_sb() keeps it where --alt has p; CELV2_TRIAL_KEEP_MB (default 256) bounds the bytes alive, process-wide.
uint64_t rd_keep_hits();
// The residual the pass scores for t, src - its prediction (w x h, stride w): predict(), average_into() and
// block_residual() as inter_cost(), intra_pred_block() as intra_cost(). refs as rd_pass_sb()'s.
void rd_trial_residual(const Frame420& src, const std::vector<const Frame420*>& refs, const RdTrial& t, int16_t* res);

// The pass's own prediction and search, for the tests (test_full_search). predict(): subpel_px() of every sample of
// the w x h block at (x, y) of r moved by (qx, qy) quarter pels, into pred (stride w). predict_chroma(): a chroma
// block as the coder predicts it (MV in luma eighths, EIGHTTAP_REGULAR at 16 phases). full_search(): CELV2_WIDE W2's
// MVs per block and reference into out (kNoMv for none); full_search_old(): the same as it was at 80b22ce.
void predict(const celv2::Plane& r, int x, int y, int w, int h, int qx, int qy, uint8_t* pred);
void predict_ref(const celv2::Plane& r, int x, int y, int w, int h, int qx, int qy, uint8_t* pred);  // C4: the scalar/int32 form, for the test
void predict_chroma(const celv2::Plane& r, int x, int y, int w, int h, int mvx, int mvy, uint8_t* pred);
void full_search(const celv2::Plane& s, const std::vector<celv2::Plane>& refs, int sb_x, int sb_y,
                 const std::vector<BlockCandidates>& cands, std::vector<int16_t>& out);
void full_search_old(const celv2::Plane& s, const std::vector<celv2::Plane>& refs, int sb_x, int sb_y,
                     const std::vector<BlockCandidates>& cands, std::vector<int16_t>& out);

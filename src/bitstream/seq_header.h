// Sequence header for celv2's minimal AV2 tool set (spec section 2: almost every tool declared off).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

extern "C" {
#include "av2/common/av2_common_int.h"
}

struct SeqConfig {
  int width, height;    // visible size
  int fps_num, fps_den;
  int qindex;           // 1..255 (0 would switch AV2 into lossless coding)
  // log2 of the tile columns/rows asked for (uniform spacing, clamped up to the level minimum),
  // and the CPU threads that code tiles in parallel (0 = one per tile).
  int tile_cols_log2 = 0, tile_rows_log2 = 0;
  int threads = 0;
  // Past frames kept as inter references (1..7). On anime clips 4 gave -8.6% bits at equal PSNR
  // against 1 for 8% of the 1080p speed; 7 gave another -1.9% for another 6%.
  int refs = 4;
  // The sequence's reference slots, 8 or 16 (C4(B), --ref-slots; acts with refs 7 only). With 16, AV2's largest, 15
  // take turns, so a 16-frame mini-GOP holds its whole pyramid (7 mids) with the anchors before it; AV2 still ranks at
  // most 7 of them for a frame. Else 8 slots, refs of them taking turns. The library's default stays 8.
  int ref_slots = 8;
  // The reference slots taking turns (CodecState::begin_frame()), the newest shown frame in the slot above them.
  int turns() const { return ref_slots == 16 && refs == 7 ? 15 : refs; }
  bool deblock = true;  // AVM's deblocking filter on all planes
  // Deblocking strength offset on every plane, in steps of 8 qindex (-16..15; + filters more).
  int deblock_delta = 0;
  // Per frame, the deblocking offset in {-4, -2, 0, 2, 4} of the lowest squared error (--preset max).
  bool deblock_search = false;
  bool cdef = true;  // CDEF after deblocking, up to 8 strength pairs a frame, one picked per 64x64 unit
  // Cross-component sample offset after CDEF: offsets by deblocked luma band and edge class, on or off
  // per unit and plane (every unit on when first measured: 33 frames 1080p q100-190: anime B Y -2.04%, U -4.03%, V -2.47%; live action
  // Y -0.78%, U -2.05%, V -0.96% BD-rate).
  bool ccso = true;
  // Multiple intra reference lines, chosen as the coder searches the luma mode (33 frames 1080p
  // q100-190: anime B Y -0.31%, live action Y -0.05%, chroma -0.3 to -2.3% BD-rate).
  bool mrls = true;
  // Adaptive MVD: NEWMV differences from a short set of values, cheaply coded, chosen by the RD
  // cost (33 frames 1080p q100-190: anime B Y -0.11%, U -0.42%, V -0.42%; live action
  // Y -0.26%, U -0.53%, V -0.67% BD-rate).
  bool amvd = true;
  // Temporal MVs (enable_ref_frame_mvs), off: 33 frames 1080p q100-190, anime A Y -3.8% but live
  // action +0.6%, anime D +2.2%, the rest within 0.5%.
  bool tmv = false;
  // A coarser MV precision (1, 4, 8 pel) per NEWMV block, chosen by RD cost (enable_flex_mvres):
  // 33 frames 1080p q100-190, Y -0.1 to -1.5% on all five sources, the same speed.
  bool flex_mv = true;
  bool tcq = true;   // trellis coded quantization of luma
  // Intra secondary transform on luma (intra and inter blocks), chosen per transform block by RD cost
  // (33 frames 1080p q100-190: anime B demo -0.27%, live action -0.27%, anime A -1.70% BD-rate, same speed).
  bool ist = true;
  // Loop restoration on luma after CDEF and CCSO (CodecState::restore()): each 128x128 unit off,
  // pixel-classified Wiener (PC_WIENER) or a Wiener filter fitted per pixel class (WIENER_NONSEP).
  // PC_WIENER alone when first measured: 33 frames 1080p q100-190, BD-rate Y /
  // YUV 6:1:1: anime B demo -0.58 / -0.44%, live action -2.00 / -1.63%, anime A -0.69 / -0.36%, 0.91x the speed.
  bool lr = true;
  // With lr: chroma loop restoration, the nonseparable Wiener filter (WIENER_NONSEP, from the chroma
  // and the luma) by least squares, in units of 64, 128 or 256: each unit off, the frame's filter or its
  // own taps coded against the unit bank, the plane without restoration on frames where it does not
  // pay. The frame filter alone when first measured: 33 frames 1080p q100-190, BD-rate
  // Y / YUV 6:1:1: anime B demo -0.06 / -0.70%, live action -0.17 / -0.85%, anime A -0.11 / -1.71%,
  // anime C -0.01 / -0.52%.
  bool lr_uv = true;
  // Chroma from luma with the derived scaling factors (CFL_DERIVED_ALPHA), searched with the chroma
  // modes. On with --tune animation (33 frames 1080p q100-190, BD-rate Y / YUV 6:1:1: anime A -4.82 /
  // -6.42%, anime B demo +0.04 / 0.00%, anime C 0.00 / -0.06%); live action +0.26 / +1.22%.
  bool cfl = false;
  // Cross-chroma transform: U and V coefficients rotated together, the angle chosen per chroma
  // transform block (TileCoder::residual_code_uv()). 33 frames 1080p q100-190, BD-rate Y / YUV 6:1:1:
  // anime B demo -0.40 / -2.34%, live action -0.02 / -0.52%, anime A -1.04 / -3.31%, anime C -1.02 / -1.98%,
  // the same speed.
  bool cctx = true;
  // Multi-hypothesis cross-component prediction (CfL with a filter fitted to the neighbours, one of
  // three directions), searched with the chroma modes like CfL (x1.2 its SATD). On without CfL (33
  // frames 1080p q100-190, BD-rate Y / YUV 6:1:1: anime A -2.04 / -2.65%, anime B demo +0.09 / +0.04%, live
  // action 0.00 / +0.01%, anime C -0.04 / -0.23%); with CfL (--tune animation) anime A +0.99 / +0.92%.
  bool mhccp = true;
  // Inter-intra: a single-reference block's prediction blended with a smooth intra prediction
  // (DC / V / H / SMOOTH), chosen per block by its luma RD cost (BlockWriter::inter_block_mode_info()).
  // Off: 33 frames 1080p q100-190, BD-rate Y anime B demo +0.05%, live action +0.12%, anime A +0.38%,
  // anime C +0.32% (docs/design/tried-not-kept.md).
  bool interintra = false;
  // --warp: WARP_NEWMV blocks coding a rotation / zoom model (WARP_DELTA), fitted to the decision
  // engine's 8x8 MVs (BlockWriter::choose_warp()).
  bool warp = false;
  // --opfl / --refinemv: optical flow and DMVR on NEW_NEWMV / JOINT_NEWMV, chosen per block by its luma RD cost
  // (BlockWriter::inter_block_mode_info(); docs/superpowers/specs/2026-11-27-opfl-refinemv-design.md).
  bool opfl = false;
  bool refinemv = false;
  // --near-opfl (unit c1b, cell C; plan 65271e6): decided blocks offered NEAR_NEARMV_OPTFLOW, with no residual and on NEW
  // compound blocks with theirs, and NEW compound blocks coded in both use_optflow forms (TileCoder::code_block()). 3: on.
  // The test switch X_C1B overrides it.
  int c1b = 0;
  bool intra_tx_part = true;  // intra blocks may split their luma transform (TileCoder::choose_intra_tx_partition)
  bool cfl_rd = false;  // --cfl-rd: CfL / MHCCP estimated from the block's reconstructed luma (TileCoder::recon_luma_for_cfl)
  bool compound = true;  // inter frames with 2+ references may average two (REFERENCE_MODE_SELECT)
  // The CPU RD pass re-picks the decision engine's partitions and modes from its candidates
  // (core/rd_pass.h; 120 frames 1080p q100-190: anime B -16.0 / -11.1%, anime C -14.1%,
  // anime D -13.4%, live action -10.0%, anime A -9.0% BD-rate, and another 0.6-2.1% with the
  // MVs of related blocks tried; anime A q130 10.2 -> 7.7 fps).
  bool rd_pass = true;
  bool rd_intra = false;  // RdPassParams::all_intra_modes
  bool intra64 = true;    // RdPassParams::intra64
  bool intra64_inter = false;  // RdPassParams::intra64_inter
  double intra64_alt = 0;      // RdPassParams::intra64_alt
  double block128 = 0;         // --block128: TileCoder::trial_128()'s margin (0: off)
  std::string alt;             // --alt: RdPassParams::alt_kinds
  bool rd_chroma = false;      // --rd-chroma: RdPassParams::uv
  int skip_txfm = 0;           // --skip-txfm: inter blocks may code no residual (TileCoder::code_block()); 3: not with chroma coded
  int cdef_skip = 0;           // --cdef-skip: CDEF on skip_txfm blocks too, 1 always on, 2 chosen per frame (enable_cdef_on_skip_txfm)
  int interp_filter = 0;       // --interp-filter: inter frames' filter, 0 EIGHTTAP_REGULAR, 1 MULTITAP_SHARP, 2 by frame
  double psy_rd = 0;      // --psy-rd strength (core/psy.h; 0: off)
  double psy_trellis = 0;  // --psy-trellis strength (quantize()'s psy before the block's weight; 0: off)
  bool psy_lines = false;  // --psy-rd's line rule (--tune animation) instead of the texture rule
  bool rd_zero = false;   // --rd-zero (core/quant.h's g_rd_zero)
  double uv_bit_weight = 0.0125;  // chroma's plain-quantizer bit weight (core/quant.h's g_uv_bit_weight); 0.14 by --tune animation
  bool real_trellis = false;  // --real-trellis: the coder's TCQ levels by real bits (core/real_trellis.h)
  int rd_share = -2;      // --preset fast: kRdHead, as CELV2_RD_SHARE=head (pipeline.cpp's rd_share(); the env wins); -2: the device's default
  static constexpr int kRdHead = -3;  // part d's share, as CELV2_RD_SHARE=head (share 8, each row to the side that starts it)
  std::string par = "acs";  // the parallel parts, as CELV2_PAR (pipeline.cpp's par_letters(); the env wins); on since R7's Ruling 2
  int engines = 1;        // decision engines the run may hold at once, sharing the GPU (vk_phase_layout())
  // --screen: 0 off (the sequence header as before), 1 the screen content tools (palette) on every
  // frame, 2 (auto) per frame by FrameSpec::screen.
  int screen = 0;
  // 8 or 10. qindex keeps the 8-bit scale: at 10 bits the frames code qindex + 48 (AV2 shares one
  // quantizer table, and 24 qindex double the step), so a qindex gives about the same quality.
  int bit_depth = 8;
  void validate() const;  // throws std::invalid_argument
  // The qindex coded for qindex q (8-bit scale).
  int coded_qindex(int q) const { return q + 24 * (bit_depth - 8); }
  int qindex_8bit(int coded) const { return coded - 24 * (bit_depth - 8); }
  // Sent with every keyframe when set: the colour description (content_interpretation_obu(); 0
  // sends none), and HDR static metadata (empty: none), the mastering display (24 bytes: R, G, B
  // and white point x / y in 0.16, max / min luminance in 24.8 / 18.14 cd/m2, big-endian) and the
  // content light level (MaxCLL, MaxFALL: 2 bytes each).
  int colour = 0;
  bool full_range = false;
  // film_grain_params_present (--grain): shown frames carry their grain (a model OBU and a seed).
  bool film_grain = false;
  std::vector<uint8_t> mdcv, cll;
};

// The smallest AV2 level from 6.0 up whose maximum picture size, width, height and display rate
// fit the sequence, else SEQ_LEVEL_MAX (no level constraints). The level bounds the reference
// frames a decoder accepts (8 needs the picture within the level's maximum) and the tile limits.
AV2_LEVEL choose_seq_level(int width, int height, int fps_num, int fps_den);
// Fills `seq` with exactly the values the AVM decoder derives when it parses our header.
void fill_sequence_params(const SeqConfig& c, SequenceHeader* seq);
// Sequence header OBU payload (including trailing bits), serialized from fill_sequence_params().
std::vector<uint8_t> write_sequence_header(const SeqConfig& c);

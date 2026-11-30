// write_frame_header() with every field this encoder writes at its widest: how many bytes it takes against the 256 its
// buffer once had (2026-11-26 external review, item 1), that it stays inside kFrameHeaderBytes, and that its tail comes
// back (a 256-byte buffer written past lost every byte after 256 when the vector grew).
#include <algorithm>
#include <cstdio>
#include <vector>

#include "bitstream/frame_header.h"
#include "check.h"
#include "state/codec_state.h"

extern "C" {
#include "av2/common/ccso.h"
#include "av2/common/restoration.h"
#include "avm_dsp/bitwriter_buffer.h"
}

// The most bits read_wienerns_framefilters_hdr() takes for one class's taps: each tap of the largest subset coded
// against its reference by refsubexpfin, every (reference, value) pair tried.
static int widest_class_taps(const WienernsFilterParameters* prm) {
  int bits = 0;
  for (int i = 0; i < prm->ncoeffs; i++) {
    if (!prm->subset_config[prm->nsubsets - 1][i]) continue;
    const int nb = prm->coeffs[i][WIENERNS_BIT_ID];
    uint32_t most = 0;
    for (int r = 0; r < 1 << nb; r++)
      for (int v = 0; v < 1 << nb; v++) {
        uint8_t b[16] = {};
        avm_write_bit_buffer wb = {b, 0};
        avm_wb_write_primitive_refsubexpfin(&wb, 1 << nb, nb - 3, r, v);
        most = std::max(most, wb.bit_offset);
      }
    bits += static_cast<int>(most);
  }
  return bits;
}

static int maximal_header() {
  SeqConfig c{1920, 1080, 30, 1, 1};
  c.film_grain = true;
  CodecState st(c);
  st.begin_frame(true);
  AV2_COMMON* const cm = st.cm();
  FeatureFlags* const f = &cm->features;
  const SequenceHeader* const seq = &cm->seq_params;
  CHECK(seq->enable_cdef && seq->enable_ccso && seq->enable_restoration && seq->enable_global_motion);
  // An inter frame (its header has the most fields), 7 references, every slot refreshed.
  cm->current_frame.frame_type = INTER_FRAME;
  cm->current_frame.refresh_frame_flags = (1 << seq->ref_frames) - 1;
  cm->current_frame.order_hint = (1 << (seq->order_hint_info.order_hint_bits_minus_1 + 1)) - 1;
  cm->ref_frames_info.num_total_refs = INTER_REFS_PER_FRAME;
  f->fr_mv_precision = MV_PRECISION_QTR_PEL, f->interp_filter = static_cast<InterpFilter>(3);  // the widest the writer takes
  f->enabled_motion_modes = seq->seq_enabled_motion_modes;
  cm->current_frame.reference_mode = REFERENCE_MODE_SELECT;
  cm->current_frame.skip_mode_info.skip_mode_allowed = 1, cm->current_frame.skip_mode_info.skip_mode_flag = 1;
  f->tx_mode = TX_MODE_SELECT, f->reduced_tx_set_used = 3;
  cm->delta_q_info.delta_q_present_flag = 1, cm->delta_q_info.delta_q_res = 8;
  // Every tile column and row the frame allows.
  CommonTileParams* const t = &cm->tiles;
  t->log2_cols = t->max_log2_cols, t->log2_rows = t->max_log2_rows, t->cols = 1 << t->log2_cols, t->rows = 1 << t->log2_rows;
  // Deblocking on every plane, each with its own delta.
  loopfilter* const lf = &cm->lf;
  lf->apply_deblocking_filter[0] = lf->apply_deblocking_filter[1] = lf->apply_deblocking_filter_u = lf->apply_deblocking_filter_v = 1;
  lf->delta_q_luma[0] = 1, lf->delta_q_luma[1] = 2, lf->delta_q_u = 3, lf->delta_q_v = 4;
  // CDEF: 8 strength pairs, each 7 bits.
  CdefInfo* const cd = &cm->cdef_info;
  cd->cdef_frame_enable = 1, cd->cdef_damping = 6, cd->nb_cdef_strengths = CDEF_MAX_STRENGTHS;
  for (int i = 0; i < CDEF_MAX_STRENGTHS; i++) cd->cdef_strengths[i] = cd->cdef_uv_strengths[i] = 63;
  // Restoration: every plane WIENER_NONSEP with frame filters, luma 16 classes (the filters' bits themselves are
  // CodecState's, added to the buffer as they stand).
  for (int p = 0; p < av2_num_planes(cm); p++) {
    RestorationInfo* const r = &cm->rst_info[p];
    r->frame_restoration_type = RESTORE_WIENER_NONSEP, r->frame_filters_on = 1, r->temporal_pred_flag = 0;
    r->num_filter_classes = max_num_classes(p);
  }
  // CCSO on every plane: edge offsets (3 x 3 classes), 8 bands, each offset -10 x scale (7 bits).
  CcsoInfo* const ci = &cm->ccso_info;
  ci->ccso_frame_flag = 1;
  for (int p = 0; p < 3; p++) {
    ci->ccso_enable[p] = 1, ci->ccso_bo_only[p] = 0, ci->scale_idx[p] = 3, ci->quant_idx[p] = 3, ci->ext_filter_support[p] = 7;
    ci->edge_clf[p] = 0, ci->max_band_log2[p] = 3;
    for (int k = 0; k < CCSO_BAND_NUM * 16; k++) ci->filter_offset[p][k] = static_cast<int8_t>(-10 * 4);
  }
  // Global motion: AFFINE on every reference, each parameter at the far end of its range.
  cm->base_global_motion_model = cm->global_motion[0];
  cm->base_global_motion_distance = 1;
  for (int r = 0; r < INTER_REFS_PER_FRAME; r++) {
    WarpedMotionParams& wm = cm->global_motion[r];
    wm.wmtype = AFFINE;
    const int one = 1 << GM_ALPHA_PREC_BITS;
    wm.wmmat[2] = wm.wmmat[5] = (one - GM_ALPHA_MAX) * (1 << GM_ALPHA_PREC_DIFF);
    wm.wmmat[3] = wm.wmmat[4] = -GM_ALPHA_MAX * (1 << GM_ALPHA_PREC_DIFF);
    wm.wmmat[0] = wm.wmmat[1] = -GM_TRANS_MAX * (1 << GM_TRANS_PREC_DIFF);
    st.gm_ref_dist[r] = 1;
  }
  cm->immediate_output_picture = 1;
  cm->cur_frame->film_grain_params.apply_grain = 1, cm->cur_frame->film_grain_params.random_seed = 0xffff;

  const std::vector<uint8_t> h = write_frame_header(c, st, false);
  const int luma_taps = widest_class_taps(get_wienerns_parameters(c.coded_qindex(c.qindex), 0));
  const int chroma_taps = widest_class_taps(get_wienerns_parameters(c.coded_qindex(c.qindex), 1));
  std::printf("maximal frame header without the restoration filters: %zu bytes (buffer before the fix 256, now %zu + the "
              "filters' bits); the filters' taps alone at their widest: luma 16 classes %d bytes, chroma 1 class %d bytes\n",
              h.size(), kFrameHeaderBytes, (16 * luma_taps + 7) / 8, (chroma_taps + 7) / 8);
  CHECK(h.size() > 256);
  CHECK(h.size() <= kFrameHeaderBytes);
  // Film grain's seed (16 one bits) lies near the end: the tail must be there.
  int ones = 0;
  for (size_t i = 256; i < h.size(); i++)
    for (int b = 0; b < 8; b++) ones += (h[i] >> b) & 1;
  CHECK(ones >= 16);
  return 0;
}

int main() {
  int fails = 0;
  fails += RUN(maximal_header);
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

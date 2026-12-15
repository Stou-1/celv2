#include "chunk_coder.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

#include "bitstream/obu.h"
#include "core/film_grain.h"
#include "core/threads.h"
#include "core/intrabc_index.h"
#include "core/perceptual_aq.h"
#include "core/profile.h"
#include "core/scene_cut.h"
#include "core/screen_gate.h"
#include "core/temporal_filter.h"
#include "core/tpl.h"

namespace {

std::atomic<bool> trial_warned{false};  // a failed GOP trial is reported once, not for every chunk
std::atomic<bool> fif_warned{false};    // likewise W3's second pipeline

// Squared error of plane o against s (the same layout) over w x h.
template <class P>
double plane_sse(const P& s, const P& o, int stride, int w, int h) {
  double se = 0;
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) {
      const int d = s[static_cast<size_t>(r) * stride + c] - o[static_cast<size_t>(r) * stride + c];
      se += static_cast<double>(d) * d;
    }
  return se;
}

// Y + U + V squared error of shown against source at the coded depth (the full-depth planes above 8 bits).
double frame_sse(const Frame420& source, const Frame420& shown) {
  const int cw = (source.width + 1) / 2, ch = (source.height + 1) / 2;
  if (source.bit_depth > 8)
    return plane_sse(source.hy, shown.hy, source.stride_y(), source.width, source.height) +
           plane_sse(source.hu, shown.hu, source.stride_uv(), cw, ch) + plane_sse(source.hv, shown.hv, source.stride_uv(), cw, ch);
  return plane_sse(source.y, shown.y, source.stride_y(), source.width, source.height) +
         plane_sse(source.u, shown.u, source.stride_uv(), cw, ch) + plane_sse(source.v, shown.v, source.stride_uv(), cw, ch);
}

// PSNR of one plane at the coded depth, peak (1 << depth) - 1 (99 when identical).
template <class P>
double plane_psnr(const P& s, const P& o, int stride, int w, int h, int depth) {
  const double peak = (1 << depth) - 1;
  const double mse = plane_sse(s, o, stride, w, h) / (static_cast<double>(w) * h);
  return mse > 0 ? std::min(99.0, 10 * std::log10(peak * peak / mse)) : 99.0;
}

}  // namespace

bool FrameBudget::take() {
  std::unique_lock<std::mutex> l(mu_);
  cv_.wait(l, [&] { return held_ < limit_ || cancelled_; });
  if (cancelled_) return false;
  held_++;
  return true;
}

void FrameBudget::give(size_t n) {
  {
    std::lock_guard<std::mutex> l(mu_);
    held_ -= std::min(held_, n);
  }
  cv_.notify_all();
}

void FrameBudget::cancel() {
  {
    std::lock_guard<std::mutex> l(mu_);
    cancelled_ = true;
  }
  cv_.notify_all();
}

void FrameQueue::push(ChunkFrame f) {
  {
    std::lock_guard<std::mutex> l(mu_);
    q_.push_back(std::move(f));
  }
  cv_.notify_all();
}

void FrameQueue::close() {
  {
    std::lock_guard<std::mutex> l(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}

const ChunkFrame* FrameQueue::at(size_t i) {
  std::unique_lock<std::mutex> l(mu_);
  cv_.wait(l, [&] { return off_ + i < q_.size() || closed_; });
  return off_ + i < q_.size() ? &q_[off_ + i] : nullptr;
}

size_t FrameQueue::size() {
  std::lock_guard<std::mutex> l(mu_);
  return q_.size() - off_;
}

void FrameQueue::keep() {
  std::lock_guard<std::mutex> l(mu_);
  keep_ = true;
}

void FrameQueue::rewind() {
  std::lock_guard<std::mutex> l(mu_);
  off_ = 0;
}

void FrameQueue::release() {
  size_t n = 0;
  {
    std::lock_guard<std::mutex> l(mu_);
    n = off_;
    q_.erase(q_.begin(), q_.begin() + static_cast<std::ptrdiff_t>(off_));
    off_ = 0;
    keep_ = false;
  }
  budget_.give(n);
}

void FrameQueue::pop(size_t n) {
  {
    std::lock_guard<std::mutex> l(mu_);
    n = std::min(n, q_.size() - off_);
    if (keep_) {
      off_ += n;
      return;
    }
    q_.erase(q_.begin(), q_.begin() + static_cast<std::ptrdiff_t>(n));
  }
  budget_.give(n);
}

ChunkCoder::ChunkCoder(const SeqConfig& cfg, Device device, const LoopConfig& lc)
    : cfg_(cfg), device_(device), lc_(lc), pipe_(std::make_unique<Pipeline>(cfg, device)), gop_trial_(lc.gop_trial) {}

void ChunkCoder::set_qindex_offset(int d) {
  pipe_->set_qindex_offset(d);
  if (trial_) trial_->set_qindex_offset(d);
  if (other_) other_->set_qindex_offset(d);
}

void ChunkCoder::code(FrameQueue& in, const std::function<void(std::vector<CodedFrame>&)>& after_group) {
  const SeqConfig& cfg = cfg_;
  const LoopConfig& a = lc_;
  const int bframes = a.bframes;
  gop_trial_ = lc_.gop_trial;  // per chunk: a trial lost to a failure is not lost for the chunks this worker takes next
  fif_ = lc_.fif;
  // Every chunk codes as on a new ChunkCoder, so --workers N gives the bytes of 1: a used state's frame buffers hold old
  // pixels below the frame, which AVM's optical-flow prediction leaves unwritten (subblocks outside the frame) and the
  // transform choice reads with the rest of the transform unit.
  if (coded_)
    for (Pipeline* p : {pipe_.get(), other_.get(), trial_.get()})
      if (p) p->fresh();
  coded_ = true;
  const bool keep_recons = a.psnr || a.recon || gop_trial_;
  // W3: off frames (a group still being coded) are ahead of the next unit's q(0); only this thread moves it.
  size_t off = 0;
  auto at = [&](size_t i) { return in.at(off + i); };
  auto q = [&](size_t i) -> const ChunkFrame& { return *at(i); };  // only for frames known to be there
  Frame420 last_ref;  // the source of the last reference coded before the next mini-GOP (TPL's first frame)
  long long change_cut = -1000;  // the last --gop-change anchor's display number
  std::vector<CodedFrame> group;
  // --grain: the model the decoder holds as model 0, sent in stream order after a keyframe and when a
  // shown frame's differs, kGrainHold shown frames apart at least: the model's ~105 bytes changed with
  // nearly every frame (120 frames 1080p: 12 KB, live action q190 +11.4% bytes against no grain).
  constexpr int kGrainHold = 16;
  std::shared_ptr<const GrainParams> sent_grain;
  int since_sent = 0;
  auto output = [&](const std::vector<uint8_t>& obus, int display, const Frame420& shown, const Frame420& source, char type,
                    int qindex, size_t bytes) {
    CodedFrame c;
    c.type = type, c.qindex = qindex;
    c.tu = make_obu(OBU_TEMPORAL_DELIMITER, {});
    c.bytes = c.tu.size() + bytes;
    std::vector<uint8_t> unit = obus;
    if (type == 'K') sent_grain.reset();
    since_sent++;
    if (cfg.film_grain && source.grain &&
        (!sent_grain || (since_sent >= kGrainHold && !same_grain_model(sent_grain->p, source.grain->p)))) {
      const std::vector<uint8_t> model = film_grain_model_obu(source.grain->p, 0);
      insert_before_first_frame(unit, model);
      c.bytes += model.size();
      sent_grain = source.grain, since_sent = 0;
    }
    c.tu.insert(c.tu.end(), unit.begin(), unit.end());
    c.display = display;
    if (a.psnr) {
      const int cw = (source.width + 1) / 2, ch = (source.height + 1) / 2, d = source.bit_depth;
      if (d > 8) {
        c.psnr[0] = plane_psnr(source.hy, shown.hy, source.stride_y(), source.width, source.height, d);
        c.psnr[1] = plane_psnr(source.hu, shown.hu, source.stride_uv(), cw, ch, d);
        c.psnr[2] = plane_psnr(source.hv, shown.hv, source.stride_uv(), cw, ch, d);
      } else {
        c.psnr[0] = plane_psnr(source.y, shown.y, source.stride_y(), source.width, source.height, d);
        c.psnr[1] = plane_psnr(source.u, shown.u, source.stride_uv(), cw, ch, d);
        c.psnr[2] = plane_psnr(source.v, shown.v, source.stride_uv(), cw, ch, d);
      }
    }
    if (a.recon) c.recon = write_y4m_frame_bytes(shown);
    group.push_back(std::move(c));
  };
  auto end_group = [&](size_t coded) {
    after_group(group);
    group.clear();
    in.pop(coded);
  };

  // With --pyramid the middle of each gap between references holding 3 or more frames is coded
  // after the anchor, hidden and kept as a reference, coarse to fine: (frame, level 1...) of a
  // mini-GOP of m frames.
  auto mids_of = [&](size_t m) {
    std::vector<std::pair<size_t, int>> mids;
    std::function<void(int, int, int)> split = [&](int lo, int hi, int level) {
      // with 1 or 2 slots the middle frame is gone when shown; the anchor and the hidden frames
      // must leave a slot for the last shown one
      if (hi - lo - 1 < 3 || cfg.refs < 3 || static_cast<int>(mids.size()) + 2 >= cfg.turns()) return;
      const int mid = (lo + hi) / 2;
      mids.emplace_back(static_cast<size_t>(mid), level);
      split(lo, mid, level + 1), split(mid, hi, level + 1);
    };
    if (a.pyramid) split(-1, static_cast<int>(m) - 1, 1);
    return mids;
  };
  const int max_coded_q = cfg.bit_depth == 8 ? 255 : 303;  // MAXQ_8_BITS / MAXQ_10_BITS
  auto coded_q = [&](int delta) { return cfg.coded_qindex(std::max(1, std::min(255, cfg.qindex + delta))); };
  // TPL of the mini-GOP q(start .. start + m) coded after the reference frame `ref`, in its coding
  // order: ref, the anchor (its last frame), the mids, then the rest, each predicting from the
  // nearest references on both sides.
  auto tpl_stats = [&](const Frame420& ref, size_t start, size_t m, const std::vector<std::pair<size_t, int>>& mids) {
    celv2::WallScope wall(celv2::Wall::Tpl);
    std::vector<int> refs_at = {-1, static_cast<int>(m) - 1};  // positions coded as references so far
    std::vector<celv2::TplFrame> fr;
    std::vector<int> index(m + 1, -1);  // position + 1 -> TPL frame
    auto add = [&](int pos) {
      celv2::TplFrame t;
      t.src = pos < 0 ? &ref : &q(start + pos).f;
      int lo = -2, hi = static_cast<int>(m);
      for (int r : refs_at)
        if (index[r + 1] >= 0) {
          if (r < pos) lo = std::max(lo, r);
          if (r > pos) hi = std::min(hi, r);
        }
      if (lo > -2) t.refs.push_back(index[lo + 1]);
      if (hi < static_cast<int>(m)) t.refs.push_back(index[hi + 1]);
      index[pos + 1] = static_cast<int>(fr.size());
      fr.push_back(t);
    };
    add(-1), add(static_cast<int>(m) - 1);
    for (const auto& md : mids) refs_at.push_back(static_cast<int>(md.first)), add(static_cast<int>(md.first));
    for (int pos = 0; pos + 1 < static_cast<int>(m); pos++)
      if (index[pos + 1] < 0) add(pos);
    return celv2::tpl_model(fr, celv2::hw_threads());
  };
  // --paq: the frame's perceptual offsets from its own source, added to the spec's (TPL's under
  // --deltaq), within +-35; every coded frame, shown or not (docs/superpowers/specs/2026-11-04-perceptual-aq-design.md).
  auto with_aq = [&](FrameSpec s, const Frame420& src) {
    // --screen: on every frame, or (auto) where the frame's luma passes the gate.
    if (a.screen == 1) s.screen = true;
    if (a.screen == 2) {
      const celv2::ScreenShares sh = celv2::screen_shares(src);
      s.screen = celv2::screen_gate(sh);
      if (const char* e = std::getenv("CELV2_GOP_LOG"); e && *e && *e != '0')
        std::fprintf(stderr, "celv2enc: screen frame %d palette %.3f repeat %.3f on %d\n", s.display, sh.palette,
                     sh.repeat, s.screen ? 1 : 0);
    }
    if (a.paq <= 0 && a.psy_rd <= 0 && a.psy_trellis <= 0 && !a.screen) return s;
    celv2::StageScope prof(celv2::Stage::Analysis);
    auto shared = std::make_shared<const celv2::AqMap>(celv2::aq_map(src, a.paq > 0 ? a.paq : 1));
    const celv2::AqMap& map = *shared;
    if (a.screen == 2 && s.key) {  // and on key frames with enough periodic texture, for the near copies
      const double share = celv2::periodic_share(map);
      if (const char* e = std::getenv("CELV2_GOP_LOG"); e && *e && *e != '0')
        std::fprintf(stderr, "celv2enc: screen key frame %d periodic %.3f\n", s.display, share);
      s.screen = s.screen || share >= celv2::kPeriodicShare;
    }
    if (s.screen) {
      auto ibc = std::make_shared<celv2::IntrabcIndex>(src, 128);  // seq_header.cpp's sb_size
      ibc->set_periods(shared);
      s.ibc = ibc;
    }
    if (a.psy_rd > 0 || a.psy_trellis > 0) s.map = shared;
    if (a.paq <= 0) return s;
    if (std::getenv("CELV2_AQ_STATS")) {
      const celv2::AqSpread sp = celv2::aq_spread(map, 128);
      std::fprintf(stderr, "celv2enc: aq frame %d: within %.2f between %.2f\n", s.display, sp.within, sp.between);
    }
    const std::vector<int> d = celv2::aq_sb64(map, cfg.width, cfg.height);
    if (s.sb_dq.empty()) {
      s.sb_dq = d;
    } else {
      for (size_t i = 0; i < d.size(); i++) s.sb_dq[i] = std::clamp(s.sb_dq[i] + d[i], -35, 35);
    }
    return s;
  };
  auto timed_aq = [&](celv2::Wall w, const FrameSpec& s, const Frame420& src) {  // CELV2_PROFILE's gap wall (M1)
    celv2::WallScope wall(w);
    return with_aq(s, src);
  };
  // Superblock qindex offsets (FrameSpec::sb_dq) of ref, the anchor and each mid from their
  // tpl_stats() (bases: their qindex deltas, in that order).
  auto tpl_offsets = [&](const std::vector<celv2::TplStats>& st, const std::vector<int>& deltas) {
    std::vector<std::vector<int>> out;
    for (size_t k = 0; k < deltas.size(); k++)
      out.push_back(celv2::tpl_sb_offsets(st[k], cfg.width, cfg.height, coded_q(deltas[k]), max_coded_q, 9 * kDeltaQRes - 1));
    return out;
  };
  // --tplq: the qindex delta whose step is the B frames' (--bq) times r0^0.7 of these stats (30
  // frames, 2: 0.5 / 0.7 / 1.0 gave -1.2 / -2.3 / +0.2% on average).
  auto tpl_delta = [&](const celv2::TplStats& s) {
    const int coded = celv2::qindex_for_step_ratio(coded_q(a.bq), std::pow(celv2::tpl_r0(s), 0.7), max_coded_q);
    return std::clamp(coded - cfg.coded_qindex(cfg.qindex), 1 - cfg.qindex, 255 - cfg.qindex);
  };
  // A frame shown by a mini-GOP: its unit's OBUs (the first one's led by the hidden frames coded
  // before it), its display index, its reconstruction (empty unless kept) and its source.
  struct Shown {
    std::vector<uint8_t> obus;
    int display;
    Frame420 recon;
    const Frame420* src;
    char type;
    int qindex;
    size_t bytes;  // CodedFrame::bytes less the temporal delimiter
  };
  // The qindex a frame of qindex_delta d is coded at on p (Pipeline::code's).
  auto frame_q = [&](const Pipeline& p, int d) { return std::max(1, std::min(255, cfg.qindex + d + p.qindex_offset())); };
  // Codes q(start, start + m) on p as one mini-GOP (m >= 2, no keyframe among them) after the
  // reference whose source is ref (TPL's first frame) and returns its shown frames in display
  // order; the caller outputs them and sets last_ref. Two may run at once on two pipelines.
  // on_final (W3): Pipeline::code_group's; from that call on the group reads no frame through q (the queue's front may
  // move), only through fr.
  auto code_minigop = [&](Pipeline& p, size_t start, size_t m, const Frame420& ref, const std::function<void()>& on_final) {
    std::vector<Shown> out;
    std::vector<const ChunkFrame*> fr(m);
    for (size_t i = 0; i < m; i++) fr[i] = &q(start + i);
    // The last one first, hidden; the others from both sides (not references); then show it.
    const ChunkFrame& anchor = q(start + m - 1);
    // The mids (mids_of()), each level 8 qindex above the one before (8-frame mini-GOPs, 30 frames
    // live action / anime: 4 / 8 / 12 gave -3.7 / -0.8%, -4.4 / -0.9%, -4.5 / -0.3%).
    const int kLevelStep = m > 8 && a.level_step16 >= 0 ? a.level_step16 : a.level_step;
    const std::vector<std::pair<size_t, int>> mids = mids_of(m);
    const size_t first = mids.empty() ? 0 : mids[0].first;  // the frame coded next
    // The more of the picture stays still through the mini-GOP, the more of the anchor later frames
    // reuse: its qindex goes down by up to 24 as the still share goes from 1/2 to all (120 frames
    // 1080p q100-190: anime C -6.1%, anime A -4.3%, live action -2.4%, anime D -2.3%,
    // anime B -2.2 / -0.4%; the fast Xiph clips, under 1/2, the same bytes; up to 16 / 32:
    // -0.5 to -5.6% / +0.2 to -6.9%; without the 1/2 floor, 12 lost up to 1.3% on busy shots).
    // Those were the mean of per-frame PSNR, which still frames near lossless pull up. By global-MSE
    // PSNR (as ffmpeg's, the avmenc comparison's) 0 beats 24 (refs 7, q100-190: 33 frames anime B 0.00%,
    // live action -2.57%, anime A -4.78%, anime C -3.72%; anime B 60 -2.12%, anime C 60 -0.30%, anime A 240
    // +0.50%, mixed anime B 600 -5.42%), so --anchor-boost defaults to 0.
    const double kStillBoost = a.anchor_boost;
    int anchor_q = a.aq - static_cast<int>(std::lround(kStillBoost * std::max(0.0, still_share(q(start).f, anchor.f) - 0.5) * 2));
    std::vector<celv2::TplStats> st;
    if ((a.deltaq || a.tplq >= 2) && ref.width == cfg.width && ref.height == cfg.height) st = tpl_stats(ref, start, m, mids);
    if (a.tplq >= 2 && !st.empty()) anchor_q = tpl_delta(st[1]);
    // An anchor --gop-change chose is a new picture the next group refers to, which this group's TPL
    // does not see (anime D's frames 77 and 100 came out +15 by r0 0.97, 2-3 dB below x264's I).
    if (a.gop_change > 0 && anchor.change > a.gop_change) anchor_q = std::min(anchor_q, 0);
    if (const char* e = std::getenv("CELV2_GOP_LOG"); e && *e && *e != '0') {  // halftone analysis spec
      char r0[32] = "-";
      if (!st.empty()) std::snprintf(r0, sizeof r0, "%.3f", celv2::tpl_r0(st[1]));
      std::fprintf(stderr, "celv2enc: gop group %d len %zu still %.3f anchor_q %d r0 %s\n", q(start).display, m,
                   still_share(q(start).f, anchor.f), anchor_q, r0);
    }
    std::vector<int> deltas = {0, anchor_q};
    int top = 0;  // the mids' deepest level
    for (const auto& md : mids) top = std::max(top, md.second);
    for (size_t k = 0; k < mids.size(); k++) {
      const int level = mids[k].second;
      if (a.tplq == 2 && !st.empty())  // from the anchor's qindex (level 0) to the B frames' (top + 1)
        deltas.push_back(anchor_q + static_cast<int>(std::lround((a.bq - anchor_q) * level / static_cast<double>(top + 1))));
      else
        deltas.push_back(a.mq + (level - 1) * kLevelStep);
    }
    std::vector<std::vector<int>> dq;
    if (a.deltaq && !st.empty()) dq = tpl_offsets(st, deltas);
    FrameSpec as{false, anchor.display, false, true, anchor_q};
    if (!dq.empty()) as.sb_dq = dq[1];
    std::vector<uint8_t> hidden = p.code(anchor.f, timed_aq(celv2::Wall::AnchorAq, as, anchor.f), &q(start + first).f, q(start + first).display);
    const size_t anchor_bytes = hidden.size();
    const int anchor_hint = p.display_order_hint();
    const Frame420 anchor_recon = keep_recons ? p.last_recon() : Frame420{};
    // With --pyramid the middle B frame of a run of 3 or more is coded next, hidden and kept as a
    // reference (qindex offset mq); it is shown in its turn below. (A middle frame in each half too
    // lost on anime A 1080p, and the four hidden references in a row broke the stream at --refs 4.)
    std::vector<int> mid_hint(m, -1), mid_q(m, 0);
    std::vector<size_t> mid_bytes(m, 0);
    std::vector<Frame420> mid_recon(m);
    for (size_t k = 0; k < mids.size(); k++) {
      const size_t mid = mids[k].first;
      const bool more = k + 1 < mids.size();
      FrameSpec ms{false, q(start + mid).display, false, true, deltas[2 + k]};
      if (!dq.empty()) ms.sb_dq = dq[2 + k];
      const auto obus = p.code(q(start + mid).f, timed_aq(celv2::Wall::MidAq, ms, q(start + mid).f), more ? &q(start + mids[k + 1].first).f : nullptr, more ? q(start + mids[k + 1].first).display : -1);
      hidden.insert(hidden.end(), obus.begin(), obus.end());
      mid_bytes[mid] = obus.size();
      mid_hint[mid] = p.display_order_hint();
      mid_q[mid] = frame_q(p, deltas[2 + k]);
      if (keep_recons) mid_recon[mid] = p.last_recon();
    }
    // The other B frames, from both sides (not references). In parallel only the last keeps a slot,
    // so they depend on none of each other and their tiles are coded at once (the same bytes as one
    // after the other); with --parallel-b 0 each keeps it in turn (other bytes: the next B frame may reference it).
    std::vector<size_t> leaves;
    for (size_t i = 0; i + 1 < m; i++)
      if (mid_hint[i] < 0) leaves.push_back(i);
    std::vector<const Frame420*> srcs;
    std::vector<FrameSpec> specs;
    // --leaf-slot 0 (W4e): no leaf keeps the slot, but where none is kept since the keyframe, or where the next mini-GOP
    // (up to bframes + 1 past this anchor) could reach more than 31 frames past the kept one. A frame's display order
    // hint is derived from the shown frames in the slots (7-bit order hints, within 64 of the newest), and the keyframe
    // leaves the shown slots empty (update_frame_buffers()). 31 is AVM's MAX_FRAME_DISTANCE: upstream dav2d misdecoded
    // a leaf 42 frames past the kept one (aa 120f q100 and q130 frame 97, AVM right) and none at 31.
    const int kept = p.last_shown_display();
    const bool keep_leaf = a.leaf_slot || kept < 0 || anchor_hint + bframes + 1 - kept > 31;  // both display order hints (a chunk keyed at display 128+ has hint = display - 128k)
    for (size_t k = 0; k < leaves.size(); k++)
      srcs.push_back(&q(start + leaves[k]).f),
          specs.push_back(timed_aq(celv2::Wall::LeafAq, FrameSpec{false, q(start + leaves[k]).display, true, false, a.bq, !a.parallel_b || (keep_leaf && k + 1 == leaves.size())},
                                  q(start + leaves[k]).f));
    const int anchor_qindex = frame_q(p, anchor_q), b_qindex = frame_q(p, a.bq);
    // hidden_bytes: the frame's own hidden frame's, when obus only shows it.
    auto shown = [&](std::vector<uint8_t> obus, size_t i, Frame420 r, char type, int qindex, size_t hidden_bytes) {
      const size_t bytes = obus.size() + hidden_bytes;
      if (out.empty()) obus.insert(obus.begin(), hidden.begin(), hidden.end());
      out.push_back(Shown{std::move(obus), fr[i]->display, std::move(r), &fr[i]->f, type, qindex, bytes});
    };
    auto show_mid = [&](size_t i) { shown(p.show_existing(mid_hint[i]), i, mid_recon[i], 'B', mid_q[i], mid_bytes[i]); };
    if (a.parallel_b && srcs.size() > 1) {
      std::vector<Frame420> rs;
      const auto obus = p.code_group(srcs, specs, keep_recons ? &rs : nullptr, on_final);
      for (size_t i = 0, k = 0; i + 1 < m; i++)
        if (mid_hint[i] >= 0)
          show_mid(i);
        else
          shown(obus[k], i, rs.empty() ? Frame420{} : rs[k], 'B', b_qindex, 0), k++;
    } else {
      for (size_t i = 0, k = 0; i + 1 < m; i++) {
        if (mid_hint[i] >= 0) {
          show_mid(i);
          continue;
        }
        const bool more = k + 1 < leaves.size();
        auto obus = p.code(q(start + i).f, specs[k], more ? &q(start + leaves[k + 1]).f : nullptr,
                           more ? q(start + leaves[k + 1]).display : -1);
        shown(std::move(obus), i, keep_recons ? p.last_recon() : Frame420{}, 'B', b_qindex, 0);
        k++;
      }
    }
    shown(p.show_existing(anchor_hint), m - 1, anchor_recon, 'A', anchor_qindex, anchor_bytes);
    return out;
  };

  // X_L0=<file>: stage 3's L0 (docs/superpowers/specs/2026-11-04-av1-gap-breakdown-design.md), measurement only: the
  // frames in the file's order, one per line: display, shown, slots refreshed, qindex. av2_get_ref_frames() ranks the
  // slots, so the refreshes give the references. Takes the whole clip as one chunk: --scenecut 0, --bframes past its length.
  if (const char* path = std::getenv("X_L0")) {
    std::ifstream list(path);
    if (!list) throw std::runtime_error("X_L0: cannot read the list");
    struct Hidden {
      int hint, qindex;
      size_t bytes;
      Frame420 recon;
    };
    std::map<int, Hidden> waiting;  // by display
    std::vector<uint8_t> carried;   // hidden frames for the next shown one's unit
    int next = 0, display, shown, refresh, qi;
    bool first = true;
    while (list >> display >> shown >> refresh >> qi) {
      const ChunkFrame& c = q(display);
      FrameSpec s;
      s.key = first, s.display = c.display, s.shown = shown != 0, s.reference = refresh != 0, s.keep_shown = false;
      s.qindex_delta = qi - cfg.qindex, s.refresh = refresh;
      first = false;
      const std::vector<uint8_t> obus = pipe_->code(c.f, with_aq(s, c.f));
      if (!shown) {
        waiting[display] = Hidden{pipe_->display_order_hint(), frame_q(*pipe_, s.qindex_delta), obus.size(), keep_recons ? pipe_->last_recon() : Frame420{}};
        carried.insert(carried.end(), obus.begin(), obus.end());
        continue;
      }
      std::vector<uint8_t> unit = std::move(carried);
      carried.clear();
      unit.insert(unit.end(), obus.begin(), obus.end());
      output(unit, c.display, pipe_->last_recon(), c.f, s.key ? 'K' : 'B', frame_q(*pipe_, s.qindex_delta), unit.size());
      next = display + 1;
      for (auto w = waiting.find(next); w != waiting.end(); w = waiting.find(++next)) {
        output(pipe_->show_existing(w->second.hint), q(next).display, w->second.recon, q(next).f, 'A', w->second.qindex, w->second.bytes);
        waiting.erase(w);
      }
    }
    end_group(static_cast<size_t>(next));
  }

  // W3 (LoopConfig::fif 1, the frame-parallel spec's F3): a mini-GOP runs on its own thread. Once its last leaf is final
  // (Pipeline::code_group's on_final), this loop goes on with the next mini-GOP on other_, synced to that state, while
  // the other leaves finish there. That group is then pending, its frames still at the queue's front (off), and is
  // output and popped before anything after it. Keyframes and lone frames wait for it.
  struct Pending {
    std::future<std::vector<Shown>> shown;  // std::async's: its destructor waits, so no group outlives what it reads
    size_t m;
  };
  std::optional<Pending> pending;
  auto finish_pending = [&] {
    if (!pending) return;
    std::vector<Shown> s = pending->shown.get();
    const size_t pm = pending->m;
    pending.reset();
    for (Shown& x : s) output(x.obus, x.display, x.recon, *x.src, x.type, x.qindex, x.bytes);
    off = 0;
    end_group(pm);
  };
  const int test_fail = std::getenv("CELV2_TEST_FIF_FAIL") ? std::atoi(std::getenv("CELV2_TEST_FIF_FAIL")) : 0;  // tests
  auto fif_off = [&](const char* what) {
    if (!fif_warned.exchange(true)) std::fprintf(stderr, "celv2enc: frames in flight off for the chunk (said once): %s\n", what);
    fif_ = 0;
  };
  // CELV2_PAR's a (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 4): once the chunk's keyframe is
  // coded, the shadows an 8-frame mini-GOP's leaves take are made for pipe_ (code_group() waits for them), and W3's
  // second pipeline with its shadows and GPU side on another thread (prep), taken where the first mini-GOP hands over
  // to it. A failure there is W3's as before (fif_off); the shadows' reaches code_group()'s caller. After the keyframe,
  // not before: the RD groups' size comes from the VRAM free at an engine's first RD buffers (vk_engine.cpp).
  const bool par_a = par_on(cfg, 'a');
  bool prepped = false;
  std::future<std::unique_ptr<Pipeline>> prep;
  auto start_prep = [&] {
    prepped = true;
    const size_t m8 = std::min<size_t>(static_cast<size_t>(bframes) + 1, 8);
    const size_t leaves = m8 - 1 - mids_of(m8).size();
    const size_t copies = a.parallel_b && leaves > 1 ? leaves - (a.leaf_slot ? 1 : 0) : 0;  // code_group()'s most
    pipe_->warm_async(copies);
    if (fif_ == 1 && other_) other_->warm_async(copies);  // an earlier chunk's, made fresh: its shadows as prep's
    if (fif_ == 1 && !other_)
      prep = std::async(std::launch::async, [this, copies, test_fail, desc = pipe_->engine_description()] {
        if (test_fail == 1) throw std::runtime_error("CELV2_TEST_FIF_FAIL=1 is set");
        auto o = std::make_unique<Pipeline>(cfg_, device_);
        if (o->engine_description() != desc) throw std::runtime_error("the second pipeline's " + o->engine_description());
        o->warm(copies, true);
        return o;
      });
  };
  auto take_prep = [&] {
    try {
      other_ = prep.get();
    } catch (const std::exception& e) {
      fif_off(e.what());
    }
  };

  while (at(0)) {
    if (q(0).key) {
      finish_pending();
      // A keyframe's qindex goes down as an anchor's (below), by up to 48 with the still share to the
      // frame up to 8 ahead (120 frames 1080p q100-190 after the anchors' boost: anime B
      // -2.0 / -2.2%, anime D -2.2%, anime A -0.5%, live action -0.2%, anime C -0.1%, the fast Xiph
      // clips the same bytes; q40-100 live action / anime -1.2 / -0.1%; 32 / 64: -0.1 to -2.2% /
      // +0.2 to -2.7%). Never past the next keyframe: the chunk ends before it.
      const double kKeyStillBoost = a.key_boost;
      size_t ahead = 0;
      // Up to bframes + 1 ahead, as far as the frame loop ever held (and as far as the read-ahead reaches).
      while (ahead < 8 && ahead < static_cast<size_t>(bframes) + 1 && at(ahead + 1) && !q(ahead + 1).key) ahead++;
      int key_q = a.kq - (ahead ? static_cast<int>(std::lround(kKeyStillBoost * std::max(0.0, still_share(q(0).f, q(ahead).f) - 0.5) * 2)) : 0);
      std::vector<celv2::TplStats> st;
      if ((a.deltaq || a.tplq == 1 || a.tplq == 2) && ahead) {  // the mini-GOP after it, as it will be coded
        const size_t m = std::min<size_t>(ahead, static_cast<size_t>(bframes) + 1);
        st = tpl_stats(q(0).f, 1, m, mids_of(m));
        if (a.tplq == 1 || a.tplq == 2) key_q = tpl_delta(st[0]) + a.kq;
      }
      // A shot shorter than 9 frames reuses its key frame less: (ahead + 1) / 9 of the boost (C7(a); 2-frame shots'
      // keys were 6.4% of S1's bytes). BD-rate q100-190: S1 (anime B 600) -5.97%, S2 anime A 600 -1.91%, anime F 120
      // -1.13%, the other 120-frame sources (no short shot) the same bytes.
      if (ahead < 8 && key_q < 0) key_q = static_cast<int>(std::lround(key_q * (ahead + 1) / 9.0));
      FrameSpec ks{true, q(0).display, true, true, key_q};
      if (a.deltaq && !st.empty()) ks.sb_dq = tpl_offsets(st, {key_q})[0];
      // --key-filter: coded averaged with the 2 frames after it (fewer with fewer B frames: the coder
      // sees bframes + 2 frames), where they show the same; shown as coded.
      Frame420 filtered;
      if (a.key_filter) {
        std::vector<const Frame420*> after;
        for (size_t k = 1; k <= std::min<size_t>(2, static_cast<size_t>(bframes) + 1) && at(k) && !q(k).key; k++) after.push_back(&q(k).f);
        filtered = celv2::temporal_filter(q(0).f, after);
        filtered.grain = q(0).f.grain;
      }
      const auto obus = pipe_->code(a.key_filter ? filtered : q(0).f, with_aq(ks, q(0).f));
      if (par_a && !prepped) start_prep();
      output(obus, q(0).display, pipe_->last_recon(), q(0).f, 'K', frame_q(*pipe_, key_q), obus.size());
      last_ref = q(0).f;
      end_group(1);
      continue;
    }
    // A mini-GOP: the frames up to the next keyframe, at most bframes + 1.
    size_t m = 0;
    while (m < static_cast<size_t>(bframes) + 1 && at(m) && !q(m).key) m++;
    // --gop-still: over 8 frames only where the picture stays still to the last one (120 frames
    // 1080p, 16 frames everywhere / where the still share is 0.7 or more: anime C -9.9 / -9.9%, live
    // action -2.6 / -1.7%, anime A +10.8 / 0%, anime B +6.8 / +1.4%, anime D +5.1 / +1.9%, the fast Xiph
    // clips +5.4 to +8.8 / 0%).
    if (m > 8 && a.gop_still > 0 && still_share(q(0).f, q(m - 1).f) < a.gop_still) m = 8;
    // --gop-change (halftone analysis spec, branch 1): a new picture arriving through a wipe lands on
    // an anchor, not on a non-reference B frame at --bq. anime D's halftone pictures were B frames
    // at qindex 146 where x264 coded I or P (docs/reports/2026-11-04-halftone-diagnosis.md).
    // The spec's rule (the share summed from the group's start passing 0.3, 4 frames at least) also
    // fired on ordinary motion: anime on twos changes a quarter to two thirds of the blocks every
    // other frame, so every group was 4 long (10 sources: SSIMULACRA2 +13% on average, live A +24%).
    // A frame that changes nearly all of the picture on its own ends the group instead, at any length
    // (a group of 1 is a P frame): anime D's new pictures change 0.96 to 1.00, live action and
    // anime A 0.6 at most. Not within kChangeGap frames of the last such anchor: the frames after a new
    // picture often change as much, and each became a P frame at the base qindex (anime D
    // SSIMULACRA2 +8.0%, PSNR +1.0%). After --gop-still's limit, so the anchor it records is the one
    // coded.
    if (a.gop_change > 0) {
      constexpr long long kChangeGap = 4;
      for (size_t k = 0; k < m; k++)
        if (q(k).change > a.gop_change && q(k).display - change_cut >= kChangeGap) {
          m = k + 1;
          change_cut = q(k).display;
          break;
        }
    }
    if (m <= 1) {
      finish_pending();
      const auto obus = pipe_->code(q(0).f, with_aq(FrameSpec{false, q(0).display}, q(0).f));
      output(obus, q(0).display, pipe_->last_recon(), q(0).f, 'P', frame_q(*pipe_, 0), obus.size());
      last_ref = q(0).f;
      end_group(1);
      continue;
    }
    if (m > 8 && gop_trial_ && !trial_) {
      try {
        trial_ = std::make_unique<Pipeline>(cfg, device_);
      } catch (const std::exception& e) {
        if (!trial_warned.exchange(true)) std::fprintf(stderr, "celv2enc: --gop-trial off for the chunk (said once): %s\n", e.what());
        gop_trial_ = false;
      }
    }
    if (fif_ == 1 && !other_ && !prep.valid()) {  // (with prep: taken where the group hands over)
      try {
        if (test_fail == 1) throw std::runtime_error("CELV2_TEST_FIF_FAIL=1 is set");
        other_ = std::make_unique<Pipeline>(cfg, device_);
        // Auto falls back to the CPU on a GPU that fails to start: W3 never moves decisions to another engine.
        if (other_->engine_description() != pipe_->engine_description())
          throw std::runtime_error("the second pipeline's " + other_->engine_description());
      } catch (const std::exception& e) {
        fif_off(e.what());
        other_.reset();
      }
    }
    std::vector<Shown> shown;
    if (m > 8 && gop_trial_) {
      // --gop-trial: the m frames as one mini-GOP (on a copy of the state, on its own thread)
      // against 8 and the rest, at the same time; the lower squared error + sse_per_bit x bits is
      // kept (the trial's state taken with it).
      trial_->sync_from(*pipe_);
      std::vector<Shown> one;
      std::exception_ptr trial_err;
      std::thread trial_thread([&] {
        try {
          if (std::getenv("CELV2_TEST_TRIAL_FAIL")) throw std::runtime_error("CELV2_TEST_TRIAL_FAIL is set");  // tests/test_cli.cpp
          one = code_minigop(*trial_, 0, m, last_ref, nullptr);
        } catch (...) {
          trial_err = std::current_exception();
        }
      });
      try {
        shown = code_minigop(*pipe_, 0, 8, last_ref, nullptr);
        if (m - 8 >= 2) {
          for (Shown& s : code_minigop(*pipe_, 8, m - 8, q(7).f, nullptr)) shown.push_back(std::move(s));
        } else {  // one frame left: as the loop codes a lone frame
          auto obus = pipe_->code(q(8).f, with_aq(FrameSpec{false, q(8).display}, q(8).f));
          const size_t bytes = obus.size();
          shown.push_back(Shown{std::move(obus), q(8).display, pipe_->last_recon(), &q(8).f, 'P', frame_q(*pipe_, 0), bytes});
        }
      } catch (...) {
        trial_thread.join();
        throw;
      }
      trial_thread.join();
      // GPU memory is taken once coding starts, so a trial that could be built can still run out:
      // only the trial is lost, the main pipeline's coding stands.
      auto cost = [&](const std::vector<Shown>& v) {
        double d = 0, bits = 0;
        for (const Shown& s : v) d += frame_sse(*s.src, s.recon), bits += 8.0 * s.obus.size();
        return d + pipe_->sse_per_bit() * bits;
      };
      if (trial_err) {
        try {
          std::rethrow_exception(trial_err);
        } catch (const std::exception& e) {
          if (!trial_warned.exchange(true)) std::fprintf(stderr, "celv2enc: --gop-trial off for the chunk (said once): %s\n", e.what());
        }
        trial_.reset();
        gop_trial_ = false;
      } else if (cost(one) < cost(shown)) {
        std::swap(pipe_, trial_), shown = std::move(one);
      }
    } else if (fif_ == 1) {
      // The group's thread signals its state final (reached) or its end (ended), whichever comes first; it outlives
      // this iteration, so the signal is shared.
      struct Final {
        std::mutex mu;
        std::condition_variable cv;
        bool reached = false, ended = false;
        void set(bool Final::*flag) {
          {
            std::lock_guard<std::mutex> l(mu);
            this->*flag = true;
          }
          cv.notify_all();
        }
      };
      const auto fin = std::make_shared<Final>();
      Pipeline* const p = pipe_.get();
      const bool fail = test_fail == 2 && pending;
      std::future<std::vector<Shown>> fut = std::async(std::launch::async, [&, p, m, fail, fin] {
        struct End {
          std::shared_ptr<Final> f;
          ~End() { f->set(&Final::ended); }
        } end{fin};
        if (fail) throw std::runtime_error("CELV2_TEST_FIF_FAIL=2 is set");
        return code_minigop(*p, 0, m, last_ref, [fin] { fin->set(&Final::reached); });
      });
      bool reached;
      {
        std::unique_lock<std::mutex> l(fin->mu);
        fin->cv.wait(l, [&] { return fin->reached || fin->ended; });
        reached = fin->reached;
      }
      if (reached && prep.valid()) take_prep();  // CELV2_PAR's a; failed: this group ends here, as W3 off
      if (reached && other_) {  // the next mini-GOP may start: on the other pipeline, from this state
        last_ref = q(m - 1).f;
        finish_pending();
        pending = Pending{std::move(fut), m};
        off = m;
        std::swap(pipe_, other_);
        {
          celv2::WallScope w(celv2::Wall::OtherSync);
          pipe_->sync_from(*other_);
        }
        continue;
      }
      try {
        shown = fut.get();
      } catch (const std::exception& e) {
        if (!pending) throw;
        // On the second pipeline (GPU memory is taken once coding starts): the mini-GOP again on the first one, which
        // holds the same state once the pending leaves are done, as without W3.
        fif_off(e.what());
        finish_pending();
        std::swap(pipe_, other_);
        other_.reset();
        shown = code_minigop(*pipe_, 0, m, last_ref, nullptr);
      }
    } else {
      shown = code_minigop(*pipe_, 0, m, last_ref, fif_ == 2 ? std::function<void()>([] {}) : nullptr);
    }
    finish_pending();
    for (Shown& s : shown) output(s.obus, s.display, s.recon, *s.src, s.type, s.qindex, s.bytes);
    last_ref = q(m - 1).f;
    end_group(m);
  }
  finish_pending();
  if (prep.valid()) {  // made but not reached: kept for the next chunk (a failure: the next chunk makes it as before)
    try {
      other_ = prep.get();
    } catch (const std::exception&) {
    }
  }
}

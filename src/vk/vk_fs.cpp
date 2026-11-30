#include "vk/vk_fs.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "vk_shaders/fs_refine.h"
#include "vk_shaders/fs_whole.h"

namespace celv2::vk {

namespace {

struct FsPlane {  // common.slang's Plane
  uint64_t p;
  int32_t stride, w, h;
  uint64_t phase;
};
static_assert(sizeof(FsPlane) == 32);
struct FsFrame {  // fs.slang's Frame
  FsPlane src, refs[7];
  uint64_t out, rowbest, mv, dbg, blk;
  int32_t sb_cols, nrefs;
};
static_assert(sizeof(FsFrame) == 304);
constexpr int kSearched = 169;  // fs.slang's: the blocks with min(w, h) >= 8
struct FsBlk {  // fs.slang's Blk
  int32_t b, x, y, w, h;
};
struct FsParams {  // frame_'s contents: the frame, then the searched-block table
  FsFrame f;
  FsBlk blk[kSearched];
};
static_assert(sizeof(FsParams) % 4 == 0 && offsetof(FsParams, blk) == sizeof(FsFrame));
struct FsPush {  // fs.slang's Push
  uint64_t f;
  int32_t row, u0, n, pad;
};
static_assert(sizeof(FsPush) == 24);

FsPlane plane(const DevPlane& d) { return {d.buf->addr + d.offset, d.stride, d.w, d.h, d.phase}; }

}  // namespace

FullSearch::FullSearch(Context& ctx)
    : ctx_(ctx),
      whole_(ctx.kernel(kSpv_fs_whole, sizeof(FsPush))),
      refine_(ctx.kernel(kSpv_fs_refine, sizeof(FsPush))) {
  whole_.name = "fs whole", refine_.name = "fs refine";
  frame_ = ctx.buffer(sizeof(FsParams));
  try {
    rowbest_ = ctx.buffer(kScratchBytes);
  } catch (...) {
    ctx.free(frame_);
    throw;
  }
}

FullSearch::~FullSearch() {
  ctx_.free(frame_), ctx_.free(rowbest_);
}

void FullSearch::frame(const DevPlane& src, const DevPlane* refs, int nrefs, int sb_cols, const Buffer& out,
                       const Buffer& mv, const Buffer* dbg) {
  FsParams p{};
  FsFrame& f = p.f;
  f.src = plane(src);
  for (int r = 0; r < nrefs; r++) f.refs[r] = plane(refs[r]);
  f.out = out.addr, f.rowbest = rowbest_.addr, f.mv = mv.addr, f.dbg = dbg ? dbg->addr : 0;
  f.blk = frame_.addr + offsetof(FsParams, blk);
  f.sb_cols = sb_cols, f.nrefs = nrefs;
  int n = 0;
  for (int b = 0; b < kSbBlocks; b++) {
    int x, y, w, h;
    sb_block_geom(b, &x, &y, &w, &h);
    if (std::min(w, h) < 8) continue;
    if (n < kSearched) p.blk[n] = {b, x, y, w, h};
    n++;
  }
  if (n != kSearched) throw std::logic_error("FullSearch: the searched-block table");
  ctx_.update(frame_, &p, sizeof p);
  sb_cols_ = sb_cols, nrefs_ = nrefs;
}

void FullSearch::row(int r) {
  const int units = sb_cols_ * nrefs_;
  for (int u0 = 0; u0 < units; u0 += kChunk) {
    const int n = std::min(kChunk, units - u0);
    const FsPush p{frame_.addr, r, u0, n, per_lane ? 1 : 0};
    ctx_.dispatch(whole_, &p, 129, static_cast<uint32_t>(n));
    ctx_.dispatch(refine_, &p, kSearched, static_cast<uint32_t>(n));
  }
}

}  // namespace celv2::vk

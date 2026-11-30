// Kind w's full search on the GPU (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md): shaders/fs.slang's
// kernels, their scratch and their parameters. The MVs equal rd_pass.cpp's full_search()'s.
#pragma once
#include <cstddef>
#include <cstdint>

#include "gpu/sb_blocks.h"
#include "vk/vk_kernels.h"

namespace celv2::vk {

class FullSearch {
 public:
  static constexpr int kChunk = 256;  // units (a superblock and a reference) a dispatch: the scratch's (a 1080p row: 1)
  static constexpr size_t kSbMvBytes = static_cast<size_t>(kSbBlocks) * 7 * 2 * sizeof(int16_t);  // a superblock's MVs
  // The scratch's bytes (a fixed part of an engine's VRAM).
  static constexpr size_t kScratchBytes = static_cast<size_t>(kChunk) * 169 * 129 * 4;  // rowbest (22 MB)
  // Builds the kernels and allocates the scratch; throws std::runtime_error (the CPU searches).
  explicit FullSearch(Context& ctx);
  ~FullSearch();
  FullSearch(const FullSearch&) = delete;
  FullSearch& operator=(const FullSearch&) = delete;
  // A frame's inputs, recorded in the open batch: the source and nrefs references (level 0, with their phases), the
  // engine's SbOut buffer (sb_cols superblocks a row) and mv, the output: full_search()'s array, kSbMvBytes a
  // superblock in raster order. dbg (tests): fs_refine's whole pel, 4 ints a superblock, reference and block.
  void frame(const DevPlane& src, const DevPlane* refs, int nrefs, int sb_cols, const Buffer& out, const Buffer& mv,
             const Buffer* dbg = nullptr);
  // Superblock row r's search, recorded in the open batch after the work that writes its SbOuts.
  void row(int r);
  bool per_lane = false;  // tests: fs_whole's per-lane atomics (the path of waves that span quadrants) on any GPU

 private:
  Context& ctx_;
  Kernel whole_, refine_;
  Buffer frame_, rowbest_;
  int sb_cols_ = 0, nrefs_ = 0;
};

}  // namespace celv2::vk

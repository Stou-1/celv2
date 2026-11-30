// The coder's MV stacks for the RD pass's MV price (docs/superpowers/specs/2026-11-15-mv-stack-price-design.md,
// docs/superpowers/specs/2026-11-16-priced-tree-in-coder-design.md).
// In the product: the recorder (BlockWriter::write_stacks() into an Out: per block coded, the first max_drl_bits + 1
// MVs of each single reference's stack, av2_find_mv_refs() as BlockWriter reads it, per 8x8 cell the block covers)
// and the grid the pass prices against (Grid::stack()); --alt p records the first tree's while trial_64() codes it.
// In a gate build (CMake CELV2_MVS_GATE) also the files:
//   X_MVS_OUT=<file>: every block of an inter frame as finally coded, per frame.
//   X_MVS_IN=<file>: the RD pass prices each single-reference trial's MV against the stack of the cell at its top
//     left (BlockWriter's estimate: NEARMV index + 1, or NEWMV index + 1 and mvd_comp_bits() of the difference to the
//     nearest entry); X_MVW: the weight on the difference bits (1.0); X_MVN=1: S_r[0], S_r[1] of each reference
//     with an engine candidate also tried.
//   "{q}" in either file name: the --qindex.
// A frame is found by its display order hint and its references' (a GOP trial codes a frame twice, with other
// references); the first record of a key, and of a cell, wins.
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace celv2::mvs {

constexpr int kMaxMvs = 6;  // MAX_REF_MV_STACK_SIZE

// The recorded stacks of blocks as they are coded (from any tile row thread).
struct Out {
  uint64_t key = 0;  // X_MVS_OUT's frame key
  int cols = 0, rows = 0, nref = 0, nmv = 0;  // the frame's 8x8 cells; references and MVs per stack
  std::mutex mu;
  std::vector<int16_t> recs;  // a block: x0, y0, x1, y1 (cells, x1 / y1 past its last), then nref x nmv x (row, col)
  void add(int x0, int y0, int x1, int y1, const int16_t* mvs);
};

// Stacks per 8x8 cell of a window of the frame (x0, y0: its first cell), pointing into the records they came from.
struct Grid {
  int x0 = 0, y0 = 0, cols = 0, rows = 0, nref = 0, nmv = 0;
  std::vector<const int16_t*> cell;  // nref x nmv x (row, col); null: no block wrote it
  // The stack of reference r in the frame's cell (cx, cy); null where there is none.
  const int16_t* stack(int cx, int cy, int r) const {
    cx -= x0, cy -= y0;
    if (cx < 0 || cy < 0 || cx >= cols || cy >= rows || r >= nref) return nullptr;
    const int16_t* const c = cell[static_cast<size_t>(cy) * cols + cx];
    return c ? c + r * nmv * 2 : nullptr;
  }
};
// The window (x0, y0, cols, rows) of records recs (Out's layout): each cell the first record over it.
void fill(Grid& g, int x0, int y0, int cols, int rows, int nref, int nmv, const std::vector<int16_t>& recs);

#ifdef CELV2_MVS_GATE
uint64_t frame_key(int display, const std::vector<int>& ref_hints);
void init(int qindex);  // once per process: opens X_MVS_OUT, loads X_MVS_IN
bool writing();
bool reading();    // X_MVS_IN set
bool trials();     // X_MVN=1
double weight();   // X_MVW
void write(const Out& o);
std::unique_ptr<const Grid> grid(uint64_t key);  // null: X_MVS_IN unset, or the frame is not in it
#else
inline double weight() { return 1.0; }
#endif

}  // namespace celv2::mvs

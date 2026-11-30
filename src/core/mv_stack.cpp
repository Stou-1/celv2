#include "core/mv_stack.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace celv2::mvs {

void Out::add(int x0, int y0, int x1, int y1, const int16_t* mvs) {
  const std::lock_guard<std::mutex> lock(mu);
  for (const int v : {x0, y0, x1, y1}) recs.push_back(static_cast<int16_t>(v));
  recs.insert(recs.end(), mvs, mvs + nref * nmv * 2);
}

void fill(Grid& g, int x0, int y0, int cols, int rows, int nref, int nmv, const std::vector<int16_t>& recs) {
  g.x0 = x0, g.y0 = y0, g.cols = cols, g.rows = rows, g.nref = nref, g.nmv = nmv;
  g.cell.assign(static_cast<size_t>(cols) * rows, nullptr);
  const size_t len = 4 + static_cast<size_t>(nref) * nmv * 2;
  for (size_t at = 0; at + len <= recs.size(); at += len) {
    const int16_t* const r = &recs[at];
    for (int y = std::max<int>(r[1], y0); y < std::min<int>(r[3], y0 + rows); y++)
      for (int x = std::max<int>(r[0], x0); x < std::min<int>(r[2], x0 + cols); x++) {
        const int16_t*& c = g.cell[static_cast<size_t>(y - y0) * cols + (x - x0)];
        if (!c) c = r + 4;  // the first block coded over the cell (4x4 / 8x4 / 4x8: the first)
      }
  }
}

#ifdef CELV2_MVS_GATE
namespace {

struct Frame {
  int cols, rows, nref, nmv;
  std::vector<int16_t> recs;  // Out::recs
};

// The process's files. A record: the key (8 bytes), cols, rows, nref, nmv, the int16 count (4 bytes each), the int16s.
struct State {
  std::once_flag once;
  FILE* out = nullptr;
  std::mutex out_mu;
  std::unordered_map<uint64_t, Frame> in;  // filled once in init(), then only read
  bool reading = false;
  std::atomic<int> asked{0}, found{0};
  ~State() {
    if (out) std::fclose(out);
    if (reading) std::fprintf(stderr, "celv2 mvs: X_MVS_IN held %d of the %d inter frames the pass asked for\n", found.load(), asked.load());
  }
} g;

std::string named(const char* e, int qindex) {
  std::string s = e;
  const size_t at = s.find("{q}");
  if (at != std::string::npos) s.replace(at, 3, std::to_string(qindex));
  return s;
}

}  // namespace

uint64_t frame_key(int display, const std::vector<int>& ref_hints) {
  uint64_t k = 0xcbf29ce484222325ull;
  auto mix = [&](int64_t v) { k = (k ^ static_cast<uint64_t>(v)) * 0x100000001b3ull; };
  mix(display);
  mix(static_cast<int64_t>(ref_hints.size()));
  for (const int h : ref_hints) mix(h);
  return k;
}

void init(int qindex) {
  std::call_once(g.once, [&] {
    if (const char* e = std::getenv("X_MVS_OUT"); e && *e) {
      const std::string p = named(e, qindex);
      if (!(g.out = std::fopen(p.c_str(), "wb"))) throw std::runtime_error("X_MVS_OUT: cannot write " + p);
    }
    if (const char* e = std::getenv("X_MVS_IN"); e && *e) {
      const std::string p = named(e, qindex);
      FILE* const f = std::fopen(p.c_str(), "rb");
      if (!f) throw std::runtime_error("X_MVS_IN: cannot read " + p);
      int64_t key;
      int32_t h[5];
      while (std::fread(&key, 8, 1, f) == 1 && std::fread(h, 4, 5, f) == 5) {
        Frame fr{h[0], h[1], h[2], h[3], std::vector<int16_t>(static_cast<size_t>(h[4]))};
        if (std::fread(fr.recs.data(), 2, fr.recs.size(), f) != fr.recs.size()) {
          std::fclose(f);
          throw std::runtime_error("X_MVS_IN: truncated " + p);
        }
        g.in.emplace(static_cast<uint64_t>(key), std::move(fr));  // the first of a key wins
      }
      std::fclose(f);
      g.reading = true;
    }
  });
}

bool writing() { return g.out != nullptr; }

bool reading() {
  static const bool on = std::getenv("X_MVS_IN") && *std::getenv("X_MVS_IN");
  return on;
}

bool trials() {
  static const bool on = std::getenv("X_MVN") && std::atoi(std::getenv("X_MVN")) == 1;
  return on;
}

double weight() {
  static const double w = std::getenv("X_MVW") ? std::atof(std::getenv("X_MVW")) : 1.0;
  return w;
}

void write(const Out& o) {
  if (!g.out) return;
  const int64_t key = static_cast<int64_t>(o.key);
  const int32_t h[5] = {o.cols, o.rows, o.nref, o.nmv, static_cast<int32_t>(o.recs.size())};
  const std::lock_guard<std::mutex> lock(g.out_mu);
  if (std::fwrite(&key, 8, 1, g.out) != 1 || std::fwrite(h, 4, 5, g.out) != 5 ||
      std::fwrite(o.recs.data(), 2, o.recs.size(), g.out) != o.recs.size() || std::fflush(g.out))
    throw std::runtime_error("X_MVS_OUT: write failed");
}

std::unique_ptr<const Grid> grid(uint64_t key) {
  if (!g.reading) return nullptr;
  g.asked++;
  const auto it = g.in.find(key);
  if (it == g.in.end()) return nullptr;
  g.found++;
  const Frame& f = it->second;
  auto out = std::make_unique<Grid>();
  fill(*out, 0, 0, f.cols, f.rows, f.nref, f.nmv, f.recs);
  return out;
}
#endif

}  // namespace celv2::mvs

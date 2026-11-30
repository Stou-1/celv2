// The intra prediction of a whole block, for the RD pass (the speed-first spec's step 1, C18 (c)): the same values
// as intra_pred() and dc_value() (gpu/intra_common.h, which the shaders port sample by sample), computed from the
// block's edges read once instead of through the clamped accessor for every sample.
#pragma once
#include <cstdint>
#include <cstring>

#include "gpu/intra_common.h"

namespace celv2 {

// pred (stride w) = the w x h block at (x, y) predicted by `mode` (IntraMode order); w, h up to 64.
// C3 (exact speedups): DC, V and H as fills; Smooth's division by w + h + 2 as an exact multiply-shift, SmoothV's and
// SmoothH's by a power of two as a shift; the directional z1 / z3 rows from edges padded past `last` with its value
// (the clamps as plain reads). The same integers as before (test_gpu_intra checks every sample against intra_pred()).
inline void intra_pred_block(const Plane& s, int x, int y, int w, int h, int mode, uint8_t* pred) {
  const int last = w + h - 1;
  int above_buf[1 + 64 + 64 + 2], left_buf[1 + 64 + 64 + 2];
  int* const a = above_buf + 1;  // a[k] = edge_above(k), k = -1 .. last; past last, a[last] (z1's clamp)
  int* const l = left_buf + 1;
  for (int k = -1; k <= last; k++) a[k] = edge_above(s, x, y, k), l[k] = edge_left(s, x, y, k);
  for (int k = last + 1; k <= 64 + 64; k++) a[k] = a[last], l[k] = l[last];
  auto put = [&](auto f) {
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++) pred[i * w + j] = static_cast<uint8_t>(f(i, j));
  };
  auto log2_of = [](int v) {  // v a power of two, else -1
    int k = 0;
    while ((1 << k) < v) k++;
    return (1 << k) == v ? k : -1;
  };
  switch (mode) {
    case 0: {  // DC
      const bool has_a = y > 0, has_l = x > 0;
      int sum = 0, n = 0;
      if (has_a)
        for (int j = 0; j < w; j++) sum += a[j], n++;
      if (has_l)
        for (int i = 0; i < h; i++) sum += l[i], n++;
      const int dc = n ? (sum + n / 2) / n : 128;
      std::memset(pred, dc, static_cast<size_t>(w) * h);
      return;
    }
    case 1: {  // V (edge_above is 128 at the top, as intra_pred)
      for (int j = 0; j < w; j++) pred[j] = static_cast<uint8_t>(a[j]);
      for (int i = 1; i < h; i++) std::memcpy(pred + i * w, pred, w);
      return;
    }
    case 2:  // H
      for (int i = 0; i < h; i++) std::memset(pred + i * w, l[i], w);
      return;
    case 3: {  // Smooth: n / den = (n m) >> 32, m = ceil(2^32 / den), exact as n den < 2^32 (n < 2^16, den <= 130)
      const int tr = a[w - 1], bl = l[h - 1], den = w + h + 2;
      const uint64_t m = ((uint64_t{1} << 32) + den - 1) / den;
      return put([&](int i, int j) {
        const int n = (h - i) * a[j] + (i + 1) * bl + (w - j) * l[i] + (j + 1) * tr + den / 2;
        return static_cast<int>((static_cast<uint64_t>(n) * m) >> 32);
      });
    }
    case 4: {  // SmoothV (the sums are not negative: / h as >> log2 h)
      const int sh = log2_of(h);
      if (sh < 0) return put([&](int i, int j) { return ((h - 1 - i) * a[j] + (i + 1) * l[h - 1] + h / 2) / h; });
      return put([&](int i, int j) { return ((h - 1 - i) * a[j] + (i + 1) * l[h - 1] + h / 2) >> sh; });
    }
    case 5: {  // SmoothH
      const int sh = log2_of(w);
      if (sh < 0) return put([&](int i, int j) { return ((w - 1 - j) * l[i] + (j + 1) * a[w - 1] + w / 2) / w; });
      return put([&](int i, int j) { return ((w - 1 - j) * l[i] + (j + 1) * a[w - 1] + w / 2) >> sh; });
    }
    case 6:  // Paeth
      return put([&](int i, int j) {
        const int av = a[j], lv = l[i], tl = a[-1], base = av + lv - tl;
        const int pa = base > av ? base - av : av - base, pl = base > lv ? base - lv : lv - base;
        const int ptl = base > tl ? base - tl : tl - base;
        return pl <= pa && pl <= ptl ? lv : pa <= ptl ? av : tl;
      });
    default: {  // directional, as dir_pred()
      const int angles[6] = {45, 67, 113, 135, 157, 203};
      const int angle = angles[mode - 7];
      if (angle < 90) {  // a row: one shift, a run of the padded edge (base + 1 <= h + w <= 128)
        const int d = dr_derivative(angle);
        for (int i = 0; i < h; i++) {
          const int pos = (i + 1) * d, b0 = pos >> 6, shift = (pos & 63) >> 1;
          const int* const e = a + b0;
          uint8_t* const out = pred + i * w;
          for (int j = 0; j < w; j++) out[j] = static_cast<uint8_t>((e[j] * (32 - shift) + e[j + 1] * shift + 16) >> 5);
        }
        return;
      }
      if (angle > 180) {  // a column likewise, from the left edge
        const int d = dr_derivative(270 - angle);
        for (int j = 0; j < w; j++) {
          const int pos = (j + 1) * d, b0 = pos >> 6, shift = (pos & 63) >> 1;
          const int* const e = l + b0;
          for (int i = 0; i < h; i++) pred[i * w + j] = static_cast<uint8_t>((e[i] * (32 - shift) + e[i + 1] * shift + 16) >> 5);
        }
        return;
      }
      const int dx = dr_derivative(180 - angle), dy = dr_derivative(angle - 90);
      return put([&](int i, int j) {
        const int px = (j << 6) - (i + 1) * dx;
        const int bx = px >= 0 ? px >> 6 : -((-px + 63) >> 6);
        if (bx >= -1) {
          const int shift = (px - bx * 64) >> 1;
          return (a[bx] * (32 - shift) + a[bx + 1] * shift + 16) >> 5;
        }
        const int py = (i << 6) - (j + 1) * dy;
        const int by = py >= 0 ? py >> 6 : -((-py + 63) >> 6);
        const int shift = (py - by * 64) >> 1;
        const int b0 = by < -1 ? -1 : by, b1 = by + 1 < -1 ? -1 : by + 1;
        return (l[b0] * (32 - shift) + l[b1] * shift + 16) >> 5;
      });
    }
  }
}

}  // namespace celv2

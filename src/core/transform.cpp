#include "core/transform.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "core/lee_table.h"
#include "core/profile.h"

extern "C" {
#include "av2/common/av2_txfm.h"
#include "av2/common/common_data.h"
#include "av2/common/txb_common.h"
}

namespace {

// Lee's odd-half factors 1 / (2 cos(pi (2i+1) / (2n))), i < n/2, for n = 2..64, by log2 n.
constexpr const auto& kLee = kLeeTable;

constexpr int log2_of(int n) { return n <= 1 ? 0 : 1 + log2_of(n / 2); }

// Unnormalised DCT-II X[k] = sum_i x[i] cos(pi (2i+1) k / (2n)) of `lanes` signals at once, in
// place: x[i * lanes + l] is sample i of signal l. Lee's recursion: the even outputs are the
// half-length DCT of a[i] = x[i] + x[n-1-i]; the odd ones are X[2m+1] = C[m] + C[m+1], C being the
// half-length DCT of (x[i] - x[n-1-i]) / (2 cos(pi (2i+1) / (2n))). Every step loops over the
// lanes, so it vectorises; the size is a template argument so the small ones unroll. tmp holds
// 2 * n * lanes floats.
// L > 0: that many lanes, known when compiled (4 and 8: the loops unroll into whole vectors; the same per-lane
// operations, so the same values); 0: `lanes_rt`.
template <int N, int L = 0>
void dct_lanes(float* x, int lanes_rt, float* tmp) {
  const int lanes = L ? L : lanes_rt;
  if constexpr (N == 2) {  // X[0] = x0 + x1, X[1] = (x0 - x1) / (2 cos(pi/4)); saves the n = 1 calls
    const float f = kLee[1][0];
    for (int l = 0; l < lanes; l++) {
      const float a = x[l], b = x[lanes + l];
      x[l] = a + b;
      x[lanes + l] = (a - b) * f;
    }
  } else {
    constexpr int h = N / 2;
    constexpr int lg = log2_of(N);  // a constant: MSVC called log2_of at run time
    const float* f = kLee[lg].data();
    float* a = tmp;
    float* c = tmp + h * lanes;
    for (int i = 0; i < h; i++) {
      const float* p = x + i * lanes;
      const float* q = x + (N - 1 - i) * lanes;
      float* pa = a + i * lanes;
      float* pc = c + i * lanes;
      const float fi = f[i];
      for (int l = 0; l < lanes; l++) {
        pa[l] = p[l] + q[l];
        pc[l] = (p[l] - q[l]) * fi;
      }
    }
    float* const next = tmp + N * lanes;
    dct_lanes<h, L>(a, lanes, next);
    dct_lanes<h, L>(c, lanes, next);
    for (int m = 0; m < h; m++) {
      const float* pa = a + m * lanes;
      const float* c0 = c + m * lanes;
      float* e = x + 2 * m * lanes;
      float* o = e + lanes;
      for (int l = 0; l < lanes; l++) e[l] = pa[l];
      if (m + 1 < h) {
        const float* c1 = c0 + lanes;
        for (int l = 0; l < lanes; l++) o[l] = c0[l] + c1[l];
      } else {
        for (int l = 0; l < lanes; l++) o[l] = c0[l];
      }
    }
  }
}

// The first K outputs of dct_lanes<N, L>, in place in x[0 .. K * lanes): the outputs past K are not computed. None of
// the first K depends on them, so theirs are the same operations (fwd_dct_avx512's dct16 prunes alike).
template <int N, int K, int L>
void dct_first(float* x, int lanes_rt, float* tmp) {
  if constexpr (K >= N) {
    dct_lanes<N, L>(x, lanes_rt, tmp);
  } else if constexpr (N == 2) {  // K == 1
    const int lanes = L ? L : lanes_rt;
    for (int l = 0; l < lanes; l++) x[l] = x[l] + x[lanes + l];
  } else {
    const int lanes = L ? L : lanes_rt;
    constexpr int h = N / 2;
    constexpr int ka = (K + 1) / 2;                                // X[2m] = A[m], 2m < K
    constexpr int kc = K < 2 ? 0 : K / 2 + 1 > h ? h : K / 2 + 1;  // X[2m+1] = C[m] + C[m+1], 2m+1 < K
    constexpr int lg = log2_of(N);
    const float* f = kLee[lg].data();
    float* a = tmp;
    float* c = tmp + h * lanes;
    for (int i = 0; i < h; i++) {
      const float* p = x + i * lanes;
      const float* q = x + (N - 1 - i) * lanes;
      float* pa = a + i * lanes;
      float* pc = c + i * lanes;
      const float fi = f[i];
      for (int l = 0; l < lanes; l++) {
        pa[l] = p[l] + q[l];
        if constexpr (kc > 0) pc[l] = (p[l] - q[l]) * fi;
      }
    }
    float* const next = tmp + N * lanes;
    dct_first<h, ka, L>(a, lanes, next);
    if constexpr (kc > 0) dct_first<h, kc, L>(c, lanes, next);
    for (int m = 0; m < ka; m++) {
      const float* pa = a + m * lanes;
      float* e = x + 2 * m * lanes;
      for (int l = 0; l < lanes; l++) e[l] = pa[l];
    }
    for (int m = 0; 2 * m + 1 < K; m++) {
      const float* c0 = c + m * lanes;
      float* o = x + (2 * m + 1) * lanes;
      if (m + 1 < h) {
        const float* c1 = c0 + lanes;
        for (int l = 0; l < lanes; l++) o[l] = c0[l] + c1[l];
      } else {
        for (int l = 0; l < lanes; l++) o[l] = c0[l];
      }
    }
  }
}

template <int L>
void dct_lanes_n(float* x, int n, int lanes, float* tmp) {
  switch (n) {
    case 4: return dct_lanes<4, L>(x, lanes, tmp);
    case 8: return dct_lanes<8, L>(x, lanes, tmp);
    case 16: return dct_lanes<16, L>(x, lanes, tmp);
    case 32: return dct_lanes<32, L>(x, lanes, tmp);
    case 64: return dct_first<64, 32, L>(x, lanes, tmp);  // fwd_dct_avx2 keeps 32 of a 64-point pass's outputs
  }
  throw std::invalid_argument("dct_lanes: size");
}

void dct_lanes(float* x, int n, int lanes, float* tmp) {
  if (lanes == 4) return dct_lanes_n<4>(x, n, lanes, tmp);
  if (lanes == 8) return dct_lanes_n<8>(x, n, lanes, tmp);
  if (lanes == 16) return dct_lanes_n<16>(x, n, lanes, tmp);
  if (lanes == 32) return dct_lanes_n<32>(x, n, lanes, tmp);
  if (lanes == 64) return dct_lanes_n<64>(x, n, lanes, tmp);
  dct_lanes_n<0>(x, n, lanes, tmp);
}

// 8 / 4 floats of s, or 8 / 4 int16 converted (exact).
inline __m256 load8(const float* s) { return _mm256_loadu_ps(s); }
inline __m256 load8(const int16_t* s) {
  return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s))));
}
inline __m128 load4(const float* s) { return _mm_loadu_ps(s); }
inline __m128 load4(const int16_t* s) { return _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s)))); }

// d[c * dst_stride + r] = s[r * src_stride + c] for an 8x8 block (S float, or int16 converted on the load).
template <class S>
void transpose8(const S* s, int src_stride, float* d, int dst_stride) {
  __m256 r[8], t[8];
  for (int i = 0; i < 8; i++) r[i] = load8(s + i * src_stride);
  for (int i = 0; i < 8; i += 2) t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]), t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
  for (int i = 0; i < 8; i += 4) {
    r[i] = _mm256_shuffle_ps(t[i], t[i + 2], 0x44), r[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xee);
    r[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44), r[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xee);
  }
  for (int i = 0; i < 4; i++) {
    _mm256_storeu_ps(d + i * dst_stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x20));
    _mm256_storeu_ps(d + (i + 4) * dst_stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x31));
  }
}

// The same for a 4x4 block.
template <class S>
void transpose4(const S* s, int src_stride, float* d, int dst_stride) {
  __m128 r0 = load4(s), r1 = load4(s + src_stride), r2 = load4(s + 2 * src_stride), r3 = load4(s + 3 * src_stride);
  _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
  _mm_storeu_ps(d, r0), _mm_storeu_ps(d + dst_stride, r1), _mm_storeu_ps(d + 2 * dst_stride, r2),
      _mm_storeu_ps(d + 3 * dst_stride, r3);
}

// d[c * dst_stride + r] = s[r * src_stride + c] for an h x w block: 8x8 blocks where both divide, else 4x4 (every
// transform size is a multiple of 4).
template <class S>
void transpose(const S* s, int src_stride, float* d, int dst_stride, int h, int w) {
  if (h % 8 == 0 && w % 8 == 0) {
    for (int r = 0; r < h; r += 8)
      for (int c = 0; c < w; c += 8) transpose8(s + r * src_stride + c, src_stride, d + c * dst_stride + r, dst_stride);
    return;
  }
  for (int r = 0; r < h; r += 4)
    for (int c = 0; c < w; c += 4) transpose4(s + r * src_stride + c, src_stride, d + c * dst_stride + r, dst_stride);
}

}  // namespace

const float* lee_table() { return kLee[0].data(); }  // transform_avx512.cpp

bool simd_avx512() {
  static const bool on = [] {
    if (const char* e = std::getenv("CELV2_SIMD"); e && (!std::strcmp(e, "avx2") || !std::strcmp(e, "scalar"))) return false;
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    if (!(r[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;  // OSXSAVE; the OS saves YMM, opmask and ZMM
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 16)) && (r[1] & (1 << 30)) && (r[1] & (1u << 31));  // AVX512F, BW, VL
  }();
  return on;
}

void fwd_dct(const int16_t* residual, int stride, TX_SIZE tx, double scale, tran_low_t* out) {
  celv2::HotScope prof(celv2::Stage::Transform);
  if (simd_avx512() && fwd_dct_avx512(residual, stride, tx, scale, out)) return;
  fwd_dct_avx2(residual, stride, tx, scale, out);
}

void fwd_dct_avx2(const int16_t* residual, int stride, TX_SIZE tx, double scale, tran_low_t* out) {
  const int w = tx_size_wide[tx], h = tx_size_high[tx];
  const int cw = w > 32 ? 32 : w, ch = h > 32 ? 32 : h;
  alignas(32) float rows[64 * 64];  // [x][y]: sample x of row y
  alignas(32) float tmp[2 * 64 * 64];
  transpose(residual, stride, rows, h, h, w);  // int16 to float (exact) on the transpose's loads
  dct_lanes(rows, w, h, tmp);  // rows[u * h + y]: horizontal frequency u of row y
  alignas(32) float cols[64 * 32];  // [y][u]: the kept horizontal frequencies, row by row
  transpose(rows, h, cols, cw, cw, h);
  dct_lanes(cols, h, cw, tmp);  // cols[v * cw + u]
  // Orthonormal scale: the horizontal factor per column, the vertical one (with the AVM coefficient
  // scale) per row.
  alignas(32) float ku[32];
  ku[0] = static_cast<float>(std::sqrt(1.0 / w));
  for (int u = 1; u < cw; u++) ku[u] = static_cast<float>(std::sqrt(2.0 / w));
  const float kv0 = static_cast<float>(scale * std::sqrt(1.0 / h));
  const float kv = static_cast<float>(scale * std::sqrt(2.0 / h));
  // Round half away from zero, like lround (a call per value). Eight at a time: the same products, the same +-0.5
  // by the sign test, the same truncation.
  for (int v = 0; v < ch; v++) {
    const float k = v ? kv : kv0;
    const float* const row = cols + v * cw;
    tran_low_t* const o = out + v * cw;
    int u = 0;
    for (; u + 8 <= cw; u += 8) {
      const __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(row + u), _mm256_load_ps(ku + u)), _mm256_set1_ps(k));
      const __m256 half = _mm256_blendv_ps(_mm256_set1_ps(-0.5f), _mm256_set1_ps(0.5f), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GE_OQ));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + u), _mm256_cvttps_epi32(_mm256_add_ps(x, half)));
    }
    for (; u < cw; u++) {
      const float x = row[u] * ku[u] * k;
      o[u] = static_cast<tran_low_t>(x + (x >= 0 ? 0.5f : -0.5f));
    }
  }
}

namespace {

// AVM's forward kernel of one 1D type and size (rows: output frequency, columns: input sample).
const int* fwd_kernel(int kind, int n) {
  switch (kind) {
    case DCT2: return n == 4 ? tx_kernel_dct2_size4[FWD_TXFM][0] : n == 8 ? tx_kernel_dct2_size8[FWD_TXFM][0]
                    : n == 16 ? tx_kernel_dct2_size16[FWD_TXFM][0] : tx_kernel_dct2_size32[FWD_TXFM][0];
    case DST7: return n == 4 ? tx_kernel_adst_size4[FWD_TXFM][0] : n == 8 ? tx_kernel_adst_size8[FWD_TXFM][0]
                    : tx_kernel_adst_size16[FWD_TXFM][0];
    case DCT8: return n == 4 ? tx_kernel_fdst_size4[FWD_TXFM][0] : n == 8 ? tx_kernel_fdst_size8[FWD_TXFM][0]
                    : tx_kernel_fdst_size16[FWD_TXFM][0];
    default: return nullptr;  // IDT: a scale
  }
}

// One pass over `line` vectors of n samples (sample k of vector i at src[i + k * line]); vector i's
// coefficients go to dst[i * n ..]. fwd_transform_1d_c with no skipped lines.
void fwd_1d(const int* src, int* dst, int shift, int line, int n, int kind) {
  const int offset = shift > 0 ? 1 << (shift - 1) : 0;  // int sums, as fwd_txfm_*_c
  const int* const mat = fwd_kernel(kind, n);
  const int idt = n == 4 ? 128 : n == 8 ? 181 : n == 16 ? 256 : 362;  // fwd_txfm_idtx_size*_c
  for (int i = 0; i < line; i++)
    for (int j = 0; j < n; j++) {
      int s = 0;
      if (!mat)
        s = src[i + j * line] * idt;
      else
        for (int k = 0; k < n; k++) s += src[i + k * line] * mat[j * n + k];
      dst[i * n + j] = static_cast<int>((s + offset) >> shift);
    }
}

// fwd_1d with vectors i .. i+L-1 in the lanes (L 8, or 4 when line is 4): each lane the same int products and sums
// (wrapping alike), offset and arithmetic shift, then transposed to dst[i * n + j] (moves only, so bit for bit).
template <int L>
void fwd_1d_lanes(const int* src, int* dst, int shift, int line, int n, int kind) {
  using V = std::conditional_t<L == 8, __m256i, __m128i>;
  auto load = [](const int* p) {
    if constexpr (L == 8) return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    else return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  };
  auto set1 = [](int x) {
    if constexpr (L == 8) return _mm256_set1_epi32(x);
    else return _mm_set1_epi32(x);
  };
  auto mul = [](V a, V b) {
    if constexpr (L == 8) return _mm256_mullo_epi32(a, b);
    else return _mm_mullo_epi32(a, b);
  };
  auto add = [](V a, V b) {
    if constexpr (L == 8) return _mm256_add_epi32(a, b);
    else return _mm_add_epi32(a, b);
  };
  const __m128i sh = _mm_cvtsi32_si128(shift);
  auto round_store = [&](int* p, V s) {
    if constexpr (L == 8) _mm256_store_si256(reinterpret_cast<__m256i*>(p), _mm256_sra_epi32(s, sh));
    else _mm_store_si128(reinterpret_cast<__m128i*>(p), _mm_sra_epi32(s, sh));
  };
  const V offset = set1(shift > 0 ? 1 << (shift - 1) : 0);
  const int* const mat = fwd_kernel(kind, n);
  const int idt = n == 4 ? 128 : n == 8 ? 181 : n == 16 ? 256 : 362;
  alignas(32) int t[32 * L];  // t[j * L + l]: coefficient j of vector i + l
  for (int i = 0; i < line; i += L) {
    for (int j = 0; j < n; j++) {
      V s;
      if (!mat) {
        s = mul(load(src + i + j * line), set1(idt));
      } else {
        s = mul(load(src + i), set1(mat[j * n]));
        for (int k = 1; k < n; k++) s = add(s, mul(load(src + i + k * line), set1(mat[j * n + k])));
      }
      round_store(t + j * L, add(s, offset));
    }
    // The float transpose moves 32-bit patterns only (MSVC: no type-based aliasing).
    transpose(reinterpret_cast<const float*>(t), L, reinterpret_cast<float*>(dst + i * n), n, n, L);
  }
}

void fwd_1d_avx2(const int* src, int* dst, int shift, int line, int n, int kind) {
  if (line == 4) return fwd_1d_lanes<4>(src, dst, shift, line, n, kind);
  fwd_1d_lanes<8>(src, dst, shift, line, n, kind);
}

// The encoder's pass: AVX2, or the scalar reference with CELV2_SIMD=scalar.
void fwd_pass(const int* src, int* dst, int shift, int line, int n, int kind) {
  static const bool scalar = [] {
    const char* e = std::getenv("CELV2_SIMD");
    return e && !std::strcmp(e, "scalar");
  }();
  if (scalar) return fwd_1d(src, dst, shift, line, n, kind);
  fwd_1d_avx2(src, dst, shift, line, n, kind);
}

}  // namespace

namespace celv2::kern {  // tests/checkasm
void fwd_1d_c(const int* src, int* dst, int shift, int line, int n, int kind) { ::fwd_1d(src, dst, shift, line, n, kind); }
void fwd_1d_avx2(const int* src, int* dst, int shift, int line, int n, int kind) { ::fwd_1d_avx2(src, dst, shift, line, n, kind); }
}  // namespace celv2::kern

void fwd_transform(const int16_t* residual, int stride, TX_SIZE tx, TX_TYPE type, tran_low_t* out) {
  celv2::HotScope prof(celv2::Stage::Transform);
  const int w = tx_size_wide[tx], h = tx_size_high[tx];
  int in[32 * 32], buf[32 * 32];
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) in[y * w + x] = residual[y * stride + x];
  fwd_pass(in, buf, fwd_tx_shift[tx][0], w, h, g_ver_tx_type[type]);   // columns
  fwd_pass(buf, in, fwd_tx_shift[tx][1], h, w, g_hor_tx_type[type]);   // rows: in[v * w + u]
  const bool sqrt2 = (tx_size_wide_log2[tx] + tx_size_high_log2[tx]) & 1;
  for (int i = 0; i < w * h; i++)
    out[i] = sqrt2 ? round_shift(static_cast<int64_t>(in[i]) * NewSqrt2, NewSqrt2Bits) : in[i];
}

#ifdef CELV2_ORACLE
void fwd_long(const int16_t* residual, int stride, TX_SIZE tx, TX_TYPE type, tran_low_t* out) {
  const int w = tx_size_wide[tx], h = tx_size_high[tx], cw = std::min(w, 32), ch = std::min(h, 32);
  std::vector<int> in(w * h), buf(w * h);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) in[y * w + x] = residual[y * stride + x];
  auto pass = [](const int* src, int* dst, int shift, int line, int n, int kind) {
    if (n != 64) return fwd_1d(src, dst, shift, line, n, kind);
    const int offset = shift > 0 ? 1 << (shift - 1) : 0;
    for (int i = 0; i < line; i++)
      for (int j = 0; j < n; j++) {
        int64_t s = 0;
        for (int k = 0; k < n; k++) s += static_cast<int64_t>(src[i + k * line]) * tx_kernel_dct2_size64[FWD_TXFM][j][k];
        dst[i * n + j] = static_cast<int>((s + offset) >> shift);
      }
  };
  pass(in.data(), buf.data(), fwd_tx_shift[tx][0], w, h, g_ver_tx_type[type]);
  pass(buf.data(), in.data(), fwd_tx_shift[tx][1], h, w, g_hor_tx_type[type]);
  const bool sqrt2 = (tx_size_wide_log2[tx] + tx_size_high_log2[tx]) & 1;
  for (int v = 0; v < ch; v++)
    for (int u = 0; u < cw; u++) {
      const int x = in[v * w + u];
      out[v * cw + u] = sqrt2 ? round_shift(static_cast<int64_t>(x) * NewSqrt2, NewSqrt2Bits) : x;
    }
}
#endif

TX_TYPE most_compact(const int16_t* residual, int stride, TX_SIZE tx, const TX_TYPE* types, int n, tran_low_t* out) {
  celv2::HotScope prof(celv2::Stage::Transform);
  const int w = tx_size_wide[tx], h = tx_size_high[tx];
  const bool sqrt2 = (tx_size_wide_log2[tx] + tx_size_high_log2[tx]) & 1;
  int in[16 * 16], cols[4][16 * 16], row[16 * 16];
  bool have[4] = {};
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) in[y * w + x] = residual[y * stride + x];
  int64_t least = INT64_MAX;
  TX_TYPE best = types[0];
  for (int k = 0; k < n; k++) {
    const int v = g_ver_tx_type[types[k]];  // DCT2, IDT, DST7 or DCT8
    if (!have[v]) fwd_pass(in, cols[v], fwd_tx_shift[tx][0], w, h, v), have[v] = true;
    fwd_pass(cols[v], row, fwd_tx_shift[tx][1], h, w, g_hor_tx_type[types[k]]);
    int64_t l1 = 0;
    for (int i = 0; i < w * h; i++) l1 += std::abs(row[i]);  // the sqrt(2) step scales every type alike
    if (l1 < least) {
      least = l1, best = types[k];
      for (int i = 0; i < w * h; i++)
        out[i] = sqrt2 ? round_shift(static_cast<int64_t>(row[i]) * NewSqrt2, NewSqrt2Bits) : row[i];
    }
  }
  return best;
}
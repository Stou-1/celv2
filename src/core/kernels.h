// SIMD kernels that live in anonymous namespaces, reachable for tests/checkasm (design
// docs/superpowers/specs/2026-11-26-checkasm-determinism-design.md section 4.2, user ruling Q2). Each is a
// forwarding function defined beside its kernel, so the encoder's own calls (and their inlining) stay as they were.
#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {
#include "av2/common/av2_common_int.h"
#include "av2/common/scan.h"
}

namespace celv2::kern {

// tpl.cpp: SAD of a 16x16 / 8x8 block of 8-bit samples.
int tpl_sad16(const uint8_t* a, int as, const uint8_t* b, int bs);
int tpl_sad8(const uint8_t* a, int as, const uint8_t* b, int bs);

// cdef_search.cpp: sum of min(a[g], b[g]) over g < n, or the partial sum once one at g % 64 == 60 reaches stop.
int64_t cdef_min_sum(const int64_t* a, const int64_t* b, int n, int64_t stop);

// encoder.cpp: sum of |4x4 Hadamard(src - dst)| over a w x h block (multiples of 4, samples of 10 bits at most).
int64_t satd_src(const uint8_t* s, ptrdiff_t ss, const uint16_t* d, ptrdiff_t ds, int w, int h);
int64_t satd_src(const uint16_t* s, ptrdiff_t ss, const uint16_t* d, ptrdiff_t ds, int w, int h);

// codec_state.cpp: squared error of a packed bs x bs block f (bs 8 or 4) to the source at o, stride os.
int64_t block_sse(const uint16_t* f, int bs, const uint8_t* o, int os);
int64_t block_sse(const uint16_t* f, int bs, const uint16_t* o, int os);

// quant.cpp: TCQ's magnitudes in steps and end of block (n a multiple of 4), and its Viterbi (force_eob >= 0: that end).
int tcq_prep(const tran_low_t* coeff, int n, double step_dc, double step_ac, const SCAN_ORDER* so, double* e_of, double psy,
             double weight);
int tcq_levels(const tran_low_t* coeff, tran_low_t* qcoeff, tran_low_t* dqcoeff, TX_SIZE tx, int qindex, const SCAN_ORDER* so,
               double* cost, int bd, double psy, int force_eob);

// transform.cpp: AVM's forward 1D pass of fwd_transform() and most_compact() over `line` vectors (sample k of vector i at
// src[i + k * line], coefficients to dst[i * n ..]; kind DCT2, IDT, DST7 or DCT8), the scalar reference and AVX2.
void fwd_1d_c(const int* src, int* dst, int shift, int line, int n, int kind);
void fwd_1d_avx2(const int* src, int* dst, int shift, int line, int n, int kind);

}  // namespace celv2::kern

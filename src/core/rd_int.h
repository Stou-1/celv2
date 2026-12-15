// The RD pass's transform and quantizers in integers (C17 step 1, docs/superpowers/specs/2026-11-09-gpu-rd-pass-design.md),
// so a GPU port can give the same costs. Units, per superblock qindex:
// - dqv: av2_ac_quant_QTX(qindex, 0, 0, kQDepth), the step with 3 fractional bits (CelV2 sets no DC delta: the DC
//   step is the same);
// - J: 1/(1024 dqv^2) of a squared quantizer step in every transform size;
// - bits: 1/512 bit (AVM's cost unit).
// A trial's J is its distortion plus lam x its bits, lam = llround(2 w dqv^2) for a weight w in squared steps a bit.
#pragma once
#include <cstdint>

extern "C" {
#include "av2/common/enums.h"
}

namespace celv2::rdi {

constexpr int64_t kInf = int64_t{1} << 62;  // a block with no choice; sums stop there
inline int64_t add(int64_t a, int64_t b) { return a >= kInf - b ? kInf : a + b; }  // a, b in [0, kInf]

// lam for a weight of `w` squared steps a bit at qindex.
int64_t lam_of(int qindex, double w);
// llround(512 x bits).
inline int64_t bits512(double bits) { return static_cast<int64_t>(bits * 512 + (bits >= 0 ? 0.5 : -0.5)); }

// The coder's scale over AVM's integer gain, per coefficient (AVM's layout), Q14: fwd_dct()'s `scale` (an orthonormal
// DCT's times it; Encoder::luma_scale(): 1 over the inverse transform's DC gain) against AVM's matrices' row norms,
// which are off by up to 1% a pass on AC rows and 0.6% in all on 2:1 sizes, with the sqrt(2) of 2:1 sizes in it.
// Made on the CPU (gains_of()), uploaded as a table to a GPU. AVM's own gains, and rounding again after AVM's sqrt(2)
// step, cost 0.3-1.4% BD-rate on anime A, anime B and anime E (global PSNR-Y).
struct Gains {
  alignas(32) int g14[1024];
};
void gains_of(TX_SIZE t, double scale, Gains* g);  // scale > 0

// The low min(w, 32) x min(h, 32) coefficients of res's DCT2 in AVM's layout, as av2_fwd_txfm2d() makes them (AVM's
// matrices; AVM's total shift, less of it in the first pass), then to g's scale, rounded once (null: AVM's own scale
// and sqrt(2) step). *dropped: the squares of what a 64-point transform leaves out (0 below 64) at the same scale, each
// output by its rows' norms, as an orthonormal DCT's (fwd_dct()'s Parseval sum). res: stride `stride`, |r| < 2^8.
void fdct(const int16_t* res, int stride, TX_SIZE t, const Gains* g, int32_t* coeff, int64_t* dropped);
// The same by plain matrix products (the tests' reference).
void fdct_ref(const int16_t* res, int stride, TX_SIZE t, const Gains* g, int32_t* coeff, int64_t* dropped);

// A transform's cost: distortion in J against the decoder's dequantization (the dropped coefficients included) and
// the bits of its levels and end of block.
struct TxCost {
  int64_t d = 0, bits = 0;
};

// Quantized as the coder does, the RD pass's way: trellis coded quantization when tcq (the Viterbi over the 8
// states as tcq_levels(), kTcqBitWeight a bit), else quantize()'s levels and trailing-1 trim (kBitWeight); rd_zero:
// --rd-zero's whole-block choice. levels (signed) and dq (the decoder's dequantization), AVM's layout, when given.
TxCost quant_cost(const int32_t* coeff, int64_t dropped, TX_SIZE t, int qindex, bool tcq, bool rd_zero,
                  int32_t* levels = nullptr, int32_t* dq = nullptr);
// TCQ's levels by a plain scalar Viterbi (the tests' reference for quant_cost()'s vector one); returns the end of
// block.
int tcq_ref(const int32_t* coeff, TX_SIZE t, int qindex, bool rd_zero, int32_t* levels);
int tcq_vec(const int32_t* coeff, TX_SIZE t, int qindex, bool rd_zero, int32_t* levels);

// The sums of a transform's cost from its levels (end of block `end` in scan order).
TxCost sums(const int32_t* coeff, int64_t dropped, const int32_t* levels, int end, TX_SIZE t, int qindex, bool tcq,
            int32_t* dq = nullptr);
// C2 (exact speedups, tests): sums() as it was before its vector error sum; and the number of X in [x0, x1) whose
// candidates by tcq_vec()'s pre-pass differ from the scalar cands_of()'s at qindex.
TxCost sums_ref(const int32_t* coeff, int64_t dropped, const int32_t* levels, int end, TX_SIZE t, int qindex, bool tcq,
                int32_t* dq = nullptr);
int64_t cands_mismatches(int qindex, int64_t x0, int64_t x1);

// --- C17 step 2 (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, section 1): the GPU's reference.

// Test counters of quant_cost_carried()'s rare branches, on paths below kInfV.
struct CarriedHits {
  int64_t tie[2] = {};       // odd == even at a pair's first (0: even taken) and second next state (1: odd taken)
  int64_t second_even = 0;   // the second even candidate taken
  int64_t restart = 0;       // --rd-zero: a path restarted
  int64_t zero_win = 0, zero_tie = 0;  // --rd-zero: all zero won, all zero tied with the levels (the levels taken)
};
// quant_cost(tcq = true)'s (d, bits) by the Viterbi without traceback: each state carries its path's search cost, the
// squared error less the squared coefficients of its stored levels and their bits. *flag: past the bounds where it
// equals quant_cost() (a |coeff| >= 2^(20 - txs), or a winner at the Viterbi's infinity); (d, bits) are then 0 and
// the caller scores with quant_cost().
TxCost quant_cost_carried(const int32_t* coeff, int64_t dropped, TX_SIZE t, int qindex, bool rd_zero, bool* flag,
                          CarriedHits* hits = nullptr);

// The tables a GPU port of quant_cost_carried() uploads.
struct TcqParams {
  int32_t dqv, maxl_tcq;
  int64_t lam_tcq, first;
};
TcqParams tcq_params(int qindex);
int64_t level_bits512(int l);  // a level's bits (l >= 0)
int64_t eob_bits512(int eob);  // the end of block's (eob 0..1024; 0: the all-zero flag)

// dropped_energy()'s (rd_pass.cpp) last line from its integer sums, every operation on its own (volatile): what the
// GPU computes in fp64.
int64_t dropped_fp64(int64_t all, int64_t kept, double scale);

}  // namespace celv2::rdi

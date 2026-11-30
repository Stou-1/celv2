// C17 step 2b spike (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, sections 1-2): rdi::
// quant_cost_carried() and the 64-point dropped energy on the GPU, against the CPU's quant_cost() bit for bit. Three
// entry points (each its own SPIR-V), every item of a dispatch one transform size, its coefficients from c17_lee:
// - drop: dropped_energy() in fp64 (a workgroup an item: sum r^2, sum c^2, then three precise operations);
// - tcq_inv: the carried Viterbi, an invocation an item (the 8 states in registers, no subgroup operation);
// - tcq_lane: the same, 8 lanes an item (a lane a state, its predecessors by subgroup reads), with no lane-dependent
//   control flow: every lane loops to its subgroup's largest end of block, the rest are selects.

static const int64_t kInfV = int64_t(1) << 61;  // the Viterbi's: a missing candidate, an unreachable state
static const int64_t kInf = int64_t(1) << 62;

struct Q {  // rdi::TcqParams of a qindex
  int dqv, maxl;
  int64_t lam, first;
};
struct Out {
  int64_t d;
  int bits, flag;  // flag: past the bounds, the CPU scores it
};
struct Block {  // c17_lee's
  int at;
  float kv0, kv;
  int pad;
};

// --- drop ---

struct DropParams {
  int16_t* res;
  Block* blocks;
  int* coeff;  // 1024 an item
  double* scale;
  int64_t* dropped;
  int n_items, gx, wh, n;  // items, groups a row, w h samples, kept coefficients
};

[vk::push_constant] ConstantBuffer<DropParams> dp;
groupshared int64_t g_all[64], g_kept[64];

[shader("compute")]
[numthreads(64, 1, 1)]
void drop(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int item = int(gid.y) * dp.gx + int(gid.x);
  if (item >= dp.n_items) return;
  const int t = int(tid);
  int all = 0;  // < 4096 x 2^16
  for (int i = t; i < dp.wh; i += 64) {
    const int r = dp.res[dp.blocks[item].at + i];
    all += r * r;
  }
  int64_t kept = 0;
  for (int i = t; i < dp.n; i += 64) {
    const int c = dp.coeff[item * 1024 + i];
    kept += int64_t(c) * c;
  }
  g_all[t] = all;
  g_kept[t] = kept;
  GroupMemoryBarrierWithGroupSync();
  if (t == 0) {
    int64_t a = 0, k = 0;
    for (int i = 0; i < 64; i++) {
      a += g_all[i];
      k += g_kept[i];
    }
    // dropped_energy(): max(0, llround(all * scale * scale - kept)), each operation rounded alone.
    const double s = dp.scale[item];
    precise double p = double(a) * s;
    precise double q = p * s;
    precise double x = q - double(k);
    int64_t d = 0;
    if (x >= 0.5) {
      const int64_t i = int64_t(x);
      precise double f = x - double(i);
      d = i + (f >= 0.5 ? 1 : 0);
    }
    dp.dropped[item] = d;
  }
}


// --- tcq ---
// Written with select(), & and | (no ?:, && or ||, which Slang turns into branches), so the lane form has no
// lane-dependent control flow before its subgroup reads; the invocation form shares the helpers.

struct TcqParams {
  int* coeff;        // 1024 an item, AVM's layout
  int64_t* dropped;  // an item's
  int* qindex;       // an item's
  Q* q;              // 256
  int* lb;           // a level's bits, 0 .. the largest maxl
  int* eb;           // the end of block's, 0 .. 1024
  int* scan;         // the size's scan
  Out* out;
  int n_items, gx, n, txs, rd_zero, pad;
};
[vk::push_constant] ConstantBuffer<TcqParams> tp;

// A coefficient's candidates under quantizer q1, as cands_of() (rd_int.cpp): base, base + 1, 0 in that order, a clamped
// repeat (and level 0 on the last position) left out; costs kInfV where none.
struct Cand {
  int64_t ec0, ec1, oc;
  int el0, el1, ol;
  bool has_e0, has_o;
};
Cand cands(int X, Q q, bool last, int q1) {
  Cand k;
  k.ec0 = kInfV;
  k.ec1 = kInfV;
  k.oc = kInfV;
  k.el0 = 0;
  k.el1 = 0;
  k.ol = 0;
  k.has_o = false;
  int ne = 0;
  const int base = (X + select(q1 != 0, q.dqv, 0)) / (2 * q.dqv);  // exact: the flag keeps X below 2^24
  int prev = -1;
  [unroll] for (int i = 0; i < 3; i++) {
    const int l = min(select(i == 0, base, select(i == 1, base + 1, 0)), q.maxl);
    const bool skip = ((l == 0) & last) | ((i == 2) & (base == 0)) | (l == prev);
    prev = select(skip, prev, l);
    const int64_t e = int64_t(X) - select(l == 0, int64_t(0), int64_t(2 * l - q1) * q.dqv);
    const int64_t j = ((e * e) << 8) + q.lam * int64_t(tp.lb[l]);
    const bool odd = (l & 1) != 0;
    const bool to_o = !skip & odd, to_e0 = !skip & !odd & (ne == 0), to_e1 = !skip & !odd & (ne == 1);
    k.oc = select(to_o, j, k.oc);
    k.ol = select(to_o, l, k.ol);
    k.has_o = k.has_o | to_o;
    k.ec0 = select(to_e0, j, k.ec0);
    k.el0 = select(to_e0, l, k.el0);
    k.ec1 = select(to_e1, j, k.ec1);
    k.el1 = select(to_e1, l, k.el1);
    ne += select(to_e0 | to_e1, 1, 0);
  }
  k.has_e0 = ne > 0;
  return k;
}

// A stored level's terms (sums()): its bits, and (c - dq)^2 - c^2 with the level read back as int16 (tcq_vec()) and
// dequantized by the quantizer of the state it was taken from.
struct Term {
  int64_t e;
  int b;
};
Term term(int l, int q1, int cf, Q q, int txs) {
  const int l16 = (l << 16) >> 16;
  const int level = select(cf < 0, -l16, l16), la = abs(level);
  const int v = int((((int64_t(2 * la - q1) * q.dqv) & 0xffffff) + 4) >> 3) >> (txs + 1);
  const int dq = clamp(select(level < 0, -v, v), -32768, 32767);
  const int64_t e = int64_t(cf - dq);
  Term r;
  r.e = select(la == 0, int64_t(0), e * e - int64_t(cf) * cf);
  r.b = tp.lb[la];
  return r;
}

// The candidates' terms (even 0, even 1, odd).
struct Terms {
  Term e0, e1, o;
};
Terms terms_of(Cand k, int q1, int cf, Q q, int txs) {
  Terms t;
  t.e0 = term(k.el0, q1, cf, q, txs);
  t.e1 = term(k.el1, q1, cf, q, txs);
  t.o = term(k.ol, q1, cf, q, txs);
  return t;
}

// The end: (d, bits, flag) from the winner's (J, E, B), the tail and the squared coefficients.
Out finish(int64_t Js, int64_t Es, int Bs, int64_t tail, int64_t c2, int64_t dropped, Q q, int eob) {
  const int dsh = 16 + 2 * tp.txs;
  const bool zero = (eob == 0) | ((tp.rd_zero != 0) & (tail + q.lam * 512 < Js));
  const int64_t e2 = c2 + dropped + select(zero, int64_t(0), Es);
  Out o;
  o.d = select(e2 >= (kInf >> dsh), kInf, e2 << dsh);
  o.bits = select(zero, tp.eb[0], Bs);
  o.flag = select(!zero & (Js >= kInfV), 1, 0);
  return o;
}

// The end of block, sum c^2 and the flag over an item's scan positions from, from + step, ...
void prep(int base, int from, int step, Q q, inout int eob, inout int64_t c2, inout bool flag) {
  const int sh = 4 + tp.txs;
  for (int c = from; c < tp.n; c += step) {
    const int cf = tp.coeff[base + tp.scan[c]];
    const uint a = select(cf < 0, 0u - uint(cf), uint(cf));
    flag = flag | (a >= (1u << (20 - tp.txs)));
    c2 += int64_t(cf) * cf;
    eob = select((int64_t(a) << sh) >= q.first, c + 1, eob);
  }
}

static const int kNext = 0x37265140;  // next[self][0], a nibble a state

[shader("compute")]
[numthreads(64, 1, 1)]
void tcq_inv(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int item = (int(gid.y) * tp.gx + int(gid.x)) * 64 + int(tid);
  if (item >= tp.n_items) return;
  const Q q = tp.q[tp.qindex[item]];
  const int sh = 4 + tp.txs, base = item * 1024;
  int eob = 0;
  int64_t c2 = 0;
  bool flag = false;
  prep(base, 0, 1, q, eob, c2, flag);
  if (flag) {
    Out o;
    o.d = 0;
    o.bits = 0;
    o.flag = 1;
    tp.out[item] = o;
    return;
  }
  int64_t J[8], E[8];
  int B[8];
  [unroll] for (int s = 0; s < 8; s++) {
    J[s] = select((s == 0) & (tp.rd_zero == 0), int64_t(0), kInfV);
    E[s] = 0;
    B[s] = tp.eb[eob];
  }
  int64_t tail = 0;
  for (int c = eob - 1; c >= 0; c--) {
    const int cf = tp.coeff[base + tp.scan[c]];
    const int X = abs(cf) << sh;
    const bool last = (tp.rd_zero == 0) & (c == eob - 1);
    const Cand k0 = cands(X, q, last, 0), k1 = cands(X, q, last, 1);
    const Terms t0 = terms_of(k0, 0, cf, q, tp.txs), t1 = terms_of(k1, 1, cf, q, tp.txs);
    int64_t nJ[8], nE[8];
    int nB[8];
    [unroll] for (int a = 0; a < 8; a += 2) {
      const bool q1 = (a & 2) != 0;
      const Cand k = q1 ? k1 : k0;  // q1 is a constant once unrolled
      const Terms t = q1 ? t1 : t0;
      [unroll] for (int side = 0; side < 2; side++) {
        const int self = a + side, other = a + 1 - side, ns = (kNext >> (4 * self)) & 15;
        const int64_t c0 = J[self] + k.ec0, c1 = J[self] + k.ec1;
        const bool se = c1 < c0;
        const int64_t even = select(se, c1, c0), odd = J[other] + k.oc;
        const bool take = select(side != 0, odd <= even, odd < even);
        const int64_t v = select(take, odd, even);
        nJ[ns] = select(v < kInfV, v, kInfV);
        nE[ns] = select(take, E[other] + t.o.e, E[self] + select(se, t.e1.e, t.e0.e));
        nB[ns] = select(take, B[other] + t.o.b, B[self] + select(se, t.e1.b, t.e0.b));
      }
    }
    [unroll] for (int s = 0; s < 8; s++) {
      J[s] = nJ[s];
      E[s] = nE[s];
      B[s] = nB[s];
    }
    // --rd-zero: the path may start here (end of block c + 1, from state 0) into states 0 and 4.
    const bool at = (tp.rd_zero != 0) & (X >= q.first);
    const int64_t s = tail + q.lam * tp.eb[c + 1];
    const bool r0 = at & k0.has_e0 & (k0.el0 != 0) & (s + k0.ec0 < J[0]), r4 = at & k0.has_o & (s + k0.oc < J[4]);
    J[0] = select(r0, s + k0.ec0, J[0]);
    E[0] = select(r0, t0.e0.e, E[0]);
    B[0] = select(r0, tp.eb[c + 1] + t0.e0.b, B[0]);
    J[4] = select(r4, s + k0.oc, J[4]);
    E[4] = select(r4, t0.o.e, E[4]);
    B[4] = select(r4, tp.eb[c + 1] + t0.o.b, B[4]);
    const int64_t t2 = tail + ((int64_t(X) * X) << 8);
    tail = select(tp.rd_zero != 0, select(t2 < kInfV, t2, kInfV), tail);
  }
  int64_t Js = J[0], Es = E[0];
  int Bs = B[0];
  [unroll] for (int s = 1; s < 8; s++) {
    const bool lt = J[s] < Js;
    Js = select(lt, J[s], Js);
    Es = select(lt, E[s], Es);
    Bs = select(lt, B[s], Bs);
  }
  tp.out[item] = finish(Js, Es, Bs, tail, c2, tp.dropped[item], q, eob);
}

uint2 split(int64_t v) { return uint2(uint(v), uint(uint64_t(v) >> 32)); }
int64_t join(uint2 v) { return int64_t(uint64_t(v.x) | (uint64_t(v.y) << 32)); }
int64_t read64(int64_t v, uint lane) {  // 64-bit values by two 32-bit reads (no shaderSubgroupExtendedTypes)
  const uint2 s = split(v);
  return join(uint2(WaveReadLaneAt(s.x, lane), WaveReadLaneAt(s.y, lane)));
}

// Lane & 7 holds next state ns: its predecessors (self: an even level, other: an odd one) and side (1: the odd wins a
// tie), a nibble or a bit a state.
static const int kSelf = 0x64317520, kOther = 0x75206431, kSide = 0x3c;

// 64 threads: 8 items x 8 lanes, subgroups of 32 (full, required at the pipeline).
[shader("compute")]
[numthreads(64, 1, 1)]
void tcq_lane(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const uint lane = WaveGetLaneIndex();
  const int item = (int(gid.y) * tp.gx + int(gid.x)) * 8 + int(tid >> 5) * 4 + int(lane >> 3);
  const int st = int(lane & 7);
  const uint first_lane = lane & ~7u;
  const bool valid = item < tp.n_items;
  const int ic = min(item, tp.n_items - 1);
  const Q q = tp.q[tp.qindex[ic]];
  const int sh = 4 + tp.txs, base = ic * 1024;
  const int self = (kSelf >> (4 * st)) & 15, other = (kOther >> (4 * st)) & 15, side = (kSide >> st) & 1;
  const int q1 = select((self & 2) != 0, 1, 0);
  // The end of block, sum c^2 and the flag, a lane every eighth scan position (n is a multiple of 8: the same trip
  // count in every lane), then over the item's 8 lanes.
  int eob = 0;
  int64_t c2 = 0;
  bool flag = false;
  prep(base, st, 8, q, eob, c2, flag);
  [unroll] for (uint m = 1; m < 8; m <<= 1) {
    eob = max(eob, WaveReadLaneAt(eob, lane ^ m));
    flag = flag | (WaveReadLaneAt(select(flag, 1u, 0u), lane ^ m) != 0);
    c2 += read64(c2, lane ^ m);
  }
  eob = select(flag | !valid, 0, eob);  // a flagged item runs no position (its X are 0)
  const int maxe = WaveActiveMax(eob);
  int64_t J = select((st == 0) & (tp.rd_zero == 0), int64_t(0), kInfV), E = 0;
  int B = tp.eb[eob];
  int64_t tail = 0;
  for (int c = maxe - 1; c >= 0; c--) {  // the subgroup's trip count; past its own eob an item keeps its values
    const bool active = c < eob;
    const int cf = select(active, tp.coeff[base + tp.scan[c]], 0);
    const int X = abs(cf) << sh;
    const bool last = (tp.rd_zero == 0) & (c == eob - 1);
    const Cand k = cands(X, q, last, q1);
    const Terms t = terms_of(k, q1, cf, q, tp.txs);
    const int64_t Js = read64(J, first_lane + self), Jo = read64(J, first_lane + other);
    const int64_t Es = read64(E, first_lane + self), Eo = read64(E, first_lane + other);
    const int Bs = WaveReadLaneAt(B, first_lane + self), Bo = WaveReadLaneAt(B, first_lane + other);
    const int64_t c0 = Js + k.ec0, c1 = Js + k.ec1;
    const bool se = c1 < c0;
    const int64_t even = select(se, c1, c0), odd = Jo + k.oc;
    const bool take = select(side != 0, odd <= even, odd < even);
    const int64_t v = select(take, odd, even);
    int64_t nJ = select(v < kInfV, v, kInfV);
    int64_t nE = select(take, Eo + t.o.e, Es + select(se, t.e1.e, t.e0.e));
    int nB = select(take, Bo + t.o.b, Bs + select(se, t.e1.b, t.e0.b));
    // --rd-zero's restarts into states 0 and 4 (their lanes' q1 is 0).
    const bool at = (tp.rd_zero != 0) & (X >= q.first);
    const int64_t s = tail + q.lam * tp.eb[c + 1];
    const bool r0 = at & (st == 0) & k.has_e0 & (k.el0 != 0) & (s + k.ec0 < nJ);
    const bool r4 = at & (st == 4) & k.has_o & (s + k.oc < nJ);
    nJ = select(r0, s + k.ec0, select(r4, s + k.oc, nJ));
    nE = select(r0, t.e0.e, select(r4, t.o.e, nE));
    nB = select(r0, tp.eb[c + 1] + t.e0.b, select(r4, tp.eb[c + 1] + t.o.b, nB));
    const int64_t t2 = tail + ((int64_t(X) * X) << 8);
    J = select(active, nJ, J);
    E = select(active, nE, E);
    B = select(active, nB, B);
    tail = select(active & (tp.rd_zero != 0), select(t2 < kInfV, t2, kInfV), tail);
  }
  // The first least J of the item's 8 states.
  int64_t Jm = read64(J, first_lane);
  uint sm = 0;
  [unroll] for (uint s = 1; s < 8; s++) {
    const int64_t j = read64(J, first_lane + s);
    sm = select(j < Jm, s, sm);
    Jm = select(j < Jm, j, Jm);
  }
  const int64_t Em = read64(E, first_lane + sm);
  const int Bm = WaveReadLaneAt(B, first_lane + sm);
  Out o = finish(Jm, Em, Bm, tail, c2, tp.dropped[ic], q, eob);
  o.d = select(flag, int64_t(0), o.d);
  o.bits = select(flag, 0, o.bits);
  o.flag = select(flag, 1, o.flag);
  if (valid & (st == 0)) tp.out[item] = o;
}

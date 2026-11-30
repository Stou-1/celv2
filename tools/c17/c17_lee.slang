// C17 step 2 spike: fwd_dct() (src/core/transform.cpp, the float Lee DCT the RD pass and the coder use) on the GPU,
// to give the CPU's coefficients bit for bit: the same operations on the same values in each lane, every one precise
// (SPIR-V NoContraction, so no FMA), the factors as the CPU's float bits. One workgroup a block, every block of a
// dispatch one size: rows (w points, a lane a row), then the kept columns (h points, a lane a column), then the
// scale and fwd_dct()'s rounding (half away from zero, truncated).
#include "c17_lee_gen.slang"

struct Block {
  int at;    // the residual's first sample in res (stride w)
  float kv0;  // (float)(scale * sqrt(1 / h)): row 0's factor
  float kv;   // (float)(scale * sqrt(2 / h))
  int pad;
};
struct Params {
  int16_t* res;
  Block* blocks;
  int* out;  // 1024 a block, AVM's layout (v * cw + u)
  int n, gx;
  int w, h, cw, ch;
  float ku0, ku1;  // (float)sqrt(1 / w), (float)sqrt(2 / w)
};
[vk::push_constant] ConstantBuffer<Params> pc;

groupshared float S[64 * 32];  // [y][u]: the kept horizontal frequencies of row y

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int b = int(gid.y) * pc.gx + int(gid.x);
  if (b >= pc.n) return;
  const Block blk = pc.blocks[b];
  float v[64];
  const int t = int(tid);
  if (t < pc.h) {
    [unroll] for (int i = 0; i < 64; i++) v[i] = i < pc.w ? float(pc.res[blk.at + t * pc.w + i]) : 0.0;
    lee(pc.w, v);
    [unroll] for (int u = 0; u < 32; u++) if (u < pc.cw) S[t * 32 + u] = v[u];
  }
  GroupMemoryBarrierWithGroupSync();
  if (t < pc.cw) {
    [unroll] for (int i = 0; i < 64; i++) v[i] = i < pc.h ? S[i * 32 + t] : 0.0;
    lee(pc.h, v);
    const float ku = t == 0 ? pc.ku0 : pc.ku1;
    [unroll] for (int r = 0; r < 32; r++) {
      if (r < pc.ch) {
        precise float x0 = v[r] * ku;
        precise float x = x0 * (r == 0 ? blk.kv0 : blk.kv);
        precise float y = x + (x >= 0.0 ? 0.5 : -0.5);
        pc.out[b * 1024 + r * pc.cw + t] = int(y);
      }
    }
  }
}

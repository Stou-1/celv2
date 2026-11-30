// C17 step 2c's test kernel (tests/test_vk_kernels.cpp): rd_tx's prediction and residual (common.slang's rd_*), one
// workgroup an item: src - pred of its tw x th samples into out.
import common;

struct Trial {
  int x, y, w, h;      // the block in the frame
  int ox, oy, tw, th;  // the item: the block's samples [oy, oy + th) x [ox, ox + tw)
  int mode;            // intra mode, or -1: inter
  int ref, ref2;       // ref2 255: one reference
  int mvx, mvy, mv2x, mv2y;  // the engine's quarter-pel fields (rd_quarter())
  int at;              // the item's first sample in out (stride tw)
};
struct Params {
  Plane src;
  Plane* refs;
  Trial* trials;
  int16_t* out;
  int n, gx;
};
[vk::push_constant] ConstantBuffer<Params> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int b = int(gid.y) * pc.gx + int(gid.x);
  if (b >= pc.n) return;
  const Trial t = pc.trials[b];
  Plane s = pc.src;
  const bool inter = t.mode < 0;
  const bool comp = inter && t.ref2 != 255 && (t.w < t.h ? t.w : t.h) >= 8;
  Plane r0 = s, r1 = s;
  if (inter) r0 = pc.refs[t.ref];
  if (comp) r1 = pc.refs[t.ref2];
  const int qx0 = rd_quarter(t.mvx), qy0 = rd_quarter(t.mvy), qx1 = rd_quarter(t.mv2x), qy1 = rd_quarter(t.mv2y);
  const int dc = t.mode == 0 ? dc_value(s, t.x, t.y, t.w, t.h) : 0;
  for (int k = int(tid); k < t.tw * t.th; k += 64) {
    const int i = t.oy + k / t.tw, j = t.ox + k % t.tw;  // in the block
    const int yy = t.y + i, xx = t.x + j;
    int p = 0;
    if (inter) p = rd_inter_pred(r0, qx0, qy0, r1, qx1, qy1, comp, yy, xx);
    else p = rd_intra_px(s, t.x, t.y, t.w, t.h, t.mode, dc, i, j);
    pc.out[t.at + k] = int16_t(s.at(yy, xx) - p);
  }
}

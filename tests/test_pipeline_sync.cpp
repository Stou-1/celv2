// Pipeline::sync_from: a pipeline that takes another's state codes the next frames as that one would.
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "pipeline.h"
#include "test_frames.h"
#include "verify/avm_decode.h"

namespace {

struct Coded {
  std::vector<std::vector<uint8_t>> obus;
  std::vector<Frame420> recons;
};

// A mini-GOP after the frame at display `base`: the anchor at base + 4 (hidden, a reference, qindex
// offset anchor_q), the B frames before it shown (with group, at once: Pipeline::code_group, only
// the last keeping a slot), then the anchor shown.
Coded minigop(Pipeline& p, int base, int anchor_q = -16, bool group = false) {
  Coded c;
  auto frame = [&](int d) { return scene_frame(64, 48, 2 * d, d); };
  const Frame420 anchor = frame(base + 4);
  c.obus.push_back(p.code(anchor, FrameSpec{false, base + 4, false, true, anchor_q}));
  c.recons.push_back(p.last_recon());
  const int hint = p.display_order_hint();
  if (group) {
    std::vector<Frame420> srcs;
    std::vector<FrameSpec> specs;
    for (int d = base + 1; d < base + 4; d++) srcs.push_back(frame(d)), specs.push_back(FrameSpec{false, d, true, false, 16, d == base + 3});
    std::vector<const Frame420*> ptrs;
    for (const Frame420& f : srcs) ptrs.push_back(&f);
    std::vector<Frame420> rs;
    for (auto& o : p.code_group(ptrs, specs, &rs)) c.obus.push_back(o);
    for (auto& r : rs) c.recons.push_back(r);
  } else {
    for (int d = base + 1; d < base + 4; d++) {
      c.obus.push_back(p.code(frame(d), FrameSpec{false, d, true, false, 16}));
      c.recons.push_back(p.last_recon());
    }
  }
  c.obus.push_back(p.show_existing(hint));
  return c;
}

int same(const Coded& a, const Coded& b) {
  CHECK_EQ(a.obus.size(), b.obus.size());
  for (size_t i = 0; i < a.obus.size(); i++) CHECK(a.obus[i] == b.obus[i]);
  for (size_t i = 0; i < a.recons.size(); i++) CHECK_EQ(first_diff(a.recons[i], b.recons[i]), std::string());
  return 0;
}

int pipeline_sync_codes_alike() {
  for (Device dev : {Device::Cpu, Device::Auto}) {
    SeqConfig c{64, 48, 30, 1, 120};
    c.refs = 7;
    Pipeline a(c, dev), b(c, dev);
    a.code(scene_frame(64, 48), FrameSpec{true, 0});
    minigop(a, 0);
    b.sync_from(a);
    CHECK_EQ(same(minigop(a, 4), minigop(b, 4)), 0);
    // b goes its own way (other anchors, long enough to reuse the buffers that held a's frames),
    // then takes a's state again.
    for (int base = 8; base < 48; base += 4) minigop(b, base, -40);
    b.sync_from(a);
    CHECK_EQ(same(minigop(a, 8), minigop(b, 8)), 0);
    CHECK_EQ(same(minigop(a, 12), minigop(b, 12)), 0);
    // The same with the B frames coded at once (celv2enc's --parallel-b).
    for (int base = 16; base < 56; base += 4) minigop(b, base, -40, true);
    b.sync_from(a);
    for (int base = 16; base < 28; base += 4) CHECK_EQ(same(minigop(a, base, -16, true), minigop(b, base, -16, true)), 0);
  }
  return 0;
}

// The sequence qindex moved by set_qindex_offset codes as a Pipeline made at that qindex: frame by
// frame (code and code_group), the RD weight, and sync_from takes the offset along.
int pipeline_qindex_offset() {
  for (Device dev : {Device::Cpu, Device::Auto}) {
    SeqConfig c130{64, 48, 30, 1, 130}, c120{64, 48, 30, 1, 120};
    c130.refs = c120.refs = 7;
    Pipeline a(c130, dev), b(c120, dev), c(c120, dev);
    b.set_qindex_offset(10);
    CHECK_EQ(b.qindex_offset(), 10);
    CHECK(a.code(scene_frame(64, 48), FrameSpec{true, 0}) == b.code(scene_frame(64, 48), FrameSpec{true, 0}));
    CHECK(a.sse_per_bit() == b.sse_per_bit());
    CHECK_EQ(same(minigop(a, 0), minigop(b, 0)), 0);
    CHECK_EQ(same(minigop(a, 4, 0, true), minigop(b, 4, 0, true)), 0);
    c.sync_from(b);
    CHECK_EQ(c.qindex_offset(), 10);
    CHECK_EQ(same(minigop(b, 8), minigop(c, 8)), 0);
  }
  return 0;
}

// A chunk from its keyframe on a fresh Pipeline codes as on the pipeline that coded the frames
// before it (--workers): the keyframe at display 9 and the mini-GOP after it, frame by frame.
int pipeline_fresh_at_keyframe() {
  for (Device dev : {Device::Cpu, Device::Auto}) {
    SeqConfig c{64, 48, 30, 1, 120};
    c.refs = 7;
    Pipeline a(c, dev), b(c, dev);
    a.code(scene_frame(64, 48), FrameSpec{true, 0});
    minigop(a, 0);
    minigop(a, 4);
    const Frame420 key = scene_frame(64, 48, 18, 9);
    CHECK(a.code(key, FrameSpec{true, 9}) == b.code(key, FrameSpec{true, 9}));
    CHECK_EQ(same(minigop(a, 9), minigop(b, 9)), 0);
    CHECK_EQ(same(minigop(a, 13, -16, true), minigop(b, 13, -16, true)), 0);
  }
  return 0;
}

// CELV2_RD_SHARE=auto's controller (C17 step 2e): phases 8, 0, 8, 0 of 12 launches, then 8 only if each share-8 phase
// beats the share-0 phase after it by 3%; launches past the 48 trials get 0 until the last trial is done.
int rd_auto_phases() {
  using C = RdAuto::Clock;
  auto run = [](const double secs[4], int* pick) {  // a phase's launches 1 ms apart, the last one ending at secs
    RdAuto a;
    const C::time_point t = C::now();
    for (int k = 0; k < RdAuto::kTrials; k++) {
      int ticket = 0;
      const int share = a.start(&ticket);
      if (ticket != k || share != (k / RdAuto::kPhase % 2 ? 0 : 8)) return 1;
      const int p = k / RdAuto::kPhase, i = k % RdAuto::kPhase;
      const C::time_point base = t + std::chrono::seconds(p), t0 = base + std::chrono::milliseconds(i);
      const C::time_point t1 = i + 1 < RdAuto::kPhase ? t0 : base + std::chrono::duration_cast<C::duration>(std::chrono::duration<double>(secs[p]));
      if (k + 1 == RdAuto::kTrials) {
        int t2 = 0;
        if (a.start(&t2) != 0 || t2 != -1) return 1;  // all trials started, the last not done: 0, no ticket
      }
      if (a.finish(ticket, t0, t1) != (k + 1 == RdAuto::kTrials)) return 1;
    }
    int t3 = 0;
    *pick = a.start(&t3);
    return t3 != -1 || *pick != a.pick() ? 1 : 0;
  };
  int pick = -1;
  const double gain[4] = {1.0, 1.04, 1.0, 1.04};  // share 8 4% faster in both pairs
  CHECK_EQ(run(gain, &pick), 0);
  CHECK_EQ(pick, 8);
  const double one[4] = {1.0, 1.04, 1.0, 1.02};  // the second pair 2%
  CHECK_EQ(run(one, &pick), 0);
  CHECK_EQ(pick, 0);
  const double loss[4] = {1.04, 1.0, 1.04, 1.0};
  CHECK_EQ(run(loss, &pick), 0);
  CHECK_EQ(pick, 0);
  const double r[4] = {10.4, 10.0, 10.31, 10.0};
  CHECK_EQ(RdAuto::decide(r), 8);
  const double r2[4] = {10.4, 10.0, 10.29, 10.0};
  CHECK_EQ(RdAuto::decide(r2), 0);
  return 0;
}

// M7: a trial launch whose launch or collect failed gives its ticket back (RdAuto::abort): the next start() takes it
// again, also once all 48 were started, with its phase's share, and the 48 finishes still end in a pick.
int rd_auto_abort() {
  RdAuto a;
  int t = 0;
  for (int k = 0; k < RdAuto::kTrials; k++) {
    a.start(&t);
    CHECK_EQ(t, k);
  }
  CHECK_EQ(a.start(&t), 0);
  CHECK_EQ(t, -1);
  a.abort(5);
  CHECK_EQ(a.start(&t), 8);  // phase 0
  CHECK_EQ(t, 5);
  CHECK_EQ(a.start(&t), 0);
  CHECK_EQ(t, -1);
  const RdAuto::Clock::time_point t0 = RdAuto::Clock::now(), t1 = t0 + std::chrono::seconds(1);
  for (int k = 0; k < RdAuto::kTrials; k++) CHECK_EQ(a.finish(k, t0, t1), k + 1 == RdAuto::kTrials);
  CHECK(a.pick() >= 0);
  return 0;
}

// CELV2_FS_GPU=auto (gpu_turn()): the fs auto's 48 trial launches on, off, on, off in inter frames only, the RD share's
// auto held at 0 with no ticket until the fs auto has picked, then its own phases; 1 and 0 as set, without tickets.
int fs_auto_turns() {
  using C = RdAuto::Clock;
  RdAuto fa, ra;
  int ft = 0, rt = 0;
  const C::time_point t = C::now();
  int k = 0;
  for (int launch = 0; k < RdAuto::kTrials; launch++) {
    const bool inter = launch % 5 != 0;  // a key frame now and then: no fs ticket, the share still held
    const GpuTurn g = gpu_turn(-1, true, inter, fa, &ft, -1, true, ra, &rt);
    CHECK_EQ(g.share, 0);
    CHECK_EQ(rt, -1);
    if (!inter) {
      CHECK(!g.fs && ft == -1);
      continue;
    }
    CHECK_EQ(ft, k);
    CHECK_EQ(g.fs, k / RdAuto::kPhase % 2 == 0);
    const int p = k / RdAuto::kPhase;  // the on phases 4% faster
    const double secs = p % 2 ? 1.04 : 1.0;
    const C::time_point base = t + std::chrono::seconds(2 * p);
    fa.finish(ft, base, k % RdAuto::kPhase + 1 < RdAuto::kPhase ? base : base + std::chrono::duration_cast<C::duration>(std::chrono::duration<double>(secs)));
    k++;
  }
  CHECK_EQ(fa.pick(), 8);
  GpuTurn g = gpu_turn(-1, true, true, fa, &ft, -1, true, ra, &rt);
  CHECK(g.fs && ft == -1);
  CHECK(g.share == 8 && rt == 0);  // the share's first trial
  g = gpu_turn(-1, false, true, fa, &ft, -1, true, ra, &rt);  // no --alt w: no search, the share's trials go on
  CHECK(!g.fs && ft == -1 && rt == 1);
  RdAuto fb, rb;
  g = gpu_turn(1, true, true, fb, &ft, 8, true, rb, &rt);
  CHECK(g.fs && ft == -1 && g.share == 8 && rt == -1);
  g = gpu_turn(0, true, true, fb, &ft, -1, true, rb, &rt);  // fs off: the share's auto runs at once
  CHECK(!g.fs && ft == -1 && g.share == 8 && rt == 0);
  g = gpu_turn(1, true, false, fb, &ft, -1, false, rb, &rt);  // a key frame; no share where it cannot run
  CHECK(!g.fs && g.share == 0 && rt == -1);
  return 0;
}

}  // namespace

int main() {
  int fails = 0;
  fails += RUN(pipeline_sync_codes_alike);
  fails += RUN(pipeline_qindex_offset);
  fails += RUN(pipeline_fresh_at_keyframe);
  fails += RUN(rd_auto_phases);
  fails += RUN(rd_auto_abort);
  fails += RUN(fs_auto_turns);
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

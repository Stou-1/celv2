// C17 step 2 spike: c17_lee.slang (fwd_dct() on the GPU) against the CPU's fwd_dct_avx2() and fwd_dct_avx512() on
// residuals dumped from real encodes (CELV2_TX_DUMP), every coefficient compared; then the kernel's time per size,
// projected to ms a frame as c17_gpu does (every call: the GPU has no memo).
// usage: c17_lee <dump> <frames> [device index] [rounds]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/transform.h"
#include "vk/vk_context.h"
#include "vk_shaders/c17_lee.h"

extern "C" {
#include "av2/common/common_data.h"
}

namespace {

struct Rec {
  int t;
  double scale;
  size_t at;
};
struct Block {
  int at;
  float kv0, kv;
  int pad;
};
struct Push {
  uint64_t res, blocks, out;
  int n, gx, w, h, cw, ch;
  float ku0, ku1;
};
static_assert(sizeof(Push) == 56);

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: c17_lee <dump> <frames> [device index] [rounds]\n");
    return 2;
  }
  const int frames = std::atoi(argv[2]);
  const int dev = argc > 3 ? std::atoi(argv[3]) : 0;
  const int rounds = argc > 4 ? std::atoi(argv[4]) : 5;
  std::vector<int16_t> pool;
  std::vector<Rec> recs;
  {
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return std::perror(argv[1]), 1;
    for (;;) {
      uint8_t head[2];
      int16_t q;
      double sc;
      if (std::fread(head, 1, 2, f) != 2 || std::fread(&q, 2, 1, f) != 1 || std::fread(&sc, 8, 1, f) != 1) break;
      const int n = tx_size_wide[head[0]] * tx_size_high[head[0]];
      const size_t at = pool.size();
      pool.resize(at + n);
      if (std::fread(pool.data() + at, 2, n, f) != static_cast<size_t>(n)) break;
      recs.push_back({head[0], sc, at});
    }
    std::fclose(f);
  }
  unsigned long long calls[TX_SIZES_ALL] = {};
  if (FILE* c = std::fopen((std::string(argv[1]) + ".counts").c_str(), "r")) {
    unsigned every;
    if (std::fscanf(c, "every %u", &every) == 1) {
      int t;
      unsigned long long a, b;
      while (std::fscanf(c, "%d %llu %llu", &t, &a, &b) == 3) calls[t] = a;
    }
    std::fclose(c);
  }
  if (pool.size() >= (1ull << 31)) return std::fprintf(stderr, "dump too large\n"), 1;

  celv2::vk::Context ctx(dev);
  std::printf("%s: %zu records, %d frames; AVX-512 %s\n", ctx.name().c_str(), recs.size(), frames,
              simd_avx512() ? "on" : "off");
  celv2::vk::Kernel k = ctx.kernel(kSpv_c17_lee, sizeof(Push));
  celv2::vk::Buffer res = ctx.buffer(pool.size() * 2);
  ctx.upload(res, pool.data(), pool.size() * 2);

  std::printf("%-8s %8s %10s %9s %9s %12s %12s\n", "size", "blocks", "calls/f", "us/block", "ms/f", "diff avx2", "diff avx512");
  double total = 0;
  long long bad2 = 0, bad5 = 0, coeffs = 0;
  for (int t = 0; t < TX_SIZES_ALL; t++) {
    std::vector<Block> blocks;
    std::vector<const Rec*> rs;
    const TX_SIZE tx = static_cast<TX_SIZE>(t);
    const int w = tx_size_wide[tx], h = tx_size_high[tx], cw = std::min(w, 32), ch = std::min(h, 32);
    for (const Rec& r : recs)
      if (r.t == t) {
        blocks.push_back({static_cast<int>(r.at), static_cast<float>(r.scale * std::sqrt(1.0 / h)),
                          static_cast<float>(r.scale * std::sqrt(2.0 / h)), 0});
        rs.push_back(&r);
      }
    if (blocks.empty()) continue;
    celv2::vk::Buffer bb = ctx.buffer(blocks.size() * sizeof(Block)), out = ctx.buffer(blocks.size() * 4096);
    ctx.upload(bb, blocks.data(), blocks.size() * sizeof(Block));
    const int n = static_cast<int>(blocks.size()), gx = std::min(n, 65535), gy = (n + gx - 1) / gx;
    const Push p{res.addr, bb.addr, out.addr, n, gx, w, h, cw, ch, static_cast<float>(std::sqrt(1.0 / w)),
                 static_cast<float>(std::sqrt(2.0 / w))};
    ctx.dispatch(k, &p, gx, gy);  // also the results compared
    std::vector<int32_t> o(blocks.size() * 1024);
    ctx.download(o.data(), out, o.size() * 4);
    long long d2 = 0, d5 = 0;
    alignas(32) tran_low_t c2[1024], c5[1024];
    for (size_t i = 0; i < rs.size(); i++) {
      const int16_t* r = pool.data() + rs[i]->at;
      fwd_dct_avx2(r, w, tx, rs[i]->scale, c2);
      const bool have5 = simd_avx512() && fwd_dct_avx512(r, w, tx, rs[i]->scale, c5);
      for (int j = 0; j < cw * ch; j++) {
        d2 += o[i * 1024 + j] != c2[j];
        d5 += have5 && o[i * 1024 + j] != c5[j];
      }
      coeffs += cw * ch;
    }
    bad2 += d2, bad5 += d5;
    double best = 1e300;
    for (int r = 0; r < rounds; r++) {
      const auto t0 = std::chrono::steady_clock::now();
      ctx.begin_batch();
      for (int i = 0; i < 4; i++) ctx.dispatch(k, &p, gx, gy);
      ctx.wait(ctx.submit());
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4);
    }
    const double us = best / n, per_frame = frames ? static_cast<double>(calls[t]) / frames : 0, ms = us * per_frame / 1e3;
    total += ms;
    std::printf("%2dx%-5d %8d %10.0f %9.3f %9.2f %12lld %12lld\n", w, h, n, per_frame, us, ms, d2, d5);
    ctx.free(bb), ctx.free(out);
  }
  std::printf("coefficients %lld, different from avx2 %lld, from avx512 %lld\n", coeffs, bad2, bad5);
  std::printf("total GPU ms a frame (every call): %.1f\n", total);
  ctx.free(res);
  return bad2 || bad5 ? 1 : 0;
}

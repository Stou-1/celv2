#include "vk/vk_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <intrin.h>  // _InterlockedCompareExchange (G2's gates)

#include "core/profile.h"
#include "core/rd_int.h"
#include "gpu/inter_common.h"
#include "gpu/kernels_ref.h"
#include "gpu/sb_out.h"
#include "io/memory.h"
#include "vk/vk_fs.h"
#include "vk/vk_kernels.h"
#include "vk_shaders/rd_list.h"
#include "vk_shaders/rd_sum.h"
#include "vk_shaders/rd_tcq.h"
#include "vk_shaders/rd_tx.h"

extern "C" {
#include "av2/common/filter.h"
#include "av2/common/idct.h"
#include "av2/common/scan.h"
}

namespace {

constexpr int kIntraCosts = celv2::kSbBlocks * celv2::kNumModes;  // as shaders/common.slang
constexpr int kInterSlots = 4400;
// Workgroups a superblock of the cost kernel; any number gives the same costs.
constexpr int kShares = 4;

// C17 step 2d (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, section 4): the RD pass's scoring on
// the GPU, shaders/rd.slang's layouts.
constexpr int kRdSizes = 13;  // TX_4X4 .. TX_64X32
// Step 2d-2: the kernels run per group of GPU rows, at most this many superblocks a group (CELV2_RD_GROUP in its place)
// and at most kRdRows rows; the VRAM a group may take (W) can make it smaller, never under a row. 255 (8 rows of 1080p):
// S1's best fps at share 8 with 120 (within 0.1%), and the least RD batch time of the two
// (docs/reports/2026-11-15-c17-step2d2-groups.md).
constexpr int kRdGroupSbs = 255;
constexpr int kRdRows = 64;
constexpr uint64_t kOtherPerPixel = 38;  // the engine's VRAM a pixel beside its references' planes (vk_phase_layout())
struct RdPlane {  // common.slang's Plane
  uint64_t p;
  int32_t stride, w, h;
  uint64_t phase;
};
static_assert(sizeof(RdPlane) == 32);
struct RdFrame {  // rd.slang's Frame
  RdPlane src, refs[7];
  uint64_t out, sb_q, q, lb, eb, scan[kRdSizes];
  int64_t lam[256];
  double scale[kRdSizes];
  float ku0[kRdSizes], ku1[kRdSizes], kv0[kRdSizes], kv[kRdSizes];
  int32_t txs[kRdSizes];
  int32_t sb_cols, nrefs, intra_frame, intra64, rd_intra, rd_zero, S, verify;
  RdPlane src_uv[2], refs_uv[14];
  uint64_t ftap;
  int32_t uv, cap;
  uint64_t wmv;  // G2
  int32_t width, height;
};
static_assert(sizeof(RdFrame) == 3392 && offsetof(RdFrame, src_uv) == 2848);
struct RdBand {  // rd.slang's Band
  uint64_t trials, args, items[kRdSizes], coeff[kRdSizes], dropped[kRdSizes], outs[kRdSizes];
  int32_t cap[kRdSizes];
  uint64_t unused, counts, vt;
  int32_t rows[kRdRows];
  uint64_t recs, first, parts, uv, bitems, cfl;
  uint64_t xrecs, xn, xuv, gate;  // G2: the batch's (rd_xbatch())
  uint64_t xctr;                  // G2: the row's records so far (device memory)
  uint64_t mgate;                 // part d: the main tree's row gates (host memory; 0: none, the share's rows are the GPU's)
};
static_assert(sizeof(RdBand) == 864 && offsetof(RdBand, rows) == 512 && offsetof(RdBand, xrecs) == 816);
// Part d: rd_list's mark of a superblock it skipped (its row the CPU's), in its first block's count (a block has at most
// 30 trials); rd_sum skips it too.
constexpr uint8_t kRdSkipped = 255;
struct RdPush {  // rd.slang's Push
  uint64_t f, bd;
  int32_t nsb, t, kind, xcap;
};
static_assert(sizeof(RdPush) == 32);
constexpr size_t kRdTrial = 64, kRdItem = 8, kRdOut = 16;  // rd.slang's Trial, Item, Out
// G1: records a superblock (RdRec), at most; a trial past them is computed on the CPU. A key frame's superblock has 5525
// trials (425 blocks x 13 modes), an inter one about 2600-3500 (the RD work design's step 0a).
constexpr int kRdCap = 6144;
static_assert(CFL_ALPHABET_SIZE == 8, "rd.slang's CfL clamps alphas to +-8");
// G2: the alt kinds the GPU may score ("qwi"[k] is kind k), and each one's records a superblock in the host's lists, on
// average over a row (a row's records past sb_cols x this are computed on the CPU): q's 8 neighbours of each single
// (step 0a: md 3900, yo 8900 new trials an inter superblock), w's full search singles (at most 169 blocks x 7), i's 5
// blocks x 13 modes.
constexpr char kXKinds[] = "qwi";
constexpr int kXCap[3] = {10240, 1184, 65};
// G2 (plan 2c7bcb9, item 3): a hard cap on the bytes queued for the GPU, CELV2_RD_QUEUE_MB (default 1024): an item's
// bytes are the records it may write (its row's list); an item that would take the items given and not done past the
// cap is not given, and the RD-pass worker scores it at once (the yielding share's CPU path, the same bytes).
uint64_t x_queue_cap() {
  static const uint64_t cap = [] {
    const char* const e = std::getenv("CELV2_RD_QUEUE_MB");
    return static_cast<uint64_t>(e && *e ? std::max(0.0, std::atof(e)) * 1048576.0 : 1024.0 * 1048576.0);
  }();
  return cap;
}

// The host slots' grant: the bytes this process's engines hold, and --memory-limit's part for them.
std::mutex g_rd_mu;
uint64_t g_rd_granted = 0;
std::atomic<uint64_t> g_rd_limit{UINT64_MAX};

// CELV2_TEST_RD_FAULT (step 2d's test 4): count, cpu (every record flagged), alloc, source; gates (the head's row gates).
const char* rd_fault() {
  static const char* const e = std::getenv("CELV2_TEST_RD_FAULT");
  return e ? e : "";
}

// CELV2_TEST_RD_HEAD (part d's tests, independent of timing): cpu, every head row the CPU's (the gates set before the
// GPU starts, so every rd_list skips); gpu, none (the workers never take a row).
char rd_head_test() {
  static const char t = [] {
    const char* const e = std::getenv("CELV2_TEST_RD_HEAD");
    return e && !std::strcmp(e, "cpu") ? 'c' : e && !std::strcmp(e, "gpu") ? 'g' : 0;
  }();
  return t;
}

// CELV2_TEST_FS_FAULT (kind w on the GPU, step 4): alloc, kernel, source. Each leaves the search to the CPU.
const char* fs_fault() {
  static const char* const e = std::getenv("CELV2_TEST_FS_FAULT");
  return e ? e : "";
}

}  // namespace

bool rd_grant_fits(uint64_t granted, uint64_t bytes, uint64_t free, uint64_t limit) {
  return granted + bytes <= (free + granted) / 2 && granted + bytes <= limit;
}
bool rd_grant_ask(long long refused_at, long long launch) { return refused_at < 0 || launch - refused_at >= 100; }
void set_rd_slot_limit(uint64_t bytes) { g_rd_limit = bytes; }

// The CUDA engine's structure on Vulkan: the work is recorded in batches on one queue (a launch's
// motion search, then each superblock row with the download of its decisions, so collect() takes
// rows as they finish), references are kept under their keys, and prepare() uploads the next
// source and its intra costs behind the current launch.
struct VulkanEngine::Impl {
  int width, height, sb_size, sb_cols, sb_rows;
  celv2::vk::Context ctx;
  celv2::vk::Kernels k{ctx};
  // A luma pyramid (level 0, a reference's with its quarter-pel phases), with its upload buffer.
  struct Pyramid {
    celv2::vk::Buffer lv[celv2::kMeLevels];
    celv2::vk::DevPlane plane[celv2::kMeLevels];
    celv2::vk::HostBuffer stage;
  };
  // A reference's pyramid kept across launches under its key: a reconstruction is the reference
  // of several frames.
  struct RefSlot {
    long long key = -1;   // -1: none (or the caller gave no keys)
    long long used = -1;  // the launch that last used it
    Pyramid p;
    // G1: its U, V (one after the other) for the RD scoring's chroma, uploaded for key uv_key (-1: none).
    celv2::vk::Buffer uv;
    celv2::vk::HostBuffer uv_stage;
    long long uv_key = -1;
  };
  std::vector<std::unique_ptr<RefSlot>> slots;
  long long launches = 0;
  // A source's pyramid and intra costs. Two: while one frame is decided, prepare() makes the next one's.
  struct Src {
    long long key = -1;  // prepare()d for the launch with this src_key (-1: none)
    uint64_t done = 0;   // prepare()'s batch: it reads p.stage, so it is waited for before p.stage is written again
    Pyramid p;
    celv2::vk::Buffer intra;
    celv2::vk::Buffer uv;  // G1: the coded source's U, V, uploaded by a launch that scores chroma
    celv2::vk::HostBuffer uv_stage;
  };
  Src srcs[2];
  int cur_set = 0;  // the Src of the last launch
  celv2::vk::Buffer mvx[celv2::kMaxRefs][celv2::kMeLevels], mvy[celv2::kMaxRefs][celv2::kMeLevels];
  // The cost kernel's output for one superblock row (rows run one after the other on the queue, so
  // the next row's costs wait for this row's finalize): 1/sb_rows of the frame's (8 GB at 16K).
  celv2::vk::Buffer costs, out;
  celv2::vk::HostBuffer host_out;
  int row_streams = 1;
  std::vector<int> order;          // the superblock rows in the order launched
  std::vector<uint64_t> row_done;  // row_done[r]: the batch that brings row r's SbOut to host_out

  // C17 step 2d: the RD pass's trials scored on the GPU, a group of rows' batch after the engine batch of its last row
  // (rd_group()).
  struct Rd {
    int state = 0;  // 0: not tried, 1: the kernels built, -1: the CPU scores (no fp64, a kernel failed)
    celv2::vk::Kernel list, tx, tcq, sum;
    int smax = 0;         // slots a block the buffers hold (0: none)
    bool verify = false;  // they hold the trials too
    bool uv = false;      // they hold chroma items (G1)
    bool fuv = false;     // this launch scores chroma
    celv2::vk::Buffer tables, frame, band, args, work, recs, first, parts, buv, bitems, cfl, counts, vt, sbq;
    celv2::vk::HostBuffer hrecs, hfirst, hparts, huv, hcounts, hvt;
    uint64_t granted = 0;        // the host bytes this engine holds
    long long asks = 0, refused_at = -1;
    bool told = false;           // the refusal's line was written
    std::vector<uint64_t> done;  // done[r]: the batch that brings row r's slots to the host (0: the CPU scores it)
    std::vector<char> last;      // last[r]: r is its group's last row in the launch order
    int S = 0;                   // this launch's slots a block
    int kmax = 1;                // rows a group, at most (the buffers')
    long long rows = 0, groups = 0, frames = 0;  // rows and groups scored on the GPU, frames with any
    RdBand bd{};
    uint64_t tq = 0, tlb = 0, teb = 0, tscan[kRdSizes] = {}, tftap = 0;
    // G2: the alt kinds' records per kind, the frame's, written by rd_sum into host memory; the items' gates
    celv2::vk::HostBuffer hx[3], hxn[3], hxuv, gates;
    celv2::vk::Buffer xctr;
    int xhave = 0;  // the kinds the host lists hold (bit k)
    uint64_t xgranted = 0;
    long long xrefused_at = -1;
    bool xtold = false;
    // Part d: the main tree's row gates (head); the last group batch recorded (the gates are reset after it)
    celv2::vk::HostBuffer mgates;
    uint64_t mlast = 0;
    bool mtold = false;  // the gates' failure line was written
  } rd;

  // G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5; the plan's G2 step 0, ruling 2): the alt kinds'
  // new trials, a batch (an item) a superblock row and kind, recorded behind all of the frame's main-tree batches, row by
  // row in launch order (as the RD-pass workers come to them), each row's in the order q, w, i: the GPU takes the queue
  // in the order main tree, q, w, i. Each item has a gate in host memory: the GPU's rd_list marks it started (0 to 1) and
  // skips the item where the CPU took it (2). With the yielding share
  // (CELV2_RD_SHARE=yield), an RD-pass worker that needs an item the GPU has not started takes it (0 to 2) and scores it
  // itself (x_take()); else it waits for the GPU. Nothing is scored twice (a race, if the two sides' atomics are not one,
  // costs a duplicate, never a byte: a skipped superblock leaves no records, and the CPU computes what it finds none for).
  struct XSource : RdXSource {
    Impl* m = nullptr;
    bool take(char kind, int sb, RdXSet& out) override { return m->x_take(kind, sb, out); }
  } xsrc;
  int xmask = 0;  // this launch's kinds (bit k: kXKinds[k])
  bool xyield = false;
  std::vector<uint64_t> xvalue;  // xvalue[row * 3 + k]: its batch, 0: none (its gate at the same index)
  uint64_t xlast = 0;            // the last launch's last item
  long long xgpu[3] = {};                // items given, per kind
  std::atomic<long long> xcpu[3] = {};   // those the CPU took (the workers, x_take()) or the queue cap kept
  long long xcapped = 0;                  // items the queue cap kept from the GPU
  std::atomic<long long> xlost[3] = {};  // trials past a row's records (computed on the CPU)
  std::atomic<long long> xwait_us{0};    // the workers' time waiting in x_take()

  // Part d (docs/superpowers/specs/2026-11-27-parallel-chain-design.md, section 5; CELV2_RD_SHARE=head): every row in
  // share 8's groups, each row with a gate in host memory. The GPU's rd_list marks a superblock's row started (0 to 1),
  // or skips the superblock where the CPU took the row (2). collect() publishes a row once its engine batch is done; the
  // first RD-pass worker in a row takes it (0 to 2) where the GPU has not started it, else waits for the row's group
  // (m_take()). mown[r], the row's side as the workers saw it (0 not yet, 1 GPU, 2 CPU), makes one choice a row for them;
  // a superblock the GPU skipped all the same (the two sides' atomics not one across the bus) is the CPU's too. The same
  // bytes either way (the CPU and GPU records are the same, CELV2_RD_VERIFY).
  struct MainSource : RdMainSource {
    Impl* m = nullptr;
    void take(int sb, SbDecision& d) override { m->m_take(sb, d); }
  } msrc;
  bool mhead = false;  // this launch's
  std::unique_ptr<std::atomic<int>[]> mown;
  std::atomic<long long> mcpu{0}, mgpu{0}, mwait_us{0};  // rows the CPU took, the GPU's, the workers' wait for those

  int engines = 1;  // vk_phase_layout()'s

  // Kind w's full search (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md): its kernels and scratch,
  // made at the first launch that asks; the frame's MVs (kSbMvBytes a superblock), on the device and copied to the host
  // row by row in the engine's row batches.
  struct Fs {
    int state = 0;  // 0: not tried, 1: ready, -1: the CPU searches (a kernel or an allocation failed)
    std::unique_ptr<celv2::vk::FullSearch> k;
    celv2::vk::Buffer mv;
    celv2::vk::HostBuffer host;
    bool on = false;            // this launch's
    long long rows = 0, frames = 0;
  } fs;

  // The kernels and scratch once, the MV buffers for nsb superblocks; false: the CPU searches (one line, once).
  bool fs_ready(size_t nsb) {
    if (fs.state == 0) {
      fs.state = -1;
      try {
        if (!std::strcmp(fs_fault(), "kernel")) throw std::runtime_error("CELV2_TEST_FS_FAULT=kernel");
        if (!std::strcmp(fs_fault(), "alloc")) throw std::runtime_error("CELV2_TEST_FS_FAULT=alloc");
        fs.k = std::make_unique<celv2::vk::FullSearch>(ctx);
        fs.state = 1;
      } catch (const std::exception& e) {
        std::fprintf(stderr, "celv2: kind w's full search on the CPU: %s\n", e.what());
        return false;
      }
    }
    if (fs.state < 0) return false;
    try {
      ensure(fs.mv, nsb * celv2::vk::FullSearch::kSbMvBytes);
      ensure(fs.host, nsb * celv2::vk::FullSearch::kSbMvBytes);
    } catch (const std::exception& e) {
      fs.state = -1;
      fs.k.reset();
      ctx.free(fs.mv), ctx.free(fs.host);
      std::fprintf(stderr, "celv2: kind w's full search on the CPU: %s\n", e.what());
      return false;
    }
    return true;
  }

  Impl(int w, int h, int sb, int device)
      : width(w), height(h), sb_size(sb), sb_cols((w + sb - 1) / sb), sb_rows((h + sb - 1) / sb), ctx(device),
        row_done(sb_rows, 0), mown(new std::atomic<int>[sb_rows]()) {
    xsrc.m = this, msrc.m = this;
  }
  ~Impl() {
    try {
      ctx.finish();
    } catch (...) {  // a lost device: nothing left to wait for
    }
    auto free_pyramid = [&](Pyramid& p) {
      for (celv2::vk::Buffer& b : p.lv) ctx.free(b);
      ctx.free(p.stage);
    };
    for (Src& s : srcs) free_pyramid(s.p), ctx.free(s.intra), ctx.free(s.uv), ctx.free(s.uv_stage);
    for (auto& s : slots) free_pyramid(s->p), ctx.free(s->uv), ctx.free(s->uv_stage);
    for (int r = 0; r < celv2::kMaxRefs; r++)
      for (int l = 0; l < celv2::kMeLevels; l++) ctx.free(mvx[r][l]), ctx.free(mvy[r][l]);
    ctx.free(costs), ctx.free(out), ctx.free(host_out);
    fs.k.reset();
    ctx.free(fs.mv), ctx.free(fs.host);
    if (std::getenv("CELV2_FS_GPU"))
      std::fprintf(stderr, "celv2: kind w's full search on %s: %lld superblock rows in %lld frames\n", ctx.name().c_str(),
                   fs.rows, fs.frames);
    rd_free();
    ctx.free(rd.tables);
    if (std::getenv("CELV2_RD_SHARE"))
      std::fprintf(stderr, "celv2: rd scoring on %s: %lld superblock rows on the GPU, %lld groups in %lld frames (%.2f a frame)\n",
                   ctx.name().c_str(), rd.rows, rd.groups, rd.frames, rd.frames ? double(rd.groups) / rd.frames : 0.0);
    if (std::getenv("CELV2_RD_SHARE") || std::getenv("CELV2_RD_ALT"))
      std::fprintf(stderr, "celv2: rd alt kinds on %s: rows the GPU scored / the CPU took / trials past the lists: q %lld / %lld / %lld, "
                   "w %lld / %lld / %lld, i %lld / %lld / %lld; workers waited %.1f s; %lld kept by the queue cap\n", ctx.name().c_str(),
                   xgpu[0] - xcpu[0], xcpu[0].load(), xlost[0].load(), xgpu[1] - xcpu[1], xcpu[1].load(), xlost[1].load(), xgpu[2] - xcpu[2],
                   xcpu[2].load(), xlost[2].load(), xwait_us.load() / 1e6, xcapped);
    if (mcpu + mgpu > 0 && (std::getenv("CELV2_RD_SHARE") || celv2::profiling()))  // part d (the spec's M4)
      std::fprintf(stderr, "celv2: rd head on %s: rows the CPU took / the GPU scored: %lld / %lld; workers waited %.1f s for the GPU's\n",
                   ctx.name().c_str(), mcpu.load(), mgpu.load(), mwait_us.load() / 1e6);
  }

  void rd_free() {
    rd_xfree();
    for (celv2::vk::Buffer* b : {&rd.frame, &rd.band, &rd.args, &rd.work, &rd.recs, &rd.first, &rd.parts, &rd.buv, &rd.bitems,
                                 &rd.cfl, &rd.counts, &rd.vt, &rd.sbq, &rd.xctr})
      ctx.free(*b);
    for (celv2::vk::HostBuffer* b : {&rd.hrecs, &rd.hfirst, &rd.hparts, &rd.huv, &rd.hcounts, &rd.hvt, &rd.mgates}) ctx.free(*b);
    const std::lock_guard<std::mutex> lock(g_rd_mu);
    g_rd_granted -= rd.granted;
    rd.granted = 0, rd.smax = 0;
  }

  // The kernels and tables, once (false: the CPU scores, with one line on stderr).
  bool rd_kernels() {
    if (rd.state) return rd.state > 0;
    rd.state = -1;
    if (!ctx.has_fp64()) {
      std::fprintf(stderr, "celv2: rd scoring on the CPU: %s has no shaderFloat64\n", ctx.name().c_str());
      return false;
    }
    try {
      rd.list = ctx.kernel(kSpv_rd_list, sizeof(RdPush)), rd.tx = ctx.kernel(kSpv_rd_tx, sizeof(RdPush));
      rd.tcq = ctx.kernel(kSpv_rd_tcq, sizeof(RdPush)), rd.sum = ctx.kernel(kSpv_rd_sum, sizeof(RdPush));
      rd.list.name = "rd list", rd.tx.name = "rd tx", rd.tcq.name = "rd tcq", rd.sum.name = "rd sum";
      // The tables of section 1: per qindex (dqv, maxl, lam, first), the levels' bits, the end of block's, the scans.
      std::vector<uint8_t> blob;
      auto put = [&](const void* p, size_t n) {
        const size_t at = (blob.size() + 15) & ~size_t{15};
        blob.resize(at + n);
        std::memcpy(blob.data() + at, p, n);
        return at;
      };
      std::vector<celv2::rdi::TcqParams> q(256);
      int maxl = 0;
      for (int i = 0; i < 256; i++) q[i] = celv2::rdi::tcq_params(i), maxl = std::max(maxl, int{q[i].maxl_tcq});
      std::vector<int32_t> lb(maxl + 1), eb(1025);
      for (int l = 0; l <= maxl; l++) lb[l] = static_cast<int32_t>(celv2::rdi::level_bits512(l));
      for (int e = 0; e <= 1024; e++) eb[e] = static_cast<int32_t>(celv2::rdi::eob_bits512(e));
      const size_t oq = put(q.data(), q.size() * sizeof q[0]), olb = put(lb.data(), lb.size() * 4), oeb = put(eb.data(), eb.size() * 4);
      // G1: predict_chroma()'s kernels (rd_pass.cpp): EIGHTTAP_REGULAR's for a side of 4 or less, then for more.
      std::vector<int32_t> ftap;
      for (const int side : {4, 8}) {
        const InterpFilterParams* const fp = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, side);
        for (int ph = 0; ph < 16; ph++) {
          const int16_t* const k = av2_get_interp_filter_subpel_kernel(fp, ph);
          ftap.insert(ftap.end(), k, k + 8);
        }
      }
      const size_t oft = put(ftap.data(), ftap.size() * 4);
      size_t os[kRdSizes];
      for (int t = 0; t < kRdSizes; t++) {
        const int n = std::min(int{tx_size_wide[t]}, 32) * std::min(int{tx_size_high[t]}, 32);
        const SCAN_ORDER* const so = get_scan(static_cast<TX_SIZE>(t), DCT_DCT);
        const std::vector<int32_t> sc(so->scan, so->scan + n);
        os[t] = put(sc.data(), sc.size() * 4);
      }
      rd.tables = ctx.buffer(blob.size());
      ctx.upload(rd.tables, blob.data(), blob.size());
      const uint64_t a = rd.tables.addr;
      rd.tq = a + oq, rd.tlb = a + olb, rd.teb = a + oeb, rd.tftap = a + oft;
      for (int t = 0; t < kRdSizes; t++) rd.tscan[t] = a + os[t];
    } catch (const std::exception& e) {
      std::fprintf(stderr, "celv2: rd scoring on the CPU: %s\n", e.what());
      return false;
    }
    rd.state = 1;
    return true;
  }

  // The buffers for smax slots a block (verify: and the trials; uv: chroma items), the host ones by the grant of the free
  // RAM (section 4, "Buffers"); false: refused or failed, the CPU scores (asked again 100 launches after).
  bool rd_buffers(int smax, bool verify, bool uv) {
    if (rd.smax >= smax && rd.verify == verify && (rd.uv || !uv)) return true;
    if (!rd_grant_ask(rd.refused_at, rd.asks)) return false;
    rd_free();
    const size_t nsb = static_cast<size_t>(sb_cols) * sb_rows, blocks = nsb * celv2::kSbBlocks;
    // A superblock's host bytes: records, first records, the 64-size blocks' parts, intra chroma, counts.
    const size_t sb_host = kRdCap * sizeof(RdRec) + celv2::kSbBlocks * (4 + sizeof(RdUv) + 1) + 5 * smax * sizeof(RdParts);
    const uint64_t bytes = nsb * sb_host + (verify ? blocks * smax * 16 : 0);
    try {
      if (!std::strcmp(rd_fault(), "alloc")) throw std::runtime_error("CELV2_TEST_RD_FAULT=alloc");
      {
        const std::lock_guard<std::mutex> lock(g_rd_mu);
        uint64_t free = available_memory_bytes();
        if (test_free_memory()) free -= std::min(free, g_rd_granted);  // a committed buffer's bytes are no longer free
        if (!rd_grant_fits(g_rd_granted, bytes, free, g_rd_limit)) {
          if (!rd.told)
            std::fprintf(stderr, "celv2: rd scoring on the CPU: %.1f MB of records, %.1f MB free RAM, %.1f MB granted\n",
                         bytes / 1048576.0, free / 1048576.0, g_rd_granted / 1048576.0);
          rd.told = true, rd.refused_at = rd.asks;
          return false;
        }
        // Filled at once: committed, so the next grant's free RAM has it.
        auto host = [&](celv2::vk::HostBuffer& b, size_t n) { b = ctx.host_buffer(n), std::memset(b.map, 0, b.size); };
        host(rd.hrecs, nsb * kRdCap * sizeof(RdRec)), host(rd.hfirst, blocks * 4), host(rd.hparts, nsb * 5 * smax * sizeof(RdParts));
        host(rd.huv, blocks * sizeof(RdUv)), host(rd.hcounts, blocks);
        if (verify) host(rd.hvt, blocks * smax * 16);
        g_rd_granted += bytes, rd.granted = bytes;
      }
      // Each size's items a superblock: per slot a trial of every block, a 64-size block's 32x32 parts too, its chroma
      // U and V (uv, 8 or more a side); per block its chroma DC and CfL, U and V. Then the group's.
      int per[kRdSizes] = {}, blk[kRdSizes] = {};
      for (int b = 0; b < celv2::kSbBlocks; b++) {
        int x, y, w, h;
        celv2::sb_block_geom(b, &x, &y, &w, &h);
        for (int t = 0; t < kRdSizes; t++) per[t] += tx_size_wide[t] == w && tx_size_high[t] == h;
        if (w == 64 || h == 64) per[TX_32X32] += (w / 32) * (h / 32);
        if (!uv || std::min(w, h) < 8) continue;
        for (int t = 0; t < kRdSizes; t++)
          if (tx_size_wide[t] == w / 2 && tx_size_high[t] == h / 2) per[t] += 2, blk[t] += 4;
      }
      // A group's rows (section 4, "Groups, batches and rows"): N = min(kRdGroupSbs, W / a superblock's bytes), W half
      // of what this engine's part of the free VRAM leaves after its own estimate; never under a row.
      size_t per_sb = static_cast<size_t>(celv2::kSbBlocks) * smax * (kRdTrial + (verify ? 16 : 0)) + sb_host + celv2::kSbBlocks * 24;
      for (int t = 0; t < kRdSizes; t++)
        per_sb += static_cast<size_t>(smax * per[t] + blk[t]) *
                  (kRdItem + 4 * std::min(int{tx_size_wide[t]}, 32) * std::min(int{tx_size_high[t]}, 32) + 8 + kRdOut);
      const char* const fv = std::getenv("CELV2_TEST_FREE_VRAM_MB");
      const uint64_t vram = fv && *fv ? std::strtoull(fv, nullptr, 10) << 20 : ctx.free_vram();
      const int64_t planes = layout == 'A' ? 1 : layout == 'B' ? 4 : celv2::kSubpelPhases;
      const int64_t W = std::max<int64_t>(0, (static_cast<int64_t>(vram / std::max(engines, 1)) -
                                              static_cast<int64_t>(width) * height * static_cast<int64_t>(planes * 7 + kOtherPerPixel + (uv ? 4 : 0))) / 2);
      const char* const eg = std::getenv("CELV2_RD_GROUP");
      const int64_t N = std::min<int64_t>(eg && std::atoi(eg) > 0 ? std::atoi(eg) : kRdGroupSbs, W / static_cast<int64_t>(per_sb));
      rd.kmax = static_cast<int>(std::clamp<int64_t>(N / sb_cols, 1, std::min(kRdRows, sb_rows)));
      const size_t gsb = static_cast<size_t>(rd.kmax) * sb_cols, gblocks = gsb * celv2::kSbBlocks;
      size_t at = 0;
      auto take = [&](size_t n) {
        const size_t o = at;
        at = (at + n + 255) & ~size_t{255};
        return o;
      };
      const size_t o_trials = take(gblocks * smax * kRdTrial);
      size_t o_items[kRdSizes], o_coeff[kRdSizes], o_drop[kRdSizes], o_out[kRdSizes];
      for (int t = 0; t < kRdSizes; t++) {
        const size_t cap = gsb * (smax * per[t] + blk[t]);
        const int n = std::min(int{tx_size_wide[t]}, 32) * std::min(int{tx_size_high[t]}, 32);
        rd.bd.cap[t] = static_cast<int32_t>(cap);
        o_items[t] = take(cap * kRdItem), o_coeff[t] = take(cap * n * 4), o_drop[t] = take(cap * 8), o_out[t] = take(cap * kRdOut);
      }
      rd.work = ctx.buffer(at);
      rd.args = ctx.buffer(kRdSizes * 32, true);
      rd.frame = ctx.buffer(sizeof(RdFrame)), rd.band = ctx.buffer(sizeof(RdBand));
      rd.recs = ctx.buffer(gsb * kRdCap * sizeof(RdRec)), rd.first = ctx.buffer(gblocks * 4);
      rd.parts = ctx.buffer(gsb * 5 * smax * sizeof(RdParts)), rd.buv = ctx.buffer(gblocks * sizeof(RdUv));
      rd.bitems = ctx.buffer(gblocks * 16), rd.cfl = ctx.buffer(gblocks * 8);
      rd.counts = ctx.buffer((gblocks + 3) & ~size_t{3});
      if (verify) rd.vt = ctx.buffer(gblocks * smax * 16);
      rd.sbq = ctx.buffer((nsb + 3) & ~size_t{3});
      rd.xctr = ctx.buffer(4);
      if (std::getenv("CELV2_RD_SHARE"))  // step 2d-2's measurement 4
        std::fprintf(stderr, "celv2: rd groups on %s: %.0f MB free VRAM, %.0f MB after the RD buffers (%.0f MB), W %.0f MB: "
                     "at most %d rows (%zu superblocks) a group\n", ctx.name().c_str(), vram / 1048576.0,
                     ctx.free_vram() / 1048576.0, (at + rd.recs.size + rd.first.size + rd.parts.size + rd.buv.size + rd.bitems.size + rd.cfl.size) / 1048576.0,
                     W / 1048576.0, rd.kmax, gsb);
      const uint64_t w = rd.work.addr;
      rd.bd.trials = w + o_trials, rd.bd.args = rd.args.addr;
      for (int t = 0; t < kRdSizes; t++)
        rd.bd.items[t] = w + o_items[t], rd.bd.coeff[t] = w + o_coeff[t], rd.bd.dropped[t] = w + o_drop[t], rd.bd.outs[t] = w + o_out[t];
      rd.bd.unused = 0, rd.bd.counts = rd.counts.addr, rd.bd.vt = verify ? rd.vt.addr : 0;
      rd.bd.recs = rd.recs.addr, rd.bd.first = rd.first.addr, rd.bd.parts = rd.parts.addr, rd.bd.uv = rd.buv.addr;
      rd.bd.bitems = rd.bitems.addr, rd.bd.cfl = rd.cfl.addr, rd.bd.xctr = rd.xctr.addr;
      ctx.upload(rd.band, &rd.bd, sizeof rd.bd);
    } catch (const std::exception& e) {
      rd_free();
      if (!rd.told) std::fprintf(stderr, "celv2: rd scoring on the CPU: %s\n", e.what());
      rd.told = true, rd.refused_at = rd.asks;
      return false;
    }
    rd.smax = smax, rd.verify = verify, rd.uv = uv;
    return true;
  }

  // A group's RD batch: its row table and the counters zeroed, rd_list over its superblocks, rd_tx and rd_tcq per size,
  // rd_sum; then each row's slots to the row's place in the host buffer. One timeline value for the group's rows.
  void rd_group(const std::vector<int>& rows) {
    ctx.begin_batch();
    ctx.span_begin();
    uint32_t zero[kRdSizes * 8];
    for (int t = 0; t < kRdSizes; t++) {
      const uint32_t z[8] = {1024, 0, 1, 16, 0, 1, 0, 0};  // rd_tx's (1024, lines, 1), rd_tcq's (16, lines, 1), n
      std::copy(z, z + 8, zero + 8 * t);
    }
    ctx.update(rd.args, zero, sizeof zero);
    int32_t table[kRdRows] = {};
    std::copy(rows.begin(), rows.end(), table);
    ctx.update(rd.band, table, sizeof table, offsetof(RdBand, rows));
    const int n = static_cast<int>(rows.size()) * sb_cols;
    RdPush p{rd.frame.addr, rd.band.addr, n, 0, 0, 0};
    ctx.dispatch(rd.list, &p, static_cast<uint32_t>(n));
    for (int t = rd.fuv ? 0 : 1; t < kRdSizes; t++) {  // 4x4: chroma alone
      p.t = t;
      ctx.dispatch_indirect(rd.tx, &p, rd.args, t * 32, false);
    }
    ctx.barrier();
    for (int t = rd.fuv ? 0 : 1; t < kRdSizes; t++) {
      p.t = t;
      ctx.dispatch_indirect(rd.tcq, &p, rd.args, t * 32 + 12, false);
    }
    ctx.barrier();
    p.t = 0;
    ctx.dispatch(rd.sum, &p, static_cast<uint32_t>(n));
    const size_t blocks = static_cast<size_t>(sb_cols) * celv2::kSbBlocks, sbs = sb_cols;
    for (size_t i = 0; i < rows.size(); i++) {
      const size_t first = static_cast<size_t>(rows[i]) * blocks, from = i * blocks, fsb = rows[i] * sbs, gsb = i * sbs;
      ctx.copy(rd.hrecs, fsb * kRdCap * sizeof(RdRec), rd.recs, gsb * kRdCap * sizeof(RdRec), sbs * kRdCap * sizeof(RdRec));
      ctx.copy(rd.hfirst, first * 4, rd.first, from * 4, blocks * 4);
      ctx.copy(rd.hparts, fsb * 5 * rd.S * sizeof(RdParts), rd.parts, gsb * 5 * rd.S * sizeof(RdParts), sbs * 5 * rd.S * sizeof(RdParts));
      if (rd.fuv) ctx.copy(rd.huv, first * sizeof(RdUv), rd.buv, from * sizeof(RdUv), blocks * sizeof(RdUv));
      ctx.copy(rd.hcounts, first, rd.counts, from, blocks);
      if (rd.verify) ctx.copy(rd.hvt, first * rd.S * 16, rd.vt, from * rd.S * 16, blocks * rd.S * 16);
    }
    ctx.span_end("rd batch");
    const uint64_t done = ctx.submit();
    for (int r : rows) rd.done[r] = done;
    rd.last[rows.back()] = 1, rd.mlast = done;
    rd.rows += static_cast<long long>(rows.size()), rd.groups++;
  }

  // G2: the host lists of the kinds in mask (all held after) and the gates, by the grant as rd_buffers()'s; false:
  // refused or failed, the CPU scores those kinds (asked again 100 launches after).
  void rd_xfree() {
    for (int k = 0; k < 3; k++) ctx.free(rd.hx[k]), ctx.free(rd.hxn[k]);
    ctx.free(rd.hxuv), ctx.free(rd.gates);
    const std::lock_guard<std::mutex> lock(g_rd_mu);
    g_rd_granted -= rd.xgranted;
    rd.xgranted = 0, rd.xhave = 0;
  }
  bool rd_xhost(int mask) {
    if ((rd.xhave & mask) == mask) return true;
    if (!rd_grant_ask(rd.xrefused_at, rd.asks)) return false;
    mask |= rd.xhave;
    rd_xfree();
    const size_t nsb = static_cast<size_t>(sb_cols) * sb_rows, nrow = (1 + 3 * static_cast<size_t>(sb_cols)) * 4 * sb_rows;
    uint64_t bytes = (mask & 4 ? nsb * 5 * sizeof(RdUv) : 0) + static_cast<size_t>(sb_rows) * 3 * 4;
    for (int k = 0; k < 3; k++)
      if (mask >> k & 1) bytes += nsb * kXCap[k] * sizeof(RdXRec) + nrow;
    try {
      const std::lock_guard<std::mutex> lock(g_rd_mu);
      uint64_t free = available_memory_bytes();
      if (test_free_memory()) free -= std::min(free, g_rd_granted);
      if (!rd_grant_fits(g_rd_granted, bytes, free, g_rd_limit)) {
        if (!rd.xtold)
          std::fprintf(stderr, "celv2: rd alt kinds on the CPU: %.1f MB of records, %.1f MB free RAM, %.1f MB granted\n",
                       bytes / 1048576.0, free / 1048576.0, g_rd_granted / 1048576.0);
        rd.xtold = true, rd.xrefused_at = rd.asks;
        return false;
      }
      auto host = [&](celv2::vk::HostBuffer& b, size_t n) { b = ctx.host_buffer(n, true), std::memset(b.map, 0, b.size); };
      for (int k = 0; k < 3; k++)
        if (mask >> k & 1) host(rd.hx[k], nsb * kXCap[k] * sizeof(RdXRec)), host(rd.hxn[k], nrow);
      if (mask & 4) host(rd.hxuv, nsb * 5 * sizeof(RdUv));
      host(rd.gates, static_cast<size_t>(sb_rows) * 3 * 4);
      g_rd_granted += bytes, rd.xgranted = bytes, rd.xhave = mask;
    } catch (const std::exception& e) {
      for (int k = 0; k < 3; k++) ctx.free(rd.hx[k]), ctx.free(rd.hxn[k]);
      ctx.free(rd.hxuv), ctx.free(rd.gates);
      rd.xhave = 0;
      if (!rd.xtold) std::fprintf(stderr, "celv2: rd alt kinds on the CPU: %s\n", e.what());
      rd.xtold = true, rd.xrefused_at = rd.asks;
      return false;
    }
    return true;
  }

  // G2: kind k's batch for superblock row r (rd_group()'s kernels with Push::kind), writing the row's place in the kind's
  // host lists; its gate is r * 3 + k.
  uint64_t rd_xbatch(int r, int k) {
    ctx.begin_batch();
    ctx.span_begin();
    uint32_t zero[kRdSizes * 8];
    for (int t = 0; t < kRdSizes; t++) {
      const uint32_t z[8] = {1024, 0, 1, 16, 0, 1, 0, 0};
      std::copy(z, z + 8, zero + 8 * t);
    }
    ctx.update(rd.args, zero, sizeof zero);
    int32_t table[kRdRows] = {r};
    ctx.update(rd.band, table, sizeof table, offsetof(RdBand, rows));
    const size_t nn = 1 + 3 * static_cast<size_t>(sb_cols);
    const uint64_t at[4] = {rd.hx[k].addr + static_cast<size_t>(r) * sb_cols * kXCap[k] * sizeof(RdXRec), rd.hxn[k].addr + r * nn * 4,
                            k == 2 && rd.fuv ? rd.hxuv.addr + static_cast<size_t>(r) * sb_cols * 5 * sizeof(RdUv) : 0,
                            rd.gates.addr + (r * 3 + k) * 4};
    ctx.update(rd.band, at, sizeof at, offsetof(RdBand, xrecs));
    const uint32_t z0 = 0;
    ctx.update(rd.xctr, &z0, 4);
    RdPush p{rd.frame.addr, rd.band.addr, sb_cols, 0, k + 1, sb_cols * kXCap[k]};
    ctx.dispatch(rd.list, &p, static_cast<uint32_t>(sb_cols));
    for (int t = rd.fuv ? 0 : 1; t < kRdSizes; t++) {
      p.t = t;
      ctx.dispatch_indirect(rd.tx, &p, rd.args, t * 32, false);
    }
    ctx.barrier();
    for (int t = rd.fuv ? 0 : 1; t < kRdSizes; t++) {
      p.t = t;
      ctx.dispatch_indirect(rd.tcq, &p, rd.args, t * 32 + 12, false);
    }
    ctx.barrier();
    p.t = 0;
    ctx.dispatch(rd.sum, &p, static_cast<uint32_t>(sb_cols));
    ctx.span_end(k == 0 ? "rd q" : k == 1 ? "rd w" : "rd i");
    return ctx.submit();
  }

  // RdXSource::take(): kind's records of superblock sb, or false: the CPU scores them (not listed, or, with the yielding
  // share, not started on the GPU, which this call then makes the CPU's).
  bool x_take(char kind, int sb, RdXSet& out) {
    const char* const p = kind ? std::strchr(kXKinds, kind) : nullptr;
    const int k = p ? static_cast<int>(p - kXKinds) : -1, row = sb / sb_cols;
    if (k < 0 || !(xmask >> k & 1) || row < 0 || row >= sb_rows || !xvalue[row * 3 + k]) return false;
    volatile long* const gate = static_cast<volatile long*>(rd.gates.map) + row * 3 + k;
    if (xyield && (*gate == 2 || _InterlockedCompareExchange(gate, 2, 0) == 0)) {
      if (sb % sb_cols == 0) xcpu[k]++;  // shortcut: counted at the row's first superblock (a row's are taken together)
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ctx.wait(xvalue[row * 3 + k]);
    xwait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    const int32_t* const n = static_cast<const int32_t*>(rd.hxn[k].map) + static_cast<size_t>(row) * (1 + 3 * sb_cols) + 3 * (sb % sb_cols);
    out.n = n[3];
    // n[2] (the superblock's first record) only where it has records: past the cap it may point past the list's end.
    out.recs = static_cast<const RdXRec*>(rd.hx[k].map) + static_cast<size_t>(row) * sb_cols * kXCap[k] + (out.n ? n[2] : 0);
    out.uv = k == 2 && rd.fuv ? static_cast<const RdUv*>(rd.hxuv.map) + static_cast<size_t>(sb) * 5 : nullptr;
    if (n[1] > n[3]) xlost[k] += n[1] - n[3];
    if (out.n && !std::strcmp(rd_fault(), "xcost")) const_cast<RdXRec*>(out.recs)->d[0] += 1;  // CELV2_TEST_RD_FAULT
    return true;
  }

  // Frame superblock i's main-tree records from the host buffers (its group done) into d.
  void m_attach(size_t i, SbDecision& d) {
    const int S = rd.S;
    RdRec* const recs = static_cast<RdRec*>(rd.hrecs.map);
    uint8_t* const counts = static_cast<uint8_t*>(rd.hcounts.map);
    d.rd_counts = counts + i * celv2::kSbBlocks, d.rd_first = static_cast<const int32_t*>(rd.hfirst.map) + i * celv2::kSbBlocks;
    d.rd_recs = recs + i * kRdCap, d.rd_parts = static_cast<const RdParts*>(rd.hparts.map) + i * 5 * S;
    d.rd_uv = rd.fuv ? static_cast<const RdUv*>(rd.huv.map) + i * celv2::kSbBlocks : nullptr;
    d.rd_cap = kRdCap, d.rd_stride = S;
    d.rd_trials = rd.verify ? static_cast<const int32_t*>(rd.hvt.map) + i * celv2::kSbBlocks * S * 4 : nullptr;
    if (i % sb_cols) return;
    // CELV2_TEST_RD_FAULT (test 4): the row's first block with trials gets its count changed (count); cpu: every record
    // of the row's first superblock flagged.
    const char* const fault = rd_fault();
    if (!std::strcmp(fault, "cpu"))
      for (int k = 0; k < kRdCap; k++) recs[i * kRdCap + k].flag = 1;
    for (size_t b = i * celv2::kSbBlocks; !std::strcmp(fault, "count") && b < (i + 1) * celv2::kSbBlocks; b++)
      if (counts[b]) {
        counts[b]++;
        break;
      }
  }

  // Part d: RdMainSource::take() (MainSource's rule).
  void m_take(int sb, SbDecision& d) {
    const int row = sb / sb_cols;
    int o = mown[row].load();
    if (!o) {
      volatile long* const gate = static_cast<volatile long*>(rd.mgates.map) + row;
      const long prev = rd_head_test() == 'g' ? 1 : *gate == 2 ? 2 : _InterlockedCompareExchange(gate, 2, 0);
      const int want = prev == 1 ? 1 : 2;
      if (mown[row].compare_exchange_strong(o, want)) (want == 2 ? mcpu : mgpu)++, o = want;
    }
    if (o == 2) return;
    const auto t0 = std::chrono::steady_clock::now();
    ctx.wait(rd.done[row]);
    mwait_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (static_cast<const uint8_t*>(rd.hcounts.map)[static_cast<size_t>(sb) * celv2::kSbBlocks] == kRdSkipped) return;
    m_attach(static_cast<size_t>(sb), d);
  }

  // b holds at least n bytes (reallocated when smaller).
  void ensure(celv2::vk::Buffer& b, size_t n) {
    if (b.size >= n) return;
    ctx.free(b);
    b = ctx.buffer(n);
  }
  void ensure(celv2::vk::HostBuffer& b, size_t n) {
    if (b.size >= n) return;
    ctx.free(b);
    b = ctx.host_buffer(n);
  }

  // G1: f's U and V, one after the other, into b (recorded in the open batch).
  void upload_uv(const Frame420& f, celv2::vk::Buffer& b, celv2::vk::HostBuffer& st) {
    const size_t n = f.u.size() + f.v.size();
    ensure(b, n);
    ensure(st, n);
    std::memcpy(st.map, f.u.data(), f.u.size());
    std::memcpy(static_cast<uint8_t*>(st.map) + f.u.size(), f.v.data(), f.v.size());
    ctx.copy(b, 0, st, 0, n);
  }

  char layout = '1';  // vk_phase_layout()'s
  static constexpr uint64_t kOnDemand = 1ull << 63, kHalf = 1ull << 62;

  // As the CUDA engine's upload, recorded in the open batch: the padded luma plane and its pyramid; a
  // reference's level 0 also gets its quarter-pel phases.
  void upload(const Frame420& f, Pyramid& p, bool phases) {
    const size_t n = f.y.size();
    ensure(p.lv[0], !phases || layout == 'A' ? n : layout == 'B' ? n * 4 : n * celv2::kSubpelPhases);
    ensure(p.stage, n);
    std::memcpy(p.stage.map, f.y.data(), n);
    ctx.copy(p.lv[0], 0, p.stage, 0, n);
    p.plane[0] = {&p.lv[0], f.stride_y(), f.pw, f.ph};
    if (phases && layout == 'A') {
      p.plane[0].phase = kOnDemand;
    } else if (phases && layout == 'B') {
      k.subpel(p.plane[0], p.lv[0], n, true);
      p.plane[0].phase = n | kHalf;
    } else if (phases) {
      k.subpel(p.plane[0], p.lv[0], n);
      p.plane[0].phase = n;
    }
    for (int l = 1; l < celv2::kMeLevels; l++) {
      const int w = p.plane[l - 1].w / 2, h = p.plane[l - 1].h / 2;
      ensure(p.lv[l], static_cast<size_t>(w) * h);
      k.downsample(p.plane[l - 1], p.lv[l]);
      p.plane[l] = {&p.lv[l], w, w, h};
    }
  }
};

// How a reference's quarter-pel phases are held (the speed budget spec), by frame size: whole encode, 16 planes
// against 4, 2026-11-05 (under load): 1080p 9.44 / 5.42 fps on the RTX 5090, 1.40 / 0.78 on the Arc Pro B50; 4K 2.09 /
// 1.80, 0.42 / 0.26; 8K 1.90 / 1.95 s a frame, 4.6 / 5.4; 16K 7.3 / 7.1, 23.1 / 19.4. Between 8K and 16K is not
// measured. Then by free VRAM: seven references' planes, and the rest: other 4.66 GiB, 38 B/px (7 refs, 2026-11-07;
// 2026-11-04-vram-16k.md).
char vk_phase_layout(int64_t pixels, uint64_t free_vram, int engines) {
  free_vram /= static_cast<uint64_t>(std::max(engines, 1));
  constexpr int64_t kHalfPlanesFrom = 8192ll * 8192;
  auto fits = [&](int planes) { return static_cast<uint64_t>(pixels) * (planes * 7 + kOtherPerPixel) <= free_vram; };
  if (pixels < kHalfPlanesFrom && fits(celv2::kSubpelPhases)) return '1';
  return fits(4) ? 'B' : fits(1) ? 'A' : 0;
}

VulkanEngine::VulkanEngine(int width, int height, int sb_size, int device, int engines) {
  if (width <= 0 || height <= 0) throw std::runtime_error("VulkanEngine: frame size must be positive");
  if (sb_size != 64) throw std::runtime_error("VulkanEngine: only 64x64 superblocks are supported");
  impl_ = std::make_unique<Impl>(width, height, sb_size, device);
  impl_->engines = engines;
  const char* const e = std::getenv("CELV2_VK_PHASES");  // A, B or 16: that layout (tests)
  // Kind w's full search, where it may run (CELV2_FS_GPU): its fixed scratch and its MVs (2.9 B a pixel) an engine.
  const char* const fe = std::getenv("CELV2_FS_GPU");
  const int64_t pixels = static_cast<int64_t>(width) * height;
  const uint64_t fs_vram = !fe || *fe != '0' ? (celv2::vk::FullSearch::kScratchBytes + pixels * 3) * std::max(engines, 1) : 0;
  const uint64_t vram = impl_->ctx.free_vram();
  impl_->layout = e && (*e == 'A' || *e == 'B') ? *e : e ? '1' : vk_phase_layout(pixels, vram - std::min(vram, fs_vram), engines);
  if (!impl_->layout) throw std::runtime_error("VulkanEngine: not enough free VRAM");
}

VulkanEngine::~VulkanEngine() = default;

const std::string& VulkanEngine::device_name() const { return impl_->ctx.name(); }

void VulkanEngine::set_row_streams(int n) { impl_->row_streams = n; }

void VulkanEngine::warm(int slots, bool verify, bool uv, bool fs) {
  Impl& m = *impl_;
  if (slots > 0 && m.rd_kernels()) m.rd_buffers(slots, verify, uv);  // as launch()'s (refused: asked again 100 launches on)
  if (fs) m.fs_ready(static_cast<size_t>(m.sb_cols) * m.sb_rows);
}

void VulkanEngine::prepare(const Frame420& next, long long key) {
  Impl& m = *impl_;
  if (key < 0 || next.width != m.width || next.height != m.height) return;
  // The Src the last launch does not use: its previous work (two launches back) was collected.
  Impl::Src& s = m.srcs[1 - m.cur_set];
  s.key = -1;
  if (s.done) m.ctx.wait(s.done);
  m.ctx.begin_batch();
  try {
    m.upload(next, s.p, false);
    m.ensure(s.intra, static_cast<size_t>(m.sb_cols) * m.sb_rows * kIntraCosts * sizeof(int64_t));
    m.k.intra(s.p.plane[0], m.sb_cols, 0, m.sb_rows, kShares, s.intra);
  } catch (...) {
    m.ctx.finish();
    throw;
  }
  s.done = m.ctx.submit();
  s.key = key;
}

void VulkanEngine::launch(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex, DecisionMap& dm,
                          const std::vector<long long>& ref_keys, long long src_key) {
  Impl& m = *impl_;
  if (src.width != m.width || src.height != m.height)
    throw std::runtime_error("VulkanEngine: source size does not match the engine");
  for (const Frame420* r : refs)
    if (r->width != m.width || r->height != m.height)
      throw std::runtime_error("VulkanEngine: reference size does not match the engine");
  if (refs.size() > static_cast<size_t>(celv2::kMaxRefs)) throw std::runtime_error("VulkanEngine: too many references");
  if (!ref_keys.empty() && ref_keys.size() != refs.size())
    throw std::invalid_argument("VulkanEngine: one key per reference");
  const int nrefs = static_cast<int>(refs.size());
  const size_t nsb = static_cast<size_t>(m.sb_cols) * m.sb_rows;
  m.xmask = 0, m.mhead = false;
  // C17 step 2d: the RD pass's trials scored on the GPU (rd_ given, a share above 0); else, or where the kernels or
  // buffers are missing, the CPU scores them (the same bytes).
  const RdScoring* const rd = rd_ && rd_->share > 0 && rd_->sb_qindex.size() == nsb ? rd_ : nullptr;
  bool rd_on = false;
  m.rd.done.assign(m.sb_rows, 0), m.rd.last.assign(m.sb_rows, 0);
  if (rd) {
    m.rd.asks++;
    m.rd.S = nrefs ? (rd->rd_intra ? 29 : 17) : 13;
    m.rd.fuv = rd->uv;
    rd_on = m.rd_kernels() && m.rd_buffers(rd->rd_intra ? 29 : 17, rd->verify, rd->uv) && m.rd.S <= m.rd.smax;
  }
  try {  // a failure leaves no batch open or running
    m.ctx.begin_batch();
    // The Src prepare()d for this frame, else the other one, uploaded now (its intra costs per row).
    int use = -1;
    for (int i = 0; i < 2; i++)
      if (src_key >= 0 && m.srcs[i].key == src_key) use = i;
    const bool prepared = use >= 0;
    if (!prepared) {
      use = 1 - m.cur_set;
      if (m.srcs[use].done) m.ctx.wait(m.srcs[use].done);
      m.upload(src, m.srcs[use].p, false);
      m.ensure(m.srcs[use].intra, nsb * kIntraCosts * sizeof(int64_t));
    }
    m.srcs[use].key = -1;  // used: a later prepare() may overwrite it
    m.cur_set = use;
    Impl::Src& cs = m.srcs[use];
    // A prepared source may be another picture than the one coded (--key-filter codes a filtered one): the engine
    // keeps it (its candidates as they are), the scoring needs the coded one, so the CPU scores this frame.
    if (rd_on && prepared)
      rd_on = cs.p.stage.size >= src.y.size() && !std::memcmp(cs.p.stage.map, src.y.data(), src.y.size()) &&
              std::strcmp(rd_fault(), "source") != 0;
    // Kind w on the GPU: the same source as the RD pass's (as the scoring's check above) and references.
    m.fs.on = fs_ && nrefs > 0 && m.fs_ready(nsb);
    if (m.fs.on && prepared)
      m.fs.on = cs.p.stage.size >= src.y.size() && !std::memcmp(cs.p.stage.map, src.y.data(), src.y.size()) &&
                std::strcmp(fs_fault(), "source") != 0;
    // G2: the alt kinds the GPU scores in this inter frame (w where it searches it too), where the host lists fit.
    int xmask = 0;
    if (rd_on && nrefs > 0)
      for (int k = 0; k < 3; k++)
        if (rd->alt.find(kXKinds[k]) != std::string::npos && (k != 1 || m.fs.on)) xmask |= 1 << k;
    if (xmask && !m.rd_xhost(xmask)) xmask = 0;
    m.xmask = xmask, m.xyield = rd_on && rd->yield;
    m.xvalue.assign(static_cast<size_t>(m.sb_rows) * 3, 0);
    if (xmask) {  // the last launch's items are done (those the CPU took may still be queued) before their gates go
      if (m.xlast) m.ctx.wait(m.xlast);
      std::memset(m.rd.gates.map, 0, m.rd.gates.size);
    }
    // Part d: the same for the main tree's row gates; CELV2_TEST_RD_HEAD=cpu sets them all taken.
    m.mhead = rd_on && rd->head;
    if (m.mhead) {
      if (m.rd.mlast) m.ctx.wait(m.rd.mlast);
      // shortcut: the gates' bytes (4 a row) are left out of the host grant; count them if they ever grow past a row's int.
      if (!m.rd.mgates.map) {
        try {
          if (!std::strcmp(rd_fault(), "gates")) throw std::runtime_error("CELV2_TEST_RD_FAULT=gates");
          m.rd.mgates = m.ctx.host_buffer(static_cast<size_t>(m.sb_rows) * 4, true);
        } catch (const std::exception& e) {  // the GPU scores every row, as share 8 (the same bytes), not a stopped encode
          if (!m.rd.mtold) std::fprintf(stderr, "celv2: rd head off, its rows as share 8's: %s\n", e.what());
          m.rd.mtold = true, m.mhead = false;
        }
      }
    }
    if (m.mhead)
      for (int r = 0; r < m.sb_rows; r++) static_cast<volatile long*>(m.rd.mgates.map)[r] = rd_head_test() == 'c' ? 2 : 0, m.mown[r] = 0;
    celv2::vk::Refs vr;
    vr.n = nrefs;
    const long long now = ++m.launches;
    std::vector<Impl::RefSlot*> used(nrefs);
    for (int ri = 0; ri < nrefs; ri++) {
      // The slot holding this key, else the least recently used one that no reference of this launch needs, else a
      // new one.
      const long long key = ref_keys.empty() ? -1 : ref_keys[ri];
      Impl::RefSlot* slot = nullptr;
      for (auto& s : m.slots)
        if (key >= 0 && s->key == key) slot = s.get();
      if (!slot) {
        for (auto& s : m.slots)
          if (s->used != now && (s->key < 0 || std::find(ref_keys.begin(), ref_keys.end(), s->key) == ref_keys.end()) &&
              (!slot || s->used < slot->used))
            slot = s.get();
        if (!slot) m.slots.push_back(std::make_unique<Impl::RefSlot>()), slot = m.slots.back().get();
        slot->key = -1, slot->uv_key = -1;
        m.upload(*refs[ri], slot->p, true);
        slot->key = key;
      }
      slot->used = now;
      used[ri] = slot;
      if (rd_on && m.rd.fuv && (key < 0 || slot->uv_key != key)) m.upload_uv(*refs[ri], slot->uv, slot->uv_stage), slot->uv_key = key;
    }
    if (rd_on && m.rd.fuv) m.upload_uv(src, cs.uv, cs.uv_stage);
    // The motion search, level by level from the top: every reference's search of a
    // level, then one barrier (V3 of the Vulkan wait spec: 5 barriers, not one per search). Each
    // reference writes its own mvx, mvy and reads only the level above.
    int cols = 0, rows = 0;
    const long long frame_blocks = static_cast<long long>((cs.p.plane[0].w + 7) / 8) * ((cs.p.plane[0].h + 7) / 8);
    for (int l = celv2::kMeLevels - 1; l >= 0; l--) {
      const int pcols = cols, prows = rows;
      cols = (cs.p.plane[l].w + 7) / 8, rows = (cs.p.plane[l].h + 7) / 8;
      const size_t n = static_cast<size_t>(cols) * rows * sizeof(int);
      const bool top = l == celv2::kMeLevels - 1;
      for (int ri = 0; ri < nrefs; ri++) {
        m.ensure(m.mvx[ri][l], n), m.ensure(m.mvy[ri][l], n);
        m.k.me_level(cs.p.plane[l], used[ri]->p.plane[l], top ? nullptr : &m.mvx[ri][l + 1],
                     top ? nullptr : &m.mvy[ri][l + 1], top ? 0 : pcols, top ? 0 : prows, m.mvx[ri][l], m.mvy[ri][l],
                     cols, rows, l == 0, false, frame_blocks);
      }
      if (nrefs) m.ctx.barrier();
    }
    for (int ri = 0; ri < nrefs; ri++) {
      vr.plane[ri] = used[ri]->p.plane[0];
      vr.mvx[ri] = &m.mvx[ri][0], vr.mvy[ri] = &m.mvy[ri][0];
      vr.mv_cols = cols, vr.mv_rows = rows;
    }
    const size_t sb_costs = static_cast<size_t>(std::max(1, nrefs)) * kInterSlots * sizeof(int64_t);
    m.ensure(m.costs, m.sb_cols * sb_costs);
    m.ensure(m.out, nsb * sizeof(celv2::SbOut));
    m.ensure(m.host_out, nsb * sizeof(celv2::SbOut));
    if (m.fs.on) {  // the frame's parameters, in order with the previous frame's rows
      celv2::vk::DevPlane rp[celv2::kMaxRefs];
      for (int ri = 0; ri < nrefs; ri++) rp[ri] = used[ri]->p.plane[0];
      m.fs.k->frame(cs.p.plane[0], rp, nrefs, m.sb_cols, m.out, m.fs.mv);
      m.fs.frames++;
    }
    if (rd_on) {  // the frame's parameters, in order with the work before them (the previous frame's RD batches)
      RdFrame fr{};
      auto plane = [](const celv2::vk::DevPlane& d) { return RdPlane{d.buf->addr + d.offset, d.stride, d.w, d.h, d.phase}; };
      fr.src = plane(cs.p.plane[0]);
      for (int ri = 0; ri < nrefs; ri++) fr.refs[ri] = plane(used[ri]->p.plane[0]);
      fr.out = m.out.addr, fr.sb_q = m.rd.sbq.addr, fr.q = m.rd.tq, fr.lb = m.rd.tlb, fr.eb = m.rd.teb;
      for (int t = 0; t < kRdSizes; t++) {
        const int w = tx_size_wide[t], h = tx_size_high[t];
        fr.scan[t] = m.rd.tscan[t], fr.scale[t] = rd->scale[t];
        // fwd_dct()'s factors (transform.cpp), as c17_lee.
        fr.ku0[t] = static_cast<float>(std::sqrt(1.0 / w)), fr.ku1[t] = static_cast<float>(std::sqrt(2.0 / w));
        fr.kv0[t] = static_cast<float>(rd->scale[t] * std::sqrt(1.0 / h)), fr.kv[t] = static_cast<float>(rd->scale[t] * std::sqrt(2.0 / h));
        fr.txs[t] = av2_get_tx_scale(static_cast<TX_SIZE>(t));
      }
      std::copy(rd->lam, rd->lam + 256, fr.lam);
      fr.sb_cols = m.sb_cols, fr.nrefs = nrefs, fr.intra_frame = nrefs == 0, fr.intra64 = rd->intra64;
      fr.rd_intra = rd->rd_intra, fr.rd_zero = rd->rd_zero, fr.S = m.rd.S, fr.verify = m.rd.verify;
      if (m.rd.fuv) {  // G1: chroma planes (no phases), as rd_pass_sb()'s
        auto uv = [&](const celv2::vk::Buffer& b, const Frame420& f, int pl) {
          return RdPlane{b.addr + (pl ? f.u.size() : 0), f.stride_uv(), f.pw / 2, f.ph / 2, 0};
        };
        for (int pl = 0; pl < 2; pl++) {
          fr.src_uv[pl] = uv(cs.uv, src, pl);
          for (int ri = 0; ri < nrefs; ri++) fr.refs_uv[2 * ri + pl] = uv(used[ri]->uv, *refs[ri], pl);
        }
      }
      fr.ftap = m.rd.tftap, fr.uv = m.rd.fuv, fr.cap = kRdCap;
      fr.wmv = m.fs.on ? m.fs.mv.addr : 0, fr.width = src.width, fr.height = src.height;
      m.ctx.update(m.rd.frame, &fr, sizeof fr);
      const uint64_t mgate = m.mhead ? m.rd.mgates.addr : 0;  // part d: the groups' rd_list takes the gates, or none
      m.ctx.update(m.rd.band, &mgate, sizeof mgate, offsetof(RdBand, mgate));
      std::vector<uint8_t> q(m.rd.sbq.size, 0);
      std::copy(rd->sb_qindex.begin(), rd->sb_qindex.end(), q.begin());
      for (size_t o = 0; o < q.size(); o += 65536) m.ctx.update(m.rd.sbq, q.data() + o, std::min<size_t>(65536, q.size() - o), o);
    }
    m.ctx.submit();
    const int64_t lam = lambda_q8(qindex);
    // Row streams: the first row of each run of rows, then the second, ... (set_row_streams).
    const int streams = std::max(1, std::min(m.row_streams, m.sb_rows));
    const int run = (m.sb_rows + streams - 1) / streams;
    m.order.clear();
    for (int i = 0; i < run; i++)
      for (int s = 0; s < streams; s++)
        if (s * run + i < m.sb_rows) m.order.push_back(s * run + i);
    // The share's rows: the frame's last g in raster order, in G groups of at most K that follow each other in the
    // launch order (section 4, "Groups, batches and rows"); a group's batch goes after its last row's engine batch.
    const int g = rd_on ? (m.sb_rows * rd->share + 7) / 8 : 0, G = (g + m.rd.kmax - 1) / m.rd.kmax, K = G ? (g + G - 1) / G : 0;
    std::vector<int> group;
    int seen = 0;
    m.rd.frames += g > 0;
    for (int r : m.order) {
      m.ctx.begin_batch();
      if (!prepared) m.k.intra(cs.p.plane[0], m.sb_cols, r, 1, kShares, cs.intra);
      m.k.costs(cs.p.plane[0], vr, m.sb_cols, r, 1, kShares, lam, m.costs);
      m.k.finalize(cs.p.plane[0], vr, m.sb_cols, r, 1, lam, cs.intra, m.costs, m.out);
      const size_t first = static_cast<size_t>(r) * m.sb_cols * sizeof(celv2::SbOut);
      m.ctx.copy(m.host_out, first, m.out, first, m.sb_cols * sizeof(celv2::SbOut));
      if (m.fs.on) {  // after finalize (its barrier): the row's SbOuts are the search's input
        m.ctx.span_begin();
        m.fs.k->row(r);
        const size_t mv = static_cast<size_t>(r) * m.sb_cols * celv2::vk::FullSearch::kSbMvBytes;
        m.ctx.copy(m.fs.host, mv, m.fs.mv, mv, m.sb_cols * celv2::vk::FullSearch::kSbMvBytes);
        m.ctx.span_end("fs");
        m.fs.rows++;
      }
      m.row_done[r] = m.ctx.submit();
      if (r < m.sb_rows - g) continue;
      group.push_back(r), seen++;
      if (static_cast<int>(group.size()) != K && seen != g) continue;
      m.rd_group(group);
      group.clear();
    }
    // G2: the items behind every main-tree batch, row by row in launch order (as the workers come to them), q, w, i
    std::vector<std::pair<uint64_t, uint64_t>> queued;  // the items given: batch, bytes
    // One vkQueueSubmit for them all, each item still its own value (what x_take() waits for); no worker looks at one
    // before launch() returns.
    m.ctx.hold();
    for (int r : m.order)
      for (int k = 0; k < 3; k++) {
        if (!(m.xmask >> k & 1) || !m.rd.done[r]) continue;
        m.xgpu[k]++;
        const uint64_t bytes = static_cast<uint64_t>(m.sb_cols) * kXCap[k] * sizeof(RdXRec), done = m.ctx.completed();
        uint64_t held = bytes;
        for (const auto& q : queued) held += q.first > done ? q.second : 0;
        if (held > x_queue_cap()) {  // the CPU's at once (no batch: x_take() finds none)
          m.xcpu[k]++, m.xcapped++;
          continue;
        }
        m.xvalue[r * 3 + k] = m.xlast = m.rd_xbatch(r, k);
        queued.emplace_back(m.xlast, bytes);
      }
    m.ctx.send_held();
  } catch (...) {
    m.xlast = 0;  // a failed send_held() gives its values again: the next launch must not wait for one never sent
    m.ctx.finish();
    throw;
  }
  dm.sb_size = m.sb_size;
  dm.sb_cols = m.sb_cols;
  dm.sb_rows = m.sb_rows;
  dm.sbs.assign(nsb, SbDecision{});
}

void VulkanEngine::collect(DecisionMap& dm, RowGate& gate) {
  Impl& m = *impl_;
  try {
    const celv2::SbOut* const out = static_cast<const celv2::SbOut*>(m.host_out.map);
    std::vector<int> held;  // a group's rows converted so far: published together once its batch is done
    for (int r : m.order) {
      m.ctx.wait(m.row_done[r]);
      const size_t row = static_cast<size_t>(r) * m.sb_cols;
      for (size_t i = row; i < row + m.sb_cols; i++) celv2::sb_out_to_decision(out[i], dm.sbs[i]);
      if (m.fs.on)  // kind w's MVs, valid until the next launch (the RD pass is done before it)
        for (size_t i = row; i < row + m.sb_cols; i++)
          dm.sbs[i].w_mv = static_cast<const int16_t*>(m.fs.host.map) + i * celv2::kSbBlocks * BlockCandidates::kRefs * 2;
      if (!m.rd.done[r]) {  // the CPU scores it
        gate.publish_one(r);
        continue;
      }
      if (m.mhead) {  // part d: at once, each superblock's records taken by its worker (m_take())
        for (size_t i = row; i < row + m.sb_cols; i++) {
          dm.sbs[i].rd_m = &m.msrc;
          if (m.xmask) dm.sbs[i].rd_x = &m.xsrc, dm.sbs[i].rd_xi = static_cast<int>(i);
        }
        gate.publish_one(r);
        continue;
      }
      held.push_back(r);
      if (!m.rd.last[r]) continue;
      m.ctx.wait(m.rd.done[r]);  // the GPU's slots for the pass
      for (int h : held) {
        const size_t first = static_cast<size_t>(h) * m.sb_cols;
        for (size_t i = first; i < first + m.sb_cols; i++) {
          m.m_attach(i, dm.sbs[i]);
          if (m.xmask) dm.sbs[i].rd_x = &m.xsrc, dm.sbs[i].rd_xi = static_cast<int>(i);
        }
      }
      for (int h : held) gate.publish_one(h);
      held.clear();
    }
  } catch (...) {
    gate.fail(std::current_exception());
    throw;
  }
}

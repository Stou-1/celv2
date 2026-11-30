#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>

#include "check.h"
#include "io/ivf.h"
#include "io/memory.h"
#include "io/y4m.h"

namespace fs = std::filesystem;

// Bytes allocated by operator new (this test program's, for y4m_8_to_10_allocates_one_frame).
static std::atomic<size_t> g_new_bytes{0};
void* operator new(size_t n) {
  g_new_bytes += n;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

static std::string tmp(const char* name) { return (fs::temp_directory_path() / name).string(); }

static void write_raw_y4m(const std::string& path, const std::string& header,
                          const std::string& frame_payload) {
  std::ofstream f(path, std::ios::binary);
  f << header << "\n" << "FRAME\n" << frame_payload;
}

// The installed RAM, or CELV2_TEST_TOTAL_RAM_MB's (tests of the memory cap).
static int installed_memory() {
  CHECK(installed_memory_bytes() > (1ull << 30));
  _putenv_s("CELV2_TEST_TOTAL_RAM_MB", "1024");
  const uint64_t m = installed_memory_bytes();
  _putenv_s("CELV2_TEST_TOTAL_RAM_MB", "");
  CHECK_EQ(m, 1ull << 30);
  return 0;
}

static int y4m_roundtrip() {
  Frame420 f;
  f.width = 16; f.height = 8; f.pw = 16; f.ph = 8;
  f.y.resize(16 * 8); f.u.resize(8 * 4); f.v.resize(8 * 4);
  for (size_t i = 0; i < f.y.size(); i++) f.y[i] = static_cast<uint8_t>(i * 3);
  for (size_t i = 0; i < f.u.size(); i++) { f.u[i] = static_cast<uint8_t>(100 + i); f.v[i] = static_cast<uint8_t>(200 - i); }
  const auto bytes = write_y4m_frame_bytes(f);
  write_raw_y4m(tmp("celv2_rt.y4m"), "YUV4MPEG2 W16 H8 F30:1 Ip A1:1 C420jpeg",
                std::string(bytes.begin(), bytes.end()));
  Y4mReader r(tmp("celv2_rt.y4m"));
  CHECK_EQ(r.width(), 16); CHECK_EQ(r.height(), 8);
  CHECK_EQ(r.fps_num(), 30); CHECK_EQ(r.fps_den(), 1);
  Frame420 g;
  CHECK(r.read(g));
  CHECK_EQ(g.width, 16); CHECK_EQ(g.height, 8); CHECK_EQ(g.pw, 16); CHECK_EQ(g.ph, 8);
  CHECK(g.y == f.y); CHECK(g.u == f.u); CHECK(g.v == f.v);
  CHECK(!r.read(g));
  return 0;
}

static int y4m_odd_size_chroma() {
  const int w = 201, h = 121, cw = 101, ch = 61;
  std::string payload(w * h + 2 * cw * ch, '\0');
  for (int i = 0; i < w * h; i++) payload[i] = static_cast<char>(i % 251);
  for (int i = 0; i < cw * ch; i++) {
    payload[w * h + i] = static_cast<char>(i % 199);
    payload[w * h + cw * ch + i] = static_cast<char>(i % 97);
  }
  write_raw_y4m(tmp("celv2_odd.y4m"), "YUV4MPEG2 W201 H121 F25:1 Ip A1:1 C420jpeg", payload);
  Y4mReader r(tmp("celv2_odd.y4m"));
  Frame420 g;
  CHECK(r.read(g));
  CHECK_EQ(g.pw, 208); CHECK_EQ(g.ph, 128);
  const int s = g.stride_uv();
  CHECK_EQ(s, 104);
  CHECK_EQ(int(g.u[60 * s + 100]), int(static_cast<uint8_t>(payload[w * h + 60 * cw + 100])));
  CHECK_EQ(g.u[60 * s + 101], g.u[60 * s + 100]);   // right padding replicates the edge
  CHECK_EQ(g.u[63 * s + 5], g.u[60 * s + 5]);       // bottom padding replicates the edge
  CHECK_EQ(g.y[120 * 208 + 207], g.y[120 * 208 + 200]);
  return 0;
}

static int y4m_rejects_unsupported() {
  // (10 bits are read: test_cli)
  for (const char* hdr : {"YUV4MPEG2 W16 H8 F30:1 C444", "YUV4MPEG2 W16 H8 F30:1 C420p12"}) {
    write_raw_y4m(tmp("celv2_bad.y4m"), hdr, std::string(16 * 8 * 3, '\0'));
    bool threw = false;
    try { Y4mReader r(tmp("celv2_bad.y4m")); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
  }
  return 0;
}

// Malformed W / H / F numbers: a runtime_error naming the field (was std::stoi's bare "invalid stoi argument", or for
// F0:1 / F-1:1 / F30:0 no error until the sequence header).
static int y4m_rejects_bad_header_numbers() {
  for (const char* hdr : {"YUV4MPEG2 W16 H8 F0:1", "YUV4MPEG2 W16 H8 F-1:1", "YUV4MPEG2 W16 H8 F30:0", "YUV4MPEG2 W16 H8 F30",
                          "YUV4MPEG2 W16 H8 F", "YUV4MPEG2 W16 H8 F:", "YUV4MPEG2 W16 H8 Fabc:1", "YUV4MPEG2 W16 H8 F30x:1",
                          "YUV4MPEG2 W16 H8 F30:1:7", "YUV4MPEG2 W16 H8 F99999999999:1", "YUV4MPEG2 Wx H8 F30:1",
                          "YUV4MPEG2 W16 H0 F30:1"}) {
    write_raw_y4m(tmp("celv2_badhdr.y4m"), hdr, std::string(16 * 8 * 3 / 2, '\0'));
    std::string msg = "no error";
    try {
      Y4mReader r(tmp("celv2_badhdr.y4m"));
    } catch (const std::runtime_error& e) {
      msg = e.what();
    } catch (const std::exception& e) {
      msg = std::string("not a runtime_error: ") + e.what();
    }
    if (msg.find("bad y4m header field") == std::string::npos) {
      std::fprintf(stderr, "%s: %s\n", hdr, msg.c_str());
      return 1;
    }
  }
  // No F: 30 fps; a fractional rate as given.
  write_raw_y4m(tmp("celv2_noF.y4m"), "YUV4MPEG2 W16 H8 C420jpeg", std::string(16 * 8 * 3 / 2, '\0'));
  Y4mReader a(tmp("celv2_noF.y4m"));
  CHECK_EQ(a.fps_num(), 30); CHECK_EQ(a.fps_den(), 1);
  write_raw_y4m(tmp("celv2_ntsc.y4m"), "YUV4MPEG2 W16 H8 F30000:1001", std::string(16 * 8 * 3 / 2, '\0'));
  Y4mReader b(tmp("celv2_ntsc.y4m"));
  CHECK_EQ(b.fps_num(), 30000); CHECK_EQ(b.fps_den(), 1001);
  return 0;
}

// An 8-bit file read for 10 bits: the samples shifted by 2, the 8-bit planes kept, and one frame's planes allocated
// (4.5 bytes a pixel; 6 before, when an 8-bit frame was made and dropped per frame).
static int y4m_8_to_10_allocates_one_frame() {
  const int w = 64, h = 48;
  std::string payload(w * h * 3 / 2, '\0');
  for (size_t i = 0; i < payload.size(); i++) payload[i] = static_cast<char>(i * 7 % 251);
  write_raw_y4m(tmp("celv2_8to10.y4m"), "YUV4MPEG2 W64 H48 F30:1 C420jpeg", payload);
  Y4mReader r(tmp("celv2_8to10.y4m"));
  r.set_bit_depth(10);
  Frame420 g;
  const size_t before = g_new_bytes;
  CHECK(r.read(g));
  const size_t bytes = g_new_bytes - before;
  if (bytes >= 5u * w * h) {
    std::fprintf(stderr, "read() allocated %zu bytes for a %dx%d frame\n", bytes, w, h);
    return 1;
  }
  CHECK_EQ(g.bit_depth, 10);
  CHECK_EQ(int(g.y[47 * w + 63]), int(static_cast<uint8_t>(payload[47 * w + 63])));
  CHECK_EQ(int(g.v[23 * 32 + 31]), int(static_cast<uint8_t>(payload[w * h + 32 * 24 + 23 * 32 + 31])));
  for (auto [p8, p16] : {std::pair{&g.y, &g.hy}, std::pair{&g.u, &g.hu}, std::pair{&g.v, &g.hv}}) {
    CHECK_EQ(p8->size(), p16->size());
    for (size_t i = 0; i < p8->size(); i++) CHECK_EQ(int((*p16)[i]), int((*p8)[i]) << 2);
  }
  return 0;
}

static int ivf_roundtrip() {
  const std::string p = tmp("celv2_rt.ivf");
  {
    IvfWriter w(p, 64, 32, 30, 1);
    w.write({1, 2, 3}, 0);
    w.write({4, 5, 6, 7, 8}, 1);
    w.close();
  }
  std::ifstream f(p, std::ios::binary);
  char hdr[32];
  f.read(hdr, 32);
  CHECK(std::string(hdr, 4) == "DKIF");
  CHECK(std::string(hdr + 8, 4) == "AV02");
  CHECK_EQ(int(static_cast<unsigned char>(hdr[24])), 2);
  const auto tus = read_ivf(p);
  CHECK_EQ(tus.size(), 2u);
  CHECK(tus[0] == std::vector<uint8_t>({1, 2, 3}));
  CHECK(tus[1] == std::vector<uint8_t>({4, 5, 6, 7, 8}));
  return 0;
}

int main() {
  if (int r = y4m_roundtrip()) return r;
  if (int r = y4m_odd_size_chroma()) return r;
  if (int r = y4m_rejects_unsupported()) return r;
  if (int r = y4m_rejects_bad_header_numbers()) return r;
  if (int r = y4m_8_to_10_allocates_one_frame()) return r;
  if (int r = ivf_roundtrip()) return r;
  if (int r = installed_memory()) return r;
  return 0;
}

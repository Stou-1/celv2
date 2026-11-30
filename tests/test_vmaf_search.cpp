#include <windows.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "core/vmaf_probe.h"

// A scene whose VMAF falls smoothly with qindex: 100 - 3 x 2^(q / 40) (about 94 at q 40, 88 at q 80).
static double smooth(int q) { return 100 - 3 * std::pow(2.0, q / 40.0); }

// The pick meets the target and lies within a few qindex of the true crossing, in at most 5 probes.
static int finds_the_crossing() {
  for (const double target : {80.0, 88.0, 93.0, 96.0}) {
    for (const int start : {1, 60, 130, 200}) {
      int probes = 0;
      const int q = celv2::vmaf_search(target, start, smooth, 4, &probes);
      const int truth = static_cast<int>(std::floor(40 * std::log2((100 - target) / 3)));
      CHECK(probes <= 5);
      CHECK(q >= 1 && q <= 255);
      if (truth >= 1) CHECK(smooth(q) >= target - 0.5);
      if (truth >= 1 && truth <= 255) CHECK(std::abs(q - truth) <= 4);
    }
  }
  return 0;
}

// Out of reach: above the target even at 255 takes 255; below it even at 1 takes 1.
static int out_of_reach_clamps() {
  CHECK_EQ(celv2::vmaf_search(50, 130, [](int) { return 99.0; }), 255);
  CHECK_EQ(celv2::vmaf_search(99, 130, [](int) { return 40.0; }), 1);
  return 0;
}

// Each probe asks a new qindex (no qindex probed twice).
static int no_repeated_probe() {
  std::set<int> seen;
  bool repeated = false;
  celv2::vmaf_search(93, 130, [&](int q) {
    repeated = repeated || !seen.insert(q).second;
    return smooth(q);
  });
  CHECK(!repeated);
  return 0;
}

namespace fs = std::filesystem;

// vmaf_stub's runs, one per line: its parent's process id, then (argument, exists 0/1) pairs.
static std::vector<std::vector<std::string>> stub_runs(const fs::path& log) {
  std::vector<std::vector<std::string>> runs;
  std::ifstream f(log, std::ios::binary);
  for (std::string line; std::getline(f, line);) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    for (std::string x; std::getline(ss, x, '\t');) fields.push_back(x);
    runs.push_back(fields);
  }
  return runs;
}

static std::vector<std::string> args_of(const std::vector<std::string>& run) {
  std::vector<std::string> a;
  for (size_t i = 1; i < run.size(); i += 2) a.push_back(run[i]);
  return a;
}

static int vmaf_files(const fs::path& dir) {
  int n = 0;
  for (const auto& e : fs::directory_iterator(dir)) n += e.path().filename().u8string().rfind("celv2_vmaf_", 0) == 0;
  return n;
}

// --ffmpeg and the temporary folder reach the probe's program as they are, with no shell between: a path with
// & % ^ ! ( ) ; , = ' and spaces (once cmd.exe expanded %CELV2_INJ% in it and ran the stub a second time, with
// "injected"). The y4m files in the temporary folder are gone after every run, failed or not.
static int probe_runs_no_shell() {
  const fs::path stub = fs::u8path(VMAF_STUB_PATH);
  const fs::path root = fs::temp_directory_path() / ("celv2 stub " + std::to_string(GetCurrentProcessId()));
  const fs::path bin = root / fs::u8path(u8"bin & x %CELV2_INJ% ^!(;,=') 日本");
  const fs::path tmp = root / fs::u8path(u8"tmp & %TEMP% y");
  fs::remove_all(root);
  fs::create_directories(bin);
  fs::create_directories(tmp);
  const fs::path ff = bin / "ffmpeg.exe", log = root / "log.txt";
  fs::copy_file(stub, ff);
  SetEnvironmentVariableW(L"CELV2_STUB_LOG", log.wstring().c_str());
  SetEnvironmentVariableW(L"CELV2_INJ", (L"\" & \"" + stub.wstring() + L"\" injected & rem \"").c_str());
  SetEnvironmentVariableW(L"TMP", tmp.wstring().c_str());  // the probe's temporary folder
  SetEnvironmentVariableW(L"TEMP", tmp.wstring().c_str());
  const std::string pid = std::to_string(GetCurrentProcessId());

  CHECK(celv2::ffmpeg_has_libvmaf(ff.u8string()));
  Frame420 f = make_frame(16, 16);
  const std::vector<const Frame420*> src{&f, &f};
  const std::vector<std::vector<uint8_t>> recon(2, write_y4m_frame_bytes(f));
  CHECK_EQ(celv2::ffmpeg_vmaf(ff.u8string(), src, recon, 30, 1), 91.25);
  CHECK_EQ(vmaf_files(tmp), 0);
  auto runs = stub_runs(log);
  CHECK_EQ(runs.size(), 2u);  // nothing else ran
  for (const auto& r : runs) CHECK_EQ(r[0], pid);  // started by this process, no cmd.exe between
  CHECK(args_of(runs[0]) == std::vector<std::string>({ff.u8string(), "-nostdin", "-hide_banner", "-filters"}));
  const std::vector<std::string> a = args_of(runs[1]);
  CHECK_EQ(a.size(), 13u);
  CHECK(a == std::vector<std::string>({ff.u8string(), "-nostdin", "-hide_banner", "-nostats", "-i", a[5], "-i", a[7],
                                       "-lavfi", "[0:v][1:v]libvmaf=n_threads=8", "-f", "null", "-"}));
  for (const int i : {5, 7}) {
    const fs::path y = fs::u8path(a[i]);
    CHECK(fs::equivalent(y.parent_path(), tmp) || y.parent_path() == tmp);
    CHECK(runs[1][2 * i + 2] == "1");  // there while the probe ran
  }
  CHECK(fs::u8path(a[5]).filename().u8string().rfind("celv2_vmaf_", 0) == 0);
  CHECK(a[5].size() > 8 && a[5].substr(a[5].size() - 8) == "_dis.y4m" && a[7].substr(a[7].size() - 8) == "_ref.y4m");

  auto fails = [&](const fs::path& exe) {
    try {
      celv2::ffmpeg_vmaf(exe.u8string(), src, recon, 30, 1);
      return false;
    } catch (const std::runtime_error&) {
      return true;
    }
  };
  SetEnvironmentVariableW(L"CELV2_STUB_EXIT", L"1");
  CHECK(fails(ff));
  CHECK_EQ(vmaf_files(tmp), 0);
  SetEnvironmentVariableW(L"CELV2_STUB_EXIT", nullptr);
  SetEnvironmentVariableW(L"CELV2_STUB_NOSCORE", L"1");
  CHECK(fails(ff));
  CHECK_EQ(vmaf_files(tmp), 0);
  CHECK(fails(bin / "none.exe"));  // cannot start
  CHECK(!celv2::ffmpeg_has_libvmaf((bin / "none.exe").u8string()));
  CHECK_EQ(vmaf_files(tmp), 0);
  CHECK_EQ(stub_runs(log).size(), 4u);
  std::error_code e;
  fs::remove_all(root, e);
  return 0;
}

int main() {
  int fails = 0;
  fails += RUN(finds_the_crossing);
  fails += RUN(out_of_reach_clamps);
  fails += RUN(no_repeated_probe);
  fails += RUN(probe_runs_no_shell);  // last: it sets TMP
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

// A stand-in for ffmpeg in test_vmaf_search's probe_runs_no_shell: appends one line to the file CELV2_STUB_LOG
// per run (its parent's process id, then each argument and whether it names an existing file, tab-separated, UTF-8),
// prints what ffmpeg would ("-filters": a libvmaf line, else a VMAF score unless CELV2_STUB_NOSCORE is set) and
// exits with CELV2_STUB_EXIT (default 0).
#include <windows.h>
#include <tlhelp32.h>

#include <cstdio>
#include <cstdlib>
#include <string>

static std::string utf8(const wchar_t* w) {
  const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 0 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
  return s;
}

static DWORD parent_pid() {
  const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  PROCESSENTRY32W e{sizeof e};
  DWORD parent = 0;
  for (BOOL more = Process32FirstW(snap, &e); more; more = Process32NextW(snap, &e))
    if (e.th32ProcessID == GetCurrentProcessId()) parent = e.th32ParentProcessID;
  CloseHandle(snap);
  return parent;
}

int wmain(int argc, wchar_t** argv) {
  std::string line = std::to_string(parent_pid());
  bool filters = false;
  for (int i = 0; i < argc; i++) {
    line += "\t" + utf8(argv[i]) + (GetFileAttributesW(argv[i]) != INVALID_FILE_ATTRIBUTES ? "\t1" : "\t0");
    filters = filters || std::wstring(argv[i]) == L"-filters";
  }
  if (const wchar_t* log = _wgetenv(L"CELV2_STUB_LOG")) {
    if (FILE* f = _wfopen(log, L"ab")) {
      std::fprintf(f, "%s\n", line.c_str());
      std::fclose(f);
    }
  }
  if (filters) std::printf(" ... libvmaf          VV->V      Calculate the VMAF between two video streams.\n");
  else if (!_wgetenv(L"CELV2_STUB_NOSCORE")) std::fprintf(stderr, "[libvmaf @ 0000] VMAF score: 91.250000\n");
  const wchar_t* rc = _wgetenv(L"CELV2_STUB_EXIT");
  return rc ? _wtoi(rc) : 0;
}

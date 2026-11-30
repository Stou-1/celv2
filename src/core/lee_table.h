// Lee's odd-half factors (float)(0.5 / cos(pi (2i+1) / (2n))), i < n/2, for n = 2..64, by log2 n: fwd_dct()'s
// (transform.cpp) and, through tools/c17/gen_lee.py, the GPU's (rd.slang). Fixed literals so every PC has the same
// bytes; test_transform checks them against the formula they came from, bit for bit. Row 0 is unused.
#pragma once
#include <array>

inline constexpr std::array<std::array<float, 32>, 7> kLeeTable = {{
    {{}},
    {{0x1.6a09e6p-1f}},
    {{0x1.1517a8p-1f, 0x1.4e7aeap+0f}},
    {{0x1.0503eep-1f, 0x1.33e37ap-1f, 0x1.ccc9aep-1f, 0x1.480d9ep+1f}},
    {{0x1.013d1ap-1f, 0x1.0b84fp-1f, 0x1.22467ep-1f, 0x1.4b2c3ap-1f, 0x1.9389p-1f, 0x1.0f8892p+0f, 0x1.b8f24cp+0f,
      0x1.467938p+2f}},
    {{0x1.004f0ap-1f, 0x1.02cd16p-1f, 0x1.07e8b6p-1f, 0x1.0fe4dp-1f, 0x1.1b307p-1f, 0x1.2a7674p-1f, 0x1.3eb8dcp-1f,
      0x1.59807ap-1f, 0x1.7d33dcp-1f, 0x1.adbf3cp-1f, 0x1.f1f476p-1f, 0x1.2b606ap+0f, 0x1.7bf236p+0f, 0x1.07655ep+1f,
      0x1.b42c84p+1f, 0x1.46148cp+3f}},
    {{0x1.0013bep-1f, 0x1.00b20ep-1f, 0x1.01f098p-1f, 0x1.03d342p-1f, 0x1.06600ap-1f, 0x1.099f32p-1f, 0x1.0d9b8ap-1f,
      0x1.1262c6p-1f, 0x1.1805f4p-1f, 0x1.1e9a26p-1f, 0x1.263934p-1f, 0x1.2f02d6p-1f, 0x1.391e0cp-1f, 0x1.44baf8p-1f,
      0x1.52157p-1f,  0x1.617874p-1f, 0x1.7343p-1f,   0x1.87eedap-1f, 0x1.a01a7ep-1f, 0x1.bc97aep-1f, 0x1.de81bep-1f,
      0x1.03b042p+0f, 0x1.1cb0bap+0f, 0x1.3bdc76p+0f, 0x1.63a8c4p+0f, 0x1.980e92p+0f, 0x1.dfeac4p+0f, 0x1.241a38p+1f,
      0x1.765a3ap+1f, 0x1.056a44p+2f, 0x1.b2fdf6p+2f, 0x1.45fb68p+4f}},
}};

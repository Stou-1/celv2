// The decision engine on Vulkan (plan step 5): the CUDA engine's work (removed 2026-11-08) with the vk::Kernels, so the same
// decisions on any Vulkan GPU (the RTX 5090, the Arc Pro B50), queued as that engine queued them.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu/decision_engine.h"

// How a frame of this many pixels holds a reference's quarter-pel phases: '1' all 16 planes, 'B' the 4 half-pel
// ones, 'A' none, each interpolated when read (the same decisions in all); 0: not even that fits. engines: how many
// share free_vram, each allocating only at its first frame.
char vk_phase_layout(int64_t pixels, uint64_t free_vram, int engines = 1);

// C17 step 2d's host slots (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, section 4, "Buffers"):
// an engine gets `bytes` when granted + bytes <= (free + granted) / 2 and granted + bytes <= limit (free: the available
// RAM; granted: what this process's engines hold); a refused engine asks again 100 launches after (rd_grant_ask()).
bool rd_grant_fits(uint64_t granted, uint64_t bytes, uint64_t free, uint64_t limit);
bool rd_grant_ask(long long refused_at, long long launch);
// The limit above for every engine (--memory-limit's remainder after the workers' estimate; UINT64_MAX: none).
void set_rd_slot_limit(uint64_t bytes);

class VulkanEngine : public DecisionEngine {
 public:
  // device: the index into celv2::vk::Context::devices(). engines: vk_phase_layout()'s. Throws std::runtime_error.
  VulkanEngine(int width, int height, int sb_size, int device = 0, int engines = 1);
  ~VulkanEngine() override;
  VulkanEngine(const VulkanEngine&) = delete;
  VulkanEngine& operator=(const VulkanEngine&) = delete;

  using DecisionEngine::launch;
  void launch(const Frame420& src, const std::vector<const Frame420*>& refs, int qindex, DecisionMap& dm,
              const std::vector<long long>& ref_keys = {}, long long src_key = -1) override;
  void prepare(const Frame420& next, long long key) override;
  void collect(DecisionMap& dm, RowGate& gate) override;
  void set_row_streams(int n) override;
  void warm(int slots, bool verify, bool uv, bool fs) override;
  const std::string& device_name() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

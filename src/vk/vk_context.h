// A Vulkan compute device for the decision kernels (plan step 5): device-local buffers that the
// kernels reach by device address (as the CUDA kernels take pointers), compute pipelines from
// embedded SPIR-V with push constants only, dispatches run at once or recorded in batches. The
// loader (vulkan-1.dll) is opened at run time, so celv2 links and runs without Vulkan installed.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace celv2::vk {

struct Fns;
struct Device;

// A buffer in device memory; `addr` is what a kernel's push constants point at.
struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  size_t size = 0;
  uint64_t addr = 0;
};

// A buffer in host memory that batches copy from or into, mapped at `map`; made with host_buffer(size, true), kernels
// reach it at `addr` too.
struct HostBuffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  size_t size = 0;
  void* map = nullptr;
  uint64_t addr = 0;
};

// One compute shader taking `push_bytes` of push constants (its parameters, buffers by address).
struct Kernel {
  VkPipeline pipe = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  int push_bytes = 0;
  const char* name = "kernel";  // CELV2_VK_TIMES' label
};

class Context {
 public:
  // The discrete GPUs' names, in the loader's order (empty without a Vulkan loader or GPU).
  static std::vector<std::string> devices();
  // Opens devices()[index]; throws std::runtime_error on failure.
  explicit Context(int index = 0);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  // The queue family a Context takes, from each family's flags: `forced` if it has compute
  // (CELV2_VK_FAMILY, for the runs), else one with compute and no graphics, else the first with
  // compute. flags.size() when none fits.
  static uint32_t compute_family(const std::vector<VkQueueFlags>& flags, int forced);

  const std::string& name() const { return name_; }
  VkQueueFlags queue_flags() const { return queue_flags_; }
  bool has_fp64() const;  // shaderFloat64 is enabled (the device has it)
  VkDevice device() const { return dev_; }
  VkQueue queue() const { return queue_; }
  // What the largest device-local heap has left (VK_EXT_memory_budget), or its size without that.
  uint64_t free_vram() const;

  Buffer buffer(size_t size, bool indirect = false);  // indirect: also dispatch_indirect()'s arguments
  void free(Buffer& b);
  HostBuffer host_buffer(size_t size, bool device_address = false);  // cached where the driver has it (fast to read back)
  void free(HostBuffer& b);
  // Synchronous copies (not inside a batch).
  void upload(const Buffer& dst, const void* src, size_t size);
  void download(void* dst, const Buffer& src, size_t size);

  // A batch: from begin_batch() to submit(), dispatch(), copy() and update() are recorded, each
  // after everything before it (on the queue, so across batches too), and run on submit(), which
  // returns the value wait() takes to know the batch done. Outside a batch dispatch() and update()
  // run at once and wait. One thread records and submits; any thread may wait().
  void begin_batch();
  uint64_t submit();
  void wait(uint64_t value);
  uint64_t completed() const;  // the batches done so far (any thread)
  // From hold() to send_held(), submit() gives each batch its value but keeps it; send_held() sends them all in one
  // vkQueueSubmit, in order, each signalling its own value. Nobody may wait() for a kept value before send_held()
  // (begin_batch(), idle() and finish() send them first).
  void hold();
  void send_held();
  // Submits the open batch (if any) and waits for every batch.
  void finish();
  void copy(const Buffer& dst, size_t dst_off, const HostBuffer& src, size_t src_off, size_t size);
  void copy(const HostBuffer& dst, size_t dst_off, const Buffer& src, size_t src_off, size_t size);
  // dst + offset = data (size and offset multiples of 4, at most 65536 bytes), in order with the batch's work (an
  // offset only in a batch).
  void update(const Buffer& dst, const void* data, size_t size, size_t offset = 0);

  template <size_t N>
  Kernel kernel(const uint32_t (&spv)[N], int push_bytes, int subgroup = 0) {
    return kernel_words(spv, N, push_bytes, subgroup);
  }
  // subgroup > 0: every subgroup is exactly that wide and full (the CUDA kernels' warps of 32).
  // (Not an overload of kernel(): kernel(spv, push, subgroup) would pick it, words = push.)
  Kernel kernel_words(const uint32_t* spv, size_t words, int push_bytes, int subgroup);
  // Runs k on gx x gy x gz workgroups and waits for it. In a batch: records it, then a barrier()
  // unless then_barrier is false (dispatches on separate buffers, ordered by one barrier() after them).
  void dispatch(const Kernel& k, const void* push, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                bool then_barrier = true);
  // In a batch: k on the workgroup counts a VkDispatchIndirectCommand at args + offset holds when it runs (args made
  // with buffer(size, true)), then a barrier() unless then_barrier is false.
  void dispatch_indirect(const Kernel& k, const void* push, const Buffer& args, size_t offset, bool then_barrier = true);
  void barrier();  // in a batch: everything recorded so far before everything after

  // CELV2_VK_TIMES=1 (the speed-first spec's step 0): GPU time stamps around each dispatch and copy in a batch,
  // summed per GPU and kernel name over the process, and printed at its end. A barrier goes before each, so the
  // timed work runs one dispatch at a time (no overlap: totals above an untimed run's) and each interval is that
  // dispatch's own time. CELV2_VK_TIMES=2 (C17 step 2d-2): none of those, only the spans between span_begin() and
  // span_end() (a whole RD batch: its dispatches overlap as untimed).
  void span_begin();
  void span_end(const char* name);
  struct KernelTime {
    std::string device, kernel;
    uint64_t calls = 0;
    double ms = 0;
  };
  static std::vector<KernelTime> kernel_times();
  // --profile 2 and up: as CELV2_VK_TIMES=1 for the Contexts made after (where the environment sets no level).
  static void set_times(int level);
  // The totals' "vk-times" lines on stderr, once (at the process's end, or before --profile's summary).
  static void print_times();

 private:
  void copy(VkBuffer dst, VkBuffer src, size_t size);
  void staging(size_t size);
  void begin();
  void submit_wait();
  void to_host(VkCommandBuffer cb);
  // The stages of the work a batch records: dispatches and copies or updates.
  static constexpr VkPipelineStageFlags kWorkStages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
  void barrier(VkPipelineStageFlags src, VkPipelineStageFlags dst);
  // Waits for this Context's submitted batches (not the open one, not other Contexts'). Before a free:
  // vkDeviceWaitIdle would wait for every Context on the GPU and needs all its queues held.
  void idle();

  // The batches' command buffers, each free again once the value it signals is reached.
  struct Batch {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    uint64_t value = 0;
    VkQueryPool qp = VK_NULL_HANDLE;  // CELV2_VK_TIMES: two stamps per mark
    std::vector<const char*> marks;
  };
  static constexpr uint32_t kMarks = 1024;  // stamped dispatches and copies a batch, at most
  void stamp_begin(int level = 1);  // stamps when CELV2_VK_TIMES is level
  void stamp_end(const char* name, int level = 1);
  void harvest(Batch& b);  // b's stamps into the totals (b done)
  int times_ = 0;  // CELV2_VK_TIMES: 1 each dispatch and copy, 2 the spans
  double tick_ms_ = 0;
  uint64_t tick_mask_ = 0;
  static constexpr size_t kMaxBatches = 256;
  std::vector<Batch> batches_;
  Batch* open_ = nullptr;
  bool hold_ = false;
  std::vector<Batch*> held_;  // submitted while held, not yet sent
  VkSemaphore timeline_ = VK_NULL_HANDLE;
  uint64_t submitted_ = 0;

  // The GPU's device, shared by every Context on it (V2 of the Vulkan wait spec); the rest of the
  // handles below are its, copied. queue_mu_ guards queue_, which other Contexts may share.
  std::shared_ptr<Device> d_;
  Fns* f_ = nullptr;
  std::mutex* queue_mu_ = nullptr;
  std::string name_;
  VkInstance inst_ = VK_NULL_HANDLE;
  VkPhysicalDevice pd_ = VK_NULL_HANDLE;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  uint32_t family_ = 0;
  VkQueueFlags queue_flags_ = 0;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cb_ = VK_NULL_HANDLE;
  VkFence fence_ = VK_NULL_HANDLE;
  std::vector<Kernel> kernels_;
  VkBuffer stage_ = VK_NULL_HANDLE;  // host-visible, for upload / download
  VkDeviceMemory stage_mem_ = VK_NULL_HANDLE;
  void* stage_map_ = nullptr;
  size_t stage_size_ = 0;
};

}  // namespace celv2::vk

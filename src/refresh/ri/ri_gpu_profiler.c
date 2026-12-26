#include "ri_gpu_profiler.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ri_platform.h"
#include "ri_renderer.h"
#include "ri_stb_ds.h"

#if (DEVICE_IMPL_VULKAN)
#define RI_TIMESTAMP_STAGE VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
#endif

static void ri__copy_name(char *dst, const char *src) {
  strncpy(dst, src ? src : "", RI_GPU_PROFILER_NAME_LEN - 1);
  dst[RI_GPU_PROFILER_NAME_LEN - 1] = '\0';
}

#if (DEVICE_IMPL_MTL)
#include <stdio.h>
#include <time.h>

#include "ri_command.h"
#include "ri_device.h"
#include "mtl/ri_mtl.h"

static int64_t ri__mtl_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000ll + (int64_t)ts.tv_nsec;
}

// Tick length from two sampleTimestamps calls against the monotonic clock. The
// anchor stays put, so the estimate sharpens as the session runs.
static void ri__mtl_calibrate(struct RIGpuProfiler *self, bool force) {
  if (!self->mtlDevice)
    return;
  const int64_t now = ri__mtl_now_ns();
  if (!force && now - self->mtlLastCalibNs < 1000000000ll)
    return;
  self->mtlLastCalibNs = now;
  uint64_t cpu = 0, gpu = 0;
  mtlc_device_sample_timestamps(self->mtlDevice->mtl.device, &cpu, &gpu);
  if (force || self->mtlAnchorGpu == 0) {
    self->mtlAnchorGpu = gpu;
    self->mtlAnchorNs = now;
    return;
  }
  const int64_t dn = now - self->mtlAnchorNs;
  if (gpu > self->mtlAnchorGpu && dn >= 100000000ll)
    self->ticksToMs = (double)dn / 1.0e6 / (double)(gpu - self->mtlAnchorGpu);
}

// Stable C string for `name`; interned strings live for the process.
static const char *ri__mtl_intern_label(struct RIGpuProfiler *self, const char *name) {
  if (!name)
    name = "";
  for (ptrdiff_t i = 0; i < arrlen(self->labelNames); i++)
    if (strcmp(self->labelNames[i], name) == 0)
      return self->labelNames[i];
  const size_t len = strlen(name);
  char *copy = (char *)malloc(len + 1);
  memcpy(copy, name, len + 1);
  arrput(self->labelNames, copy);
  return copy;
}

// 0 or MTLCounterErrorValue: the encoder did no work at that boundary.
static bool ri__mtl_valid(uint64_t v) { return v != 0 && v != MTLC_COUNTER_ERROR_VALUE; }

// Earliest valid start / latest valid end over encoders [first, last].
static bool ri__mtl_span(const uint64_t *data, uint32_t first, uint32_t last, uint64_t *b,
                         uint64_t *e) {
  bool haveB = false, haveE = false;
  for (uint32_t i = first; i <= last && !haveB; ++i)
    if (ri__mtl_valid(data[2 * i])) {
      *b = data[2 * i];
      haveB = true;
    }
  for (uint32_t i = last + 1; i-- > first && !haveE;)
    if (ri__mtl_valid(data[2 * i + 1])) {
      *e = data[2 * i + 1];
      haveE = true;
    }
  return haveB && haveE && *e >= *b;
}

struct RIMTLProfilerInterval {
  uint64_t begin;
  uint64_t end;
};

static int ri__mtl_compare_interval(const void *a, const void *b) {
  const struct RIMTLProfilerInterval *ia = (const struct RIMTLProfilerInterval *)a;
  const struct RIMTLProfilerInterval *ib = (const struct RIMTLProfilerInterval *)b;
  if (ia->begin != ib->begin)
    return ia->begin < ib->begin ? -1 : 1;
  if (ia->end != ib->end)
    return ia->end < ib->end ? -1 : 1;
  return 0;
}
#endif

#if (DEVICE_IMPL_D3D12)
// The `failInit` lambda of the D3D12 branch of init.
static void ri__d3d12_fail_init(struct RIGpuProfiler *self, struct RIDevice *device) {
  for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
    struct RIGpuProfilerSlot *s = &self->slots[i];
    if (!ri_buffer_is_empty(&s->readback)) {
      ri_buffer_dispose(&s->readback, device);
      memset(&s->readback, 0, sizeof(s->readback));
    }
    s->mapped = NULL;
    if (s->queryHeap) {
      ID3D12QueryHeap_Release(s->queryHeap);
      s->queryHeap = NULL;
    }
    s->timelineValue = 0;
    s->resolved = true;
    s->queryCount = 0;
    arrsetlen(s->scopes, 0);
  }
}
#endif

void ri_gpu_profiler_init(struct RIGpuProfiler *self, struct RIDevice *device) {
  ri_gpu_profiler_dispose(self, device);
  self->enabled = false;
  self->validBitsMask = ~0ull;
  if (!device)
    return;

#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && device->vk.device &&
      device->physicalAdapter.vk.physicalDevice) {
    const uint64_t freq = device->physicalAdapter.timestampFrequencyHz;
    if (freq == 0)
      return;
    // timestampValidBits is per queue family; 0 means the family cannot write
    // timestamps at all.
    VkPhysicalDevice phys = device->physicalAdapter.vk.physicalDevice;
    const uint32_t qfIdx = device->queues[RI_QUEUE_GRAPHICS].vk.queueFamilyIdx;
    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, NULL);
    VkQueueFamilyProperties *qfProps =
        (VkQueueFamilyProperties *)calloc(qfCount ? qfCount : 1, sizeof(*qfProps));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qfCount, qfProps);
    const uint32_t validBits = (qfIdx < qfCount) ? qfProps[qfIdx].timestampValidBits : 0;
    free(qfProps);
    if (validBits == 0)
      return;
    self->validBitsMask = (validBits >= 64) ? ~0ull : ((1ull << validBits) - 1ull);
    self->ticksToMs = 1000.0 / (double)freq;
    for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
      struct RIGpuProfilerSlot *slot = &self->slots[i];
      VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      ci.queryCount = RI_GPU_PROFILER_MAX_QUERIES;
      if (!VK_WrapResult(vkCreateQueryPool(device->vk.device, &ci, NULL, &slot->pool))) {
        for (size_t j = 0; j < ARRAY_COUNT(self->slots); j++) {
          struct RIGpuProfilerSlot *s = &self->slots[j];
          if (s->pool) {
            vkDestroyQueryPool(device->vk.device, s->pool, NULL);
            s->pool = VK_NULL_HANDLE;
          }
          if (s->auxPool) {
            vkDestroyQueryPool(device->vk.device, s->auxPool, NULL);
            s->auxPool = VK_NULL_HANDLE;
          }
        }
        return;
      }
      slot->timelineValue = 0;
      slot->resolved = true;
      slot->queryCount = 0;
      arrsetlen(slot->scopes, 0);
      // The aux pool is optional: without it only the aux span is lost.
      VkQueryPoolCreateInfo aux = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      aux.queryType = VK_QUERY_TYPE_TIMESTAMP;
      aux.queryCount = 2;
      if (vkCreateQueryPool(device->vk.device, &aux, NULL, &slot->auxPool) != VK_SUCCESS)
        slot->auxPool = VK_NULL_HANDLE;
      slot->auxBegun = false;
      slot->auxWritten = false;
    }
    self->enabled = true;
    return;
  }
#endif

#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL) && !mtlc_device_is_nil(device->mtl.device) &&
      mtlc_device_supports_stage_boundary_timestamps(device->mtl.device)) {
    bool ok = true;
    for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
      struct RIGpuProfilerSlot *slot = &self->slots[i];
      slot->samples = mtlc_device_new_timestamp_sample_buffer(
          device->mtl.device, 2 * RI_GPU_PROFILER_MTL_MAX_ENCODERS, "RIGpuProfiler");
      slot->auxSamples = mtlc_device_new_timestamp_sample_buffer(
          device->mtl.device, 2 * RI_GPU_PROFILER_MTL_MAX_AUX_ENCODERS, "RIGpuProfiler aux");
      ok = ok && !mtlc_counter_sample_buffer_is_nil(slot->samples);
      slot->timelineValue = 0;
      slot->resolved = true;
      slot->encoderCount = 0;
      slot->auxEncoderCount = 0;
    }
    if (!ok) {
      ri_gpu_profiler_dispose(self, device);
      return;
    }
    self->mtlDevice = device;
    self->validBitsMask = ~0ull;
    self->ticksToMs = 1.0e-6; // Apple GPUs tick in ns; ri__mtl_calibrate measures it
    ri__mtl_calibrate(self, true);
    self->enabled = true;
    return;
  }
#endif

#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12) && device->d3d12.device &&
      device->d3d12.queues[RI_QUEUE_GRAPHICS]) {
    UINT64 freq = 0;
    if (!D3D12_WrapResult(ID3D12CommandQueue_GetTimestampFrequency(
            device->d3d12.queues[RI_QUEUE_GRAPHICS], &freq)) ||
        freq == 0)
      return;
    self->ticksToMs = 1000.0 / (double)freq;
    const UINT64 readbackSize = sizeof(uint64_t) * RI_GPU_PROFILER_MAX_QUERIES;
    for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
      struct RIGpuProfilerSlot *slot = &self->slots[i];
      const D3D12_QUERY_HEAP_DESC queryDesc = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                               RI_GPU_PROFILER_MAX_QUERIES, 0};
      if (!D3D12_WrapResult(ID3D12Device_CreateQueryHeap(
              device->d3d12.device, &queryDesc, &IID_ID3D12QueryHeap,
              (void **)&slot->queryHeap))) {
        ri__d3d12_fail_init(self, device);
        return;
      }
      const struct RIBufferDesc readbackDesc = {
          readbackSize, RI_BUFFER_USAGE_TRANSFER_DST, RI_MEMORY_HOST_READBACK, 0};
      slot->readback = ri_buffer_create(device, &readbackDesc, 0);
      if (ri_buffer_is_empty(&slot->readback) || !slot->readback.mappedAddress) {
        ri__d3d12_fail_init(self, device);
        return;
      }
      slot->mapped = (uint64_t *)slot->readback.mappedAddress;
      slot->timelineValue = 0;
      slot->resolved = true;
      slot->queryCount = 0;
      arrsetlen(slot->scopes, 0);
    }
    self->enabled = true;
  }
#endif
}

void ri_gpu_profiler_dispose(struct RIGpuProfiler *self, struct RIDevice *device) {
  for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
    struct RIGpuProfilerSlot *slot = &self->slots[i];
#if (DEVICE_IMPL_VULKAN)
    if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
      if (slot->pool && device && device->vk.device) {
        vkDestroyQueryPool(device->vk.device, slot->pool, NULL);
        slot->pool = VK_NULL_HANDLE;
      }
      if (slot->auxPool && device && device->vk.device) {
        vkDestroyQueryPool(device->vk.device, slot->auxPool, NULL);
        slot->auxPool = VK_NULL_HANDLE;
      }
    }
#endif
#if (DEVICE_IMPL_D3D12)
    if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
      if (!ri_buffer_is_empty(&slot->readback) && device) {
        ri_buffer_dispose(&slot->readback, device);
        memset(&slot->readback, 0, sizeof(slot->readback));
        slot->mapped = NULL;
      }
      if (slot->queryHeap) {
        ID3D12QueryHeap_Release(slot->queryHeap);
        slot->queryHeap = NULL;
      }
    }
#endif
#if (DEVICE_IMPL_MTL)
    // Not gated on the selected backend (as in Soma): the handles are nil
    // unless the Metal branch of init created them.
    if (!mtlc_counter_sample_buffer_is_nil(slot->samples))
      mtlc_counter_sample_buffer_release(slot->samples);
    if (!mtlc_counter_sample_buffer_is_nil(slot->auxSamples))
      mtlc_counter_sample_buffer_release(slot->auxSamples);
    slot->samples = mtlc_counter_sample_buffer_from_id(NULL);
    slot->auxSamples = mtlc_counter_sample_buffer_from_id(NULL);
#endif
    arrfree(slot->scopes);
    slot->scopes = NULL;
    slot->queryCount = 0;
    slot->timelineValue = 0;
    slot->resolved = true;
  }
  (void)device;
#if (DEVICE_IMPL_MTL)
  self->mtlDevice = NULL;
  arrfree(self->mtlScratch);
  self->mtlScratch = NULL;
  arrsetlen(self->labelStack, 0);
#endif
  self->enabled = false;
  arrfree(self->openStack);
  self->openStack = NULL;
  arrfree(self->lastResults);
  self->lastResults = NULL;
  self->openLabelCount = 0;
  self->frameScopeOpen = false;
}

static void ri__begin_frame_slot(struct RIGpuProfiler *self, struct RICmd *cmd, uint32_t slot,
                                 uint64_t timelineValue) {
  self->activeSlot = slot;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    struct RIGpuProfilerSlot *s = &self->slots[slot];
    if (!cmd || mtlc_counter_sample_buffer_is_nil(s->samples))
      return;
    // Encoders opened before the frame scope are not timed.
    RIMTL_CloseTransientEncoder(cmd);
    cmd->mtl.tsBuffer = s->samples;
    cmd->mtl.tsEncoderCount = 0;
    cmd->mtl.tsEncoderCap = RI_GPU_PROFILER_MTL_MAX_ENCODERS;
    s->encoderCount = 0;
    arrsetlen(s->scopes, 0);
    s->timelineValue = timelineValue;
    s->resolved = false;
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK)) {
    struct RIGpuProfilerSlot *s = &self->slots[slot];
    if (!cmd || !cmd->vk.cmd || !s->pool)
      return;
    vkCmdResetQueryPool(cmd->vk.cmd, s->pool, 0, RI_GPU_PROFILER_MAX_QUERIES);
    s->queryCount = 0;
    arrsetlen(s->scopes, 0);
    s->timelineValue = timelineValue;
    s->resolved = false;
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    struct RIGpuProfilerSlot *s = &self->slots[slot];
    s->queryCount = 0;
    arrsetlen(s->scopes, 0);
    s->timelineValue = timelineValue;
    s->resolved = false;
  }
#endif
  (void)cmd;
  (void)timelineValue;
}

void ri_gpu_profiler_begin_frame(struct RIGpuProfiler *self, struct RICmd *cmd, uint32_t slot,
                                 uint64_t timelineValue) {
  arrsetlen(self->openStack, 0);
  self->frameScopeOpen = false;
  if (!self->enabled || slot >= ARRAY_COUNT(self->slots))
    return;
  ri__begin_frame_slot(self, cmd, slot, timelineValue);
  ri_gpu_profiler_begin_scope(self, cmd, "Frame");
  self->frameScopeOpen = true;
}

void ri_gpu_profiler_end_frame(struct RIGpuProfiler *self, struct RICmd *cmd, bool willSubmit) {
  if (self->frameScopeOpen) {
    self->frameScopeOpen = false;
    if (willSubmit)
      ri_gpu_profiler_end_scope(self, cmd);
  }
#if (DEVICE_IMPL_MTL)
  if (self->enabled && RIIsTargetSelected(RI_DEVICE_API_MTL) && cmd &&
      !mtlc_counter_sample_buffer_is_nil(cmd->mtl.tsBuffer)) {
    RIMTL_CloseTransientEncoder(cmd);
    self->slots[self->activeSlot].encoderCount = cmd->mtl.tsEncoderCount;
    cmd->mtl.tsBuffer = mtlc_counter_sample_buffer_from_id(NULL);
    cmd->mtl.tsEncoderCount = 0;
    cmd->mtl.tsEncoderCap = 0;
  }
#endif
  if (!willSubmit && self->enabled) {
    // The queries were never executed; make sure resolve never reads them.
    struct RIGpuProfilerSlot *s = &self->slots[self->activeSlot];
    s->timelineValue = 0;
    s->resolved = true;
  }
#if (DEVICE_IMPL_D3D12)
  // The query-heap -> readback copy; must precede ending the command list.
  if (willSubmit && self->enabled && RIIsTargetSelected(RI_DEVICE_API_D3D12) && cmd &&
      cmd->d3d12.cmdList) {
    struct RIGpuProfilerSlot *s = &self->slots[self->activeSlot];
    if (s->queryCount != 0)
      ID3D12GraphicsCommandList_ResolveQueryData(
          cmd->d3d12.cmdList, s->queryHeap, D3D12_QUERY_TYPE_TIMESTAMP, 0, s->queryCount,
          s->readback.d3d12.resource, 0);
  }
#endif
}

/* The command-stream labels of Vulkan and D3D12. True when one was opened. */
static bool ri__emit_label_begin(struct RICmd *cmd, const char *name) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && vkCmdBeginDebugUtilsLabelEXT && cmd &&
      cmd->vk.cmd) {
    VkDebugUtilsLabelEXT label = {VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    label.pLabelName = name ? name : "";
    vkCmdBeginDebugUtilsLabelEXT(cmd->vk.cmd, &label);
    return true;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12) && cmd && cmd->d3d12.cmdList) {
    // Metadata 0 = WINPIX_EVENT_UNICODE_VERSION with a wchar_t payload. DRED
    // records breadcrumb context strings only for Unicode events, so this is
    // what lets a device-removal dump name the scope that hung.
    wchar_t label[128] = {0};
    const int length =
        name ? MultiByteToWideChar(CP_UTF8, 0, name, -1, label, (int)ARRAY_COUNT(label)) : 0;
    if (length <= 0)
      label[0] = L'\0';
    label[ARRAY_COUNT(label) - 1] = L'\0';
    const UINT kPixEventUnicodeVersion = 0;
    ID3D12GraphicsCommandList_BeginEvent(cmd->d3d12.cmdList, kPixEventUnicodeVersion, label,
                                         (UINT)((wcslen(label) + 1) * sizeof(wchar_t)));
    return true;
  }
#endif
  (void)cmd;
  (void)name;
  return false;
}

static void ri__emit_label_end(struct RICmd *cmd) {
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && vkCmdEndDebugUtilsLabelEXT && cmd && cmd->vk.cmd) {
    vkCmdEndDebugUtilsLabelEXT(cmd->vk.cmd);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12) && cmd && cmd->d3d12.cmdList) {
    ID3D12GraphicsCommandList_EndEvent(cmd->d3d12.cmdList);
  }
#endif
  (void)cmd;
}

void ri_cmd_begin_label(struct RICmd *cmd, const char *name) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    if (cmd->mtl.labelDepth < RI_MTL_MAX_LABELS) {
      cmd->mtl.labels[cmd->mtl.labelDepth] = name;
      cmd->mtl.encoderLabel = name;
    }
    cmd->mtl.labelDepth++;
    return;
  }
#endif
  ri__emit_label_begin(cmd, name);
}

void ri_cmd_end_label(struct RICmd *cmd) {
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    RI_Assert(cmd->mtl.labelDepth > 0);
    if (cmd->mtl.labelDepth == 0)
      return;
    const uint32_t depth = --cmd->mtl.labelDepth;
    if (depth <= RI_MTL_MAX_LABELS)
      cmd->mtl.encoderLabel = depth ? cmd->mtl.labels[depth - 1] : NULL;
    return;
  }
#endif
  ri__emit_label_end(cmd);
}

void ri_gpu_profiler_begin_scope(struct RIGpuProfiler *self, struct RICmd *cmd, const char *name) {
  if (ri__emit_label_begin(cmd, name))
    ++self->openLabelCount;
  if (!self->enabled)
    return;
  struct RIGpuProfilerSlot *s = &self->slots[self->activeSlot];
  struct RIGpuProfilerScope scope;
  ri__copy_name(scope.name, name);
  scope.depth = (uint32_t)arrlen(self->openStack);
  scope.beginIdx = UINT32_MAX;
  scope.endIdx = UINT32_MAX;
#if (DEVICE_IMPL_MTL)
  // Metal: beginIdx/endIdx hold the first/last encoder index of the scope.
  if (RIIsTargetSelected(RI_DEVICE_API_MTL) && cmd &&
      !mtlc_counter_sample_buffer_is_nil(cmd->mtl.tsBuffer)) {
    RIMTL_CloseTransientEncoder(cmd);
    const uint32_t count = cmd->mtl.tsEncoderCount;
    // Opened inside a render pass: that pass's encoder is the first one.
    const bool inRender = !mtlc_render_command_encoder_is_nil(cmd->mtl.render);
    const uint32_t first = (inRender && count > 0) ? count - 1 : count;
    if (first < cmd->mtl.tsEncoderCap)
      scope.beginIdx = first;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && cmd && cmd->vk.cmd && s->pool &&
      s->queryCount < RI_GPU_PROFILER_MAX_QUERIES) {
    scope.beginIdx = s->queryCount++;
    vkCmdWriteTimestamp2(cmd->vk.cmd, RI_TIMESTAMP_STAGE, s->pool, scope.beginIdx);
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12) && cmd && cmd->d3d12.cmdList &&
      s->queryCount < RI_GPU_PROFILER_MAX_QUERIES) {
    scope.beginIdx = s->queryCount++;
    ID3D12GraphicsCommandList_EndQuery(cmd->d3d12.cmdList, s->queryHeap,
                                       D3D12_QUERY_TYPE_TIMESTAMP, scope.beginIdx);
  }
#endif
  arrput(s->scopes, scope);
  arrput(self->openStack, (uint32_t)(arrlen(s->scopes) - 1));
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    arrput(self->labelStack, ri__mtl_intern_label(self, name));
    if (cmd)
      cmd->mtl.encoderLabel = arrlast(self->labelStack);
  }
#endif
}

void ri_gpu_profiler_end_scope(struct RIGpuProfiler *self, struct RICmd *cmd) {
  if (self->enabled && arrlen(self->openStack) > 0) {
    struct RIGpuProfilerSlot *s = &self->slots[self->activeSlot];
    const uint32_t idx = arrpop(self->openStack);
    struct RIGpuProfilerScope *sc = &s->scopes[idx];
#if (DEVICE_IMPL_MTL)
    if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
      if (arrlen(self->labelStack) > 0)
        (void)arrpop(self->labelStack);
      if (cmd)
        cmd->mtl.encoderLabel = arrlen(self->labelStack) > 0 ? arrlast(self->labelStack) : NULL;
      if (cmd && sc->beginIdx != UINT32_MAX &&
          !mtlc_counter_sample_buffer_is_nil(cmd->mtl.tsBuffer)) {
        RIMTL_CloseTransientEncoder(cmd);
        uint32_t count = cmd->mtl.tsEncoderCount;
        if (count > cmd->mtl.tsEncoderCap)
          count = cmd->mtl.tsEncoderCap;
        if (count > sc->beginIdx)
          sc->endIdx = count - 1;
      }
    }
#endif
#if (DEVICE_IMPL_VULKAN)
    if (RIIsTargetSelected(RI_DEVICE_API_VK) && cmd && cmd->vk.cmd && s->pool &&
        sc->beginIdx != UINT32_MAX && s->queryCount < RI_GPU_PROFILER_MAX_QUERIES) {
      sc->endIdx = s->queryCount++;
      vkCmdWriteTimestamp2(cmd->vk.cmd, RI_TIMESTAMP_STAGE, s->pool, sc->endIdx);
    }
#endif
#if (DEVICE_IMPL_D3D12)
    if (RIIsTargetSelected(RI_DEVICE_API_D3D12) && cmd && cmd->d3d12.cmdList &&
        sc->beginIdx != UINT32_MAX && s->queryCount < RI_GPU_PROFILER_MAX_QUERIES) {
      sc->endIdx = s->queryCount++;
      ID3D12GraphicsCommandList_EndQuery(cmd->d3d12.cmdList, s->queryHeap,
                                         D3D12_QUERY_TYPE_TIMESTAMP, sc->endIdx);
    }
#endif
    (void)s;
    (void)sc;
  }
  if (self->openLabelCount != 0) {
    ri__emit_label_end(cmd);
    --self->openLabelCount;
  }
}

void ri_gpu_profiler_begin_aux(struct RIGpuProfiler *self, struct RICmd *cmd, uint32_t slot) {
  self->auxSlot = slot;
  if (!self->enabled || slot >= ARRAY_COUNT(self->slots))
    return;
  struct RIGpuProfilerSlot *s = &self->slots[slot];
  s->auxBegun = false;
  s->auxWritten = false;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL) && cmd &&
      !mtlc_counter_sample_buffer_is_nil(s->auxSamples)) {
    RIMTL_CloseTransientEncoder(cmd);
    cmd->mtl.tsBuffer = s->auxSamples;
    cmd->mtl.tsEncoderCount = 0;
    cmd->mtl.tsEncoderCap = RI_GPU_PROFILER_MTL_MAX_AUX_ENCODERS;
    s->auxEncoderCount = 0;
    s->auxBegun = true;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && cmd && cmd->vk.cmd && s->auxPool) {
    vkCmdResetQueryPool(cmd->vk.cmd, s->auxPool, 0, 2);
    vkCmdWriteTimestamp2(cmd->vk.cmd, RI_TIMESTAMP_STAGE, s->auxPool, 0);
    s->auxBegun = true;
  }
#else
  (void)cmd;
#endif
}

void ri_gpu_profiler_end_aux(struct RIGpuProfiler *self, struct RICmd *cmd) {
  if (!self->enabled || self->auxSlot >= ARRAY_COUNT(self->slots))
    return;
  struct RIGpuProfilerSlot *s = &self->slots[self->auxSlot];
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL) && cmd && s->auxBegun &&
      !mtlc_counter_sample_buffer_is_nil(cmd->mtl.tsBuffer)) {
    RIMTL_CloseTransientEncoder(cmd);
    s->auxEncoderCount = cmd->mtl.tsEncoderCount;
    s->auxWritten = s->auxEncoderCount != 0;
    cmd->mtl.tsBuffer = mtlc_counter_sample_buffer_from_id(NULL);
    cmd->mtl.tsEncoderCount = 0;
    cmd->mtl.tsEncoderCap = 0;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && cmd && cmd->vk.cmd && s->auxBegun) {
    vkCmdWriteTimestamp2(cmd->vk.cmd, RI_TIMESTAMP_STAGE, s->auxPool, 1);
    s->auxWritten = true;
  }
#else
  (void)cmd;
#endif
  s->auxBegun = false;
}

// Idle GPU time between two consecutive frames: this frame's first timestamp minus
// the previous frame's last. Skipped when frames were dropped in between.
static void ri__track_frame_gap(struct RIGpuProfiler *self, uint64_t beginTick, uint64_t endTick,
                                uint64_t timelineValue) {
  if (self->prevFrameTimeline != 0 && timelineValue > self->prevFrameTimeline &&
      timelineValue - self->prevFrameTimeline <= 4 && beginTick >= self->prevFrameEndTick) {
    const double gap = (double)(beginTick - self->prevFrameEndTick) * self->ticksToMs;
    if (isfinite(gap) && gap <= (double)FLT_MAX)
      self->lastGapMs = (float)gap;
  }
  self->prevFrameTimeline = timelineValue;
  self->prevFrameEndTick = endTick;
}

void ri_gpu_profiler_resolve(struct RIGpuProfiler *self, struct RIDevice *device,
                             uint64_t completedTimeline) {
  if (!self->enabled)
    return;
#if (DEVICE_IMPL_MTL)
  if (RIIsTargetSelected(RI_DEVICE_API_MTL)) {
    (void)device;
    ri__mtl_calibrate(self, false);
    uint64_t bestValue = 0;
    struct RIMTLProfilerInterval *intervals = NULL; // stb_ds array
    for (size_t si = 0; si < ARRAY_COUNT(self->slots); si++) {
      struct RIGpuProfilerSlot *slot = &self->slots[si];
      if (slot->resolved || slot->timelineValue == 0 || slot->timelineValue > completedTimeline)
        continue;
      slot->resolved = true;
      if (slot->auxWritten) {
        slot->auxWritten = false;
        const uint32_t n = slot->auxEncoderCount < RI_GPU_PROFILER_MTL_MAX_AUX_ENCODERS
                               ? slot->auxEncoderCount
                               : RI_GPU_PROFILER_MTL_MAX_AUX_ENCODERS;
        arrsetlen(self->mtlScratch, 2 * (size_t)n);
        memset(self->mtlScratch, 0, sizeof(uint64_t) * 2 * (size_t)n);
        uint64_t b = 0, e = 0;
        if (n != 0 &&
            mtlc_counter_sample_buffer_resolve(slot->auxSamples, 0, 2 * n, self->mtlScratch) ==
                2 * n &&
            ri__mtl_span(self->mtlScratch, 0, n - 1, &b, &e))
          self->lastBlasMs = (float)((double)(e - b) * self->ticksToMs);
      }
      const uint32_t n = slot->encoderCount < RI_GPU_PROFILER_MTL_MAX_ENCODERS
                             ? slot->encoderCount
                             : RI_GPU_PROFILER_MTL_MAX_ENCODERS;
      if (n == 0 || slot->timelineValue < bestValue)
        continue;
      arrsetlen(self->mtlScratch, 2 * (size_t)n);
      memset(self->mtlScratch, 0, sizeof(uint64_t) * 2 * (size_t)n);
      if (mtlc_counter_sample_buffer_resolve(slot->samples, 0, 2 * n, self->mtlScratch) != 2 * n)
        continue;
      bestValue = slot->timelineValue;
      const uint64_t *data = self->mtlScratch;
      // HPL_GPU_ENCODER_LOG=1: every 40th frame, each encoder's start and end
      // in ms from the frame's first one, with its innermost scope. Shows
      // where the GPU sat idle, which the per-scope numbers only hint at.
      static int encoderLog = -1;
      static uint32_t encoderLogFrame = 0;
      if (encoderLog < 0)
        encoderLog = getenv("HPL_GPU_ENCODER_LOG") != NULL;
      if (encoderLog && ++encoderLogFrame % 40u == 0) {
        const uint64_t origin = data[0];
        for (uint32_t i = 0; i < n; ++i) {
          const char *name = "";
          for (ptrdiff_t k = 0; k < arrlen(slot->scopes); k++) {
            const struct RIGpuProfilerScope *sc = &slot->scopes[k];
            if (sc->beginIdx != UINT32_MAX && i >= sc->beginIdx && i <= sc->endIdx)
              name = sc->name;
          }
          const uint64_t is = data[2 * i], ie = data[2 * i + 1];
          fprintf(stderr, "ENC %3u start %8.3f end %8.3f raw %d%d %s\n", i,
                  (double)(int64_t)(is - origin) * self->ticksToMs,
                  (double)(int64_t)(ie - origin) * self->ticksToMs, (int)ri__mtl_valid(is),
                  (int)ri__mtl_valid(ie), name);
        }
        fprintf(stderr, "ENC ----\n");
      }
      arrsetlen(self->lastResults, 0);
      float total = 0.0f;
      for (ptrdiff_t k = 0; k < arrlen(slot->scopes); k++) {
        const struct RIGpuProfilerScope *sc = &slot->scopes[k];
        float ms = 0.0f;
        uint64_t b = 0, e = 0;
        struct RIGpuPassTiming timing = {0};
        memcpy(timing.name, sc->name, sizeof(timing.name));
        timing.depth = sc->depth;
        if (sc->beginIdx != UINT32_MAX && sc->endIdx != UINT32_MAX && sc->endIdx < n) {
          if (ri__mtl_span(data, sc->beginIdx, sc->endIdx, &b, &e)) {
            const double elapsed = (double)(e - b) * self->ticksToMs;
            if (isfinite(elapsed) && elapsed <= (double)FLT_MAX)
              ms = (float)elapsed;
          }
          // Busy: union of the encoders' own [start, end] intervals. Apple
          // GPUs overlap encoders, so a plain sum could exceed the span.
          arrsetlen(intervals, 0);
          for (uint32_t i = sc->beginIdx; i <= sc->endIdx; ++i) {
            const uint64_t is = data[2 * i], ie = data[2 * i + 1];
            ++timing.encoders;
            // A torn sample can pass ri__mtl_valid(): no encoder runs for 10 s.
            if (ri__mtl_valid(is) && ri__mtl_valid(ie) && ie >= is &&
                (double)(ie - is) * self->ticksToMs < 10000.0) {
              const struct RIMTLProfilerInterval interval = {is, ie};
              arrput(intervals, interval);
            } else {
              ++timing.unsampled;
            }
          }
          if (arrlen(intervals) > 1)
            qsort(intervals, (size_t)arrlen(intervals), sizeof(*intervals),
                  ri__mtl_compare_interval);
          uint64_t busy = 0, curB = 0, curE = 0;
          bool open = false;
          for (ptrdiff_t i = 0; i < arrlen(intervals); i++) {
            const uint64_t ib = intervals[i].begin, ie = intervals[i].end;
            if (open && ib <= curE) {
              if (ie > curE)
                curE = ie;
              continue;
            }
            if (open)
              busy += curE - curB;
            curB = ib;
            curE = ie;
            open = true;
          }
          if (open)
            busy += curE - curB;
          const double busyMs = (double)busy * self->ticksToMs;
          if (isfinite(busyMs) && busyMs <= (double)FLT_MAX)
            timing.busyMs = (float)busyMs;
        }
        timing.ms = ms;
        arrput(self->lastResults, timing);
        if (sc->depth == 0)
          total += ms;
      }
      self->lastTotalMs = total;
      uint64_t fb = 0, fe = 0;
      if (arrlen(slot->scopes) > 0 && slot->scopes[0].beginIdx != UINT32_MAX &&
          slot->scopes[0].endIdx != UINT32_MAX && slot->scopes[0].endIdx < n &&
          ri__mtl_span(data, slot->scopes[0].beginIdx, slot->scopes[0].endIdx, &fb, &fe))
        ri__track_frame_gap(self, fb, fe, slot->timelineValue);
    }
    arrfree(intervals);
    return;
  }
#endif
#if (DEVICE_IMPL_VULKAN)
  if (RIIsTargetSelected(RI_DEVICE_API_VK) && device && device->vk.device) {
    uint64_t bestValue = 0;
    for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
      struct RIGpuProfilerSlot *slot = &self->slots[i];
      if (slot->resolved || slot->timelineValue == 0 || slot->timelineValue > completedTimeline)
        continue;
      slot->resolved = true;
      if (slot->auxWritten && slot->auxPool) {
        slot->auxWritten = false;
        uint64_t aux[2] = {0};
        if (vkGetQueryPoolResults(device->vk.device, slot->auxPool, 0, 2, sizeof(aux), aux,
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
          const uint64_t b = aux[0] & self->validBitsMask;
          const uint64_t e = aux[1] & self->validBitsMask;
          if (e >= b)
            self->lastBlasMs = (float)((double)(e - b) * self->ticksToMs);
        }
      }
      if (slot->queryCount == 0)
        continue;
      uint64_t data[RI_GPU_PROFILER_MAX_QUERIES] = {0};
      const VkResult r = vkGetQueryPoolResults(
          device->vk.device, slot->pool, 0, slot->queryCount,
          sizeof(uint64_t) * slot->queryCount, data, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
      // Publish only the newest completed frame.
      if (r != VK_SUCCESS || slot->timelineValue < bestValue)
        continue;
      bestValue = slot->timelineValue;
      arrsetlen(self->lastResults, 0);
      float total = 0.0f;
      for (ptrdiff_t k = 0; k < arrlen(slot->scopes); k++) {
        const struct RIGpuProfilerScope *sc = &slot->scopes[k];
        struct RIGpuPassTiming timing = {0};
        memcpy(timing.name, sc->name, sizeof(timing.name));
        timing.depth = sc->depth;
        if (sc->beginIdx != UINT32_MAX && sc->endIdx != UINT32_MAX) {
          const uint64_t b = data[sc->beginIdx] & self->validBitsMask;
          const uint64_t e = data[sc->endIdx] & self->validBitsMask;
          if (e >= b) {
            const double elapsed = (double)(e - b) * self->ticksToMs;
            if (isfinite(elapsed) && elapsed <= (double)FLT_MAX)
              timing.ms = (float)elapsed;
          }
        }
        arrput(self->lastResults, timing);
        if (sc->depth == 0)
          total += timing.ms;
      }
      self->lastTotalMs = total;
      if (arrlen(slot->scopes) > 0 && slot->scopes[0].beginIdx != UINT32_MAX &&
          slot->scopes[0].endIdx != UINT32_MAX)
        ri__track_frame_gap(self, data[slot->scopes[0].beginIdx] & self->validBitsMask,
                            data[slot->scopes[0].endIdx] & self->validBitsMask,
                            slot->timelineValue);
    }
    return;
  }
#endif
#if (DEVICE_IMPL_D3D12)
  if (RIIsTargetSelected(RI_DEVICE_API_D3D12)) {
    uint64_t bestValue = 0;
    for (size_t i = 0; i < ARRAY_COUNT(self->slots); i++) {
      struct RIGpuProfilerSlot *slot = &self->slots[i];
      if (slot->resolved || slot->timelineValue == 0 || slot->timelineValue > completedTimeline)
        continue;
      slot->resolved = true;
      if (slot->queryCount == 0 || !slot->mapped || slot->timelineValue < bestValue)
        continue;
      bestValue = slot->timelineValue;
      arrsetlen(self->lastResults, 0);
      float total = 0.0f;
      for (ptrdiff_t k = 0; k < arrlen(slot->scopes); k++) {
        const struct RIGpuProfilerScope *sc = &slot->scopes[k];
        struct RIGpuPassTiming timing = {0};
        memcpy(timing.name, sc->name, sizeof(timing.name));
        timing.depth = sc->depth;
        if (sc->beginIdx != UINT32_MAX && sc->endIdx != UINT32_MAX) {
          const uint64_t b = slot->mapped[sc->beginIdx];
          const uint64_t e = slot->mapped[sc->endIdx];
          if (e >= b) {
            const double elapsed = (double)(e - b) * self->ticksToMs;
            if (isfinite(elapsed) && elapsed <= (double)FLT_MAX)
              timing.ms = (float)elapsed;
          }
        }
        arrput(self->lastResults, timing);
        if (sc->depth == 0)
          total += timing.ms;
      }
      self->lastTotalMs = total;
      if (arrlen(slot->scopes) > 0 && slot->scopes[0].beginIdx != UINT32_MAX &&
          slot->scopes[0].endIdx != UINT32_MAX)
        ri__track_frame_gap(self, slot->mapped[slot->scopes[0].beginIdx],
                            slot->mapped[slot->scopes[0].endIdx], slot->timelineValue);
    }
    return;
  }
#endif
  (void)device;
  (void)completedTimeline;
}

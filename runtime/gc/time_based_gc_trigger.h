/*
 * Copyright (C) 2026 The Android Open Source Project
 * Copyright (C) 2026 The Yasvara Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ART_RUNTIME_GC_TIME_BASED_GC_TRIGGER_H_
#define ART_RUNTIME_GC_TIME_BASED_GC_TRIGGER_H_

#include <cstddef>
#include <cstdint>

#include "base/macros.h"
#include "base/time_utils.h"
#include "gc/yasvara_gc_trigger_rs/include/yasvara_gc_trigger_ffi.h"

namespace art HIDDEN {
namespace gc {

class TimeBasedGcTrigger {
 public:
  TimeBasedGcTrigger(bool enable_time_based_gc_trigger,
                     double memory_gc_cost_factor,
                     double total_memory_kb = GetTotalMemoryKb());

  bool IsEnabled() const { return yasvara_gc_trigger_is_enabled(&rust_state_); }

  // Time based GC trigger doesn't kick in until after the first GC in a process. Use IsActive to
  // check if that's happened yet or not.
  bool IsActive() const { return yasvara_gc_trigger_is_active(&rust_state_); }

  // Reset time based GC triggering to the inactive state.
  void Reset(uint64_t now = Now());

  // Yasvara SOTA-Max v3: foreground/background, low-memory regime hints & SM8735 CPU mask.
  void SetProcessState(bool is_foreground) {
    yasvara_gc_trigger_set_process_state(&rust_state_, is_foreground);
  }
  void SetLowMemoryMode(bool low_memory_mode) {
    yasvara_gc_trigger_set_low_memory_mode(&rust_state_, low_memory_mode);
  }
  uint32_t RecommendedCpuMask(size_t bytes_allocated,
                              size_t growth_limit,
                              uint64_t now = Now()) const {
    return yasvara_gc_trigger_recommended_cpu_mask(&rust_state_,
                                                   static_cast<uint64_t>(bytes_allocated),
                                                   static_cast<uint64_t>(growth_limit),
                                                   now);
  }

  // Call after GC has completed.
  void GcCompleted(bool full,
                   uint64_t last_gc_start_time,
                   size_t num_bytes_alive_after_gc,
                   size_t native_bytes,
                   uint64_t gc_cost_ms,
                   uint64_t now = Now());

  // Called when changing the scheduled time of the next threshold check.
  void ThresholdCheckScheduled(uint64_t target_time, size_t bytes_allocated) {
    yasvara_gc_trigger_threshold_check_scheduled(
        &rust_state_, target_time, static_cast<uint64_t>(bytes_allocated));
  }

  // Checks whether we should garbage collect:
  enum NeedGc { kNoNeedGc, kNeedGc, kNeedFullGc, kNeedGcThresholdCheck };
  NeedGc ShouldConcurrentGCForJava(size_t new_num_bytes_allocated,
                                   size_t concurrent_start_bytes,
                                   size_t growth_limit,
                                   uint64_t now = Now());

  // Checks the current progress of things based on the passage of time.
  NeedGc ThresholdCheck(size_t bytes_allocated,
                        size_t growth_limit,
                        /*out*/ uint64_t* next_check_target_time,
                        uint64_t now = Now());

  // Return the ratio of the weighted native + java allocated bytes to its target value.
  float NativeMemoryOverTarget(size_t java_bytes_allocated,
                               size_t current_native_bytes,
                               size_t min_native_bytes_since_last_gc,
                               size_t weighted_num_bytes_allocated,
                               size_t java_gc_start_bytes,
                               /*out*/ bool* prefer_full,
                               uint64_t now = Now());

 private:
  static_assert(sizeof(YasvaraGcTriggerState) == 320,
                "YasvaraGcTriggerState ABI size mismatch with Rust");
  YasvaraGcTriggerState rust_state_{};

  // Returns the total memory on device.
  static double GetTotalMemoryKb();

  static uint64_t Now() { return NanoTime(); }

  DISALLOW_COPY_AND_ASSIGN(TimeBasedGcTrigger);
};

}  // namespace gc
}  // namespace art

#endif  // ART_RUNTIME_GC_TIME_BASED_GC_TRIGGER_H_

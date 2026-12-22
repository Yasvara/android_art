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

#include "time_based_gc_trigger.h"

#include <unistd.h>

#include <cmath>
#include <limits>

#include "android-base/logging.h"
#include "base/globals.h"
#include "base/systrace.h"
#include "base/time_utils.h"
#include "com_android_art_rw_flags.h"

namespace art HIDDEN {
namespace gc {

namespace {

constexpr double kQ16Scale = 65536.0;

inline TimeBasedGcTrigger::NeedGc FromRustNeedGc(uint32_t raw) {
  switch (raw) {
    case YASVARA_NEED_GC:
      return TimeBasedGcTrigger::kNeedGc;
    case YASVARA_NEED_FULL_GC:
      return TimeBasedGcTrigger::kNeedFullGc;
    case YASVARA_NEED_GC_THRESHOLD_CHECK:
      return TimeBasedGcTrigger::kNeedGcThresholdCheck;
    case YASVARA_NO_NEED_GC:
    default:
      return TimeBasedGcTrigger::kNoNeedGc;
  }
}

inline uint64_t DoubleToQ16(double val) {
  if (!std::isfinite(val) || val <= 0.0) {
    return static_cast<uint64_t>(kQ16Scale);
  }
  double scaled = val * kQ16Scale + 0.5;
  if (scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(scaled);
}

}  // namespace

TimeBasedGcTrigger::TimeBasedGcTrigger(bool enable_time_based_gc_trigger,
                                       double memory_gc_cost_factor,
                                       double total_memory_kb) {
  const uint64_t cost_q16 = DoubleToQ16(memory_gc_cost_factor);
  const uint64_t total_kb =
      (std::isfinite(total_memory_kb) && total_memory_kb > 0.0)
          ? static_cast<uint64_t>(total_memory_kb)
          : 0;
  const bool via_integral =
      com::android::art::rw::flags::time_based_gc_triggering_via_integral();
  const bool gen_heuristics =
      com::android::art::rw::flags::time_based_gc_triggering_generational_heuristics();
  yasvara_gc_trigger_init(&rust_state_,
                          enable_time_based_gc_trigger,
                          cost_q16,
                          total_kb,
                          via_integral,
                          gen_heuristics);
}

void TimeBasedGcTrigger::Reset(uint64_t now) {
  yasvara_gc_trigger_reset(&rust_state_, now);
}

void TimeBasedGcTrigger::GcCompleted(bool full,
                                     uint64_t last_gc_start_time,
                                     size_t num_bytes_alive_after_gc,
                                     size_t native_bytes,
                                     uint64_t gc_cost_ms,
                                     uint64_t now) {
  yasvara_gc_trigger_gc_completed(&rust_state_,
                                  full,
                                  last_gc_start_time,
                                  static_cast<uint64_t>(num_bytes_alive_after_gc),
                                  static_cast<uint64_t>(native_bytes),
                                  gc_cost_ms,
                                  now);
}

TimeBasedGcTrigger::NeedGc TimeBasedGcTrigger::ShouldConcurrentGCForJava(
    size_t new_num_bytes_allocated,
    size_t concurrent_start_bytes,
    size_t growth_limit,
    uint64_t now) {
  return FromRustNeedGc(yasvara_gc_trigger_should_concurrent_gc_for_java(
      &rust_state_,
      static_cast<uint64_t>(new_num_bytes_allocated),
      static_cast<uint64_t>(concurrent_start_bytes),
      static_cast<uint64_t>(growth_limit),
      now));
}

TimeBasedGcTrigger::NeedGc TimeBasedGcTrigger::ThresholdCheck(
    size_t bytes_allocated,
    size_t growth_limit,
    /*out*/ uint64_t* next_check_target_time,
    uint64_t now) {
  const NeedGc res = FromRustNeedGc(yasvara_gc_trigger_threshold_check(
      &rust_state_,
      static_cast<uint64_t>(bytes_allocated),
      static_cast<uint64_t>(growth_limit),
      next_check_target_time,
      now));
  if (res == kNeedGc || res == kNeedFullGc) {
    ScopedTrace trace("YasvaraTimeBasedGcRequested");
  }
  return res;
}

float TimeBasedGcTrigger::NativeMemoryOverTarget(size_t java_bytes_allocated,
                                                 size_t current_native_bytes,
                                                 size_t min_native_bytes_since_last_gc,
                                                 size_t weighted_num_bytes_allocated,
                                                 size_t java_gc_start_bytes,
                                                 /*out*/ bool* prefer_full,
                                                 uint64_t now) {
  CHECK(min_native_bytes_since_last_gc <= current_native_bytes);
  const uint32_t ratio_q16 = yasvara_gc_trigger_native_memory_over_target_q16(
      &rust_state_,
      static_cast<uint64_t>(java_bytes_allocated),
      static_cast<uint64_t>(current_native_bytes),
      static_cast<uint64_t>(min_native_bytes_since_last_gc),
      static_cast<uint64_t>(weighted_num_bytes_allocated),
      static_cast<uint64_t>(java_gc_start_bytes),
      prefer_full,
      now);
  return static_cast<float>(ratio_q16) / static_cast<float>(kQ16Scale);
}

double TimeBasedGcTrigger::GetTotalMemoryKb() {
  double num_pages = static_cast<double>(sysconf(_SC_PHYS_PAGES));
  double page_size = static_cast<double>(sysconf(_SC_PAGESIZE));
  return num_pages * page_size / KB;
}

}  // namespace gc
}  // namespace art

/*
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

#ifndef ART_RUNTIME_GC_YASVARA_GC_TRIGGER_FFI_H_
#define ART_RUNTIME_GC_YASVARA_GC_TRIGGER_FFI_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Mirror of TimeBasedGcTrigger::NeedGc
enum YasvaraNeedGc {
  YASVARA_NO_NEED_GC = 0,
  YASVARA_NEED_GC = 1,
  YASVARA_NEED_FULL_GC = 2,
  YASVARA_NEED_GC_THRESHOLD_CHECK = 3,
};

// Fixed 320-byte, 8-byte aligned POD storage for Rust YasvaraGcTriggerState (v3 CUSUM).
// Embedded inline inside art::gc::TimeBasedGcTrigger (zero heap allocation).
typedef struct YasvaraGcTriggerState {
  uint64_t words[40];
} YasvaraGcTriggerState;

void yasvara_gc_trigger_init(YasvaraGcTriggerState* state,
                             bool enable_time_based_gc_trigger,
                             uint64_t cost_factor_q16,
                             uint64_t total_memory_kb,
                             bool via_integral,
                             bool generational_heuristics);

bool yasvara_gc_trigger_is_enabled(const YasvaraGcTriggerState* state);
bool yasvara_gc_trigger_is_active(const YasvaraGcTriggerState* state);

void yasvara_gc_trigger_reset(YasvaraGcTriggerState* state, uint64_t now_ns);

void yasvara_gc_trigger_set_process_state(YasvaraGcTriggerState* state, bool is_foreground);
void yasvara_gc_trigger_set_low_memory_mode(YasvaraGcTriggerState* state, bool low_memory_mode);

void yasvara_gc_trigger_gc_completed(YasvaraGcTriggerState* state,
                                     bool full,
                                     uint64_t last_gc_start_time_ns,
                                     uint64_t num_bytes_alive_after_gc,
                                     uint64_t native_bytes,
                                     uint64_t gc_cost_ms,
                                     uint64_t now_ns);

void yasvara_gc_trigger_threshold_check_scheduled(YasvaraGcTriggerState* state,
                                                  uint64_t target_time_ns,
                                                  uint64_t bytes_allocated);

uint32_t yasvara_gc_trigger_should_concurrent_gc_for_java(const YasvaraGcTriggerState* state,
                                                          uint64_t new_num_bytes_allocated,
                                                          uint64_t concurrent_start_bytes,
                                                          uint64_t growth_limit,
                                                          uint64_t now_ns);

uint32_t yasvara_gc_trigger_threshold_check(YasvaraGcTriggerState* state,
                                            uint64_t bytes_allocated,
                                            uint64_t growth_limit,
                                            uint64_t* next_check_target_time_ns,
                                            uint64_t now_ns);

// Returns urgency ratio in Q16.16 fixed-point (65536 == 1.0f).
uint32_t yasvara_gc_trigger_native_memory_over_target_q16(const YasvaraGcTriggerState* state,
                                                          uint64_t java_bytes_allocated,
                                                          uint64_t current_native_bytes,
                                                          uint64_t min_native_bytes_since_last_gc,
                                                          uint64_t weighted_num_bytes_allocated,
                                                          uint64_t java_gc_start_bytes,
                                                          bool* prefer_full,
                                                          uint64_t now_ns);

// Returns SM8735-safe CPU affinity bitmask (always includes Silver cores 0-1, bitmask 0x03,
// so sched_setaffinity never fails with -EINVAL in Android background cpusets).
// Normal BG/FG: 0x63 (CPUs 0,1,5,6). High FG burst / >=85% heap: 0x7F (CPUs 0-6, never Prime 7).
uint32_t yasvara_gc_trigger_recommended_cpu_mask(const YasvaraGcTriggerState* state,
                                                 uint64_t bytes_allocated,
                                                 uint64_t growth_limit,
                                                 uint64_t now_ns);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ART_RUNTIME_GC_YASVARA_GC_TRIGGER_FFI_H_

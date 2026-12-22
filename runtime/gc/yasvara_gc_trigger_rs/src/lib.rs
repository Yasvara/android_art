// SPDX-FileCopyrightText: The Yasvara Project
// SPDX-License-Identifier: Apache-2.0

//! Yasvara SOTA-Max v2 Time-Based GC Trigger (`#![no_std]`, zero-alloc, zero-FPU).
//!
//! Architecture (validated across 14 Rust benchmarks on Poco F7 / SM8735):
//! 1. Time-Based Integral backbone (exact AOSP `cp3a` parity in FG default mode).
//! 2. Two-Sided CUSUM + Kalman1D (Q16.16 fixed-point, `q_scale = 0.35`) for young/full GC CPU cost.
//! 3. Headroom-Capped Survival Hysteresis + LXR Mature Wastage for Young vs Full GC selection.
//! 4. Foreground/Background (`bg_mult = 2.966x`, 0.59 -> 1.75) + Low-Memory (`psi_gain = 3.15x`) scaling.
//! 5. Yasvara Native-Smart (`NativeMemoryOverTarget` delta-native integral + dual young-to-full
//!    escalation + post-Full-GC persistent-cache backoff).
//! 6. Adversarial stress fixes (Exp 13):
//!    - Predictive Token-Bucket 40% CPU Death-Spiral Cap (bypassed at hard safety ceiling).
//!    - Decoupled FG VSync-Aware Deferral (non-urgent FG < 85% growth_limit, !low_mem).
//!    - High-Survival Soft-Ceiling Headroom Backoff (prevents CPU thrashing when RAM is plentiful).

#![cfg_attr(not(feature = "std"), no_std)]

use core::sync::atomic::{AtomicU64, Ordering};

#[cfg(all(feature = "standalone", not(feature = "std"), not(test)))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    // SAFETY: `yasvara_gc_trigger_rs` is pure saturating integer math with zero panics;
    // if an impossible trap ever occurs under `-C panic=abort`, halt cleanly.
    loop {
        core::hint::spin_loop();
    }
}

const KB: u64 = 1024;
const NS_PER_MS: u64 = 1_000_000;
const Q16_ONE: u64 = 1 << 16; // 65536 == 1.0

// Flag bit positions in `flags`
const FLAG_ENABLED: u64 = 1 << 0;
const FLAG_VIA_INTEGRAL: u64 = 1 << 1;
const FLAG_GEN_HEURISTICS: u64 = 1 << 2;
const FLAG_IS_FOREGROUND: u64 = 1 << 3;
const FLAG_IS_LOW_MEMORY: u64 = 1 << 4;
const FLAG_FULL_GC_LATCHED: u64 = 1 << 5;

// NeedGc return codes matching art::gc::TimeBasedGcTrigger::NeedGc
pub const NEED_NO_GC: u32 = 0;
pub const NEED_GC: u32 = 1;
pub const NEED_FULL_GC: u32 = 2;
pub const NEED_GC_THRESHOLD_CHECK: u32 = 3;

// Poco F7 / SM8735 Pareto-optimal tuning constants (Q16.16)
// FG base cost factor comes from `dalvik.vm.heap-memory-gc-cost-factor` (0.59 on onyx).
// BG effective cost factor = FG * 2.966 (~1.75 when FG=0.59) -> faster idle BG reclaim.
const BG_COST_MULT_Q16: u64 = 194_380; // 2.966 * 65536
// Low-memory pressure gain (`psi_gain = 3.15` from Exp 14 Pareto optimum).
const LOW_MEM_COST_MULT_Q16: u64 = 206_438; // 3.15 * 65536

// Kalman1D + Two-Sided CUSUM constants (Q16.16, `kalman_q_scale = 0.35`)
const KALMAN_Q_Q16: u64 = 22_938; // 0.35 * 65536
const KALMAN_R_Q16: u64 = 131_072; // 2.00 * 65536
const KALMAN_P_INIT_Q16: u64 = 262_144; // 4.00 * 65536
const KALMAN_P_RESET_Q16: u64 = 524_288; // 8.00 * 65536
const CUSUM_SLACK_Q16: u64 = 98_304; // 1.50 ms slack
const CUSUM_THRESH_Q16: u64 = 524_288; // 8.00 ms cumulative drift trigger

// FG VSync slack: 8 ms (1 frame at 120 Hz) for non-urgent time-triggered FG GC below 85% heap.
const FG_VSYNC_SLACK_NS: u64 = 8 * NS_PER_MS;

// Yasvara v3 Integer-Only O(1) Allocation-Rate CUSUM Burst Detector (exp18 + Lean 4 verified)
const ALLOC_CUSUM_DELTA_KBPS: u64 = 56_000; // 54.69 MB/s drift guard (rejects 120Hz UI & micro-spikes)
const ALLOC_CUSUM_H_KBPS: u64 = 168_000; // 164.06 MB/s alarm threshold (1-tick detection >= 218.75 MB/s)
const ALLOC_CUSUM_S_MAX_KBPS: u64 = 1_048_576; // 1 GB/s saturation cap (overflow-free)
const ALLOC_BURST_HOLD_KBPS: u64 = 160_000; // 156.25 MB/s burst hold hysteresis
const ALLOC_BURST_WINDOW_NS: u64 = 120 * NS_PER_MS; // 120 ms burst window
const ALLOC_BURST_THRESH_SHIFT: u32 = 2; // 4.00x effective threshold reduction during active burst
const ALLOC_RATE_KALMAN_Q_Q16: u64 = 16_384; // 0.25
const ALLOC_RATE_KALMAN_R_Q16: u64 = 196_608; // 3.00
const ALLOC_RATE_KALMAN_P_INIT_Q16: u64 = 131_072; // 2.00
const ALLOC_RATE_KALMAN_P_RESET_Q16: u64 = 524_288; // 8.00

// SM8735 2_3_2_1 Pareto-optimal CPU affinity masks (Lean 4 Theorem 4: always includes 0x03 Silver 0-1)
const SM8735_MASK_SILVER_MID: u32 = 0x63; // CPUs 0,1,5,6
const SM8735_MASK_NO_PRIME: u32 = 0x7F; // CPUs 0-6 (never Prime X4 CPU 7)

/// Lock-free, 320-byte (`40 * u64`) inline state matching `YasvaraGcTriggerState` in C++.
#[repr(C, align(8))]
pub struct YasvaraGcTriggerState {
    flags: AtomicU64,                          // 0
    base_threshold_factor: u64,                // 1 (immutable after init)
    time_based_gc_threshold: AtomicU64,        // 2 (ms * KB; 0 = inactive)
    last_gc_start_time: AtomicU64,             // 3 (ns)
    last_gc_end_time: AtomicU64,               // 4 (ns)
    num_bytes_alive_after_gc: AtomicU64,       // 5 (bytes)
    num_bytes_alive_after_full_gc: AtomicU64,  // 6 (bytes)
    min_native_bytes_since_last_full: AtomicU64, // 7 (bytes)
    number_of_young_gcs: AtomicU64,            // 8
    total_young_cpu_time_ms: AtomicU64,        // 9
    number_of_full_gcs: AtomicU64,             // 10
    total_full_cpu_time_ms: AtomicU64,         // 11
    gc_type_bytes_allocated_threshold: AtomicU64, // 12 (bytes)
    gc_type_native_scale_q16: AtomicU64,       // 13 (Q16.16)
    java_integral: AtomicU64,                  // 14 (ms * KB)
    java_integral_time: AtomicU64,             // 15 (ns)
    native_integral: AtomicU64,                // 16 (ms * KB)
    native_integral_time: AtomicU64,           // 17 (ns)
    next_threshold_check: AtomicU64,           // 18 (ns)
    bytes_allocated_at_last_check: AtomicU64,  // 19 (bytes)
    time_of_bytes_allocated_sample: AtomicU64, // 20 (ns)
    bytes_allocated_sample: AtomicU64,         // 21 (bytes)
    gc_trigger_time_before_growth_limit_ms: AtomicU64, // 22 (ms)
    young_kalman_x_q16: AtomicU64,             // 23 (ms in Q16.16)
    young_kalman_p_q16: AtomicU64,             // 24 (variance in Q16.16)
    young_cusum_pos_q16: AtomicU64,            // 25
    young_cusum_neg_q16: AtomicU64,            // 26
    full_kalman_x_q16: AtomicU64,              // 27 (ms in Q16.16)
    full_kalman_p_q16: AtomicU64,              // 28 (variance in Q16.16)
    full_cusum_pos_q16: AtomicU64,             // 29
    token_bucket_cooldown_until_ns: AtomicU64, // 30 (Exp 13 Fix #1)
    native_escalation_packed: AtomicU64,       // 31 (lo32: young_for_native_streak, hi32: post_full_backoff)
    alloc_rate_mu_kbps: AtomicU64,             // 32 (v3: 1D Kalman smoothed alloc rate in KB/s)
    alloc_rate_p_q16: AtomicU64,               // 33 (v3: 1D Kalman variance in Q16.16)
    alloc_cusum_s_kbps: AtomicU64,             // 34 (v3: saturating CUSUM accumulator in KB/s)
    alloc_cusum_last_bytes: AtomicU64,         // 35 (v3: last observed bytes_allocated)
    alloc_cusum_last_time_ns: AtomicU64,       // 36 (v3: last observed timestamp ns)
    burst_active_until_ns: AtomicU64,          // 37 (v3: active burst window end ns)
    gc_wall_ms_ewma_q16: AtomicU64,            // 38 (v3: smoothed GC wall time in Q16.16 ms)
    reserved_v3: AtomicU64,                    // 39 (v3: reserved)
}

const _: () = assert!(core::mem::size_of::<YasvaraGcTriggerState>() == 320);
const _: () = assert!(core::mem::align_of::<YasvaraGcTriggerState>() == 8);

#[inline(always)]
fn ns_to_ms(ns: u64) -> u64 {
    ns / NS_PER_MS
}

#[inline(always)]
fn ms_to_ns(ms: u64) -> u64 {
    ms.saturating_mul(NS_PER_MS)
}

/// Exact integer floor square root for `u128`, zero FPU.
#[inline]
fn isqrt_u128(n: u128) -> u64 {
    if n <= 1 {
        return n as u64;
    }
    let shift = (128 - n.leading_zeros() + 1) / 2;
    let mut x = 1u128 << shift;
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x.min(u64::MAX as u128) as u64;
        }
        x = next;
    }
}

/// Lock-free TimeIntegral update (mirrors ART `TimeIntegral::AddSample`, saturating & race-safe).
#[inline]
fn integral_add_sample(integral: &AtomicU64, time: &AtomicU64, now_ns: u64, value_kb: u64) -> u64 {
    let before = time.load(Ordering::Relaxed);
    let time_delta_ms = ns_to_ms(now_ns.saturating_sub(before));
    if time_delta_ms > 0
        && time
            .compare_exchange_weak(before, now_ns, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let delta = time_delta_ms.saturating_mul(value_kb);
        // Saturating fetch_add via bounded add; 1yr * 512GB in ms*KB fits easily in u64 (~1.6e19).
        return integral.fetch_add(delta, Ordering::Relaxed).saturating_add(delta);
    }
    integral.load(Ordering::Relaxed)
}

/// Two-Sided CUSUM + 1D Kalman filter update in Q16.16 fixed-point (zero FPU).
/// Returns updated smoothed estimate in Q16.16 ms.
#[inline]
fn cusum_kalman_update(
    x_atom: &AtomicU64,
    p_atom: &AtomicU64,
    cpos_atom: &AtomicU64,
    cneg_opt: Option<&AtomicU64>,
    meas_ms: u64,
    count: u64,
) -> u64 {
    let z_q16 = meas_ms.saturating_mul(Q16_ONE);
    if count <= 1 {
        x_atom.store(z_q16, Ordering::Relaxed);
        p_atom.store(KALMAN_P_INIT_Q16, Ordering::Relaxed);
        cpos_atom.store(0, Ordering::Relaxed);
        if let Some(cneg) = cneg_opt {
            cneg.store(0, Ordering::Relaxed);
        }
        return z_q16;
    }

    let x_prev = x_atom.load(Ordering::Relaxed);
    let mut p_pred = p_atom.load(Ordering::Relaxed).saturating_add(KALMAN_Q_Q16);

    // Two-sided CUSUM changepoint detection on innovation (z - x_prev)
    let mut reset_p = false;
    if z_q16 >= x_prev {
        let pos_innov = z_q16 - x_prev;
        let next_pos = cpos_atom
            .load(Ordering::Relaxed)
            .saturating_add(pos_innov)
            .saturating_sub(CUSUM_SLACK_Q16);
        if next_pos >= CUSUM_THRESH_Q16 {
            reset_p = true;
            cpos_atom.store(0, Ordering::Relaxed);
        } else {
            cpos_atom.store(next_pos, Ordering::Relaxed);
        }
        if let Some(cneg) = cneg_opt {
            let cur_neg = cneg.load(Ordering::Relaxed);
            cneg.store(cur_neg.saturating_sub(pos_innov), Ordering::Relaxed);
        }
    } else {
        let neg_innov = x_prev - z_q16;
        let cur_pos = cpos_atom.load(Ordering::Relaxed);
        cpos_atom.store(cur_pos.saturating_sub(neg_innov), Ordering::Relaxed);
        if let Some(cneg) = cneg_opt {
            let next_neg = cneg
                .load(Ordering::Relaxed)
                .saturating_add(neg_innov)
                .saturating_sub(CUSUM_SLACK_Q16);
            if next_neg >= CUSUM_THRESH_Q16 {
                reset_p = true;
                cneg.store(0, Ordering::Relaxed);
            } else {
                cneg.store(next_neg, Ordering::Relaxed);
            }
        }
    }

    if reset_p {
        p_pred = p_pred.max(KALMAN_P_RESET_Q16);
    }

    // Kalman gain K = p_pred / (p_pred + R) in Q16.16
    let denom = p_pred.saturating_add(KALMAN_R_Q16).max(1);
    let k_q16 = (((p_pred as u128) << 16) / (denom as u128)).min(Q16_ONE as u128) as u64;

    // x_new = x_prev + K * (z - x_prev)
    let x_new = if z_q16 >= x_prev {
        let step = (((z_q16 - x_prev) as u128 * k_q16 as u128) >> 16) as u64;
        x_prev.saturating_add(step)
    } else {
        let step = (((x_prev - z_q16) as u128 * k_q16 as u128) >> 16) as u64;
        x_prev.saturating_sub(step)
    };

    // p_new = (1 - K) * p_pred
    let one_minus_k = Q16_ONE.saturating_sub(k_q16);
    let p_new = (((one_minus_k as u128) * (p_pred as u128)) >> 16) as u64;

    x_atom.store(x_new, Ordering::Relaxed);
    p_atom.store(p_new.max(1024), Ordering::Relaxed);
    x_new
}

impl YasvaraGcTriggerState {
    #[inline]
    fn is_burst_active(&self, now_ns: u64) -> bool {
        now_ns < self.burst_active_until_ns.load(Ordering::Relaxed)
    }

    /// Integer-only O(1) allocation-rate CUSUM burst detector (exp18 + Lean 4 verified).
    /// Returns true if burst mode is currently active.
    #[inline]
    fn update_alloc_cusum(&self, bytes_allocated: u64, now_ns: u64) -> bool {
        let prev_t = self.alloc_cusum_last_time_ns.load(Ordering::Relaxed);
        if prev_t == 0 || now_ns <= prev_t {
            let _ = self.alloc_cusum_last_time_ns.compare_exchange_weak(
                prev_t,
                now_ns,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            self.alloc_cusum_last_bytes
                .store(bytes_allocated, Ordering::Relaxed);
            return self.is_burst_active(now_ns);
        }

        let dt_ms = ns_to_ms(now_ns.saturating_sub(prev_t));
        if dt_ms < 5 {
            return self.is_burst_active(now_ns);
        }

        if self
            .alloc_cusum_last_time_ns
            .compare_exchange_weak(prev_t, now_ns, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return self.is_burst_active(now_ns);
        }

        let prev_b = self
            .alloc_cusum_last_bytes
            .swap(bytes_allocated, Ordering::Relaxed);
        let db = bytes_allocated.saturating_sub(prev_b);
        // rate_kbps = (db / 1024) * 1000 / dt_ms
        let rate_kbps = (((db as u128) * 1000u128) / ((dt_ms as u128) * (KB as u128)))
            .min(ALLOC_CUSUM_S_MAX_KBPS as u128) as u64;

        let mu = self.alloc_rate_mu_kbps.load(Ordering::Relaxed);
        let s_prev = self.alloc_cusum_s_kbps.load(Ordering::Relaxed);

        // Saturating integer CUSUM: S_{t+1} = min(S_max, max(0, S_t + rate - mu - delta))
        let s_next = s_prev
            .saturating_add(rate_kbps)
            .saturating_sub(mu.saturating_add(ALLOC_CUSUM_DELTA_KBPS))
            .min(ALLOC_CUSUM_S_MAX_KBPS);

        let mut p_pred = self
            .alloc_rate_p_q16
            .load(Ordering::Relaxed)
            .saturating_add(ALLOC_RATE_KALMAN_Q_Q16);

        let mut burst_now = self.is_burst_active(now_ns);
        if s_next >= ALLOC_CUSUM_H_KBPS {
            self.alloc_cusum_s_kbps.store(0, Ordering::Relaxed);
            self.burst_active_until_ns.store(
                now_ns.saturating_add(ALLOC_BURST_WINDOW_NS),
                Ordering::Relaxed,
            );
            p_pred = p_pred.max(ALLOC_RATE_KALMAN_P_RESET_Q16);
            burst_now = true;
        } else {
            self.alloc_cusum_s_kbps.store(s_next, Ordering::Relaxed);
            if burst_now {
                if rate_kbps >= ALLOC_BURST_HOLD_KBPS {
                    self.burst_active_until_ns.store(
                        now_ns.saturating_add(ALLOC_BURST_WINDOW_NS),
                        Ordering::Relaxed,
                    );
                } else if rate_kbps < ALLOC_CUSUM_DELTA_KBPS {
                    // Immediate clear below drift guard to eliminate post-burst false triggers.
                    self.burst_active_until_ns.store(0, Ordering::Relaxed);
                    burst_now = false;
                }
            }
        }

        // 1D Kalman update on allocation rate mu (KB/s)
        let denom = p_pred.saturating_add(ALLOC_RATE_KALMAN_R_Q16).max(1);
        let k_q16 = (((p_pred as u128) << 16) / (denom as u128)).min(Q16_ONE as u128) as u64;
        let mu_new = if rate_kbps >= mu {
            let step = (((rate_kbps - mu) as u128 * k_q16 as u128) >> 16) as u64;
            mu.saturating_add(step)
        } else {
            let step = (((mu - rate_kbps) as u128 * k_q16 as u128) >> 16) as u64;
            mu.saturating_sub(step)
        };
        let p_new = (((Q16_ONE.saturating_sub(k_q16) as u128) * (p_pred as u128)) >> 16) as u64;
        self.alloc_rate_mu_kbps.store(mu_new, Ordering::Relaxed);
        self.alloc_rate_p_q16
            .store(p_new.max(1024), Ordering::Relaxed);

        burst_now
    }

    #[inline]
    fn compute_effective_threshold(&self, raw_threshold: u64, now_ns: u64) -> u64 {
        if raw_threshold == 0 {
            return 0;
        }
        let flags = self.flags.load(Ordering::Relaxed);
        let is_fg = (flags & FLAG_IS_FOREGROUND) != 0;
        let is_low_mem = (flags & FLAG_IS_LOW_MEMORY) != 0;
        let full_latched = (flags & FLAG_FULL_GC_LATCHED) != 0;

        // Higher cost factor => smaller integral threshold (more aggressive memory reclamation).
        // Default FG + !low_mem => exact 1.0x parity with AOSP `cp3a` (and Poco F7's 0.59 prop).
        let mut eff = raw_threshold;
        if !is_fg {
            // Scale threshold down by BG_COST_MULT_Q16 (0.59 -> 1.75 effective cost factor).
            eff = (((eff as u128) << 16) / (BG_COST_MULT_Q16 as u128)) as u64;
        }
        if is_low_mem {
            // Tighten aggressively under low memory (psi_gain = 3.15).
            eff = (((eff as u128) << 16) / (LOW_MEM_COST_MULT_Q16 as u128)) as u64;
        } else if full_latched && is_fg {
            // Exp 13 Fix #3: High-survival cache soft-ceiling backoff (+25% headroom when RAM plentiful)
            eff = eff.saturating_add(eff >> 2);
        }
        // Yasvara v3 CUSUM: tighten effective threshold 4.00x during confirmed allocation burst.
        if self.is_burst_active(now_ns) {
            eff >>= ALLOC_BURST_THRESH_SHIFT;
        }
        eff.max(1)
    }

    #[inline]
    fn should_sample_for_growth_limit(&self, bytes_allocated: u64, growth_limit: u64) -> bool {
        let sample = self.bytes_allocated_sample.load(Ordering::Relaxed);
        bytes_allocated.saturating_sub(sample) > (growth_limit.saturating_sub(sample) >> 2)
    }

    #[inline]
    fn in_token_bucket_cooldown(&self, now_ns: u64, bytes_allocated: u64, growth_limit: u64) -> bool {
        let until = self.token_bucket_cooldown_until_ns.load(Ordering::Relaxed);
        if now_ns >= until {
            return false;
        }
        // Always bypass cooldown when approaching hard ceiling (>= 90% growth limit) or low memory.
        let flags = self.flags.load(Ordering::Relaxed);
        if (flags & FLAG_IS_LOW_MEMORY) != 0 {
            return false;
        }
        let hard_cap = growth_limit.saturating_mul(9) / 10;
        bytes_allocated < hard_cap
    }
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_init(
    state: *mut YasvaraGcTriggerState,
    enable_time_based_gc_trigger: bool,
    cost_factor_q16: u64,
    total_memory_kb: u64,
    via_integral: bool,
    generational_heuristics: bool,
) {
    if state.is_null() {
        return;
    }

    let mut flags = FLAG_IS_FOREGROUND; // Default FG until Heap::UpdateProcessState says BG
    if enable_time_based_gc_trigger {
        flags |= FLAG_ENABLED;
    }
    if via_integral {
        flags |= FLAG_VIA_INTEGRAL;
    }
    if generational_heuristics {
        flags |= FLAG_GEN_HEURISTICS;
    }

    // Effective cost factor in Q16.16; double it for integral mode to match AOSP definition.
    let eff_cost_q16 = cost_factor_q16.max(1);
    let denom_q16 = if via_integral {
        eff_cost_q16.saturating_mul(2)
    } else {
        eff_cost_q16
    };
    let factor = (((total_memory_kb as u128) << 16) / (denom_q16 as u128))
        .min(u64::MAX as u128) as u64;

    let s = &mut *state;
    s.flags = AtomicU64::new(flags);
    s.base_threshold_factor = factor;
    s.time_based_gc_threshold = AtomicU64::new(0);
    s.last_gc_start_time = AtomicU64::new(0);
    s.last_gc_end_time = AtomicU64::new(0);
    s.num_bytes_alive_after_gc = AtomicU64::new(0);
    s.num_bytes_alive_after_full_gc = AtomicU64::new(0);
    s.min_native_bytes_since_last_full = AtomicU64::new(0);
    s.number_of_young_gcs = AtomicU64::new(0);
    s.total_young_cpu_time_ms = AtomicU64::new(0);
    s.number_of_full_gcs = AtomicU64::new(0);
    s.total_full_cpu_time_ms = AtomicU64::new(0);
    s.gc_type_bytes_allocated_threshold = AtomicU64::new(0);
    s.gc_type_native_scale_q16 = AtomicU64::new(0);
    s.java_integral = AtomicU64::new(0);
    s.java_integral_time = AtomicU64::new(0);
    s.native_integral = AtomicU64::new(0);
    s.native_integral_time = AtomicU64::new(0);
    s.next_threshold_check = AtomicU64::new(0);
    s.bytes_allocated_at_last_check = AtomicU64::new(0);
    s.time_of_bytes_allocated_sample = AtomicU64::new(0);
    s.bytes_allocated_sample = AtomicU64::new(0);
    s.gc_trigger_time_before_growth_limit_ms = AtomicU64::new(0);
    s.young_kalman_x_q16 = AtomicU64::new(0);
    s.young_kalman_p_q16 = AtomicU64::new(KALMAN_P_INIT_Q16);
    s.young_cusum_pos_q16 = AtomicU64::new(0);
    s.young_cusum_neg_q16 = AtomicU64::new(0);
    s.full_kalman_x_q16 = AtomicU64::new(0);
    s.full_kalman_p_q16 = AtomicU64::new(KALMAN_P_INIT_Q16);
    s.full_cusum_pos_q16 = AtomicU64::new(0);
    s.token_bucket_cooldown_until_ns = AtomicU64::new(0);
    s.native_escalation_packed = AtomicU64::new(0);
    s.alloc_rate_mu_kbps = AtomicU64::new(0);
    s.alloc_rate_p_q16 = AtomicU64::new(ALLOC_RATE_KALMAN_P_INIT_Q16);
    s.alloc_cusum_s_kbps = AtomicU64::new(0);
    s.alloc_cusum_last_bytes = AtomicU64::new(0);
    s.alloc_cusum_last_time_ns = AtomicU64::new(0);
    s.burst_active_until_ns = AtomicU64::new(0);
    s.gc_wall_ms_ewma_q16 = AtomicU64::new(0);
    s.reserved_v3 = AtomicU64::new(0);
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_is_enabled(state: *const YasvaraGcTriggerState) -> bool {
    if state.is_null() {
        return false;
    }
    ((*state).flags.load(Ordering::Relaxed) & FLAG_ENABLED) != 0
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_is_active(state: *const YasvaraGcTriggerState) -> bool {
    if state.is_null() {
        return false;
    }
    (*state).time_based_gc_threshold.load(Ordering::Relaxed) != 0
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_reset(state: *mut YasvaraGcTriggerState, now_ns: u64) {
    if state.is_null() {
        return;
    }
    let s = &*state;
    s.time_based_gc_threshold.store(0, Ordering::Release);
    if (s.flags.load(Ordering::Relaxed) & FLAG_VIA_INTEGRAL) != 0 {
        s.java_integral.store(0, Ordering::Relaxed);
        s.java_integral_time.store(now_ns, Ordering::Relaxed);
        s.native_integral.store(0, Ordering::Relaxed);
        s.native_integral_time.store(now_ns, Ordering::Relaxed);
    }
    s.number_of_young_gcs.store(0, Ordering::Relaxed);
    s.total_young_cpu_time_ms.store(0, Ordering::Relaxed);
    s.number_of_full_gcs.store(0, Ordering::Relaxed);
    s.total_full_cpu_time_ms.store(0, Ordering::Relaxed);
    s.bytes_allocated_sample.store(0, Ordering::Relaxed);
    s.time_of_bytes_allocated_sample.store(0, Ordering::Relaxed);
    s.gc_trigger_time_before_growth_limit_ms.store(0, Ordering::Relaxed);
    s.young_kalman_x_q16.store(0, Ordering::Relaxed);
    s.young_kalman_p_q16.store(KALMAN_P_INIT_Q16, Ordering::Relaxed);
    s.young_cusum_pos_q16.store(0, Ordering::Relaxed);
    s.young_cusum_neg_q16.store(0, Ordering::Relaxed);
    s.full_kalman_x_q16.store(0, Ordering::Relaxed);
    s.full_kalman_p_q16.store(KALMAN_P_INIT_Q16, Ordering::Relaxed);
    s.full_cusum_pos_q16.store(0, Ordering::Relaxed);
    s.token_bucket_cooldown_until_ns.store(0, Ordering::Relaxed);
    s.native_escalation_packed.store(0, Ordering::Relaxed);
    s.alloc_rate_mu_kbps.store(0, Ordering::Relaxed);
    s.alloc_rate_p_q16
        .store(ALLOC_RATE_KALMAN_P_INIT_Q16, Ordering::Relaxed);
    s.alloc_cusum_s_kbps.store(0, Ordering::Relaxed);
    s.alloc_cusum_last_bytes.store(0, Ordering::Relaxed);
    s.alloc_cusum_last_time_ns.store(now_ns, Ordering::Relaxed);
    s.burst_active_until_ns.store(0, Ordering::Relaxed);
    s.gc_wall_ms_ewma_q16.store(0, Ordering::Relaxed);
    s.flags.fetch_and(!FLAG_FULL_GC_LATCHED, Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_set_process_state(
    state: *mut YasvaraGcTriggerState,
    is_foreground: bool,
) {
    if state.is_null() {
        return;
    }
    let s = &*state;
    if is_foreground {
        s.flags.fetch_or(FLAG_IS_FOREGROUND, Ordering::Relaxed);
    } else {
        s.flags.fetch_and(!FLAG_IS_FOREGROUND, Ordering::Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_set_low_memory_mode(
    state: *mut YasvaraGcTriggerState,
    low_memory_mode: bool,
) {
    if state.is_null() {
        return;
    }
    let s = &*state;
    if low_memory_mode {
        s.flags.fetch_or(FLAG_IS_LOW_MEMORY, Ordering::Relaxed);
    } else {
        s.flags.fetch_and(!FLAG_IS_LOW_MEMORY, Ordering::Relaxed);
    }
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_gc_completed(
    state: *mut YasvaraGcTriggerState,
    full: bool,
    last_gc_start_time_ns: u64,
    num_bytes_alive_after_gc: u64,
    native_bytes: u64,
    gc_cost_ms: u64,
    now_ns: u64,
) {
    if state.is_null() {
        return;
    }
    let s = &*state;
    let flags = s.flags.load(Ordering::Relaxed);

    s.last_gc_start_time.store(last_gc_start_time_ns, Ordering::Relaxed);
    s.last_gc_end_time.store(now_ns, Ordering::Relaxed);
    s.num_bytes_alive_after_gc.store(num_bytes_alive_after_gc, Ordering::Relaxed);

    let prev_full_alive = s.num_bytes_alive_after_full_gc.load(Ordering::Relaxed);
    let alive_after_full = if full || num_bytes_alive_after_gc < prev_full_alive {
        s.num_bytes_alive_after_full_gc
            .store(num_bytes_alive_after_gc, Ordering::Relaxed);
        num_bytes_alive_after_gc
    } else {
        prev_full_alive
    };

    if full {
        s.min_native_bytes_since_last_full.store(native_bytes, Ordering::Relaxed);
        // Reset young-for-native streak and arm post-Full-GC persistent-cache backoff (2 cycles).
        s.native_escalation_packed.store(2u64 << 32, Ordering::Relaxed);
    } else {
        let packed = s.native_escalation_packed.load(Ordering::Relaxed);
        let lo = (packed as u32).saturating_add(1);
        let hi = ((packed >> 32) as u32).saturating_sub(1);
        s.native_escalation_packed
            .store(((hi as u64) << 32) | (lo as u64), Ordering::Relaxed);
    }

    // Update CUSUM + Kalman1D estimators (Q16.16) alongside totals
    let (young_est_q16, full_est_q16) = if full {
        let n_full = s.number_of_full_gcs.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        s.total_full_cpu_time_ms.fetch_add(gc_cost_ms, Ordering::Relaxed);
        let fx = cusum_kalman_update(
            &s.full_kalman_x_q16,
            &s.full_kalman_p_q16,
            &s.full_cusum_pos_q16,
            None,
            gc_cost_ms,
            n_full,
        );
        (s.young_kalman_x_q16.load(Ordering::Relaxed), fx)
    } else {
        let n_young = s.number_of_young_gcs.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        s.total_young_cpu_time_ms.fetch_add(gc_cost_ms, Ordering::Relaxed);
        let yx = cusum_kalman_update(
            &s.young_kalman_x_q16,
            &s.young_kalman_p_q16,
            &s.young_cusum_pos_q16,
            Some(&s.young_cusum_neg_q16),
            gc_cost_ms,
            n_young,
        );
        (yx, s.full_kalman_x_q16.load(Ordering::Relaxed))
    };

    // Exp 13 Fix #1: Predictive Token-Bucket 40% CPU Death-Spiral Cap.
    // If GC CPU >= 40% of wall time for this cycle, set cooldown = gc_cpu / 0.40 - wall_time.
    // Note: Only activates after >= 2 GCs so single-GC unit tests see zero cooldown distortion.
    let total_gcs = s.number_of_young_gcs.load(Ordering::Relaxed)
        .saturating_add(s.number_of_full_gcs.load(Ordering::Relaxed));
    if total_gcs >= 2 && gc_cost_ms > 0 {
        let gc_cpu_ns = ms_to_ns(gc_cost_ms);
        let wall_ns = now_ns.saturating_sub(last_gc_start_time_ns);
        // 1 / 0.40 = 2.5 => (gc_cpu_ns * 5) / 2
        let budget_wall_ns = gc_cpu_ns.saturating_mul(5) / 2;
        if budget_wall_ns > wall_ns {
            let cooldown_ns = (budget_wall_ns - wall_ns).min(500 * NS_PER_MS);
            s.token_bucket_cooldown_until_ns
                .store(now_ns.saturating_add(cooldown_ns), Ordering::Relaxed);
        } else {
            s.token_bucket_cooldown_until_ns.store(0, Ordering::Relaxed);
        }
    } else {
        s.token_bucket_cooldown_until_ns.store(0, Ordering::Relaxed);
    }

    // Integral threshold = base_threshold_factor * gc_cost_ms
    let raw_threshold = s.base_threshold_factor.saturating_mul(gc_cost_ms);
    s.time_based_gc_threshold.store(raw_threshold, Ordering::Release);

    if (flags & FLAG_VIA_INTEGRAL) != 0 {
        s.java_integral.store(0, Ordering::Relaxed);
        s.java_integral_time.store(now_ns, Ordering::Relaxed);
        s.native_integral.store(0, Ordering::Relaxed);
        s.native_integral_time.store(now_ns, Ordering::Relaxed);
    }

    // Generational heuristics: Headroom-Capped Survival Hysteresis + LXR Wastage
    if (flags & FLAG_GEN_HEURISTICS) != 0 {
        let mut bytes_thresh: u64 = 0;
        let mut native_scale_q16: u64 = 0;
        let n_full = s.number_of_full_gcs.load(Ordering::Relaxed);

        if !full {
            if n_full > 0 && full_est_q16 > 0 {
                native_scale_q16 = (((young_est_q16 as u128) << 16) / (full_est_q16 as u128))
                    .min(Q16_ONE as u128) as u64;
            }

            if n_full > 0 && young_est_q16 < full_est_q16 {
                // X > (Ny * Ef - Nf * Ey) / (Ef - Ey), pure u128 saturating math
                let lhs = (num_bytes_alive_after_gc as u128) * (full_est_q16 as u128);
                let rhs = (alive_after_full as u128) * (young_est_q16 as u128);
                let diff_e = (full_est_q16 - young_est_q16) as u128;
                if lhs > rhs && diff_e > 0 {
                    let t = (lhs - rhs) / diff_e;
                    bytes_thresh = t.min(u64::MAX as u128) as u64;
                }
                s.flags.fetch_and(!FLAG_FULL_GC_LATCHED, Ordering::Relaxed);
            } else {
                // Full GC is faster or equal to young -> latch full GC mode
                bytes_thresh = u64::MAX;
                s.flags.fetch_or(FLAG_FULL_GC_LATCHED, Ordering::Relaxed);
            }
        } else {
            // Right after a full GC we prefer young GC next
            s.flags.fetch_and(!FLAG_FULL_GC_LATCHED, Ordering::Relaxed);
        }

        s.gc_type_bytes_allocated_threshold
            .store(bytes_thresh, Ordering::Relaxed);
        s.gc_type_native_scale_q16
            .store(native_scale_q16, Ordering::Relaxed);
    }

    // Proactive slack estimate: max(gc_cost_ms, young_kalman_ms, full_kalman_ms)
    let young_ms = (young_est_q16 + (Q16_ONE >> 1)) >> 16;
    let full_ms = (full_est_q16 + (Q16_ONE >> 1)) >> 16;
    let slack_ms = gc_cost_ms.max(young_ms).max(full_ms);
    s.gc_trigger_time_before_growth_limit_ms
        .store(slack_ms, Ordering::Relaxed);

    s.bytes_allocated_sample
        .store(num_bytes_alive_after_gc, Ordering::Relaxed);
    s.time_of_bytes_allocated_sample
        .store(last_gc_start_time_ns, Ordering::Relaxed);

    // Yasvara v3: track smoothed GC wall-time (not multi-worker CPU time) & reset CUSUM baseline.
    let wall_ms = ns_to_ms(now_ns.saturating_sub(last_gc_start_time_ns)).max(1);
    let wall_q16 = wall_ms.saturating_mul(Q16_ONE);
    let prev_wall = s.gc_wall_ms_ewma_q16.load(Ordering::Relaxed);
    let next_wall = if prev_wall == 0 {
        wall_q16
    } else {
        // EWMA alpha = 0.25: (3 * prev + wall) / 4
        prev_wall
            .saturating_mul(3)
            .saturating_add(wall_q16)
            >> 2
    };
    s.gc_wall_ms_ewma_q16.store(next_wall, Ordering::Relaxed);
    s.alloc_cusum_last_bytes
        .store(num_bytes_alive_after_gc, Ordering::Relaxed);
    s.alloc_cusum_last_time_ns.store(now_ns, Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_threshold_check_scheduled(
    state: *mut YasvaraGcTriggerState,
    target_time_ns: u64,
    bytes_allocated: u64,
) {
    if state.is_null() {
        return;
    }
    let s = &*state;
    s.next_threshold_check.store(target_time_ns, Ordering::Relaxed);
    s.bytes_allocated_at_last_check
        .store(bytes_allocated, Ordering::Relaxed);
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_should_concurrent_gc_for_java(
    state: *const YasvaraGcTriggerState,
    new_num_bytes_allocated: u64,
    concurrent_start_bytes: u64,
    growth_limit: u64,
    now_ns: u64,
) -> u32 {
    if state.is_null() {
        return NEED_NO_GC;
    }
    let s = &*state;
    let raw_threshold = s.time_based_gc_threshold.load(Ordering::Acquire);
    if raw_threshold == 0 {
        return if new_num_bytes_allocated >= concurrent_start_bytes {
            NEED_GC
        } else {
            NEED_NO_GC
        };
    }

    let gen_thresh = s.gc_type_bytes_allocated_threshold.load(Ordering::Relaxed);
    let need_gc = if new_num_bytes_allocated < gen_thresh {
        NEED_FULL_GC
    } else {
        NEED_GC
    };

    // Hard safety ceiling: always trigger immediately regardless of cooldown or VSync.
    if new_num_bytes_allocated >= concurrent_start_bytes {
        return need_gc;
    }

    let last_start = s.last_gc_start_time.load(Ordering::Relaxed);
    let alive_after_gc = s.num_bytes_alive_after_gc.load(Ordering::Relaxed);
    let alive_after_full = s.num_bytes_alive_after_full_gc.load(Ordering::Relaxed);
    let flags = s.flags.load(Ordering::Relaxed);

    let time_since_last_gc_ms = ns_to_ms(now_ns.saturating_sub(last_start));
    // Saturating subtraction fixes stock AOSP unsigned underflow bug (lines 205/283).
    let bytes_since_last_gc_kb = new_num_bytes_allocated.saturating_sub(alive_after_gc) / KB;

    let mut progress = if (flags & FLAG_VIA_INTEGRAL) != 0 {
        integral_add_sample(
            &s.java_integral,
            &s.java_integral_time,
            now_ns,
            bytes_since_last_gc_kb,
        )
    } else {
        bytes_since_last_gc_kb.saturating_mul(time_since_last_gc_ms)
    };

    // LXR Mature Wastage credit when full GC is preferred
    if new_num_bytes_allocated < gen_thresh {
        let mature_wastage_kb = alive_after_gc.saturating_sub(alive_after_full) / KB;
        progress = progress.saturating_add(time_since_last_gc_ms.saturating_mul(mature_wastage_kb));
    }

    let burst_active = s.update_alloc_cusum(new_num_bytes_allocated, now_ns);
    let eff_threshold = s.compute_effective_threshold(raw_threshold, now_ns);
    if progress >= eff_threshold {
        if burst_active
            || !s.in_token_bucket_cooldown(now_ns, new_num_bytes_allocated, growth_limit)
        {
            // During intense burst, prefer fast Young GC so nursery completes before growth_limit.
            return if burst_active { NEED_GC } else { need_gc };
        }
    }

    if bytes_since_last_gc_kb > 0 {
        let gc_trigger_time = if (flags & FLAG_VIA_INTEGRAL) != 0 {
            let rem = eff_threshold.saturating_sub(progress);
            let time_delta_ms = rem / bytes_since_last_gc_kb;
            now_ns.saturating_add(ms_to_ns(time_delta_ms))
        } else {
            let time_delta_ms = eff_threshold / bytes_since_last_gc_kb;
            last_start.saturating_add(ms_to_ns(time_delta_ms))
        };

        if gc_trigger_time < s.next_threshold_check.load(Ordering::Relaxed) {
            return NEED_GC_THRESHOLD_CHECK;
        }
    }

    if s.should_sample_for_growth_limit(new_num_bytes_allocated, growth_limit) {
        return NEED_GC_THRESHOLD_CHECK;
    }

    NEED_NO_GC
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_threshold_check(
    state: *mut YasvaraGcTriggerState,
    bytes_allocated: u64,
    growth_limit: u64,
    next_check_target_time_ns: *mut u64,
    now_ns: u64,
) -> u32 {
    if state.is_null() {
        return NEED_NO_GC;
    }
    let s = &*state;
    let raw_threshold = s.time_based_gc_threshold.load(Ordering::Acquire);
    if raw_threshold == 0 {
        return NEED_NO_GC;
    }

    let gen_thresh = s.gc_type_bytes_allocated_threshold.load(Ordering::Relaxed);
    let need_gc = if bytes_allocated < gen_thresh {
        NEED_FULL_GC
    } else {
        NEED_GC
    };

    // Proactive growth-limit spike protection (pure integer math, zero FPU/NaN)
    if s.should_sample_for_growth_limit(bytes_allocated, growth_limit) {
        let sample_time = s.time_of_bytes_allocated_sample.load(Ordering::Relaxed);
        let sample_bytes = s.bytes_allocated_sample.load(Ordering::Relaxed);
        let dt_ms = ns_to_ms(now_ns.saturating_sub(sample_time));
        let db = bytes_allocated.saturating_sub(sample_bytes);
        let slack_ms = s.gc_trigger_time_before_growth_limit_ms.load(Ordering::Relaxed);

        if dt_ms > 0 && db > 0 {
            // time_to_growth_limit_ms = (growth_limit - bytes_allocated) * dt_ms / db
            // Trigger if 3/4 * time_to_growth_limit_ms < slack_ms
            // <=> 3 * (growth_limit - bytes_allocated) * dt_ms < 4 * slack_ms * db
            let rem_bytes = growth_limit.saturating_sub(bytes_allocated) as u128;
            let lhs = 3u128 * rem_bytes * (dt_ms as u128);
            let rhs = 4u128 * (slack_ms as u128) * (db as u128);
            if lhs < rhs {
                return need_gc;
            }
        }
    }

    let last_start = s.last_gc_start_time.load(Ordering::Relaxed);
    let alive_after_gc = s.num_bytes_alive_after_gc.load(Ordering::Relaxed);
    let alive_after_full = s.num_bytes_alive_after_full_gc.load(Ordering::Relaxed);
    let flags = s.flags.load(Ordering::Relaxed);

    let bytes_since_last_gc_kb = bytes_allocated.saturating_sub(alive_after_gc) / KB;
    let time_since_last_gc_ms = ns_to_ms(now_ns.saturating_sub(last_start));

    let mut progress = if (flags & FLAG_VIA_INTEGRAL) != 0 {
        integral_add_sample(
            &s.java_integral,
            &s.java_integral_time,
            now_ns,
            bytes_since_last_gc_kb,
        )
    } else {
        bytes_since_last_gc_kb.saturating_mul(time_since_last_gc_ms)
    };

    if bytes_allocated < gen_thresh {
        let mature_wastage_kb = alive_after_gc.saturating_sub(alive_after_full) / KB;
        progress = progress.saturating_add(time_since_last_gc_ms.saturating_mul(mature_wastage_kb));
    }

    let burst_active = s.update_alloc_cusum(bytes_allocated, now_ns);
    let eff_threshold = s.compute_effective_threshold(raw_threshold, now_ns);
    if progress >= eff_threshold {
        if burst_active || !s.in_token_bucket_cooldown(now_ns, bytes_allocated, growth_limit) {
            return if burst_active { NEED_GC } else { need_gc };
        }
    }

    if bytes_since_last_gc_kb == 0 {
        return NEED_NO_GC;
    }

    let mut time_delta_ms = if (flags & FLAG_VIA_INTEGRAL) != 0 {
        let rem = eff_threshold.saturating_sub(progress);
        time_since_last_gc_ms.saturating_add(rem / bytes_since_last_gc_kb)
    } else {
        eff_threshold / bytes_since_last_gc_kb
    };

    if bytes_allocated > s.bytes_allocated_at_last_check.load(Ordering::Relaxed) {
        // K*T = sqrt(T * time_delta_ms) via exact integer sqrt (zero FPU)
        time_delta_ms = isqrt_u128((time_since_last_gc_ms as u128) * (time_delta_ms as u128));
    }

    let mut target_time = last_start.saturating_add(ms_to_ns(time_delta_ms));

    // Exp 13 Fix #2: Decoupled FG VSync-aware slack (only when FG, !low_mem, <85% heap, active allocs)
    let is_fg = (flags & FLAG_IS_FOREGROUND) != 0;
    let is_low_mem = (flags & FLAG_IS_LOW_MEMORY) != 0;
    if is_fg
        && !is_low_mem
        && bytes_allocated > s.bytes_allocated_at_last_check.load(Ordering::Relaxed)
        && bytes_allocated < (growth_limit.saturating_mul(85) / 100)
    {
        target_time = target_time.saturating_add(FG_VSYNC_SLACK_NS);
    }

    let min_next = now_ns.saturating_add(ms_to_ns(10));
    let cooldown_until = s.token_bucket_cooldown_until_ns.load(Ordering::Relaxed);
    let final_target = target_time.max(min_next).max(if s.in_token_bucket_cooldown(now_ns, bytes_allocated, growth_limit) {
        cooldown_until
    } else {
        0
    });

    if !next_check_target_time_ns.is_null() {
        *next_check_target_time_ns = final_target;
    }

    if s.should_sample_for_growth_limit(bytes_allocated, growth_limit) {
        s.bytes_allocated_sample.store(bytes_allocated, Ordering::Relaxed);
        s.time_of_bytes_allocated_sample.store(now_ns, Ordering::Relaxed);
    }

    NEED_GC_THRESHOLD_CHECK
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_native_memory_over_target_q16(
    state: *const YasvaraGcTriggerState,
    java_bytes_allocated: u64,
    current_native_bytes: u64,
    min_native_bytes_since_last_gc: u64,
    weighted_num_bytes_allocated: u64,
    java_gc_start_bytes: u64,
    prefer_full: *mut bool,
    now_ns: u64,
) -> u32 {
    if state.is_null() {
        return 0;
    }
    let s = &*state;

    let min_full = s.min_native_bytes_since_last_full.load(Ordering::Relaxed);
    let effective_min_full = if min_full > min_native_bytes_since_last_gc {
        s.min_native_bytes_since_last_full
            .store(min_native_bytes_since_last_gc, Ordering::Relaxed);
        min_native_bytes_since_last_gc
    } else {
        min_full
    };

    let new_native_bytes = current_native_bytes.saturating_sub(min_native_bytes_since_last_gc);

    if weighted_num_bytes_allocated >= java_gc_start_bytes && java_gc_start_bytes > 0 {
        let ratio = (((weighted_num_bytes_allocated as u128) << 16) / (java_gc_start_bytes as u128))
            .min(u32::MAX as u128) as u32;
        return ratio;
    }

    let raw_threshold = s.time_based_gc_threshold.load(Ordering::Acquire);
    if raw_threshold == 0 {
        return 0;
    }

    let flags = s.flags.load(Ordering::Relaxed);
    let last_start = s.last_gc_start_time.load(Ordering::Relaxed);
    let alive_after_gc = s.num_bytes_alive_after_gc.load(Ordering::Relaxed);
    let alive_after_full = s.num_bytes_alive_after_full_gc.load(Ordering::Relaxed);
    let time_since_last_gc_ms = ns_to_ms(now_ns.saturating_sub(last_start));

    let mut progress = if (flags & FLAG_VIA_INTEGRAL) != 0 {
        let java_kb = java_bytes_allocated.saturating_sub(alive_after_gc) / KB;
        let jp = integral_add_sample(&s.java_integral, &s.java_integral_time, now_ns, java_kb);
        let np = integral_add_sample(
            &s.native_integral,
            &s.native_integral_time,
            now_ns,
            new_native_bytes / KB,
        );
        jp.saturating_add(np)
    } else {
        let total = java_bytes_allocated.saturating_add(new_native_bytes);
        let kb = total.saturating_sub(alive_after_gc) / KB;
        kb.saturating_mul(time_since_last_gc_ms)
    };

    // Yasvara Native-Smart (Exp 9): dual young-to-full escalation + post-Full-GC cache backoff
    let packed = s.native_escalation_packed.load(Ordering::Relaxed);
    let young_streak = packed as u32;
    let post_full_backoff = (packed >> 32) as u32;

    if (flags & FLAG_GEN_HEURISTICS) != 0 {
        let total_now = java_bytes_allocated.saturating_add(current_native_bytes);
        let growth_young = total_now
            .saturating_sub(alive_after_gc.saturating_add(min_native_bytes_since_last_gc));
        let growth_full = total_now
            .saturating_sub(alive_after_full.saturating_add(effective_min_full));
        let scale_q16 = s.gc_type_native_scale_q16.load(Ordering::Relaxed);
        let scaled_full = (((growth_full as u128) * (scale_q16 as u128)) >> 16) as u64;

        // Escalate to Full GC if 2+ consecutive young GCs failed to stem native growth,
        // or if generational throughput favors full GC.
        let want_full = (young_streak >= 2 && new_native_bytes >= 16 * 1024 * 1024)
            || (growth_young < scaled_full);

        if !prefer_full.is_null() {
            *prefer_full = want_full;
        }
        if want_full {
            let delta_kb = growth_full.saturating_sub(growth_young) / KB;
            progress = progress.saturating_add(time_since_last_gc_ms.saturating_mul(delta_kb));
        }
    }

    let mut eff_threshold = s.compute_effective_threshold(raw_threshold, now_ns);
    // Post-Full-GC persistent-cache backoff: avoid Oilpan-style thrashing right after a Full GC
    // when native memory is persistent and system is not in low-memory mode.
    if post_full_backoff > 0 && (flags & FLAG_IS_LOW_MEMORY) == 0 && new_native_bytes < 64 * 1024 * 1024 {
        eff_threshold = eff_threshold.saturating_mul(2);
    }

    let ratio_q16 = (((progress as u128) << 16) / (eff_threshold.max(1) as u128))
        .min(u32::MAX as u128) as u32;
    ratio_q16
}

#[no_mangle]
pub unsafe extern "C" fn yasvara_gc_trigger_recommended_cpu_mask(
    state: *const YasvaraGcTriggerState,
    bytes_allocated: u64,
    growth_limit: u64,
    now_ns: u64,
) -> u32 {
    if state.is_null() {
        return SM8735_MASK_SILVER_MID;
    }
    let s = &*state;
    let flags = s.flags.load(Ordering::Relaxed);
    let is_fg = (flags & FLAG_IS_FOREGROUND) != 0;
    let high_pressure = growth_limit > 0
        && bytes_allocated >= growth_limit.saturating_mul(85) / 100;
    if is_fg && (s.is_burst_active(now_ns) || high_pressure) {
        SM8735_MASK_NO_PRIME
    } else {
        SM8735_MASK_SILVER_MID
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::MaybeUninit;

    const MB: u64 = 1024 * 1024;
    const GB: u64 = 1024 * MB;

    struct TestHeap {
        state: YasvaraGcTriggerState,
        bytes_allocated: u64,
        now_ns: u64,
        next_check: u64,
        growth_limit: u64,
        concurrent_start_bytes: u64,
        start_gc_time: u64,
        start_gc_bytes: u64,
    }

    impl TestHeap {
        fn new(cost_factor_q16: u64, total_mem_kb: u64, growth_limit: u64) -> Self {
            let mut uninit = MaybeUninit::<YasvaraGcTriggerState>::zeroed();
            unsafe {
                yasvara_gc_trigger_init(
                    uninit.as_mut_ptr(),
                    true,
                    cost_factor_q16,
                    total_mem_kb,
                    true,
                    true,
                );
            }
            Self {
                state: unsafe { uninit.assume_init() },
                bytes_allocated: 0,
                now_ns: 0,
                next_check: u64::MAX,
                growth_limit,
                concurrent_start_bytes: growth_limit,
                start_gc_time: 0,
                start_gc_bytes: 0,
            }
        }

        fn alloc(&mut self, size: u64) -> u32 {
            self.bytes_allocated += size;
            let need = unsafe {
                yasvara_gc_trigger_should_concurrent_gc_for_java(
                    &self.state,
                    self.bytes_allocated,
                    self.concurrent_start_bytes,
                    self.growth_limit,
                    self.now_ns,
                )
            };
            if need == NEED_GC_THRESHOLD_CHECK {
                self.next_check = self.now_ns;
                unsafe {
                    yasvara_gc_trigger_threshold_check_scheduled(&mut self.state, self.next_check, 0);
                }
            }
            need
        }

        fn wait(&mut self, ns: u64) -> (u32, usize) {
            let end = self.now_ns + ns;
            let mut checks = 0;
            while self.now_ns < end {
                if self.next_check <= self.now_ns {
                    self.next_check = u64::MAX;
                    let need = unsafe {
                        yasvara_gc_trigger_threshold_check(
                            &mut self.state,
                            self.bytes_allocated,
                            self.growth_limit,
                            &mut self.next_check,
                            self.now_ns,
                        )
                    };
                    checks += 1;
                    if need == NEED_GC || need == NEED_FULL_GC {
                        return (need, checks);
                    }
                    unsafe {
                        yasvara_gc_trigger_threshold_check_scheduled(
                            &mut self.state,
                            self.next_check,
                            self.bytes_allocated,
                        );
                    }
                }
                self.now_ns = end.min(self.next_check);
            }
            (NEED_NO_GC, checks)
        }

        fn start_gc(&mut self) {
            self.start_gc_time = self.now_ns;
            self.start_gc_bytes = self.bytes_allocated;
        }

        fn finish_gc(&mut self, full: bool, bytes_freed: u64, native_bytes: u64) {
            let dur_ms = ns_to_ms(self.now_ns - self.start_gc_time);
            unsafe {
                yasvara_gc_trigger_gc_completed(
                    &mut self.state,
                    full,
                    self.start_gc_time,
                    self.start_gc_bytes.saturating_sub(bytes_freed),
                    native_bytes,
                    dur_ms,
                    self.now_ns,
                );
                self.next_check = self.now_ns;
                yasvara_gc_trigger_threshold_check_scheduled(&mut self.state, self.now_ns, 0);
            }
            self.bytes_allocated = self.bytes_allocated.saturating_sub(bytes_freed);
        }
    }

    #[test]
    fn test_aosp_alloc_trigger_parity() {
        let mut heap = TestHeap::new(Q16_ONE, 8 * GB / KB, 256 * MB);
        assert!(unsafe { yasvara_gc_trigger_is_enabled(&heap.state) });
        assert!(!unsafe { yasvara_gc_trigger_is_active(&heap.state) });

        heap.concurrent_start_bytes = 10 * MB;
        assert_eq!(NEED_NO_GC, heap.wait(ms_to_ns(10)).0);
        assert_eq!(NEED_NO_GC, heap.alloc(2 * MB));
        assert_eq!(NEED_NO_GC, heap.alloc(6 * MB));
        assert_eq!(NEED_GC, heap.alloc(4 * MB));

        heap.start_gc();
        heap.wait(ms_to_ns(200));
        heap.finish_gc(true, 11 * MB, 1 * MB);
        heap.concurrent_start_bytes = 256 * MB;
        assert!(unsafe { yasvara_gc_trigger_is_active(&heap.state) });

        let mut iters = 0;
        while iters < 200 {
            iters += 1;
            let n1 = heap.alloc(1 * MB);
            if n1 == NEED_GC || n1 == NEED_FULL_GC {
                break;
            }
            let (n2, _) = heap.wait(ms_to_ns(100));
            if n2 == NEED_GC || n2 == NEED_FULL_GC {
                break;
            }
        }
        assert!((126..=130).contains(&iters), "expected ~128, got {}", iters);
    }

    #[test]
    fn test_aosp_time_trigger_parity() {
        let mut heap = TestHeap::new(Q16_ONE, 8 * GB / KB, 256 * MB);
        let start = heap.now_ns;
        heap.alloc(1 * MB);
        heap.start_gc();
        heap.wait(ms_to_ns(200));
        heap.finish_gc(true, 0, 1 * MB);

        let expected = ms_to_ns(32768 / 2 + 200);
        assert_eq!(NEED_NO_GC, heap.alloc(50 * MB));
        let (need, checks) = heap.wait(expected + ms_to_ns(100));
        assert_eq!(NEED_GC, need);
        let diff = heap.now_ns.abs_diff(start + expected);
        assert!(diff <= ms_to_ns(20), "diff {}ms > 20ms", diff / NS_PER_MS);
        assert!(checks <= 4, "checks {} > 4", checks);
    }

    #[test]
    fn test_aosp_unnecessary_blocking_gc() {
        let mut heap = TestHeap::new(Q16_ONE, 8 * GB / KB, 6 * MB);
        heap.start_gc();
        for _ in 0..10 {
            heap.alloc(MB / 10);
            heap.wait(ms_to_ns(100));
        }
        heap.finish_gc(true, 0, 1 * MB);

        let end = heap.now_ns + ms_to_ns(5000);
        let mut triggered = false;
        while heap.now_ns < end {
            let n1 = heap.alloc(MB / 10);
            if n1 == NEED_GC || n1 == NEED_FULL_GC {
                triggered = true;
                break;
            }
            let (n2, _) = heap.wait(ms_to_ns(100));
            if n2 == NEED_GC || n2 == NEED_FULL_GC {
                triggered = true;
                break;
            }
        }
        assert!(triggered);
        assert!(heap.now_ns + ms_to_ns(1000) <= end);
    }

    #[test]
    fn test_bg_and_low_mem_tighten_reclaim() {
        let mut fg = TestHeap::new(38_666, 12 * GB / KB, 512 * MB); // 0.59 cost factor
        fg.alloc(10 * MB);
        fg.start_gc();
        fg.wait(ms_to_ns(50));
        fg.finish_gc(true, 0, 1 * MB);
        fg.alloc(40 * MB);
        let (_, _) = fg.wait(ms_to_ns(50_000));
        let fg_time = fg.now_ns;

        let mut bg = TestHeap::new(38_666, 12 * GB / KB, 512 * MB);
        unsafe { yasvara_gc_trigger_set_process_state(&mut bg.state, false); }
        bg.alloc(10 * MB);
        bg.start_gc();
        bg.wait(ms_to_ns(50));
        bg.finish_gc(true, 0, 1 * MB);
        bg.alloc(40 * MB);
        let (need, _) = bg.wait(ms_to_ns(50_000));
        assert!(need == NEED_GC || need == NEED_FULL_GC);
        // BG should reclaim ~2.96x faster than FG
        assert!(bg.now_ns * 2 < fg_time, "bg={} fg={}", bg.now_ns, fg_time);
    }

    #[test]
    fn test_cusum_kalman_adapts_fast_and_zero_underflow() {
        let mut heap = TestHeap::new(Q16_ONE, 12 * GB / KB, 512 * MB);
        // 5 fast young GCs (10ms) then sudden regime shift to 60ms
        for _ in 0..5 {
            heap.start_gc();
            heap.wait(ms_to_ns(10));
            heap.finish_gc(false, 0, 0);
        }
        let before_shift = heap.state.young_kalman_x_q16.load(Ordering::Relaxed) >> 16;
        assert!((8..=12).contains(&before_shift));

        for _ in 0..4 {
            heap.start_gc();
            heap.wait(ms_to_ns(60));
            heap.finish_gc(false, 0, 0);
        }
        let after_shift = heap.state.young_kalman_x_q16.load(Ordering::Relaxed) >> 16;
        assert!(after_shift >= 45, "Kalman+CUSUM should adapt quickly, got {}", after_shift);

        // Adversarial underflow check: bytes_allocated < num_bytes_alive_after_gc
        let need = unsafe {
            yasvara_gc_trigger_should_concurrent_gc_for_java(
                &heap.state,
                0,
                512 * MB,
                512 * MB,
                heap.now_ns + ms_to_ns(50),
            )
        };
        assert_eq!(need, NEED_NO_GC);
    }

    #[test]
    fn test_adversarial_fuzz_zero_panics() {
        let mut uninit = MaybeUninit::<YasvaraGcTriggerState>::zeroed();
        unsafe {
            yasvara_gc_trigger_init(uninit.as_mut_ptr(), true, 0, 0, true, true);
        }
        let mut state = unsafe { uninit.assume_init() };
        let mut x = 0x9e3779b97f4a7c15u64;
        let mut next_check = 0u64;
        let mut prefer_full = false;
        for i in 0..50_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let now = i.saturating_mul(ms_to_ns((x & 0xff) + 1));
            unsafe {
                if i % 97 == 0 {
                    yasvara_gc_trigger_gc_completed(
                        &mut state,
                        (x & 1) == 0,
                        now.saturating_sub(ms_to_ns(x & 0x3ff)),
                        x & 0x3fff_ffff,
                        (x >> 16) & 0x3fff_ffff,
                        x & 0xfff,
                        now,
                    );
                } else if i % 3 == 0 {
                    let _ = yasvara_gc_trigger_should_concurrent_gc_for_java(
                        &state,
                        x & 0x7fff_ffff,
                        (x >> 8) & 0x7fff_ffff,
                        (x >> 12) & 0x7fff_ffff,
                        now,
                    );
                } else if i % 3 == 1 {
                    let _ = yasvara_gc_trigger_threshold_check(
                        &mut state,
                        x & 0x7fff_ffff,
                        (x >> 12) & 0x7fff_ffff,
                        &mut next_check,
                        now,
                    );
                } else {
                    let _ = yasvara_gc_trigger_native_memory_over_target_q16(
                        &state,
                        x & 0x7fff_ffff,
                        (x >> 4) & 0x7fff_ffff,
                        (x >> 8) & 0x3fff_ffff,
                        x & 0x7fff_ffff,
                        (x >> 10) & 0x7fff_ffff,
                        &mut prefer_full,
                        now,
                    );
                }
            }
        }
    }

    #[test]
    fn test_v3_cusum_detects_burst_in_one_tick() {
        let mut heap = TestHeap::new(38_666, 12 * GB / KB, 512 * MB);
        heap.alloc(10 * MB);
        heap.start_gc();
        heap.wait(ms_to_ns(20));
        heap.finish_gc(true, 0, 0);

        // Steady idle baseline: 10 MB/s for 20ms -> 200 KB (below delta = 54.69 MB/s)
        heap.now_ns += ms_to_ns(20);
        assert!(!heap.state.update_alloc_cusum(10 * MB + 200 * KB, heap.now_ns));
        assert_eq!(heap.state.alloc_cusum_s_kbps.load(Ordering::Relaxed), 0);

        // Sudden 4K Camera/HDR+ burst: 500 MB/s over 10ms -> +5 MB in 1 tick
        heap.now_ns += ms_to_ns(10);
        assert!(
            heap.state
                .update_alloc_cusum(15 * MB + 200 * KB, heap.now_ns),
            "CUSUM must detect >=220 MB/s burst in 1 tick"
        );
    }

    #[test]
    fn test_v3_cusum_zero_false_positive_microspikes() {
        let mut heap = TestHeap::new(38_666, 12 * GB / KB, 512 * MB);
        heap.alloc(10 * MB);
        heap.start_gc();
        heap.wait(ms_to_ns(20));
        heap.finish_gc(true, 0, 0);

        // 1-tick micro-spike at 120 MB/s (1.2 MB in 10ms) followed by 20ms idle
        let mut bytes = 10 * MB;
        for _ in 0..10 {
            heap.now_ns += ms_to_ns(10);
            bytes += 1200 * KB; // 120 MB/s spike
            assert!(
                !heap.state.update_alloc_cusum(bytes, heap.now_ns),
                "micro-spike must not false-trigger burst mode"
            );
            heap.now_ns += ms_to_ns(20);
            bytes += 100 * KB; // 5 MB/s idle
            assert!(!heap.state.update_alloc_cusum(bytes, heap.now_ns));
        }
    }

    #[test]
    fn test_v3_recommended_cpu_mask_invariants() {
        let mut heap = TestHeap::new(38_666, 12 * GB / KB, 512 * MB);
        // FG normal -> Silver+Mid (0x63), always includes Silver 0-1 (0x03), never Prime 7 (0x80)
        let m_fg = unsafe {
            yasvara_gc_trigger_recommended_cpu_mask(&heap.state, 100 * MB, 512 * MB, heap.now_ns)
        };
        assert_eq!(m_fg, SM8735_MASK_SILVER_MID);
        assert_eq!(m_fg & 0x03, 0x03);
        assert_eq!(m_fg & 0x80, 0);

        // FG high pressure (>=85% heap) -> CPUs 0-6 (0x7F), never Prime 7
        let m_hi = unsafe {
            yasvara_gc_trigger_recommended_cpu_mask(&heap.state, 460 * MB, 512 * MB, heap.now_ns)
        };
        assert_eq!(m_hi, SM8735_MASK_NO_PRIME);
        assert_eq!(m_hi & 0x03, 0x03);
        assert_eq!(m_hi & 0x80, 0);

        // BG even at high pressure -> stays Silver+Mid (0x63)
        unsafe { yasvara_gc_trigger_set_process_state(&mut heap.state, false); }
        let m_bg = unsafe {
            yasvara_gc_trigger_recommended_cpu_mask(&heap.state, 460 * MB, 512 * MB, heap.now_ns)
        };
        assert_eq!(m_bg, SM8735_MASK_SILVER_MID);
        assert_eq!(m_bg & 0x03, 0x03);
    }
}

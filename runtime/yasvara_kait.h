/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ART_RUNTIME_YASVARA_KAIT_H_
#define ART_RUNTIME_YASVARA_KAIT_H_

#include <jni.h>

#include <atomic>
#include <stddef.h>
#include <stdint.h>

#include "base/locks.h"
#include "base/macros.h"

namespace art HIDDEN {

class ArtMethod;
class Runtime;

namespace yasvara {

// Magic version passed to JavaVM::GetEnv() by libyasvara_kait.so once during
// Zygote SpecializeCommon to claim the ROM-native ART operations table.
// Ignored unless ActivateKait() was invoked for a YASVARA_KAIT-flagged process,
// and sealed after the first successful claim so application code can never probe it.
static constexpr jint kKaitOpsMagic = 0x594B4149;  // 'YKAI'
static constexpr uint32_t kKaitOpsAbiVersion = 3;

// Zygote runtime flag consumed in ZygoteHooks_nativePostForkChild.
// Matches com.android.internal.os.Zygote.YASVARA_KAIT.
static constexpr uint32_t kZygoteFlagKait = 1u << 28;

// C-ABI vtable shared across the ART APEX boundary into libyasvara_kait.so (Rust).
struct KaitArtOps {
  uint32_t version;
  uint32_t reserved;

  // Hooks `target_exec` to dispatch into `hook_exec`, copying the original ArtMethod
  // state into `backup_exec`. Runs under ScopedSuspendAll, updates JIT code maps,
  // and selectively deoptimizes JIT callers that already inlined `target_exec`.
  jboolean (*hook_method)(JNIEnv* env, jobject target_exec, jobject hook_exec, jobject backup_exec);

  // Restores `target_exec` from `backup_exec` and removes it from the trampoline table.
  jboolean (*unhook_method)(JNIEnv* env, jobject target_exec, jobject backup_exec);

  // Forces `exec` (or its backup if hooked) to execute in the interpreter.
  jboolean (*deoptimize_method)(JNIEnv* env, jobject exec);

  // Marks every DexFile inside a Dalvik DexFile `mCookie` as kCorePlatform (hidden-API trusted).
  jboolean (*make_dex_trusted)(JNIEnv* env, jobject cookie);

  // Clears ACC_FINAL on `clazz` and promotes private/final constructors so XResources can subclass.
  jboolean (*make_class_inheritable)(JNIEnv* env, jclass clazz);

  // Clears ACC_FINAL on the ArtField backing `field` so reflective writes succeed on Android 17+.
  jboolean (*clear_field_final)(JNIEnv* env, jobject field);

  // Returns `<clinit>` of `clazz` as a reflected Executable without initializing `clazz`, or null.
  jobject (*find_static_initializer)(JNIEnv* env, jclass clazz);

  // Copies the canonical DEX shorty (handles Proxy methods too) into `buf` (NUL-terminated).
  // Returns length excluding NUL, or 0 on error.
  size_t (*get_method_shorty)(JNIEnv* env, jobject exec, char* buf, size_t buf_len);

  // Returns the raw ArtMethod* address backing `exec` (works regardless of JniIdType).
  uintptr_t (*get_art_method_ptr)(JNIEnv* env, jobject exec);

  // Returns JNI_TRUE if `exec` is a Proxy class method.
  jboolean (*is_proxy_method)(JNIEnv* env, jobject exec);
  // ABI 2: hooks every (targets[i], hooks[i], backups[i]) under one ScopedSuspendAll and one JIT
  // caller scan. `results` (may be null) gets one flag per entry. Returns the number hooked.
  jint (*hook_methods)(JNIEnv* env, jobjectArray targets, jobjectArray hooks,
                       jobjectArray backups, jbooleanArray results);

  // ABI 3: @FastNative zero-reflection direct backup invokers (skip Executable decode,
  // access checks, vtable lookup, and InvocationTargetException wrapping).
  jobject (*invoke_backup0)(JNIEnv* env, jclass cls, jlong backup_ptr, jobject receiver);
  jobject (*invoke_backup1)(JNIEnv* env, jclass cls, jlong backup_ptr, jobject receiver,
                            jobject a0);
  jobject (*invoke_backup2)(JNIEnv* env, jclass cls, jlong backup_ptr, jobject receiver,
                            jobject a0, jobject a1);
  jobject (*invoke_backup)(JNIEnv* env, jclass cls, jlong backup_ptr, jobject receiver,
                           jobjectArray args);
};

// Activates Kait inside this child process after Zygote fork and registers the
// one-shot GetEnv hook. Never called for unscoped processes.
void ActivateKait(Runtime* runtime);

extern std::atomic<bool> g_kait_active;

// Inline so unscoped processes pay one relaxed load on interpreter and JIT paths.
ALWAYS_INLINE inline bool IsKaitActive() {
  return g_kait_active.load(std::memory_order_relaxed);
}

// Returns true if `method` is currently hooked by Kait.
bool IsKaitHooked(ArtMethod* method);

// Returns true if `method` is hooked or explicitly deoptimized by Kait.
bool IsKaitHookedOrDeoptimized(ArtMethod* method);

// If `method` is hooked, returns its backup ArtMethod*; otherwise returns `method`.
ArtMethod* ResolveKaitBackupOrSelf(ArtMethod* method);

// Called from Instrumentation::UpdateEntryPoints().
// Returns false to cancel the entrypoint write (e.g., deoptimized method), or true
// to proceed (possibly redirecting `*method` from a hooked target to its backup).
bool RedirectKaitEntryPointUpdate(ArtMethod** method, const void* new_code)
    REQUIRES_SHARED(Locks::mutator_lock_);

}  // namespace yasvara
}  // namespace art

// Lock-free open-addressed dispatch table read directly by `art_quick_kait_trampoline`
// in assembly. Mutated only under ScopedSuspendAll (when no mutator thread can be inside
// the trampoline).
extern "C" {
struct YasvaraKaitSlot {
  void* target;
  void* hook;
};

struct YasvaraKaitTable {
  YasvaraKaitSlot* entries;
  uintptr_t mask;
};

extern HIDDEN YasvaraKaitTable g_yasvara_kait_table;
}

#endif  // ART_RUNTIME_YASVARA_KAIT_H_

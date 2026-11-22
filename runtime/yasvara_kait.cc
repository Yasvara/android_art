/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#include "yasvara_kait.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "android-base/logging.h"
#include "art_field-inl.h"
#include "art_method-inl.h"
#include "base/bit_utils.h"
#include "class_linker.h"
#include "dex/dex_file.h"
#include "dex/modifiers.h"
#include "entrypoints/runtime_asm_entrypoints.h"
#include "gc/scoped_gc_critical_section.h"
#include "hidden_api.h"
#include "instrumentation.h"
#include "jit/jit.h"
#include "jit/jit_code_cache.h"
#include "jni/java_vm_ext.h"
#include "jni/jni_internal.h"
#include "mirror/class-inl.h"
#include "mirror/executable-inl.h"
#include "mirror/field-inl.h"
#include "mirror/object-inl.h"
#include "runtime.h"
#include "scoped_thread_state_change-inl.h"
#include "thread_list.h"

extern "C" {
HIDDEN YasvaraKaitTable g_yasvara_kait_table = {nullptr, 0};
}

namespace art HIDDEN {
namespace yasvara {

namespace {

struct HookRecord {
  ArtMethod* hook;
  ArtMethod* backup;
};

std::atomic<bool> g_kait_active{false};
std::atomic<bool> g_kait_ops_claimed{false};

// Leaf mutex: never acquire ART locks while holding g_state_mutex.
std::mutex g_state_mutex;
std::unordered_map<ArtMethod*, HookRecord> g_hook_records;
std::unordered_set<ArtMethod*> g_deopt_methods;

// Owned backing storage for g_yasvara_kait_table (mutated only under ScopedSuspendAll).
size_t g_table_count = 0;
size_t g_table_cap = 0;
std::vector<YasvaraKaitSlot*> g_retired_tables;

inline size_t HashArtMethod(const void* ptr, uintptr_t mask) {
  const uintptr_t v = reinterpret_cast<uintptr_t>(ptr);
  return static_cast<size_t>(((v >> 5) ^ (v >> 13)) & mask);
}

// Must be called under ScopedSuspendAll so no mutator thread can be inside
// art_quick_kait_trampoline.
void TableInsertLocked(ArtMethod* target, ArtMethod* hook) {
  if (g_table_cap == 0 || (g_table_count + 1) * 2 >= g_table_cap) {
    const size_t new_cap = g_table_cap == 0 ? 64 : g_table_cap * 2;
    const uintptr_t new_mask = static_cast<uintptr_t>(new_cap - 1);
    auto* new_entries = new YasvaraKaitSlot[new_cap]();
    if (g_yasvara_kait_table.entries != nullptr) {
      for (size_t i = 0; i < g_table_cap; ++i) {
        void* t = g_yasvara_kait_table.entries[i].target;
        if (t == nullptr) continue;
        size_t idx = HashArtMethod(t, new_mask);
        while (new_entries[idx].target != nullptr) {
          idx = (idx + 1) & new_mask;
        }
        new_entries[idx] = g_yasvara_kait_table.entries[i];
      }
      g_retired_tables.push_back(g_yasvara_kait_table.entries);
    }
    g_yasvara_kait_table.entries = new_entries;
    g_yasvara_kait_table.mask = new_mask;
    g_table_cap = new_cap;
  }

  const uintptr_t mask = g_yasvara_kait_table.mask;
  size_t idx = HashArtMethod(target, mask);
  while (g_yasvara_kait_table.entries[idx].target != nullptr) {
    if (g_yasvara_kait_table.entries[idx].target == target) {
      g_yasvara_kait_table.entries[idx].hook = hook;
      return;
    }
    idx = (idx + 1) & mask;
  }
  g_yasvara_kait_table.entries[idx] = YasvaraKaitSlot{target, hook};
  ++g_table_count;
}

// Backward-shift deletion preserves open-addressing probe chains without tombstones.
// Must be called under ScopedSuspendAll.
void TableRemoveLocked(ArtMethod* target) {
  if (g_yasvara_kait_table.entries == nullptr || g_table_cap == 0) return;
  const uintptr_t mask = g_yasvara_kait_table.mask;
  YasvaraKaitSlot* entries = g_yasvara_kait_table.entries;
  size_t idx = HashArtMethod(target, mask);
  while (entries[idx].target != nullptr) {
    if (entries[idx].target == target) {
      size_t hole = idx;
      size_t curr = (idx + 1) & mask;
      while (entries[curr].target != nullptr) {
        size_t home = HashArtMethod(entries[curr].target, mask);
        // Shift curr into hole if hole lies cyclically between home and curr.
        const bool should_shift = (curr > hole)
            ? (home <= hole || home > curr)
            : (home <= hole && home > curr);
        if (should_shift) {
          entries[hole] = entries[curr];
          hole = curr;
        }
        curr = (curr + 1) & mask;
      }
      entries[hole] = YasvaraKaitSlot{nullptr, nullptr};
      if (g_table_count > 0) --g_table_count;
      return;
    }
    idx = (idx + 1) & mask;
  }
}

ArtMethod* DecodeExecutable(ScopedObjectAccess& soa, jobject exec)
    REQUIRES_SHARED(Locks::mutator_lock_) {
  if (exec == nullptr) return nullptr;
  ObjPtr<mirror::Object> obj = soa.Decode<mirror::Object>(exec);
  if (obj == nullptr) return nullptr;
  ObjPtr<mirror::Executable> mirror_exec = ObjPtr<mirror::Executable>::DownCast(obj);
  return mirror_exec->GetArtMethod();
}

jboolean KaitHookMethod(JNIEnv* env, jobject target_exec, jobject hook_exec, jobject backup_exec) {
  if (target_exec == nullptr || hook_exec == nullptr || backup_exec == nullptr) {
    return JNI_FALSE;
  }

  ArtMethod* target = nullptr;
  ArtMethod* hook = nullptr;
  ArtMethod* backup = nullptr;
  {
    ScopedObjectAccess soa(env);
    target = DecodeExecutable(soa, target_exec);
    hook = DecodeExecutable(soa, hook_exec);
    backup = DecodeExecutable(soa, backup_exec);
    if (target == nullptr || hook == nullptr || backup == nullptr) {
      return JNI_FALSE;
    }
    if (target->IsAbstract()) {
      return JNI_FALSE;
    }
  }

  {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (g_hook_records.find(target) != g_hook_records.end()) {
      return JNI_FALSE;  // already hooked
    }
  }

  Thread* self = Thread::Current();
  Runtime* runtime = Runtime::Current();
  const PointerSize ptr_size = runtime->GetClassLinker()->GetImagePointerSize();
  const void* kait_trampoline = GetQuickKaitTrampoline();

  bool is_proxy = false;
  {
    ScopedSuspendAll ssa("KaitHook");

    is_proxy = target->IsProxyMethod();
    if (target->IsIntrinsic()) {
      target->SetNotIntrinsic();
    }
    target->SetDontCompile();
    target->ClearPreCompiled();

    // Snapshot original target state into backup (preserving its original compiled/nterp entrypoint).
    backup->CopyFrom(target, ptr_size);

    // Clear nterp fast-path flags on target so nterp dispatches via quick entrypoint -> trampoline.
    target->SetAccessFlags(ArtMethod::ClearNterpFastPathFlags(target->GetAccessFlags()));

    // Backup must stay private when non-static so direct/reflective invocation never re-dispatches
    // virtually through target's vtable slot.
    if (!backup->IsStatic()) {
      uint32_t bflags = backup->GetAccessFlags();
      bflags &= ~(kAccPublic | kAccProtected);
      bflags |= kAccPrivate;
      backup->SetAccessFlags(bflags);
    }
    backup->SetDontCompile();
    backup->ClearPreCompiled();

    TableInsertLocked(target, hook);
    {
      std::lock_guard<std::mutex> lock(g_state_mutex);
      g_hook_records.emplace(target, HookRecord{hook, backup});
    }

    target->SetEntryPointFromQuickCompiledCodePtrSize(kait_trampoline, ptr_size);

    // Move JIT tracking from target to backup so JIT GC keeps backup's compiled code alive.
    if (jit::Jit* jit = runtime->GetJit(); jit != nullptr && !is_proxy) {
      jit->GetCodeCache()->MoveObsoleteMethod(target, backup);
    }
  }

  // Selectively deoptimize any already-JIT-compiled caller that inlined `target`.
  if (jit::Jit* jit = runtime->GetJit(); jit != nullptr && !is_proxy) {
    ScopedObjectAccess soa(env);
    jit->GetCodeCache()->DeoptimizeCallersInlining(self, target);
  }

  return JNI_TRUE;
}

jboolean KaitUnhookMethod(JNIEnv* env, jobject target_exec, jobject backup_exec) {
  if (target_exec == nullptr || backup_exec == nullptr) {
    return JNI_FALSE;
  }

  ArtMethod* target = nullptr;
  ArtMethod* backup = nullptr;
  {
    ScopedObjectAccess soa(env);
    target = DecodeExecutable(soa, target_exec);
    backup = DecodeExecutable(soa, backup_exec);
    if (target == nullptr || backup == nullptr) {
      return JNI_FALSE;
    }
  }

  Runtime* runtime = Runtime::Current();
  const PointerSize ptr_size = runtime->GetClassLinker()->GetImagePointerSize();

  ScopedSuspendAll ssa("KaitUnhook");

  {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (g_hook_records.erase(target) == 0) {
      return JNI_FALSE;
    }
  }

  TableRemoveLocked(target);
  const uint32_t target_vis = target->GetAccessFlags() & (kAccPublic | kAccProtected | kAccPrivate);
  target->CopyFrom(backup, ptr_size);
  uint32_t restored = target->GetAccessFlags();
  restored &= ~(kAccPublic | kAccProtected | kAccPrivate);
  restored |= target_vis;
  target->SetAccessFlags(restored);

  if (jit::Jit* jit = runtime->GetJit(); jit != nullptr && !target->IsProxyMethod()) {
    jit->GetCodeCache()->MoveObsoleteMethod(backup, target);
  }
  return JNI_TRUE;
}

jboolean KaitDeoptimizeMethod(JNIEnv* env, jobject exec) {
  if (exec == nullptr) return JNI_FALSE;
  ScopedObjectAccess soa(env);
  ArtMethod* method = DecodeExecutable(soa, exec);
  if (method == nullptr) return JNI_FALSE;

  ArtMethod* effective = method;
  {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_deopt_methods.insert(method);
    auto it = g_hook_records.find(method);
    if (it != g_hook_records.end()) {
      effective = it->second.backup;
      g_deopt_methods.insert(effective);
    }
  }

  if (effective->IsNative() || effective->IsAbstract()) {
    return JNI_FALSE;
  }

  effective->SetDontCompile();
  effective->ClearPreCompiled();
  effective->SetAccessFlags(ArtMethod::ClearNterpFastPathFlags(effective->GetAccessFlags()));
  Runtime::Current()->GetInstrumentation()->UpdateMethodsCode(
      effective, GetQuickToInterpreterBridge());
  return JNI_TRUE;
}

jboolean KaitMakeDexTrusted(JNIEnv* env, jobject cookie) {
  if (cookie == nullptr) return JNI_FALSE;
  auto array = reinterpret_cast<jlongArray>(cookie);
  const jsize len = env->GetArrayLength(array);
  if (env->ExceptionCheck() || len <= 1) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    return JNI_FALSE;
  }
  jlong* elems = env->GetLongArrayElements(array, nullptr);
  if (elems == nullptr || env->ExceptionCheck()) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    return JNI_FALSE;
  }
  // Index 0 is OatFile*, indices [1..len) are DexFile* (see dalvik_system_DexFile.cc).
  bool any = false;
  for (jsize i = 1; i < len; ++i) {
    auto* dex_file = reinterpret_cast<DexFile*>(static_cast<uintptr_t>(elems[i]));
    if (dex_file != nullptr) {
      dex_file->SetHiddenapiDomain(hiddenapi::Domain::kCorePlatform);
      any = true;
    }
  }
  env->ReleaseLongArrayElements(array, elems, JNI_ABORT);
  return any ? JNI_TRUE : JNI_FALSE;
}

jboolean KaitMakeClassInheritable(JNIEnv* env, jclass clazz) {
  if (clazz == nullptr) return JNI_FALSE;
  ScopedObjectAccess soa(env);
  ObjPtr<mirror::Class> klass = soa.Decode<mirror::Class>(clazz);
  if (klass == nullptr || klass->IsPrimitive() || klass->IsArrayClass() || klass->IsInterface()) {
    return JNI_FALSE;
  }
  klass->SetAccessFlags(klass->GetAccessFlags() & ~kAccFinal);

  const PointerSize ptr_size = Runtime::Current()->GetClassLinker()->GetImagePointerSize();
  for (ArtMethod& m : klass->GetDeclaredMethodsSlice(ptr_size)) {
    uint32_t flags = m.GetAccessFlags();
    if (m.IsConstructor() && !m.IsStatic()) {
      flags &= ~kAccFinal;
      if ((flags & (kAccPublic | kAccProtected)) == 0) {
        flags &= ~kAccPrivate;
        flags |= kAccProtected;
      }
      m.SetAccessFlags(flags);
    } else if (!m.IsStatic() && (flags & kAccFinal) != 0) {
      m.SetAccessFlags(flags & ~kAccFinal);
    }
  }
  return JNI_TRUE;
}

jboolean KaitClearFieldFinal(JNIEnv* env, jobject field) {
  if (field == nullptr) return JNI_FALSE;
  ScopedObjectAccess soa(env);
  ObjPtr<mirror::Object> obj = soa.Decode<mirror::Object>(field);
  if (obj == nullptr) return JNI_FALSE;
  ObjPtr<mirror::Field> mirror_field = ObjPtr<mirror::Field>::DownCast(obj);
  ArtField* art_field = mirror_field->GetArtField();
  if (art_field == nullptr) return JNI_FALSE;
  art_field->SetAccessFlags(art_field->GetAccessFlags() & ~kAccFinal);
  return JNI_TRUE;
}

jobject KaitFindStaticInitializer(JNIEnv* env, jclass clazz) {
  if (clazz == nullptr) return nullptr;
  ArtMethod* clinit = nullptr;
  {
    ScopedObjectAccess soa(env);
    ObjPtr<mirror::Class> klass = soa.Decode<mirror::Class>(clazz);
    if (klass == nullptr) return nullptr;
    const PointerSize ptr_size = Runtime::Current()->GetClassLinker()->GetImagePointerSize();
    clinit = klass->FindClassInitializer(ptr_size);
    if (clinit == nullptr) return nullptr;
  }
  // Encode safely via JniIdManager (supports both kPointer and kIndices).
  jmethodID mid = nullptr;
  {
    ScopedObjectAccess soa(env);
    mid = jni::EncodeArtMethod(clinit);
  }
  if (mid == nullptr) return nullptr;
  return env->ToReflectedMethod(clazz, mid, JNI_TRUE);
}

size_t KaitGetMethodShorty(JNIEnv* env, jobject exec, char* buf, size_t buf_len) {
  if (exec == nullptr || buf == nullptr || buf_len < 2) return 0;
  ScopedObjectAccess soa(env);
  ArtMethod* method = DecodeExecutable(soa, exec);
  if (method == nullptr) return 0;
  const PointerSize ptr_size = Runtime::Current()->GetClassLinker()->GetImagePointerSize();
  uint32_t shorty_len = 0;
  const char* shorty = method->GetInterfaceMethodIfProxy(ptr_size)->GetShorty(&shorty_len);
  if (shorty == nullptr || shorty_len == 0 || shorty_len + 1 > buf_len) {
    return 0;
  }
  std::memcpy(buf, shorty, shorty_len);
  buf[shorty_len] = '\0';
  return shorty_len;
}

uintptr_t KaitGetArtMethodPtr(JNIEnv* env, jobject exec) {
  if (exec == nullptr) return 0;
  ScopedObjectAccess soa(env);
  return reinterpret_cast<uintptr_t>(DecodeExecutable(soa, exec));
}

jboolean KaitIsProxyMethod(JNIEnv* env, jobject exec) {
  if (exec == nullptr) return JNI_FALSE;
  ScopedObjectAccess soa(env);
  ArtMethod* method = DecodeExecutable(soa, exec);
  return (method != nullptr && method->IsProxyMethod()) ? JNI_TRUE : JNI_FALSE;
}

const KaitArtOps g_kait_ops = {
    .version = kKaitOpsAbiVersion,
    .reserved = 0,
    .hook_method = &KaitHookMethod,
    .unhook_method = &KaitUnhookMethod,
    .deoptimize_method = &KaitDeoptimizeMethod,
    .make_dex_trusted = &KaitMakeDexTrusted,
    .make_class_inheritable = &KaitMakeClassInheritable,
    .clear_field_final = &KaitClearFieldFinal,
    .find_static_initializer = &KaitFindStaticInitializer,
    .get_method_shorty = &KaitGetMethodShorty,
    .get_art_method_ptr = &KaitGetArtMethodPtr,
    .is_proxy_method = &KaitIsProxyMethod,
};

jint KaitGetEnvHook(JavaVMExt* /*vm*/, void** env, jint version) {
  if (version != kKaitOpsMagic) {
    return JNI_EVERSION;
  }
  if (!g_kait_active.load(std::memory_order_acquire)) {
    return JNI_EVERSION;
  }
  bool expected = false;
  if (!g_kait_ops_claimed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return JNI_EVERSION;
  }
  *env = const_cast<KaitArtOps*>(&g_kait_ops);
  return JNI_OK;
}

}  // namespace

void ActivateKait(Runtime* runtime) {
  if (runtime == nullptr) return;
  bool expected = false;
  if (!g_kait_active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    return;
  }
  if (JavaVMExt* vm = runtime->GetJavaVM(); vm != nullptr) {
    vm->AddEnvironmentHook(&KaitGetEnvHook);
  }
}

bool IsKaitActive() {
  return g_kait_active.load(std::memory_order_relaxed);
}

bool IsKaitHooked(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_state_mutex);
  return g_hook_records.find(method) != g_hook_records.end();
}

bool IsKaitHookedOrDeoptimized(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return false;
  std::lock_guard<std::mutex> lock(g_state_mutex);
  return g_hook_records.find(method) != g_hook_records.end() ||
         g_deopt_methods.find(method) != g_deopt_methods.end();
}

ArtMethod* ResolveKaitBackupOrSelf(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return method;
  std::lock_guard<std::mutex> lock(g_state_mutex);
  auto it = g_hook_records.find(method);
  return it != g_hook_records.end() ? it->second.backup : method;
}

bool RedirectKaitEntryPointUpdate(ArtMethod** method, const void* new_code) {
  if (!IsKaitActive() || method == nullptr || *method == nullptr) return true;
  ArtMethod* m = *method;
  ArtMethod* backup = nullptr;
  bool is_deopt = false;
  bool backup_deopt = false;
  {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    is_deopt = g_deopt_methods.find(m) != g_deopt_methods.end();
    auto it = g_hook_records.find(m);
    if (it != g_hook_records.end()) {
      backup = it->second.backup;
      backup_deopt = g_deopt_methods.find(backup) != g_deopt_methods.end();
    }
  }
  if (backup != nullptr) {
    if (backup_deopt && new_code != GetQuickToInterpreterBridge()) {
      return false;
    }
    *method = backup;
    return true;
  }
  if (is_deopt && new_code != GetQuickToInterpreterBridge()) {
    return false;
  }
  return true;
}

}  // namespace yasvara
}  // namespace art

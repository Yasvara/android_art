/*
 * SPDX-FileCopyrightText: The Yasvara Project
 * SPDX-License-Identifier: Apache-2.0
 */

#include "yasvara_kait.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <set>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "android-base/logging.h"
#include "art_field-inl.h"
#include "art_method-inl.h"
#include "base/bit_utils.h"
#include "class_linker.h"
#include "common_throws.h"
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
#include "jvalue-inl.h"
#include "mirror/class-inl.h"
#include "mirror/executable-inl.h"
#include "mirror/field-inl.h"
#include "mirror/object-inl.h"
#include "mirror/object_array-inl.h"
#include "reflection.h"
#include "runtime.h"
#include "native/scoped_fast_native_object_access-inl.h"
#include "scoped_thread_state_change-inl.h"
#include "stack.h"
#include "thread_list.h"

extern "C" {
HIDDEN YasvaraKaitTable g_yasvara_kait_table = {nullptr, 0};
}

namespace art HIDDEN {
namespace yasvara {

std::atomic<bool> g_kait_active{false};

namespace {

struct HookRecord {
  ArtMethod* hook;
  ArtMethod* backup;
};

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

// Read-mostly view of g_hook_records + g_deopt_methods for the interpreter, JIT and
// instrumentation guards. Rebuilt copy-on-write under g_state_mutex. Readers hold the mutator
// lock and never cross a suspend point while holding a table, so every retired table is
// unreachable inside a ScopedSuspendAll and is freed there.
constexpr uint32_t kMetaHooked = 1u;
constexpr uint32_t kMetaDeopt = 2u;

struct MetaEntry {
  ArtMethod* key;
  ArtMethod* backup;
  uint32_t flags;
};

struct MetaTable {
  uintptr_t mask;
  std::unique_ptr<MetaEntry[]> entries;
};

std::atomic<const MetaTable*> g_meta{nullptr};
std::vector<const MetaTable*> g_retired_meta;  // guarded by g_state_mutex

MetaEntry* MetaSlot(MetaTable* t, ArtMethod* m) {
  size_t idx = HashArtMethod(m, t->mask);
  while (t->entries[idx].key != nullptr && t->entries[idx].key != m) {
    idx = (idx + 1) & t->mask;
  }
  return &t->entries[idx];
}

// Requires g_state_mutex.
void PublishMetaLocked() {
  const size_t n = g_hook_records.size() + g_deopt_methods.size();
  MetaTable* table = nullptr;
  if (n != 0) {
    size_t cap = 16;
    while (cap < n * 2) cap <<= 1;
    table = new MetaTable{static_cast<uintptr_t>(cap - 1), std::make_unique<MetaEntry[]>(cap)};
    for (const auto& [target, record] : g_hook_records) {
      MetaEntry* e = MetaSlot(table, target);
      e->key = target;
      e->backup = record.backup;
      e->flags |= kMetaHooked;
    }
    for (ArtMethod* m : g_deopt_methods) {
      MetaEntry* e = MetaSlot(table, m);
      e->key = m;
      e->flags |= kMetaDeopt;
    }
  }
  const MetaTable* old = g_meta.exchange(table, std::memory_order_acq_rel);
  if (old != nullptr) g_retired_meta.push_back(old);
}

// Requires g_state_mutex and ScopedSuspendAll.
void ReclaimRetiredMetaLocked() {
  for (const MetaTable* t : g_retired_meta) delete t;
  g_retired_meta.clear();
}

ALWAYS_INLINE inline const MetaEntry* FindMeta(ArtMethod* m) {
  const MetaTable* t = g_meta.load(std::memory_order_acquire);
  if (t == nullptr) return nullptr;
  size_t idx = HashArtMethod(m, t->mask);
  for (;;) {
    const MetaEntry& e = t->entries[idx];
    if (e.key == m) return &e;
    if (e.key == nullptr) return nullptr;
    idx = (idx + 1) & t->mask;
  }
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

struct HookRequest {
  ArtMethod* target;
  ArtMethod* hook;
  ArtMethod* backup;
  bool ok;
};

// One ScopedSuspendAll and one JIT caller scan for the whole batch.
jint HookBatch(JNIEnv* env, std::vector<HookRequest>& reqs) {
  {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    std::unordered_set<ArtMethod*> seen;
    for (HookRequest& r : reqs) {
      if (!r.ok) continue;
      if (g_hook_records.find(r.target) != g_hook_records.end() || !seen.insert(r.target).second) {
        r.ok = false;  // already hooked
      }
    }
  }

  Thread* self = Thread::Current();
  Runtime* runtime = Runtime::Current();
  const PointerSize ptr_size = runtime->GetClassLinker()->GetImagePointerSize();
  const void* kait_trampoline = GetQuickKaitTrampoline();
  jit::Jit* jit = runtime->GetJit();

  jint hooked = 0;
  std::vector<ArtMethod*> jit_targets;
  {
    ScopedSuspendAll ssa("KaitHook");

    for (HookRequest& r : reqs) {
      if (!r.ok) continue;
      ArtMethod* target = r.target;
      ArtMethod* backup = r.backup;
      if (target->IsIntrinsic()) {
        target->SetNotIntrinsic();
      }
      target->SetDontCompile();
      target->ClearPreCompiled();

      // Snapshot original target state into backup (keeps its compiled/nterp entrypoint).
      backup->CopyFrom(target, ptr_size);

      // Clear nterp fast-path flags so nterp dispatches via quick entrypoint -> trampoline.
      target->SetAccessFlags(ArtMethod::ClearNterpFastPathFlags(target->GetAccessFlags()));

      // Non-static backups stay private so invocation never re-dispatches through target's
      // vtable slot.
      if (!backup->IsStatic()) {
        uint32_t bflags = backup->GetAccessFlags();
        bflags &= ~(kAccPublic | kAccProtected);
        bflags |= kAccPrivate;
        backup->SetAccessFlags(bflags);
      }
      backup->SetDontCompile();
      backup->ClearPreCompiled();

      TableInsertLocked(target, r.hook);
    }

    {
      std::lock_guard<std::mutex> lock(g_state_mutex);
      for (const HookRequest& r : reqs) {
        if (r.ok) g_hook_records.emplace(r.target, HookRecord{r.hook, r.backup});
      }
      PublishMetaLocked();
      ReclaimRetiredMetaLocked();
    }

    for (const HookRequest& r : reqs) {
      if (!r.ok) continue;
      r.target->SetEntryPointFromQuickCompiledCodePtrSize(kait_trampoline, ptr_size);
      ++hooked;
      // JIT GC must keep backup's compiled code alive.
      if (jit != nullptr && !r.target->IsProxyMethod()) {
        jit->GetCodeCache()->MoveObsoleteMethod(r.target, r.backup);
        jit_targets.push_back(r.target);
      }
    }
  }

  // Deoptimize already-JIT-compiled callers that inlined any target.
  if (jit != nullptr && !jit_targets.empty()) {
    ScopedObjectAccess soa(env);
    jit->GetCodeCache()->DeoptimizeCallersInlining(self, jit_targets);
  }
  return hooked;
}

bool DecodeHookRequest(ScopedObjectAccess& soa, jobject t, jobject h, jobject b, HookRequest* out)
    REQUIRES_SHARED(Locks::mutator_lock_) {
  out->target = DecodeExecutable(soa, t);
  out->hook = DecodeExecutable(soa, h);
  out->backup = DecodeExecutable(soa, b);
  out->ok = out->target != nullptr && out->hook != nullptr && out->backup != nullptr &&
            !out->target->IsAbstract();
  return out->ok;
}

jboolean KaitHookMethod(JNIEnv* env, jobject target_exec, jobject hook_exec, jobject backup_exec) {
  if (target_exec == nullptr || hook_exec == nullptr || backup_exec == nullptr) {
    return JNI_FALSE;
  }
  std::vector<HookRequest> reqs(1);
  {
    ScopedObjectAccess soa(env);
    if (!DecodeHookRequest(soa, target_exec, hook_exec, backup_exec, &reqs[0])) {
      return JNI_FALSE;
    }
  }
  return HookBatch(env, reqs) == 1 ? JNI_TRUE : JNI_FALSE;
}

jint KaitHookMethods(JNIEnv* env, jobjectArray targets, jobjectArray hooks,
                     jobjectArray backups, jbooleanArray results) {
  if (targets == nullptr || hooks == nullptr || backups == nullptr) return 0;
  const jsize n = env->GetArrayLength(targets);
  if (n <= 0 || env->GetArrayLength(hooks) != n || env->GetArrayLength(backups) != n ||
      (results != nullptr && env->GetArrayLength(results) != n)) {
    return 0;
  }
  std::vector<jobject> refs(static_cast<size_t>(n) * 3);
  for (jsize i = 0; i < n; ++i) {
    refs[i * 3] = env->GetObjectArrayElement(targets, i);
    refs[i * 3 + 1] = env->GetObjectArrayElement(hooks, i);
    refs[i * 3 + 2] = env->GetObjectArrayElement(backups, i);
  }
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    for (jobject r : refs) if (r != nullptr) env->DeleteLocalRef(r);
    return 0;
  }
  std::vector<HookRequest> reqs(n);
  {
    ScopedObjectAccess soa(env);
    for (jsize i = 0; i < n; ++i) {
      DecodeHookRequest(soa, refs[i * 3], refs[i * 3 + 1], refs[i * 3 + 2], &reqs[i]);
    }
  }
  for (jobject r : refs) if (r != nullptr) env->DeleteLocalRef(r);

  const jint hooked = HookBatch(env, reqs);
  if (results != nullptr) {
    std::vector<jboolean> flags(n);
    for (jsize i = 0; i < n; ++i) flags[i] = reqs[i].ok ? JNI_TRUE : JNI_FALSE;
    env->SetBooleanArrayRegion(results, 0, n, flags.data());
  }
  return hooked;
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
    PublishMetaLocked();
    ReclaimRetiredMetaLocked();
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
    PublishMetaLocked();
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
    } else if (!m.IsStatic() && (flags & kAccFinal) != 0 &&
               !m.IsFinalMethodWithoutVTableEntry()) {
      // Android 17 QPR2 omits final virtual methods from the vtable (kVTableIndexNonOverridable)
      // and relies on IsFinal() to devirtualize invoke-virtual in NterpGetMethod. Stripping
      // kAccFinal on a vtable-less method triggers OOB vtable[0xFFFF] dispatch.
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

ALWAYS_INLINE bool AppendBackupArg(char shorty_ch,
                                   ObjPtr<mirror::Object> obj,
                                   uint32_t* buf,
                                   uint32_t* idx)
    REQUIRES_SHARED(Locks::mutator_lock_) {
  if (shorty_ch == 'L') {
    buf[(*idx)++] = StackReference<mirror::Object>::FromMirrorPtr(obj.Ptr()).AsVRegValue();
    return true;
  }
  ObjPtr<mirror::Class> prim_cls =
      Runtime::Current()->GetClassLinker()->FindPrimitiveClass(shorty_ch);
  JValue unboxed;
  if (UNLIKELY(!UnboxPrimitiveForResult(obj, prim_cls, &unboxed))) {
    return false;
  }
  if (shorty_ch == 'J' || shorty_ch == 'D') {
    const uint64_t w = static_cast<uint64_t>(unboxed.GetJ());
    buf[(*idx)++] = static_cast<uint32_t>(w);
    buf[(*idx)++] = static_cast<uint32_t>(w >> 32);
  } else {
    buf[(*idx)++] = static_cast<uint32_t>(unboxed.GetI());
  }
  return true;
}

ALWAYS_INLINE jobject FinishBackupInvoke(const ScopedFastNativeObjectAccess& soa,
                                         ArtMethod* m,
                                         const char* shorty,
                                         uint32_t* arg_buf,
                                         uint32_t idx)
    REQUIRES_SHARED(Locks::mutator_lock_) {
  JValue result;
  m->Invoke(soa.Self(), arg_buf, idx * sizeof(uint32_t), &result, shorty);
  if (UNLIKELY(soa.Self()->IsExceptionPending())) {
    return nullptr;
  }
  const char ret = shorty[0];
  if (ret == 'V') {
    return nullptr;
  }
  if (ret == 'L') {
    return soa.AddLocalReference<jobject>(result.GetL());
  }
  return soa.AddLocalReference<jobject>(BoxPrimitive(Primitive::GetType(ret), result));
}

NO_STACK_PROTECTOR
jobject KaitInvokeBackup0(JNIEnv* env, jclass /*cls*/, jlong backup_ptr, jobject java_receiver) {
  ScopedFastNativeObjectAccess soa(env);
  if (UNLIKELY(__builtin_frame_address(0) < soa.Self()->GetStackEndForInterpreter(true))) {
    ThrowStackOverflowError<kNativeStackType>(soa.Self());
    return nullptr;
  }
  auto* m = reinterpret_cast<ArtMethod*>(static_cast<uintptr_t>(backup_ptr));
  if (UNLIKELY(m == nullptr)) {
    ThrowNullPointerException("null backup ArtMethod");
    return nullptr;
  }
  uint32_t shorty_len = 0;
  const char* shorty = m->GetInterfaceMethodIfProxy(kRuntimePointerSize)->GetShorty(&shorty_len);
  if (UNLIKELY(shorty_len != 1)) {
    ThrowIllegalArgumentException("Wrong number of arguments");
    return nullptr;
  }
  uint32_t arg_buf[2];
  uint32_t idx = 0;
  if (!m->IsStatic()) {
    ObjPtr<mirror::Object> receiver = soa.Decode<mirror::Object>(java_receiver);
    if (UNLIKELY(receiver == nullptr)) {
      ThrowNullPointerException("null receiver");
      return nullptr;
    }
    arg_buf[idx++] = StackReference<mirror::Object>::FromMirrorPtr(receiver.Ptr()).AsVRegValue();
  }
  return FinishBackupInvoke(soa, m, shorty, arg_buf, idx);
}

NO_STACK_PROTECTOR
jobject KaitInvokeBackup1(JNIEnv* env,
                          jclass /*cls*/,
                          jlong backup_ptr,
                          jobject java_receiver,
                          jobject java_a0) {
  ScopedFastNativeObjectAccess soa(env);
  if (UNLIKELY(__builtin_frame_address(0) < soa.Self()->GetStackEndForInterpreter(true))) {
    ThrowStackOverflowError<kNativeStackType>(soa.Self());
    return nullptr;
  }
  auto* m = reinterpret_cast<ArtMethod*>(static_cast<uintptr_t>(backup_ptr));
  if (UNLIKELY(m == nullptr)) {
    ThrowNullPointerException("null backup ArtMethod");
    return nullptr;
  }
  uint32_t shorty_len = 0;
  const char* shorty = m->GetInterfaceMethodIfProxy(kRuntimePointerSize)->GetShorty(&shorty_len);
  if (UNLIKELY(shorty_len != 2)) {
    ThrowIllegalArgumentException("Wrong number of arguments");
    return nullptr;
  }
  uint32_t arg_buf[4];
  uint32_t idx = 0;
  if (!m->IsStatic()) {
    ObjPtr<mirror::Object> receiver = soa.Decode<mirror::Object>(java_receiver);
    if (UNLIKELY(receiver == nullptr)) {
      ThrowNullPointerException("null receiver");
      return nullptr;
    }
    arg_buf[idx++] = StackReference<mirror::Object>::FromMirrorPtr(receiver.Ptr()).AsVRegValue();
  }
  if (UNLIKELY(!AppendBackupArg(shorty[1], soa.Decode<mirror::Object>(java_a0), arg_buf, &idx))) {
    return nullptr;
  }
  return FinishBackupInvoke(soa, m, shorty, arg_buf, idx);
}

NO_STACK_PROTECTOR
jobject KaitInvokeBackup2(JNIEnv* env,
                          jclass /*cls*/,
                          jlong backup_ptr,
                          jobject java_receiver,
                          jobject java_a0,
                          jobject java_a1) {
  ScopedFastNativeObjectAccess soa(env);
  if (UNLIKELY(__builtin_frame_address(0) < soa.Self()->GetStackEndForInterpreter(true))) {
    ThrowStackOverflowError<kNativeStackType>(soa.Self());
    return nullptr;
  }
  auto* m = reinterpret_cast<ArtMethod*>(static_cast<uintptr_t>(backup_ptr));
  if (UNLIKELY(m == nullptr)) {
    ThrowNullPointerException("null backup ArtMethod");
    return nullptr;
  }
  uint32_t shorty_len = 0;
  const char* shorty = m->GetInterfaceMethodIfProxy(kRuntimePointerSize)->GetShorty(&shorty_len);
  if (UNLIKELY(shorty_len != 3)) {
    ThrowIllegalArgumentException("Wrong number of arguments");
    return nullptr;
  }
  uint32_t arg_buf[6];
  uint32_t idx = 0;
  if (!m->IsStatic()) {
    ObjPtr<mirror::Object> receiver = soa.Decode<mirror::Object>(java_receiver);
    if (UNLIKELY(receiver == nullptr)) {
      ThrowNullPointerException("null receiver");
      return nullptr;
    }
    arg_buf[idx++] = StackReference<mirror::Object>::FromMirrorPtr(receiver.Ptr()).AsVRegValue();
  }
  if (UNLIKELY(!AppendBackupArg(shorty[1], soa.Decode<mirror::Object>(java_a0), arg_buf, &idx))) {
    return nullptr;
  }
  if (UNLIKELY(!AppendBackupArg(shorty[2], soa.Decode<mirror::Object>(java_a1), arg_buf, &idx))) {
    return nullptr;
  }
  return FinishBackupInvoke(soa, m, shorty, arg_buf, idx);
}

NO_STACK_PROTECTOR
jobject KaitInvokeBackup(JNIEnv* env,
                         jclass /*cls*/,
                         jlong backup_ptr,
                         jobject java_receiver,
                         jobjectArray java_args) {
  ScopedFastNativeObjectAccess soa(env);
  if (UNLIKELY(__builtin_frame_address(0) < soa.Self()->GetStackEndForInterpreter(true))) {
    ThrowStackOverflowError<kNativeStackType>(soa.Self());
    return nullptr;
  }
  auto* m = reinterpret_cast<ArtMethod*>(static_cast<uintptr_t>(backup_ptr));
  if (UNLIKELY(m == nullptr)) {
    ThrowNullPointerException("null backup ArtMethod");
    return nullptr;
  }
  uint32_t shorty_len = 0;
  const char* shorty = m->GetInterfaceMethodIfProxy(kRuntimePointerSize)->GetShorty(&shorty_len);
  const uint32_t num_params = shorty_len > 0 ? shorty_len - 1 : 0;
  ObjPtr<mirror::ObjectArray<mirror::Object>> args =
      soa.Decode<mirror::ObjectArray<mirror::Object>>(java_args);
  const uint32_t provided = (args == nullptr) ? 0 : static_cast<uint32_t>(args->GetLength());
  if (UNLIKELY(provided != num_params)) {
    ThrowIllegalArgumentException("Wrong number of arguments");
    return nullptr;
  }

  uint32_t stack_buf[32];
  std::vector<uint32_t> heap_buf;
  uint32_t* arg_buf = stack_buf;
  const uint32_t max_slots = 1 + num_params * 2;
  if (UNLIKELY(max_slots > 32)) {
    heap_buf.resize(max_slots);
    arg_buf = heap_buf.data();
  }

  uint32_t idx = 0;
  if (!m->IsStatic()) {
    ObjPtr<mirror::Object> receiver = soa.Decode<mirror::Object>(java_receiver);
    if (UNLIKELY(receiver == nullptr)) {
      ThrowNullPointerException("null receiver");
      return nullptr;
    }
    arg_buf[idx++] = StackReference<mirror::Object>::FromMirrorPtr(receiver.Ptr()).AsVRegValue();
  }
  for (uint32_t i = 0; i < num_params; ++i) {
    if (UNLIKELY(!AppendBackupArg(shorty[i + 1], args->GetWithoutChecks(i), arg_buf, &idx))) {
      return nullptr;
    }
  }
  return FinishBackupInvoke(soa, m, shorty, arg_buf, idx);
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
    .hook_methods = &KaitHookMethods,
    .invoke_backup0 = &KaitInvokeBackup0,
    .invoke_backup1 = &KaitInvokeBackup1,
    .invoke_backup2 = &KaitInvokeBackup2,
    .invoke_backup = &KaitInvokeBackup,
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

bool IsKaitHooked(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return false;
  const MetaEntry* e = FindMeta(method);
  return e != nullptr && (e->flags & kMetaHooked) != 0;
}

bool IsKaitHookedOrDeoptimized(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return false;
  return FindMeta(method) != nullptr;
}

ArtMethod* ResolveKaitBackupOrSelf(ArtMethod* method) {
  if (!IsKaitActive() || method == nullptr) return method;
  const MetaEntry* e = FindMeta(method);
  return (e != nullptr && (e->flags & kMetaHooked) != 0) ? e->backup : method;
}

bool RedirectKaitEntryPointUpdate(ArtMethod** method, const void* new_code) {
  if (!IsKaitActive() || method == nullptr || *method == nullptr) return true;
  const MetaEntry* e = FindMeta(*method);
  if (e == nullptr) return true;
  if ((e->flags & kMetaHooked) != 0) {
    const MetaEntry* b = FindMeta(e->backup);
    if (b != nullptr && (b->flags & kMetaDeopt) != 0 && new_code != GetQuickToInterpreterBridge()) {
      return false;
    }
    *method = e->backup;
    return true;
  }
  return !((e->flags & kMetaDeopt) != 0 && new_code != GetQuickToInterpreterBridge());
}

}  // namespace yasvara
}  // namespace art

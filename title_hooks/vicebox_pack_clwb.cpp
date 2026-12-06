#include "vicebox_hooks.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>

extern "C" {
void ViceBoxPackClwbTrampoline();
uintptr_t ViceBoxOriginalPackClwb = 0;
}

namespace {

struct CallSite {
    uint32_t rva;
    std::array<uint8_t, 5> bytes;
};

constexpr CallSite kSites[] = {
    {0x0038FD58u, {0xE8, 0x13, 0xB9, 0xAB, 0x04}},
    {0x035B7858u, {0xE8, 0x13, 0x3E, 0x89, 0x01}},
};
constexpr uint32_t kClwbRva = 0x04E4B670u;
constexpr uint8_t kClwbEntry[] = {0x48, 0x8D, 0x44, 0x0A, 0xFF, 0x48, 0x83, 0xE1, 0xC0};
constexpr uint32_t kMaxViewBytes = 8192;
constexpr uint32_t kMaxEvents = 131072;

SRWLOCK g_logLock = SRWLOCK_INIT;
HANDLE g_log = INVALID_HANDLE_VALUE;
uint32_t g_events = 0;
LONG g_started = 0;
uintptr_t g_titleBase = 0;
using QueryStableMapping = BOOL (WINAPI*)(uint64_t*);
QueryStableMapping g_queryStableMapping = nullptr;
std::atomic<bool> g_uploadEnabled{false};

struct PendingWriteback {
    uintptr_t title = 0;
    uint32_t bytes = 0;
    uint64_t mapping = 0;
    std::array<uint8_t, kMaxViewBytes> data{};
};

thread_local PendingWriteback g_pendingWriteback{};

void WriteLine(const char* line) noexcept {
    DWORD written = 0;
    const DWORD bytes = static_cast<DWORD>(std::strlen(line));
    if (!::WriteFile(g_log, line, bytes, &written, nullptr) || written != bytes) {
        ::CloseHandle(g_log);
        g_log = INVALID_HANDLE_VALUE;
    }
}

void ReportInstall(const BoxPcXsXMemHostApiV1* host, const char* status, uint32_t site = 0) noexcept {
    char line[192]{};
    LARGE_INTEGER qpc{};
    ::QueryPerformanceCounter(&qpc);
    std::snprintf(line, sizeof(line),
        "{\"event\":\"install\",\"qpc\":%lld,\"tid\":%lu,\"site\":\"0x%x\",\"status\":\"%s\"}\n",
        qpc.QuadPart, ::GetCurrentThreadId(), site, status);
    ::AcquireSRWLockExclusive(&g_logLock);
    if (g_log != INVALID_HANDLE_VALUE) WriteLine(line);
    ::ReleaseSRWLockExclusive(&g_logLock);
    if (host && host->traceLine) host->traceLine(line);
}

// Take the hash on the CLWB caller, before the original helper and SRV bind.
// Guard unrelated or stale pointers without making the diagnostic affect execution.
const char* ReadView(uintptr_t title, uint64_t flushBytes, uintptr_t ctx,
                     uint32_t& viewBytes, uint64_t& hash, PendingWriteback* pending) noexcept {
    __try {
        const auto* data = reinterpret_cast<const uint8_t*>(ctx);
        viewBytes = *reinterpret_cast<const uint32_t*>(data + 0x70);
        const uint64_t writtenBytes = uint64_t(*reinterpret_cast<const uint32_t*>(data + 0x14)) * 4u;
        if (*reinterpret_cast<const uintptr_t*>(data + 0x68) != title || writtenBytes != flushBytes) {
            return "context-mismatch";
        }
        if (!title || !viewBytes || viewBytes > kMaxViewBytes) return "view-out-of-range";
        if (title > (std::numeric_limits<uintptr_t>::max)() - viewBytes) return "invalid-span";
        uint64_t value = 14695981039346656037ull;
        const auto* bytes = reinterpret_cast<const volatile uint8_t*>(title);
        // A SRV that extends past the CPU write is not a complete publication.
        const bool complete = pending && viewBytes <= flushBytes && (viewBytes & 3u) == 0u;
        for (uint32_t i = 0; i < viewBytes; ++i) {
            const uint8_t byte = bytes[i];
            if (complete) pending->data[i] = byte;
            value ^= byte;
            value *= 1099511628211ull;
        }
        if (complete) {
            pending->title = title;
            pending->bytes = viewBytes;
        }
        hash = value;
        return "hashed";
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return "read-failed";
    }
}

// Both sites and the veneer lie in the same title neighborhood. Find free
// allocation-granularity pages in both directions, staying within rel32 reach.
uint8_t* AllocateVeneer(uintptr_t base) noexcept {
    SYSTEM_INFO system{};
    ::GetSystemInfo(&system);
    const uintptr_t granularity = system.dwAllocationGranularity;
    const uintptr_t anchor = (base + kClwbRva) & ~(granularity - 1);
    for (uintptr_t distance = granularity; distance < 0x30000000u; distance += granularity) {
        const uintptr_t candidates[] = {anchor + distance, anchor - distance};
        for (const auto address : candidates) {
            if (address < reinterpret_cast<uintptr_t>(system.lpMinimumApplicationAddress) ||
                address > reinterpret_cast<uintptr_t>(system.lpMaximumApplicationAddress)) continue;
            auto* mem = static_cast<uint8_t*>(::VirtualAlloc(reinterpret_cast<void*>(address), 4096,
                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            if (mem) return mem;
        }
    }
    return nullptr;
}

bool ValidateImage(HMODULE mainExe, uintptr_t base) noexcept {
    if (!mainExe) return false;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(mainExe);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 4096) return false;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return nt->Signature == IMAGE_NT_SIGNATURE &&
        nt->FileHeader.TimeDateStamp == 0x6AF783D4u &&
        nt->OptionalHeader.SizeOfImage == 0x0B06D000u &&
        std::memcmp(reinterpret_cast<const void*>(base + kClwbRva), kClwbEntry, sizeof(kClwbEntry)) == 0;
}

} // namespace

extern "C" void ViceBoxRecordPackClwb(uintptr_t title, uint64_t flushBytes,
                                     uintptr_t ctx, uintptr_t returnAddress) noexcept {
    const DWORD oldError = ::GetLastError();
    LARGE_INTEGER qpc{};
    ::QueryPerformanceCounter(&qpc);
    const DWORD tid = ::GetCurrentThreadId();
    const uintptr_t site = returnAddress - g_titleBase - 5u;

    uint32_t viewBytes = 0;
    uint64_t hash = 0;
    const char* status = nullptr;
    if (g_uploadEnabled.load(std::memory_order_acquire)) {
        uint64_t before = 0, after = 0;
        g_pendingWriteback.bytes = 0;
        const bool stable = g_queryStableMapping(&before) && before != 0;
        status = ReadView(title, flushBytes, ctx, viewBytes, hash, stable ? &g_pendingWriteback : nullptr);
        if (stable && g_queryStableMapping(&after) && after == before) {
            g_pendingWriteback.mapping = before;
        } else {
            g_pendingWriteback.bytes = 0;
        }
    }
    ::AcquireSRWLockExclusive(&g_logLock);
    if (g_log != INVALID_HANDLE_VALUE && g_events < kMaxEvents) {
        if (!status) status = ReadView(title, flushBytes, ctx, viewBytes, hash, nullptr);
        char line[384]{};
        std::snprintf(line, sizeof(line),
            "{\"event\":\"clwb\",\"seq\":%u,\"qpc\":%lld,\"tid\":%lu,"
            "\"site\":\"0x%llx\",\"ctx\":\"0x%llx\",\"title\":\"0x%llx\","
            "\"flushBytes\":%llu,\"viewBytes\":%u,\"hash\":\"%016llx\",\"status\":\"%s\"}\n",
            ++g_events, qpc.QuadPart, tid, static_cast<unsigned long long>(site),
            static_cast<unsigned long long>(ctx), static_cast<unsigned long long>(title),
            static_cast<unsigned long long>(flushBytes), viewBytes,
            static_cast<unsigned long long>(hash), status);
        WriteLine(line);
    } else if (g_log != INVALID_HANDLE_VALUE && g_events == kMaxEvents) {
        ++g_events;
        WriteLine("{\"event\":\"limit\",\"status\":\"capacity-reached\"}\n");
    }
    ::ReleaseSRWLockExclusive(&g_logLock);
    ::SetLastError(oldError);
}

namespace vicebox_hooks {

int __cdecl TakeTitlePackClwbWriteback(uint64_t titleAddress, size_t bytes, void* destination) noexcept {
    if (!g_uploadEnabled.load(std::memory_order_acquire)) return 0;
    auto& pending = g_pendingWriteback;
    const size_t written = pending.bytes;
    pending.bytes = 0;
    if (!destination || written == 0 || pending.title != titleAddress || written != bytes) return 0;
    uint64_t before = 0, after = 0;
    if (!g_queryStableMapping(&before) || before != pending.mapping) return 0;
    // A pointer reused by the title must still contain this publication.
    __try {
        if (std::memcmp(reinterpret_cast<const void*>(pending.title), pending.data.data(), written) != 0) return 0;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return 0;
    }
    if (!g_queryStableMapping(&after) || after != before) return 0;
    std::memcpy(destination, pending.data.data(), written);
    return 1;
}

void InstallTitlePackClwbHooks(HMODULE mainExe, const BoxPcXsXMemHostApiV1* host) noexcept {
    const auto enabled = [](const wchar_t* name) noexcept {
        wchar_t value[2]{};
        return ::GetEnvironmentVariableW(name, value, 2) == 1 && value[0] == L'1';
    };
    const bool trace = enabled(L"PC_COMPAT_VICEBOX_PACK_CLWB_TRACE");
    const bool upload = enabled(L"PC_COMPAT_VICEBOX_PACK_CLWB_UPLOAD");
    if ((!trace && !upload) || ::InterlockedCompareExchange(&g_started, 1, 0) != 0) return;

    if (trace) {
        wchar_t path[4096]{};
        constexpr wchar_t suffix[] = L"\\pack-clwb-events.jsonl";
        const DWORD len = ::GetEnvironmentVariableW(L"PC_COMPAT_D3D12_CAPTURE_GBUFFER_DIR",
            path, static_cast<DWORD>(std::size(path)));
        if (!len || len >= std::size(path) || len + std::size(suffix) > std::size(path)) {
            ReportInstall(host, "capture-path-unavailable");
        } else {
            ::CreateDirectoryW(path, nullptr);
            std::memcpy(path + len, suffix, sizeof(suffix));
            g_log = ::CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
                FILE_ATTRIBUTE_NORMAL, nullptr);
            if (g_log == INVALID_HANDLE_VALUE) ReportInstall(host, "capture-open-failed");
        }
        if (!upload && g_log == INVALID_HANDLE_VALUE) return;
    }
    ReportInstall(host, "begin");

    const uintptr_t base = reinterpret_cast<uintptr_t>(mainExe);
    if (!ValidateImage(mainExe, base)) {
        ReportInstall(host, "title-build-mismatch");
        return;
    }
    if (!::IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE)) {
        ReportInstall(host, "avx-unavailable");
        return;
    }
    for (const auto& site : kSites) {
        if (std::memcmp(reinterpret_cast<const void*>(base + site.rva), site.bytes.data(), site.bytes.size()) != 0) {
            ReportInstall(host, "callsite-mismatch", site.rva);
            return;
        }
    }
    auto* veneer = AllocateVeneer(base);
    if (!veneer) {
        ReportInstall(host, "near-allocation-failed");
        return;
    }

    // The veneer jumps to the DLL without changing the title's registers.
    const uint8_t jump[] = {0xFF, 0x25, 0, 0, 0, 0};
    const uintptr_t trampoline = reinterpret_cast<uintptr_t>(&ViceBoxPackClwbTrampoline);
    std::memcpy(veneer, jump, sizeof(jump));
    std::memcpy(veneer + sizeof(jump), &trampoline, sizeof(trampoline));
    DWORD saved = 0;
    if (!::VirtualProtect(veneer, 4096, PAGE_EXECUTE_READ, &saved) ||
        !::FlushInstructionCache(::GetCurrentProcess(), veneer, 4096)) {
        ::VirtualFree(veneer, 0, MEM_RELEASE);
        ReportInstall(host, "veneer-protection-failed");
        return;
    }

    DWORD originalProtection[std::size(kSites)]{};
    int32_t displacements[std::size(kSites)]{};
    for (size_t i = 0; i < std::size(kSites); ++i) {
        const auto* code = reinterpret_cast<uint8_t*>(base + kSites[i].rva);
        const int64_t distance = reinterpret_cast<int64_t>(veneer) - reinterpret_cast<int64_t>(code + 5);
        if (distance < INT32_MIN || distance > INT32_MAX) {
            ::VirtualFree(veneer, 0, MEM_RELEASE);
            ReportInstall(host, "veneer-out-of-range", kSites[i].rva);
            return;
        }
        displacements[i] = static_cast<int32_t>(distance);
    }
    for (size_t i = 0; i < std::size(kSites); ++i) {
        auto* code = reinterpret_cast<uint8_t*>(base + kSites[i].rva);
        if (::VirtualProtect(code, 5, PAGE_EXECUTE_READWRITE, &originalProtection[i])) continue;
        for (size_t j = 0; j < i; ++j) {
            ::VirtualProtect(reinterpret_cast<void*>(base + kSites[j].rva), 5, originalProtection[j], &saved);
        }
        ::VirtualFree(veneer, 0, MEM_RELEASE);
        ReportInstall(host, "site-protection-failed", kSites[i].rva);
        return;
    }

    g_titleBase = base;
    if (upload) {
        if (HMODULE xmem = ::GetModuleHandleW(L"xmem.dll")) {
            g_queryStableMapping = reinterpret_cast<QueryStableMapping>(
                ::GetProcAddress(xmem, "XMemCompatTryGetStableMappingGeneration"));
        }
        if (!g_queryStableMapping) ReportInstall(host, "writeback-mapping-api-unavailable");
        g_uploadEnabled.store(g_queryStableMapping != nullptr, std::memory_order_release);
    }
    ViceBoxOriginalPackClwb = base + kClwbRva;
    for (size_t i = 0; i < std::size(kSites); ++i) {
        auto* code = reinterpret_cast<uint8_t*>(base + kSites[i].rva);
        // Both call instructions start on an eight-byte boundary. Atomically
        // replace the displacement while preserving the opcode and trailing bytes.
        LONG64 original = 0;
        LONG64 replacement = 0;
        std::memcpy(&original, code, sizeof(original));
        std::memcpy(&replacement, &original, sizeof(replacement));
        std::memcpy(reinterpret_cast<uint8_t*>(&replacement) + 1, &displacements[i], sizeof(displacements[i]));
        const bool changed = std::memcmp(&original, kSites[i].bytes.data(), kSites[i].bytes.size()) == 0 &&
            ::InterlockedCompareExchange64(reinterpret_cast<volatile LONG64*>(code), replacement, original) == original;
        const BOOL flushed = changed && ::FlushInstructionCache(::GetCurrentProcess(), code, 5);
        const BOOL restored = ::VirtualProtect(code, 5, originalProtection[i], &saved);
        ReportInstall(host, !changed ? "callsite-changed" :
            (flushed && restored ? "installed" : "site-finalize-failed"), kSites[i].rva);
    }
}

} // namespace vicebox_hooks

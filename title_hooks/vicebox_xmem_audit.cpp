#include "vicebox_hooks.h"

#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace vicebox_hooks {
namespace {

// Opt-in diagnostic probe on Americas v1.0.2.1 buddy_free (RVA 0x221B7D0) and
// ref/unref helpers (0x931E0 / 0xE8890), gated on PC_COMPAT_XMEM_AUDIT_BUDDY_FREE=1.
constexpr uint32_t kXMemOpBuddyFree = 9u;

const BoxPcXsXMemHostApiV1* g_xmemHost = nullptr;
uintptr_t g_buddyFreeExeBase = 0;
uintptr_t g_buddyFreeExeEnd = 0;
void*     g_buddyFreeTrampoline = nullptr;

struct BuddyRefEvent {
    uint64_t seq;
    uint64_t oldEntry;
    uint32_t vaIdx;
    uint32_t blockHead;
    uint32_t tid;
    uint32_t rva0;
    uint32_t rva1;
    uint32_t rva2;
    uint16_t kind;
    uint16_t delta;
};

constexpr size_t kBuddyRefRingCapacity = 262144u;
BuddyRefEvent*        g_buddyRefRing = nullptr;
std::atomic<uint64_t> g_buddyRefSeq{0};

void TraceFormatted(const char* fmt, ...) noexcept
{
    if (!g_xmemHost || !g_xmemHost->traceLine) {
        return;
    }
    char buf[512]{};
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    g_xmemHost->traceLine(buf);
}

void ScanStackReturnRvas(const uintptr_t* entryRsp, uintptr_t exeBase, uintptr_t exeEnd,
                         uint32_t& outRva0, uint32_t& outRva1, uint32_t& outRva2) noexcept
{
    outRva0 = 0u;
    outRva1 = 0u;
    outRva2 = 0u;
    if (!entryRsp || exeBase == 0 || exeEnd <= exeBase) {
        return;
    }
    const uintptr_t ret0 = entryRsp[0];
    if (ret0 >= exeBase && ret0 < exeEnd) {
        outRva0 = static_cast<uint32_t>(ret0 - exeBase);
    }
    uint32_t* extras[2] = { &outRva1, &outRva2 };
    size_t found = 0u;
    for (size_t i = 1u; i <= 48u && found < 2u; ++i) {
        const uintptr_t val = entryRsp[i];
        if (val < exeBase + 8u || val >= exeEnd) {
            continue;
        }
        const auto* p = reinterpret_cast<const uint8_t*>(val);
        const bool looksLikeCall = (p[-5] == 0xE8u) || (p[-2] == 0xFFu) || (p[-3] == 0xFFu) || (p[-6] == 0xFFu);
        if (!looksLikeCall) {
            continue;
        }
        const uint32_t rva = static_cast<uint32_t>(val - exeBase);
        if (rva == outRva0 || (found == 1u && rva == outRva1)) {
            continue;
        }
        *extras[found++] = rva;
    }
}

void RecordBuddyRefEvent(uint16_t kind, uint32_t vaIdx, uint16_t delta, const uintptr_t* entryRsp) noexcept
{
    BuddyRefEvent* ring = g_buddyRefRing;
    const uintptr_t exeBase = g_buddyFreeExeBase;
    const uintptr_t exeEnd = g_buddyFreeExeEnd;
    if (!ring || exeBase == 0 || exeEnd <= exeBase) {
        return;
    }
    uint64_t entryVal = 0ull;
    uint32_t blockHead = vaIdx;
    const uint64_t* buddyTable = *reinterpret_cast<const uint64_t* const*>(exeBase + 0x71BFB08u);
    if (buddyTable) {
        const uint64_t raw = buddyTable[vaIdx];
        const uint32_t ord = static_cast<uint32_t>((raw >> 15u) & 0x1Fu);
        blockHead = (ord < 0x18u) ? (vaIdx & (~0u << ord)) : vaIdx;
        entryVal = buddyTable[blockHead];
    }
    uint32_t rva0 = 0u, rva1 = 0u, rva2 = 0u;
    ScanStackReturnRvas(entryRsp, exeBase, exeEnd, rva0, rva1, rva2);
    const uint64_t seq = g_buddyRefSeq.fetch_add(1ull, std::memory_order_relaxed);
    BuddyRefEvent& ev = ring[seq & (kBuddyRefRingCapacity - 1u)];
    ev.seq = seq + 1ull;
    ev.oldEntry = entryVal;
    ev.vaIdx = vaIdx;
    ev.blockHead = blockHead;
    ev.tid = ::GetCurrentThreadId();
    ev.rva0 = rva0;
    ev.rva1 = rva1;
    ev.rva2 = rva2;
    ev.kind = kind;
    ev.delta = delta;
}

extern "C" __declspec(noinline) void WINAPI OnBuddyRefProbe(uint32_t vaIdx, uint32_t delta, const uintptr_t* entryRsp) noexcept
{
    RecordBuddyRefEvent(1u, vaIdx, static_cast<uint16_t>(delta & 0xFFFFu), entryRsp);
}

extern "C" __declspec(noinline) void WINAPI OnBuddyUnrefProbe(uint32_t vaIdx, uint32_t /*unused*/, const uintptr_t* entryRsp) noexcept
{
    RecordBuddyRefEvent(2u, vaIdx, 1u, entryRsp);
}

void DumpBuddyRefHistory(uint32_t targetVaIdx, uint32_t targetOrd) noexcept
{
    BuddyRefEvent* ring = g_buddyRefRing;
    if (!ring) {
        return;
    }
    const uint32_t span = (targetOrd < 0x18u) ? (1u << targetOrd) : 1u;
    const uint64_t total = g_buddyRefSeq.load(std::memory_order_relaxed);
    const uint64_t count = (total < kBuddyRefRingCapacity) ? total : kBuddyRefRingCapacity;
    const uint64_t start = total - count;
    uint32_t dumped = 0u;
    TraceFormatted("[vicebox_hooks][xmem] BUDDY_HISTORY_BEGIN vaIdx=0x%X span=%u totalRefEvents=%llu",
                   targetVaIdx, span, static_cast<unsigned long long>(total));
    for (uint64_t i = start; i < total; ++i) {
        const BuddyRefEvent ev = ring[i & (kBuddyRefRingCapacity - 1u)];
        const bool matchVa = (ev.vaIdx >= targetVaIdx && ev.vaIdx < targetVaIdx + span);
        const bool matchHead = (ev.blockHead >= targetVaIdx && ev.blockHead < targetVaIdx + span);
        if (!matchVa && !matchHead) {
            continue;
        }
        const uint32_t ord = static_cast<uint32_t>((ev.oldEntry >> 15u) & 0x1Fu);
        const uint32_t rc = static_cast<uint32_t>(ev.oldEntry & 0x7FFFu);
        const uint64_t pfn = (ev.oldEntry >> 20u) & 0x1FFFFFull;
        const uint32_t cpu = static_cast<uint32_t>((ev.oldEntry >> 62u) & 1u);
        const uint32_t gpu = static_cast<uint32_t>((ev.oldEntry >> 63u) & 1u);
        TraceFormatted(
            "[vicebox_hooks][xmem]   #%llu %s tid=0x%X vaIdx=0x%X head=0x%X d=%u old(rc=0x%X ord=%u pfn=0x%llX c=%u g=%u) rva=%X/%X/%X",
            static_cast<unsigned long long>(ev.seq),
            ev.kind == 1u ? "REF  " : "UNREF",
            ev.tid, ev.vaIdx, ev.blockHead, static_cast<unsigned>(ev.delta),
            rc, ord, static_cast<unsigned long long>(pfn), cpu, gpu,
            ev.rva0, ev.rva1, ev.rva2);
        if (++dumped >= 48u) {
            break;
        }
    }
    TraceFormatted("[vicebox_hooks][xmem] BUDDY_HISTORY_END vaIdx=0x%X dumped=%u", targetVaIdx, dumped);
}

extern "C" __declspec(noinline) void WINAPI OnBuddyFreeProbe(uint32_t vaIdx, const uintptr_t* entryRsp) noexcept
{
    const uintptr_t exeBase = g_buddyFreeExeBase;
    const uintptr_t exeEnd = g_buddyFreeExeEnd;
    if (exeBase == 0 || exeEnd <= exeBase) {
        return;
    }
    uint32_t rva0 = 0u, rva1 = 0u, rva2 = 0u;
    ScanStackReturnRvas(entryRsp, exeBase, exeEnd, rva0, rva1, rva2);
    uint64_t buddyEntry = 0ull;
    const uint64_t* buddyTable = *reinterpret_cast<const uint64_t* const*>(exeBase + 0x71BFB08u);
    if (buddyTable) {
        buddyEntry = buddyTable[vaIdx];
    }
    const uint32_t order = static_cast<uint32_t>((buddyEntry >> 15u) & 0x1Fu);
    const uint32_t cpuBit = static_cast<uint32_t>((buddyEntry >> 62u) & 1u);
    const uint32_t gpuBit = static_cast<uint32_t>((buddyEntry >> 63u) & 1u);
    const uint64_t pfnSlot = (buddyEntry >> 20u) & 0x1FFFFFull;
    const uint64_t poolABase = (g_xmemHost && g_xmemHost->getPoolABase) ? g_xmemHost->getPoolABase() : 0ull;
    const uint64_t va = poolABase + (static_cast<uint64_t>(vaIdx) << 16u);
    const uint64_t packedRvas = static_cast<uint64_t>(rva0) | (static_cast<uint64_t>(rva1) << 32u);
    const uint32_t aux1 = order | (cpuBit << 8u) | (gpuBit << 9u);
    if (g_xmemHost && g_xmemHost->recordAuditEvent) {
        g_xmemHost->recordAuditEvent(kXMemOpBuddyFree, va, pfnSlot, packedRvas, aux1, rva2);
    }

    const bool isFlushCall = (rva0 == 0x221BAC6u);
    const bool isOpcode5WithCpu = isFlushCall && (rva1 == 0xF2CAA0u) && (cpuBit != 0u);
    if (!isFlushCall || isOpcode5WithCpu) {
        static std::atomic<uint64_t> s_suspectCount{0};
        const uint64_t idx = s_suspectCount.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
        if (idx <= 32ull || (idx & (idx - 1ull)) == 0ull) {
            TraceFormatted(
                "[vicebox_hooks][xmem] SUSPECT_BUDDY_FREE #%llu va=0x%llX vaIdx=0x%X ord=%u cpu=%u gpu=%u pfnSlot=0x%llX rva0=0x%X rva1=0x%X rva2=0x%X",
                static_cast<unsigned long long>(idx),
                static_cast<unsigned long long>(va),
                vaIdx, order, cpuBit, gpuBit,
                static_cast<unsigned long long>(pfnSlot),
                rva0, rva1, rva2);
        }
        if (pfnSlot != 0x1FFFFFull) {
            static std::atomic<uint32_t> s_histDumps{0};
            if (s_histDumps.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                DumpBuddyRefHistory(vaIdx, order);
            }
        }
    }
}

} // namespace

void __cdecl InstallTitleXMemProbes(
    HMODULE mainExe,
    const BoxPcXsXMemHostApiV1* host) noexcept
{
    if (!mainExe || !host || host->structSize < sizeof(BoxPcXsXMemHostApiV1)) {
        return;
    }
    wchar_t envBuf[8]{};
    if (::GetEnvironmentVariableW(L"PC_COMPAT_XMEM_AUDIT_BUDDY_FREE", envBuf, 8u) != 1u || envBuf[0] != L'1') {
        return;
    }
    g_xmemHost = host;

    const auto base = reinterpret_cast<uintptr_t>(mainExe);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) {
        return;
    }
    constexpr DWORD kExpectedTimestamp = 0x6AF783D4u;
    constexpr DWORD kExpectedImageSize = 0x0B06D000u;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + static_cast<uintptr_t>(dos->e_lfanew));
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->FileHeader.TimeDateStamp != kExpectedTimestamp ||
        nt->OptionalHeader.SizeOfImage != kExpectedImageSize) {
        return;
    }
    constexpr uint8_t kExpectedPrologue[16] = {
        0x41u, 0x57u, 0x41u, 0x56u, 0x41u, 0x55u, 0x41u, 0x54u,
        0x56u, 0x57u, 0x55u, 0x53u, 0x48u, 0x83u, 0xECu, 0x28u,
    };
    auto* target = reinterpret_cast<uint8_t*>(base + 0x221B7D0u);
    if (std::memcmp(target, kExpectedPrologue, sizeof(kExpectedPrologue)) != 0) {
        return;
    }
    void* mem = ::VirtualAlloc(nullptr, 4096u, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
    if (!mem) {
        return;
    }
    g_buddyFreeExeBase = base;
    g_buddyFreeExeEnd = base + static_cast<uintptr_t>(nt->OptionalHeader.SizeOfImage);
    g_buddyFreeTrampoline = mem;

    auto* p = static_cast<uint8_t*>(mem);
    std::memcpy(p, kExpectedPrologue, sizeof(kExpectedPrologue));
    p += sizeof(kExpectedPrologue);
    const uint8_t saveAndLoad[] = {
        0x51u, 0x52u, 0x41u, 0x50u, 0x41u, 0x51u, 0x50u, 0x41u, 0x52u, 0x41u, 0x53u,
        0x48u, 0x83u, 0xECu, 0x28u,
        0x48u, 0x8Du, 0x94u, 0x24u, 0xC8u, 0x00u, 0x00u, 0x00u,
        0x48u, 0xB8u,
    };
    std::memcpy(p, saveAndLoad, sizeof(saveAndLoad));
    p += sizeof(saveAndLoad);
    const uint64_t probeAddr = reinterpret_cast<uint64_t>(&OnBuddyFreeProbe);
    std::memcpy(p, &probeAddr, sizeof(probeAddr));
    p += sizeof(probeAddr);
    const uint8_t callAndRestore[] = {
        0xFFu, 0xD0u,
        0x48u, 0x83u, 0xC4u, 0x28u,
        0x41u, 0x5Bu, 0x41u, 0x5Au, 0x58u, 0x41u, 0x59u, 0x41u, 0x58u, 0x5Au, 0x59u,
        0xFFu, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u,
    };
    std::memcpy(p, callAndRestore, sizeof(callAndRestore));
    p += sizeof(callAndRestore);
    const uint64_t resumeAddr = static_cast<uint64_t>(base + 0x221B7E0u);
    std::memcpy(p, &resumeAddr, sizeof(resumeAddr));
    ::FlushInstructionCache(::GetCurrentProcess(), mem, 128u);

    g_buddyRefRing = static_cast<BuddyRefEvent*>(
        ::VirtualAlloc(nullptr, kBuddyRefRingCapacity * sizeof(BuddyRefEvent), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));

    auto installLeafHook = [&](uint32_t rva, const uint8_t* expected, size_t patchLen,
                               uint8_t* trampStart, void* callbackFn,
                               uint8_t loadRegOpcode, const uint8_t* tailInstr, size_t tailLen) -> bool {
        auto* fnTarget = reinterpret_cast<uint8_t*>(base + rva);
        if (std::memcmp(fnTarget, expected, patchLen) != 0) {
            return false;
        }
        uint8_t* q = trampStart;
        const uint8_t saveLeaf[] = {
            0x51u, 0x52u, 0x41u, 0x50u, 0x41u, 0x51u, 0x50u, 0x41u, 0x52u, 0x41u, 0x53u,
            0x48u, 0x83u, 0xECu, 0x20u,
            0x4Cu, 0x8Du, 0x44u, 0x24u, 0x58u,
            0x48u, 0xB8u,
        };
        std::memcpy(q, saveLeaf, sizeof(saveLeaf));
        q += sizeof(saveLeaf);
        const uint64_t cbAddr = reinterpret_cast<uint64_t>(callbackFn);
        std::memcpy(q, &cbAddr, sizeof(cbAddr));
        q += sizeof(cbAddr);
        const uint8_t restoreLeaf[] = {
            0xFFu, 0xD0u,
            0x48u, 0x83u, 0xC4u, 0x20u,
            0x41u, 0x5Bu, 0x41u, 0x5Au, 0x58u, 0x41u, 0x59u, 0x41u, 0x58u, 0x5Au, 0x59u,
        };
        std::memcpy(q, restoreLeaf, sizeof(restoreLeaf));
        q += sizeof(restoreLeaf);
        const uint64_t buddyTablePtrAddr = static_cast<uint64_t>(base + 0x71BFB08u);
        q[0] = 0x48u;
        q[1] = loadRegOpcode;
        std::memcpy(q + 2, &buddyTablePtrAddr, sizeof(buddyTablePtrAddr));
        q += 10u;
        q[0] = 0x48u;
        q[1] = 0x8Bu;
        q[2] = (loadRegOpcode == 0xB8u) ? 0x00u : 0x12u;
        q += 3u;
        std::memcpy(q, tailInstr, tailLen);
        q += tailLen;
        const uint8_t jmpAbs[6] = { 0xFFu, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u };
        std::memcpy(q, jmpAbs, sizeof(jmpAbs));
        q += sizeof(jmpAbs);
        const uint64_t contAddr = static_cast<uint64_t>(base + rva + patchLen);
        std::memcpy(q, &contAddr, sizeof(contAddr));
        q += sizeof(contAddr);
        ::FlushInstructionCache(::GetCurrentProcess(), trampStart, static_cast<SIZE_T>(q - trampStart));

        DWORD oldLeafProt = 0;
        if (!::VirtualProtect(fnTarget, patchLen, PAGE_EXECUTE_READWRITE, &oldLeafProt)) {
            return false;
        }
        uint8_t patch[20]{};
        patch[0] = 0xFFu;
        patch[1] = 0x25u;
        const uint64_t trampTarget = reinterpret_cast<uint64_t>(trampStart);
        std::memcpy(patch + 6, &trampTarget, sizeof(trampTarget));
        for (size_t i = 14u; i < patchLen; ++i) {
            patch[i] = 0x90u;
        }
        std::memcpy(fnTarget, patch, patchLen);
        ::FlushInstructionCache(::GetCurrentProcess(), fnTarget, patchLen);
        DWORD dummyLeaf = 0;
        ::VirtualProtect(fnTarget, patchLen, oldLeafProt, &dummyLeaf);
        return true;
    };

    if (g_buddyRefRing) {
        constexpr uint8_t kRefPrologue[16] = {
            0x48u, 0x8Bu, 0x05u, 0x21u, 0xC9u, 0x12u, 0x07u,
            0x41u, 0x89u, 0xC8u,
            0x41u, 0xB9u, 0x0Fu, 0x05u, 0x00u, 0x00u,
        };
        constexpr uint8_t kUnrefPrologue[17] = {
            0x48u, 0x8Bu, 0x15u, 0x71u, 0x72u, 0x0Du, 0x07u,
            0x89u, 0xC8u,
            0x89u, 0xC9u,
            0x41u, 0xB8u, 0x0Fu, 0x05u, 0x00u, 0x00u,
        };
        (void)installLeafHook(
            0x931E0u, kRefPrologue, sizeof(kRefPrologue),
            static_cast<uint8_t*>(mem) + 256u, reinterpret_cast<void*>(&OnBuddyRefProbe),
            0xB8u, kRefPrologue + 7u, sizeof(kRefPrologue) - 7u);
        (void)installLeafHook(
            0xE8890u, kUnrefPrologue, sizeof(kUnrefPrologue),
            static_cast<uint8_t*>(mem) + 512u, reinterpret_cast<void*>(&OnBuddyUnrefProbe),
            0xBAu, kUnrefPrologue + 7u, sizeof(kUnrefPrologue) - 7u);
    }

    DWORD oldProt = 0;
    if (::VirtualProtect(target, 16u, PAGE_EXECUTE_READWRITE, &oldProt)) {
        uint8_t jmpPatch[16] = {
            0xFFu, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0x90u, 0x90u,
        };
        const uint64_t trampAddr = reinterpret_cast<uint64_t>(mem);
        std::memcpy(jmpPatch + 6, &trampAddr, sizeof(trampAddr));
        std::memcpy(target, jmpPatch, sizeof(jmpPatch));
        ::FlushInstructionCache(::GetCurrentProcess(), target, 16u);
        DWORD dummy = 0;
        ::VirtualProtect(target, 16u, oldProt, &dummy);
    }
}

} // namespace vicebox_hooks

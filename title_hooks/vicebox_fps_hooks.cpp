#include "vicebox_hooks.h"

#include <array>
#include <atomic>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwctype>

namespace vicebox_hooks {
namespace {

// Opt-in FPS cap unlock hook for Americas v1.0.2.1 (game_scarlett_master.exe).
// Disabled by default (strictly gated on VICEBOX_UNLOCK_FPS).
//
// Target build metadata:
//   PE TimeDateStamp = 0x6AF783D4, SizeOfImage = 0x0B06D000.
//
// How the title enforces 30 FPS:
//   1) +0x1E0FC62 (in +0x1E0FB30) and +0x224359A (in +0x22434A0) load the
//      graphics-settings frame rate (+0x210) into EAX and compute frame_us
//      (stored at +0x98F84AC), which drives SetFrameIntervalX and the title's
//      own QPC frame limiter (+0x120530).
//   2) +0x2241FDB (in +0x2241FD0) reads +0x210 to compute the minimum timer
//      simulation step (1 / rate at +0x6849844). Patching sites 1 & 2 without
//      site 3 causes simulation timers to advance at least 1/30 s per frame.
//
// All three sites are verified atomically (PE build + full SHA-256 + leading
// opcode bytes) before any page protection changes or bytes are modified.

constexpr DWORD kExpectedTimestamp = 0x6AF783D4u;
constexpr DWORD kExpectedImageSize = 0x0B06D000u;

enum class FpsPatchKind : uint8_t {
    SettingsRateLoad, // mov eax, [reg+0x210] (6B) -> mov eax, rate ; nop
    SimMinStepRate,   // cmp dword ptr [rax+0x210], 0 (7B) -> mov eax, simRate ; jmp +13
};

struct FpsPatchSite {
    const char* name;
    uint32_t rva;
    size_t verifyLen;
    size_t patchLen;
    FpsPatchKind kind;
    std::array<uint8_t, 7> expectedHead;
    std::array<uint8_t, 32> expectedSha256;
};

constexpr std::array<FpsPatchSite, 3> kFpsPatchSites = {{
    {
        "settings_apply_a",
        0x01E0FC62u,
        56u,
        6u,
        FpsPatchKind::SettingsRateLoad,
        {0x8Bu, 0x87u, 0x10u, 0x02u, 0x00u, 0x00u, 0x00u},
        {
            0x9Au, 0x39u, 0x0Eu, 0x39u, 0x6Eu, 0x2Du, 0xB6u, 0xD5u,
            0x84u, 0x93u, 0x27u, 0xAFu, 0x85u, 0x02u, 0xEAu, 0x08u,
            0xEAu, 0x54u, 0x21u, 0xFBu, 0xCAu, 0xA4u, 0xC3u, 0xB8u,
            0x34u, 0xFBu, 0x2Cu, 0x4Du, 0x97u, 0x9Bu, 0x6Cu, 0xD2u,
        },
    },
    {
        "settings_apply_b",
        0x0224359Au,
        58u,
        6u,
        FpsPatchKind::SettingsRateLoad,
        {0x8Bu, 0x86u, 0x10u, 0x02u, 0x00u, 0x00u, 0x00u},
        {
            0x74u, 0x2Cu, 0x6Cu, 0x4Fu, 0x1Au, 0xE9u, 0x01u, 0x22u,
            0x76u, 0xA7u, 0xFFu, 0x55u, 0x02u, 0xBAu, 0xE3u, 0x9Eu,
            0xB7u, 0xFDu, 0xBBu, 0xD3u, 0xEFu, 0xDEu, 0x32u, 0x06u,
            0xB3u, 0xD6u, 0xA6u, 0x90u, 0x79u, 0xCAu, 0x2Au, 0x72u,
        },
    },
    {
        "sim_min_step_rate",
        0x02241FDBu,
        25u,
        7u,
        FpsPatchKind::SimMinStepRate,
        {0x83u, 0xB8u, 0x10u, 0x02u, 0x00u, 0x00u, 0x00u},
        {
            0xFDu, 0x4Au, 0x11u, 0x74u, 0xCEu, 0x20u, 0x1Bu, 0x51u,
            0xD6u, 0x3Du, 0xCEu, 0x67u, 0x9Du, 0xD1u, 0x87u, 0xD4u,
            0x63u, 0x33u, 0x9Fu, 0x22u, 0x52u, 0x52u, 0xD5u, 0x6Du,
            0x22u, 0x1Eu, 0xC9u, 0x72u, 0x17u, 0xCFu, 0xB6u, 0x2Au,
        },
    },
}};

struct SavedPatchState {
    std::atomic<bool> installed{false};
    uintptr_t imageBase = 0;
    std::array<std::array<uint8_t, 7>, kFpsPatchSites.size()> originalBytes{};
};

SavedPatchState g_fpsState{};

constexpr uint32_t Rotr32(uint32_t value, uint32_t bits) noexcept
{
    return (value >> bits) | (value << (32u - bits));
}

// Compact RFC 6234 SHA-256 to avoid extra runtime DLL imports (kernel32.lib only).
std::array<uint8_t, 32> ComputeSha256(const uint8_t* data, size_t len) noexcept
{
    static constexpr uint32_t kRoundK[64] = {
        0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
        0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
        0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
        0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
        0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
        0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
        0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
        0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
    };

    uint32_t h[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
    };

    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64]{};
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u)  |
                   (static_cast<uint32_t>(block[i * 4u + 3u]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = Rotr32(w[i - 15u], 7u) ^ Rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = Rotr32(w[i - 2u], 17u) ^ Rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = Rotr32(e, 6u) ^ Rotr32(e, 11u) ^ Rotr32(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = k + s1 + ch + kRoundK[i] + w[i];
            const uint32_t s0 = Rotr32(a, 2u) ^ Rotr32(a, 13u) ^ Rotr32(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            k = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += k;
    };

    size_t offset = 0u;
    while (len - offset >= 64u) {
        compress(data + offset);
        offset += 64u;
    }

    uint8_t tail[128]{};
    const size_t rem = len - offset;
    if (rem > 0u) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;
    const size_t paddedLen = (rem < 56u) ? 64u : 128u;
    const uint64_t bitLen = static_cast<uint64_t>(len) * 8ull;
    for (size_t i = 0; i < 8u; ++i) {
        tail[paddedLen - 1u - i] = static_cast<uint8_t>((bitLen >> (i * 8u)) & 0xFFu);
    }
    compress(tail);
    if (paddedLen == 128u) {
        compress(tail + 64u);
    }

    std::array<uint8_t, 32> digest{};
    for (size_t i = 0; i < 8u; ++i) {
        digest[i * 4u + 0u] = static_cast<uint8_t>((h[i] >> 24u) & 0xFFu);
        digest[i * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16u) & 0xFFu);
        digest[i * 4u + 2u] = static_cast<uint8_t>((h[i] >> 8u) & 0xFFu);
        digest[i * 4u + 3u] = static_cast<uint8_t>(h[i] & 0xFFu);
    }
    return digest;
}

void TraceFormatted(const BoxPcXsXMemHostApiV1* host, const char* fmt, ...) noexcept
{
    if (!host || !host->traceLine) {
        return;
    }
    char buf[384]{};
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    host->traceLine(buf);
}

// Parse VICEBOX_UNLOCK_FPS (off / unset by default):
//   unset / "" / "0" / "off" / "false"        -> disabled (returns false)
//   "1" / "on" / "true" / "unlock" / "unlimited" -> enabled, outTargetRate = 0 (title's "no limit", simRate = 1000)
//   "<N>" where 1 <= N <= 1000                -> enabled, outTargetRate = N (e.g. 60, 90, 120)
bool ParseUnlockFpsEnv(uint32_t& outTargetRate) noexcept
{
    outTargetRate = 0u;
    wchar_t raw[64]{};
    const DWORD len = ::GetEnvironmentVariableW(L"VICEBOX_UNLOCK_FPS", raw, static_cast<DWORD>(std::size(raw)));
    if (len == 0u || len >= std::size(raw)) {
        return false;
    }

    size_t start = 0u;
    size_t end = len;
    while (start < end && std::iswspace(raw[start])) {
        ++start;
    }
    while (end > start && std::iswspace(raw[end - 1u])) {
        --end;
    }
    if (start == end) {
        return false;
    }

    wchar_t norm[64]{};
    const size_t normLen = end - start;
    for (size_t i = 0; i < normLen; ++i) {
        norm[i] = static_cast<wchar_t>(std::towlower(raw[start + i]));
    }
    norm[normLen] = L'\0';

    if (std::wcscmp(norm, L"0") == 0 ||
        std::wcscmp(norm, L"off") == 0 ||
        std::wcscmp(norm, L"false") == 0 ||
        std::wcscmp(norm, L"no") == 0) {
        return false;
    }
    if (std::wcscmp(norm, L"1") == 0 ||
        std::wcscmp(norm, L"on") == 0 ||
        std::wcscmp(norm, L"true") == 0 ||
        std::wcscmp(norm, L"unlock") == 0 ||
        std::wcscmp(norm, L"unlimited") == 0) {
        outTargetRate = 0u; // Title's own "no limit" (frame_us = 1000, simRate = 1000)
        return true;
    }

    uint32_t parsed = 0u;
    for (size_t i = 0; i < normLen; ++i) {
        if (norm[i] < L'0' || norm[i] > L'9') {
            return false;
        }
        parsed = parsed * 10u + static_cast<uint32_t>(norm[i] - L'0');
        if (parsed > 1000u) {
            return false;
        }
    }
    if (parsed < 2u || parsed > 1000u) {
        return false;
    }
    outTargetRate = parsed;
    return true;
}

void BuildReplacementBytes(FpsPatchKind kind, uint32_t targetRate, uint8_t out[7]) noexcept
{
    std::memset(out, 0, 7u);
    if (kind == FpsPatchKind::SettingsRateLoad) {
        // mov eax, targetRate ; nop (6 bytes)
        out[0] = 0xB8u;
        std::memcpy(out + 1u, &targetRate, sizeof(targetRate));
        out[5] = 0x90u;
    } else {
        // mov eax, simRate ; jmp short +13 (7 bytes, lands on vcvtsi2ss at +20)
        const uint32_t simRate = (targetRate == 0u || targetRate > 1000u) ? 1000u : targetRate;
        out[0] = 0xB8u;
        std::memcpy(out + 1u, &simRate, sizeof(simRate));
        out[5] = 0xEBu;
        out[6] = 0x0Du;
    }
}

struct PageProtGuard {
    void* addr = nullptr;
    DWORD oldProt = 0;
};

void RestorePageProtections(const PageProtGuard* guards, size_t count) noexcept
{
    for (size_t i = count; i > 0u; --i) {
        DWORD dummy = 0;
        (void)::VirtualProtect(guards[i - 1u].addr, 1u, guards[i - 1u].oldProt, &dummy);
    }
}

} // namespace

void __cdecl InstallTitleFpsUnlockHook(
    HMODULE mainExe,
    const BoxPcXsXMemHostApiV1* host) noexcept
{
    // Strictly opt-in: disabled unless VICEBOX_UNLOCK_FPS is explicitly enabled.
    uint32_t targetRate = 0u;
    if (!ParseUnlockFpsEnv(targetRate)) {
        return;
    }
    if (!mainExe || g_fpsState.installed.load(std::memory_order_acquire)) {
        return;
    }

    const auto base = reinterpret_cast<uintptr_t>(mainExe);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x10000) {
        TraceFormatted(host, "[vicebox_hooks][fps] skipped: invalid DOS header");
        return;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + static_cast<uintptr_t>(dos->e_lfanew));
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->FileHeader.TimeDateStamp != kExpectedTimestamp ||
        nt->OptionalHeader.SizeOfImage != kExpectedImageSize) {
        TraceFormatted(host, "[vicebox_hooks][fps] skipped: build mismatch (ts=0x%08X size=0x%08X)",
                       static_cast<unsigned>(nt->FileHeader.TimeDateStamp),
                       static_cast<unsigned>(nt->OptionalHeader.SizeOfImage));
        return;
    }

    // Phase 1: Validate every site atomically before modifying any page protection.
    const size_t imageSize = static_cast<size_t>(nt->OptionalHeader.SizeOfImage);
    for (const auto& site : kFpsPatchSites) {
        if (site.verifyLen < site.patchLen ||
            static_cast<size_t>(site.rva) + site.verifyLen > imageSize) {
            TraceFormatted(host, "[vicebox_hooks][fps] skipped: site %s out of image bounds", site.name);
            return;
        }
        const auto* ptr = reinterpret_cast<const uint8_t*>(base + static_cast<uintptr_t>(site.rva));
        if (std::memcmp(ptr, site.expectedHead.data(), site.patchLen) != 0) {
            TraceFormatted(host, "[vicebox_hooks][fps] skipped: opcode mismatch at %s (0x%08X)",
                           site.name, site.rva);
            return;
        }
        const auto actualHash = ComputeSha256(ptr, site.verifyLen);
        if (actualHash != site.expectedSha256) {
            TraceFormatted(host, "[vicebox_hooks][fps] skipped: sha256 mismatch at %s (0x%08X)",
                           site.name, site.rva);
            return;
        }
    }

    // Phase 2: Make all site pages writable (handling page-crossing spans safely).
    PageProtGuard guards[kFpsPatchSites.size() * 2u]{};
    size_t guardCount = 0u;
    for (const auto& site : kFpsPatchSites) {
        const uintptr_t start = base + static_cast<uintptr_t>(site.rva);
        const uintptr_t end = start + site.patchLen - 1u;
        const uintptr_t endpoints[2] = {start, end};
        for (size_t e = 0; e < 2u; ++e) {
            if (e == 1u && (endpoints[0] >> 12u) == (endpoints[1] >> 12u)) {
                continue;
            }
            DWORD oldProt = 0;
            if (!::VirtualProtect(reinterpret_cast<void*>(endpoints[e]), 1u, PAGE_EXECUTE_READWRITE, &oldProt)) {
                RestorePageProtections(guards, guardCount);
                TraceFormatted(host, "[vicebox_hooks][fps] aborted: VirtualProtect failed at %s", site.name);
                return;
            }
            guards[guardCount++] = PageProtGuard{reinterpret_cast<void*>(endpoints[e]), oldProt};
        }
    }

    // Phase 3: Save originals, apply all three patches, flush icache, restore protections.
    g_fpsState.imageBase = base;
    for (size_t i = 0; i < kFpsPatchSites.size(); ++i) {
        const auto& site = kFpsPatchSites[i];
        auto* dst = reinterpret_cast<uint8_t*>(base + static_cast<uintptr_t>(site.rva));
        std::memcpy(g_fpsState.originalBytes[i].data(), dst, site.patchLen);

        uint8_t replacement[7]{};
        BuildReplacementBytes(site.kind, targetRate, replacement);
        std::memcpy(dst, replacement, site.patchLen);
        (void)::FlushInstructionCache(::GetCurrentProcess(), dst, site.patchLen);
    }
    RestorePageProtections(guards, guardCount);
    g_fpsState.installed.store(true, std::memory_order_release);

    const uint32_t simRate = (targetRate == 0u || targetRate > 1000u) ? 1000u : targetRate;
    TraceFormatted(host, "[vicebox_hooks][fps] installed: targetRate=%u (0=unlimited) simMinStepHz=%u sites=%zu",
                   targetRate, simRate, kFpsPatchSites.size());
}

void ShutdownTitleFpsUnlockHook() noexcept
{
    if (!g_fpsState.installed.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    const uintptr_t base = g_fpsState.imageBase;
    if (base == 0u) {
        return;
    }

    PageProtGuard guards[kFpsPatchSites.size() * 2u]{};
    size_t guardCount = 0u;
    for (const auto& site : kFpsPatchSites) {
        const uintptr_t start = base + static_cast<uintptr_t>(site.rva);
        const uintptr_t end = start + site.patchLen - 1u;
        const uintptr_t endpoints[2] = {start, end};
        for (size_t e = 0; e < 2u; ++e) {
            if (e == 1u && (endpoints[0] >> 12u) == (endpoints[1] >> 12u)) {
                continue;
            }
            DWORD oldProt = 0;
            if (!::VirtualProtect(reinterpret_cast<void*>(endpoints[e]), 1u, PAGE_EXECUTE_READWRITE, &oldProt)) {
                RestorePageProtections(guards, guardCount);
                return;
            }
            guards[guardCount++] = PageProtGuard{reinterpret_cast<void*>(endpoints[e]), oldProt};
        }
    }

    for (size_t i = 0; i < kFpsPatchSites.size(); ++i) {
        const auto& site = kFpsPatchSites[i];
        auto* dst = reinterpret_cast<uint8_t*>(base + static_cast<uintptr_t>(site.rva));
        std::memcpy(dst, g_fpsState.originalBytes[i].data(), site.patchLen);
        (void)::FlushInstructionCache(::GetCurrentProcess(), dst, site.patchLen);
    }
    RestorePageProtections(guards, guardCount);
}

} // namespace vicebox_hooks

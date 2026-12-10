#include "vicebox_hooks.h"
#include "common/sha256.h"
#include "common/srw_lock.h"

#include <array>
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

SRWLOCK g_installLock = SRWLOCK_INIT;
bool g_fpsInstalled = false;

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
    const pc_compat::SrwExclusiveGuard lock(g_installLock);
    const auto writeCode = BoxPcXsFindTitleCodeWriter();
    if (!mainExe || g_fpsInstalled || !writeCode) {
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
        const auto actualHash = pc_compat::ComputeSha256Array(ptr, site.verifyLen);
        if (actualHash != site.expectedSha256) {
            TraceFormatted(host, "[vicebox_hooks][fps] skipped: sha256 mismatch at %s (0x%08X)",
                           site.name, site.rva);
            return;
        }
    }

    // Publish the simulation step together with both frame-limit sites.
    uint8_t replacements[kFpsPatchSites.size()][7]{};
    BoxPcXsTitleCodePatchV1 patches[kFpsPatchSites.size()]{};
    for (size_t i = 0; i < kFpsPatchSites.size(); ++i) {
        const auto& site = kFpsPatchSites[i];
        BuildReplacementBytes(site.kind, targetRate, replacements[i]);
        patches[i] = {reinterpret_cast<void*>(base + site.rva), site.expectedHead.data(),
                      replacements[i], site.patchLen};
    }
    if (!writeCode(patches, _countof(patches))) {
        TraceFormatted(host, "[vicebox_hooks][fps] aborted: could not publish verified sites safely");
        return;
    }
    g_fpsInstalled = true;

    const uint32_t simRate = (targetRate == 0u || targetRate > 1000u) ? 1000u : targetRate;
    TraceFormatted(host, "[vicebox_hooks][fps] installed: targetRate=%u (0=unlimited) simMinStepHz=%u sites=%zu",
                   targetRate, simRate, kFpsPatchSites.size());
}

} // namespace vicebox_hooks

#include "vicebox_hooks.h"
#include "common/runtime_context.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace vicebox_hooks {
namespace {

// Verified read-only against Americas v1.0.2.1 (game_scarlett_master.exe):
constexpr uint32_t kRvaIsXboxSeriesS           = 0x00075140u;
constexpr uint32_t kRvaGetDefaultUpscalerMode  = 0x007E93F0u;
constexpr uint32_t kRvaAllocRtPoolBackingPages = 0x01D488A0u;
constexpr uint32_t kRvaFsrGetRenderResolution  = 0x028EF680u;
constexpr uint32_t kRvaProbeUpscalerCaps       = 0x056DCF00u;
constexpr uint32_t kRvaAllocRtPoolBacking      = 0x05EB2780u;
constexpr uint32_t kRvaUpscalerInitFlag        = 0x07B98468u;
constexpr uint32_t kRvaUpscalerCaps            = 0x07B9846Cu;
constexpr uint32_t kRvaUpscaleOutputWidth      = 0x08FDC558u;
constexpr uint32_t kRvaUpscaleOutputHeight     = 0x08FDC55Cu;
constexpr uint32_t kRvaDisplayWidth            = 0x08FDC560u;
constexpr uint32_t kRvaDisplayHeight           = 0x091AC9FCu;
constexpr uint32_t kRvaInternalRenderWidth     = 0x099FECF8u;
constexpr uint32_t kRvaInternalRenderHeight    = 0x099FECFCu;
constexpr uint32_t kMinRequiredImageSize       = 0x099FED00u;
constexpr uint32_t kRvaStreamingTablePointer   = 0x071BFB08u;
constexpr uint32_t kRvaStreamingCpuBase        = 0x09E1DAC0u;
constexpr uint32_t kRvaStreamingRegionBytes    = 0x09E1DAC8u;
constexpr uint32_t kRvaStreamingGpuBase        = 0x09E1DAD0u;

constexpr uint32_t kRetailXssRtPoolPages       = 0x1290u; // 297 MiB
constexpr uint32_t kRetailXsxRtPoolPages       = 0x2C60u; // 710 MiB
constexpr uint32_t kDesktopXssRtPoolPages      = 0x1800u; // 384 MiB
constexpr uint32_t kExpandedXssRtPoolPages     = 0x2000u; // 512 MiB
constexpr uint32_t kExpandedXsxRtPoolPages     = 0x3C00u; // 960 MiB
constexpr uint32_t kMaxSafeRtPoolPages         = 0x3F00u; // 1008 MiB

constexpr std::array<uint8_t, 45> kFingerprintAllocRtPoolBackingPages = {
    0x56, 0x48, 0x83, 0xEC, 0x20, 0xE8, 0x96, 0xC8, 0x32, 0xFE, 0x84, 0xC0,
    0xB8, 0x90, 0x12, 0x00, 0x00, 0xBE, 0x60, 0x2C, 0x00, 0x00, 0x48, 0x0F,
    0x45, 0xF0, 0x89, 0xF1, 0xC1, 0xE1, 0x10, 0xE8, 0xBC, 0x9E, 0x16, 0x04,
    0x48, 0x89, 0xF0, 0x48, 0x83, 0xC4, 0x20, 0x5E, 0xC3,
};

constexpr std::array<uint8_t, 75> kFingerprintGetDefaultUpscalerMode = {
    0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x6D, 0xF0, 0x3A, 0x07, 0x00, 0x75,
    0x09, 0x83, 0x3D, 0x68, 0xF0, 0x3A, 0x07, 0x00, 0x74, 0x28, 0xE8, 0x35,
    0xBD, 0x88, 0xFF, 0x8A, 0x0D, 0x5B, 0xF0, 0x3A, 0x07, 0x80, 0xE1, 0x40,
    0x80, 0xF9, 0x01, 0xB9, 0x07, 0x00, 0x00, 0x00, 0x83, 0xD9, 0x00, 0x84,
    0xC0, 0xB8, 0x06, 0x00, 0x00, 0x00, 0x0F, 0x45, 0xC1, 0x48, 0x83, 0xC4,
    0x28, 0xC3, 0xE8, 0xCD, 0x3A, 0xEF, 0x04, 0x89, 0x05, 0x33, 0xF0, 0x3A,
    0x07, 0xEB, 0xCB,
};

constexpr std::array<uint8_t, 98> kFingerprintFsrGetRenderResolution = {
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x44, 0x89, 0xCB,
    0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7, 0x49, 0x89, 0xCE, 0xE8, 0xA6, 0x5A,
    0x78, 0xFD, 0x0F, 0xB6, 0xC0, 0x41, 0x89, 0x86, 0x90, 0x00, 0x00, 0x00,
    0x84, 0xC0, 0x75, 0x0A, 0xC5, 0xFA, 0x10, 0x05, 0x28, 0x78, 0x6D, 0x03,
    0xEB, 0x08, 0xC5, 0xFA, 0x10, 0x05, 0xA2, 0xE2, 0x86, 0x03, 0xC5, 0xF2,
    0x2A, 0x54, 0x24, 0x70, 0xC5, 0xF2, 0x2A, 0xCB, 0xC5, 0xFA, 0x59, 0xC9,
    0xC5, 0xFA, 0x2C, 0xC1, 0x89, 0x07, 0xC5, 0xFA, 0x59, 0xC2, 0xC5, 0xFA,
    0x2C, 0xC0, 0x89, 0x06, 0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5F, 0x5E, 0x41,
    0x5E, 0xC3,
};

constexpr size_t kJumpStubBytes = 12u;

using PfnProbeUpscalerCaps  = uint32_t (*)();
using PfnIsXboxSeriesS      = uint8_t (*)();
using PfnAllocRtPoolBacking = void (*)(uint64_t byteSize);

struct TitleFfxHookState {
    std::atomic<bool>          installed{false};
    std::atomic<bool>          rtPoolInstalled{false};
    std::atomic<int32_t>       verifiedHost{0}; // 0=unknown, 1=verified, -1=mismatch
    const BoxPcXsFfxHostApiV1* host = nullptr;
    uint8_t*                   moduleBase = nullptr;
    uint8_t*                   siteGetDefaultMode = nullptr;
    uint8_t*                   siteGetRenderRes = nullptr;
    uint8_t*                   siteAllocRtPool = nullptr;
    uint8_t                    origGetDefaultMode[kJumpStubBytes]{};
    uint8_t                    origGetRenderRes[kJumpStubBytes]{};
    uint8_t                    origAllocRtPool[kJumpStubBytes]{};
    uint8_t*                   pInitFlag = nullptr;
    uint32_t*                  pCaps = nullptr;
    PfnProbeUpscalerCaps       fnProbeCaps = nullptr;
    PfnIsXboxSeriesS           fnIsXboxSeriesS = nullptr;
    PfnAllocRtPoolBacking      fnAllocRtPoolBacking = nullptr;
};

TitleFfxHookState g_ffx{};

constexpr float QualityPresetToRatio(uint32_t preset) noexcept
{
    switch (preset) {
    case 0u: return 1.0f; // NativeAA
    case 1u: return 1.5f; // Quality
    case 2u: return 1.7f; // Balanced
    case 3u: return 2.0f; // Performance
    case 4u: return 3.0f; // UltraPerformance
    default: return 1.5f;
    }
}

bool IsReadableProtection(DWORD protect) noexcept
{
    if ((protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0u) {
        return false;
    }
    const DWORD base = protect & 0xFFu;
    return base == PAGE_READONLY || base == PAGE_READWRITE || base == PAGE_WRITECOPY ||
           base == PAGE_EXECUTE_READ || base == PAGE_EXECUTE_READWRITE || base == PAGE_EXECUTE_WRITECOPY;
}

bool IsWritableProtection(DWORD protect) noexcept
{
    if ((protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0u) {
        return false;
    }
    const DWORD base = protect & 0xFFu;
    return base == PAGE_READWRITE || base == PAGE_WRITECOPY ||
           base == PAGE_EXECUTE_READWRITE || base == PAGE_EXECUTE_WRITECOPY;
}

bool SehReadUint32(const void* addr, uint32_t* outValue) noexcept
{
    if (!addr || !outValue) {
        return false;
    }
    MEMORY_BASIC_INFORMATION mbi{};
    if (::VirtualQuery(addr, &mbi, sizeof(mbi)) == 0u ||
        mbi.State != MEM_COMMIT ||
        !IsReadableProtection(mbi.Protect)) {
        return false;
    }
    __try {
        *outValue = *reinterpret_cast<const volatile uint32_t*>(addr);
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool SehWriteUint32(void* addr, uint32_t value) noexcept
{
    if (!addr) {
        return false;
    }
    MEMORY_BASIC_INFORMATION mbi{};
    if (::VirtualQuery(addr, &mbi, sizeof(mbi)) == 0u ||
        mbi.State != MEM_COMMIT ||
        !IsWritableProtection(mbi.Protect)) {
        return false;
    }
    __try {
        *reinterpret_cast<volatile uint32_t*>(addr) = value;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

bool ValidatePe64ImageBounds(const uint8_t* base, uint32_t& outImageSize) noexcept
{
    outImageSize = 0u;
    if (!base) {
        return false;
    }
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x10000) {
        return false;
    }
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) {
        return false;
    }
    outImageSize = nt->OptionalHeader.SizeOfImage;
    return outImageSize >= kMinRequiredImageSize;
}

bool IsVerifiedTitleHost(uint8_t*& outBase) noexcept
{
    outBase = nullptr;
    const int32_t cached = g_ffx.verifiedHost.load(std::memory_order_acquire);
    if (cached > 0) {
        outBase = g_ffx.moduleBase;
        return outBase != nullptr;
    }
    if (cached < 0) {
        return false;
    }
    HMODULE exeMod = pc_compat::runtime_context::TitleModule();
    if (!exeMod) {
        g_ffx.verifiedHost.store(-1, std::memory_order_release);
        return false;
    }
    auto* base = reinterpret_cast<uint8_t*>(exeMod);
    uint32_t imageSize = 0u;
    if (!ValidatePe64ImageBounds(base, imageSize)) {
        g_ffx.verifiedHost.store(-1, std::memory_order_release);
        return false;
    }
    const bool matchMode = std::memcmp(
        base + kRvaGetDefaultUpscalerMode,
        kFingerprintGetDefaultUpscalerMode.data(),
        kFingerprintGetDefaultUpscalerMode.size()) == 0;
    const bool matchRes = std::memcmp(
        base + kRvaFsrGetRenderResolution,
        kFingerprintFsrGetRenderResolution.data(),
        kFingerprintFsrGetRenderResolution.size()) == 0;
    if (!matchMode || !matchRes) {
        g_ffx.verifiedHost.store(-1, std::memory_order_release);
        return false;
    }
    g_ffx.moduleBase = base;
    g_ffx.verifiedHost.store(1, std::memory_order_release);
    outBase = base;
    return true;
}

bool WriteJumpStub(uint8_t* target, const void* destFn, uint8_t (&savedOrig)[kJumpStubBytes]) noexcept
{
    if (!target || !destFn) {
        return false;
    }
    DWORD oldProt = 0u;
    if (!::VirtualProtect(target, kJumpStubBytes, PAGE_EXECUTE_READWRITE, &oldProt)) {
        return false;
    }
    std::memcpy(savedOrig, target, kJumpStubBytes);
    const uint64_t addr = reinterpret_cast<uint64_t>(destFn);
    uint8_t stub[kJumpStubBytes]{};
    stub[0] = 0x48u;
    stub[1] = 0xB8u; // mov rax, imm64
    std::memcpy(stub + 2u, &addr, sizeof(addr));
    stub[10] = 0xFFu;
    stub[11] = 0xE0u; // jmp rax
    std::memcpy(target, stub, kJumpStubBytes);
    DWORD dummy = 0u;
    ::VirtualProtect(target, kJumpStubBytes, oldProt, &dummy);
    ::FlushInstructionCache(::GetCurrentProcess(), target, kJumpStubBytes);
    return true;
}

void RestoreJumpStub(uint8_t* target, const uint8_t (&savedOrig)[kJumpStubBytes]) noexcept
{
    if (!target) {
        return;
    }
    DWORD oldProt = 0u;
    if (!::VirtualProtect(target, kJumpStubBytes, PAGE_EXECUTE_READWRITE, &oldProt)) {
        return;
    }
    std::memcpy(target, savedOrig, kJumpStubBytes);
    DWORD dummy = 0u;
    ::VirtualProtect(target, kJumpStubBytes, oldProt, &dummy);
    ::FlushInstructionCache(::GetCurrentProcess(), target, kJumpStubBytes);
}

uint32_t __cdecl HookedGetDefaultUpscalerMode() noexcept
{
    if (g_ffx.pInitFlag && g_ffx.pCaps && g_ffx.fnProbeCaps) {
        if (*g_ffx.pInitFlag == 0u && *g_ffx.pCaps == 0u) {
            *g_ffx.pCaps = g_ffx.fnProbeCaps();
        }
    }
    BoxPcXsFfxConfigViewV1 cfg{};
    if (g_ffx.host && g_ffx.host->getConfig) {
        g_ffx.host->getConfig(&cfg);
    }
    if (cfg.mode == 2u) { // FsrControlMode::Off
        return 6u; // built-in engine upscaler
    }
    const uint32_t caps = g_ffx.pCaps ? *g_ffx.pCaps : 0x40u;
    return ((caps & 0x40u) != 0u) ? 7u : 6u;
}

uint64_t __cdecl HookedAllocateRtPoolBackingPages() noexcept
{
    const bool isXss = (g_ffx.fnIsXboxSeriesS != nullptr) ? (g_ffx.fnIsXboxSeriesS() != 0u) : false;
    BoxPcXsFfxConfigViewV1 cfg{};
    if (g_ffx.host && g_ffx.host->getConfig) {
        g_ffx.host->getConfig(&cfg);
    }
    uint32_t pageCount = isXss ? kRetailXssRtPoolPages : kRetailXsxRtPoolPages;
    if (cfg.hookGame != 0u && cfg.mode != 2u) {
        // XSS FSR Quality/Balanced/Performance renders <= 1280x720 internally, so
        // 384 MiB (kDesktopXssRtPoolPages) is sufficient; reserve 512 MiB only for
        // NativeAA (preset 0, 1920x1080 internal) or explicit rtPoolOverrideMb.
        const uint32_t activeQuality =
            (cfg.bootQualityLocked != 0u) ? cfg.bootQuality : cfg.quality;
        pageCount = isXss
            ? ((activeQuality == 0u) ? kExpandedXssRtPoolPages : kDesktopXssRtPoolPages)
            : kExpandedXsxRtPoolPages;
        if (cfg.rtPoolOverrideMb >= 297u && cfg.rtPoolOverrideMb <= 1008u) {
            pageCount = std::clamp(cfg.rtPoolOverrideMb * 16u, kRetailXssRtPoolPages, kMaxSafeRtPoolPages);
        }
    } else if (isXss) {
        // Desktop footprints can exceed the console's 297 MiB pool.
        pageCount = kDesktopXssRtPoolPages;
    }
    if (pageCount > kMaxSafeRtPoolPages) {
        pageCount = kMaxSafeRtPoolPages;
    }
    if (g_ffx.host && g_ffx.host->setActiveRtPoolPages) {
        g_ffx.host->setActiveRtPoolPages(pageCount);
    }
    if (g_ffx.fnAllocRtPoolBacking) {
        g_ffx.fnAllocRtPoolBacking(static_cast<uint64_t>(pageCount) << 16u);
    }
    return static_cast<uint64_t>(pageCount);
}

void __cdecl HookedFsrGetRenderResolution(
    void* self,
    uint32_t* outW,
    uint32_t* outH,
    uint32_t displayW,
    uint32_t displayH) noexcept
{
    uint32_t activePreset = 1u;
    BoxPcXsFfxConfigViewV1 cfg{};
    if (g_ffx.host) {
        if (g_ffx.host->lockBootQuality) {
            activePreset = g_ffx.host->lockBootQuality();
        }
        if (g_ffx.host->getConfig) {
            g_ffx.host->getConfig(&cfg);
        }
    }
    const float ratio = QualityPresetToRatio(activePreset);
    float scale = (ratio > 0.0f) ? (1.0f / ratio) : (1.0f / 1.5f);

    if (displayW >= 3840u && displayH >= 2160u) {
        const bool rtExpanded =
            g_ffx.rtPoolInstalled.load(std::memory_order_acquire) &&
            cfg.activeRtPoolPages >= 0x3200u; // >= 800 MiB
        const float maxSafe4kScale = rtExpanded ? 0.78f : 0.625f;
        if (scale > maxSafe4kScale) {
            scale = maxSafe4kScale;
        }
    }

    if (self) {
        *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(self) + 0x90u) =
            (scale < 0.999f) ? 1u : 0u;
    }

    auto computeDim = [scale](uint32_t disp) noexcept -> uint32_t {
        if (disp == 0u) {
            return 0u;
        }
        uint32_t d = static_cast<uint32_t>(scale * static_cast<float>(disp));
        if (d > disp) {
            d = disp;
        }
        if (d >= 2u) {
            d &= ~1u;
        }
        return (std::max)(1u, d);
    };

    const uint32_t rw = computeDim(displayW);
    const uint32_t rh = computeDim(displayH);
    if (g_ffx.host && g_ffx.host->recordBootBounds) {
        g_ffx.host->recordBootBounds(rw, rh, displayW, displayH);
    }
    if (outW) {
        *outW = rw;
    }
    if (outH) {
        *outH = rh;
    }
}

int __cdecl FfxTryInstall(const BoxPcXsFfxHostApiV1* host) noexcept
{
    if (!host || host->structSize < sizeof(BoxPcXsFfxHostApiV1)) {
        return 0;
    }
    g_ffx.host = host;
    uint8_t* base = nullptr;
    const bool verified = IsVerifiedTitleHost(base);

    BoxPcXsFfxConfigViewV1 cfg{};
    if (host->getConfig) {
        host->getConfig(&cfg);
    }
    if (g_ffx.installed.load(std::memory_order_acquire)) {
        return 1;
    }
    if (!verified || !base) {
        return 0;
    }

    if (!g_ffx.rtPoolInstalled.load(std::memory_order_acquire)) {
        const auto isXboxSeriesS = reinterpret_cast<PfnIsXboxSeriesS>(base + kRvaIsXboxSeriesS);
        uint8_t* site = base + kRvaAllocRtPoolBackingPages;
        if ((cfg.hookGame != 0u || isXboxSeriesS() != 0u) &&
            std::memcmp(site, kFingerprintAllocRtPoolBackingPages.data(),
                        kFingerprintAllocRtPoolBackingPages.size()) == 0) {
            g_ffx.fnIsXboxSeriesS = isXboxSeriesS;
            g_ffx.fnAllocRtPoolBacking =
                reinterpret_cast<PfnAllocRtPoolBacking>(base + kRvaAllocRtPoolBacking);
            if (WriteJumpStub(site, reinterpret_cast<const void*>(&HookedAllocateRtPoolBackingPages),
                              g_ffx.origAllocRtPool)) {
                g_ffx.siteAllocRtPool = site;
                g_ffx.rtPoolInstalled.store(true, std::memory_order_release);
                if (host->setRtPoolHookInstalled) {
                    host->setRtPoolHookInstalled(1);
                }
            }
        }
    }

    if (cfg.hookGame == 0u) {
        return 0;
    }
    uint8_t* siteMode = base + kRvaGetDefaultUpscalerMode;
    uint8_t* siteRes = base + kRvaFsrGetRenderResolution;
    g_ffx.pInitFlag = base + kRvaUpscalerInitFlag;
    g_ffx.pCaps = reinterpret_cast<uint32_t*>(base + kRvaUpscalerCaps);
    g_ffx.fnProbeCaps = reinterpret_cast<PfnProbeUpscalerCaps>(base + kRvaProbeUpscalerCaps);
    if (!WriteJumpStub(siteMode, reinterpret_cast<const void*>(&HookedGetDefaultUpscalerMode), g_ffx.origGetDefaultMode)) {
        return 0;
    }
    if (!WriteJumpStub(siteRes, reinterpret_cast<const void*>(&HookedFsrGetRenderResolution), g_ffx.origGetRenderRes)) {
        RestoreJumpStub(siteMode, g_ffx.origGetDefaultMode);
        return 0;
    }
    g_ffx.siteGetDefaultMode = siteMode;
    g_ffx.siteGetRenderRes = siteRes;
    g_ffx.installed.store(true, std::memory_order_release);
    return 1;
}

void __cdecl FfxUninstall() noexcept
{
    if (g_ffx.rtPoolInstalled.exchange(false, std::memory_order_acq_rel)) {
        RestoreJumpStub(g_ffx.siteAllocRtPool, g_ffx.origAllocRtPool);
        g_ffx.siteAllocRtPool = nullptr;
    }
    if (!g_ffx.installed.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    RestoreJumpStub(g_ffx.siteGetRenderRes, g_ffx.origGetRenderRes);
    RestoreJumpStub(g_ffx.siteGetDefaultMode, g_ffx.origGetDefaultMode);
    g_ffx.siteGetRenderRes = nullptr;
    g_ffx.siteGetDefaultMode = nullptr;
}

int __cdecl FfxIsSelectionHookInstalled() noexcept
{
    return g_ffx.installed.load(std::memory_order_acquire) ? 1 : 0;
}

int __cdecl FfxIsRtPoolHookInstalled() noexcept
{
    return g_ffx.rtPoolInstalled.load(std::memory_order_acquire) ? 1 : 0;
}

int __cdecl FfxQueryResolutionGlobals(BoxPcXsFfxResGlobalsV1* outGlobals) noexcept
{
    if (!outGlobals || outGlobals->structSize < sizeof(BoxPcXsFfxResGlobalsV1)) {
        return 0;
    }
    uint8_t* base = nullptr;
    if (!IsVerifiedTitleHost(base) || !base) {
        return 0;
    }
    uint32_t rw = 0u, rh = 0u, uw = 0u, uh = 0u, dw = 0u, dh = 0u;
    const bool okRender =
        SehReadUint32(base + kRvaInternalRenderWidth, &rw) &&
        SehReadUint32(base + kRvaInternalRenderHeight, &rh);
    const bool okUpscale =
        SehReadUint32(base + kRvaUpscaleOutputWidth, &uw) &&
        SehReadUint32(base + kRvaUpscaleOutputHeight, &uh);
    const bool okDisplay =
        SehReadUint32(base + kRvaDisplayWidth, &dw) &&
        SehReadUint32(base + kRvaDisplayHeight, &dh);

    outGlobals->globalsValid = okRender ? 1u : 0u;
    if (okRender) {
        outGlobals->renderWidth = rw;
        outGlobals->renderHeight = rh;
    }
    if (okUpscale) {
        outGlobals->upscaleWidth = uw;
        outGlobals->upscaleHeight = uh;
    }
    if (okDisplay) {
        outGlobals->displayWidth = dw;
        outGlobals->displayHeight = dh;
    }
    return 1;
}

int __cdecl FfxWriteInternalRenderResolution(uint32_t width, uint32_t height) noexcept
{
    uint8_t* base = nullptr;
    if (!IsVerifiedTitleHost(base) || !base) {
        return 0;
    }
    return (SehWriteUint32(base + kRvaInternalRenderWidth, width) &&
            SehWriteUint32(base + kRvaInternalRenderHeight, height))
        ? 1
        : 0;
}

const BoxPcXsFfxTitleHooksV1 g_ffxTitleHooksV1 = {
    static_cast<uint32_t>(sizeof(BoxPcXsFfxTitleHooksV1)),
    &FfxTryInstall,
    &FfxUninstall,
    &FfxIsSelectionHookInstalled,
    &FfxIsRtPoolHookInstalled,
    &FfxQueryResolutionGlobals,
    &FfxWriteInternalRenderResolution,
};

} // namespace

const BoxPcXsFfxTitleHooksV1* GetTitleFfxHooksV1() noexcept
{
    return &g_ffxTitleHooksV1;
}

void ShutdownTitleHooksOnDetach() noexcept
{
    FfxUninstall();
}

int __cdecl QueryTitleStreamingPageGlobals(
    const uint64_t** tablePointer, const uint64_t** cpuBase,
    const uint64_t** gpuBase, const uint64_t** regionBytes) noexcept
{
    uint8_t* base = nullptr;
    uint32_t imageSize = 0;
    if (!tablePointer || !cpuBase || !gpuBase || !regionBytes ||
        !IsVerifiedTitleHost(base) || !ValidatePe64ImageBounds(base, imageSize) ||
        imageSize < kRvaStreamingGpuBase + sizeof(uint64_t)) {
        return 0;
    }
    *tablePointer = reinterpret_cast<const uint64_t*>(base + kRvaStreamingTablePointer);
    *cpuBase = reinterpret_cast<const uint64_t*>(base + kRvaStreamingCpuBase);
    *gpuBase = reinterpret_cast<const uint64_t*>(base + kRvaStreamingGpuBase);
    *regionBytes = reinterpret_cast<const uint64_t*>(base + kRvaStreamingRegionBytes);
    return 1;
}

} // namespace vicebox_hooks

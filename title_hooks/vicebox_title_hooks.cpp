#include "vicebox_hooks.h"
#include "common/runtime_context.h"

#include <array>
#include <cstring>

namespace {

void __cdecl InstallTitleXMemAndRuntimeHooks(
    HMODULE mainExe,
    const BoxPcXsXMemHostApiV1* host) noexcept
{
    vicebox_hooks::InstallTitleXMemProbes(mainExe, host);
    vicebox_hooks::InstallTitleFpsUnlockHook(mainExe, host);
}

// Only this provider knows which guest programs produce root-0 BVH headers.
uint32_t __cdecl BvhHeaderBytes(const uint8_t shaderId[16]) noexcept
{
    constexpr uint8_t construct[] = {0x91, 0xCC, 0xA6, 0x4E, 0x97, 0x2B, 0xA7, 0xB9, 0xEB, 0x12, 0x6E, 0x12, 0xF3, 0x80, 0x66, 0xDC};
    constexpr uint8_t constructPt[] = {0xA7, 0xC7, 0xC9, 0xF8, 0xFD, 0xD4, 0x7D, 0x2B, 0x05, 0x21, 0x08, 0xF0, 0x8F, 0x19, 0xA9, 0xD0};
    if (!shaderId) return 0;
    if (std::memcmp(shaderId, construct, sizeof(construct)) == 0) return 64;
    if (std::memcmp(shaderId, constructPt, sizeof(constructPt)) == 0) return 128;
    return 0;
}

const BoxPcXsTitleHooksV1 g_viceboxTitleHooks = {
    kBoxPcXsTitleHooksAbiVersion,
    static_cast<uint32_t>(sizeof(BoxPcXsTitleHooksV1)),
    "ViceBox_Scarlett_Title",
    &vicebox_hooks::InstallTitleCpuIsaPatches,
    &InstallTitleXMemAndRuntimeHooks,
    vicebox_hooks::GetTitleFfxHooksV1(),
    &vicebox_hooks::QueryTitleStreamingPageGlobals,
    &vicebox_hooks::ReserveTitleDisplayMemory,
    &BvhHeaderBytes,
};

} // namespace

namespace vicebox_hooks {

HRESULT __cdecl ReserveTitleDisplayMemory(SIZE_T bytes, void** memory) noexcept
{
    constexpr DWORD kBuildTimestamp = 0x6AF783D4u;
    constexpr DWORD kImageSize = 0x0B06D000u;
    constexpr DWORD kAllocatorRva = 0x04DEB430u;
    constexpr DWORD kDisplayCallbackRva = 0x056A2A60u;
    constexpr DWORD kDisplayAllocatorHeadRva = 0x06843770u;
    constexpr DWORD kDisplayArenaBaseRva = 0x075E6FF0u;
    constexpr DWORD kDisplayAttributes = 0x00808000u;
    constexpr SIZE_T kAllocationAlignment = 65536u;

    using Allocate = void* (WINAPI*)(SIZE_T, DWORD);
    struct CallbackEntry {
        const void* callback;
        const SIZE_T* arena;
        UINT64 thread;
        const CallbackEntry* previous;
    };
    constexpr std::array<unsigned char, 24> kAllocatorEntry{
        0x41u, 0x56u, 0x56u, 0x57u, 0x53u, 0x48u, 0x81u, 0xECu, 0x48u, 0x01u, 0x00u, 0x00u,
        0x48u, 0x89u, 0xD6u, 0x48u, 0x89u, 0xCFu, 0xE8u, 0xD9u, 0xD1u, 0xFFu, 0xFFu, 0x48u
    };

    if (!memory) {
        return E_POINTER;
    }
    *memory = nullptr;
    const auto range = pc_compat::runtime_context::TitleImageRange();
    if (!range || range.size != kImageSize) {
        return E_NOTIMPL;
    }

    static_assert(kAllocatorRva + kAllocatorEntry.size() <= kImageSize);
    static_assert(kDisplayCallbackRva < kImageSize);
    static_assert(kDisplayAllocatorHeadRva + sizeof(void*) <= kImageSize);
    static_assert(kDisplayArenaBaseRva + sizeof(SIZE_T) <= kImageSize);
    const auto* image = reinterpret_cast<const unsigned char*>(range.base);
    const CallbackEntry* head = nullptr;
    CallbackEntry entry{};
    std::array<SIZE_T, 2> arena{};
    SIZE_T arenaBase = 0u;
    // The title owns these records. A stale callback/arena pointer must fail
    // the probe without taking down the in-process runtime.
    __try {
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
        if (dos->e_lfanew <= 0 || dos->e_lfanew > 0x10000) {
            return E_NOTIMPL;
        }
        const auto* pe = reinterpret_cast<const IMAGE_NT_HEADERS64*>(image + dos->e_lfanew);
        if (pe->FileHeader.TimeDateStamp != kBuildTimestamp ||
            std::memcmp(image + kAllocatorRva, kAllocatorEntry.data(), kAllocatorEntry.size()) != 0) {
            return E_NOTIMPL;
        }
        std::memcpy(&head, image + kDisplayAllocatorHeadRva, sizeof(head));
        if (!head) {
            return E_NOTIMPL;
        }
        std::memcpy(&entry, head, sizeof(entry));
        if (entry.callback != image + kDisplayCallbackRva || !entry.arena) {
            return E_NOTIMPL;
        }
        std::memcpy(arena.data(), entry.arena, sizeof(arena));
        std::memcpy(&arenaBase, image + kDisplayArenaBaseRva, sizeof(arenaBase));
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return E_NOTIMPL;
    }
    if (arena[0] < arenaBase || arena[0] - arenaBase > arena[1]) {
        return E_UNEXPECTED;
    }
    const SIZE_T remaining = arena[1] - (arena[0] - arenaBase);
    if (!bytes || bytes > remaining || (bytes % kAllocationAlignment) != 0u) {
        return E_OUTOFMEMORY;
    }

    const auto allocate = reinterpret_cast<Allocate>(const_cast<unsigned char*>(image + kAllocatorRva));
    *memory = allocate(bytes, kDisplayAttributes);
    return *memory ? S_OK : E_OUTOFMEMORY;
}

} // namespace vicebox_hooks

extern "C" const BoxPcXsTitleHooksV1* __cdecl BoxPcXsGetTitleHooksV1(uint32_t requestedAbiVersion)
{
    if (requestedAbiVersion != kBoxPcXsTitleHooksAbiVersion) {
        return nullptr;
    }
    return &g_viceboxTitleHooks;
}

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_ATTACH) {
        ::DisableThreadLibraryCalls(instance);
    }
    return TRUE;
}

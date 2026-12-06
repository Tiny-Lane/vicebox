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
    vicebox_hooks::InstallTitlePackClwbHooks(mainExe, host);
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
    &vicebox_hooks::TakeTitlePackClwbWriteback,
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
    const auto* image = reinterpret_cast<const unsigned char*>(pc_compat::runtime_context::TitleModule());
    if (!image) {
        return E_NOTIMPL;
    }
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x10000) {
        return E_NOTIMPL;
    }
    const auto* pe = reinterpret_cast<const IMAGE_NT_HEADERS64*>(image + dos->e_lfanew);
    if (pe->Signature != IMAGE_NT_SIGNATURE ||
        pe->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        pe->FileHeader.TimeDateStamp != kBuildTimestamp ||
        pe->OptionalHeader.SizeOfImage != kImageSize ||
        std::memcmp(image + kAllocatorRva, kAllocatorEntry.data(), kAllocatorEntry.size()) != 0) {
        return E_NOTIMPL;
    }

    const CallbackEntry* head = nullptr;
    CallbackEntry entry{};
    std::array<SIZE_T, 2> arena{};
    if (!::ReadProcessMemory(::GetCurrentProcess(), image + kDisplayAllocatorHeadRva, &head, sizeof(head), nullptr) ||
        !head ||
        !::ReadProcessMemory(::GetCurrentProcess(), head, &entry, sizeof(entry), nullptr) ||
        entry.callback != image + kDisplayCallbackRva ||
        !entry.arena ||
        !::ReadProcessMemory(::GetCurrentProcess(), entry.arena, arena.data(), sizeof(arena), nullptr)) {
        return E_NOTIMPL;
    }
    SIZE_T arenaBase = 0u;
    if (!::ReadProcessMemory(::GetCurrentProcess(), image + kDisplayArenaBaseRva, &arenaBase, sizeof(arenaBase), nullptr)) {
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

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID reserved)
{
    if (reason == DLL_PROCESS_ATTACH) {
        ::DisableThreadLibraryCalls(instance);
    } else if (reason == DLL_PROCESS_DETACH && reserved == nullptr) {
        vicebox_hooks::ShutdownTitleFpsUnlockHook();
        vicebox_hooks::ShutdownTitleHooksOnDetach();
    }
    return TRUE;
}

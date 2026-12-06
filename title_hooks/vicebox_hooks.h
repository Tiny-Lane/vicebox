#pragma once

#include "common/title_hooks_abi.h"

namespace vicebox_hooks {

void __cdecl InstallTitleCpuIsaPatches(
    HMODULE mainExe,
    uint8_t bestIsa,
    uint8_t mode,
    int forceEnable,
    int needClzero,
    int needMwaitx,
    int needSse4a,
    const BoxPcXsCpuIsaHostApiV1* host) noexcept;

void __cdecl InstallTitleXMemProbes(
    HMODULE mainExe,
    const BoxPcXsXMemHostApiV1* host) noexcept;

void __cdecl InstallTitleFpsUnlockHook(
    HMODULE mainExe,
    const BoxPcXsXMemHostApiV1* host) noexcept;
void ShutdownTitleFpsUnlockHook() noexcept;
void InstallTitlePackClwbHooks(HMODULE mainExe, const BoxPcXsXMemHostApiV1* host) noexcept;
int __cdecl TakeTitlePackClwbWriteback(uint64_t titleAddress, size_t bytes, void* destination) noexcept;

const BoxPcXsFfxTitleHooksV1* GetTitleFfxHooksV1() noexcept;
int __cdecl QueryTitleStreamingPageGlobals(
    const uint64_t** tablePointer, const uint64_t** cpuBase,
    const uint64_t** gpuBase, const uint64_t** regionBytes) noexcept;
HRESULT __cdecl ReserveTitleDisplayMemory(SIZE_T bytes, void** memory) noexcept;

void ShutdownTitleHooksOnDetach() noexcept;

} // namespace vicebox_hooks

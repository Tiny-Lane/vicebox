# Americas v1.0.2.1 Title Hooks (`vicebox_title_hooks.dll`)

`title_hooks\` builds a small standalone DLL exporting `BoxPcXsGetTitleHooksV1` conforming to `boxpcxs/common/title_hooks_abi.h` (`kBoxPcXsTitleHooksAbiVersion = 1`). All title-specific RVAs and binary fingerprints for Americas `game_scarlett_master.exe` v1.0.2.1 (PE timestamp `0x6AF783D4`, `SizeOfImage` `0x0B06D000`) live here rather than inside `boxpcxs`.

## Activation Lifecycle

1. `../boxpcxs/tools/runner/mapped/launch_mapped.ps1` (driven by `runner-manifest.json`) sets `PC_COMPAT_TITLE_HOOKS_DLL=<repo>\title_hooks\build\vicebox_title_hooks.dll`, `PC_COMPAT_PACKAGE_ID=VICEBOX_BASE_PKG`, and canonical upscaler overrides (`PC_COMPAT_UPSCALER_MODE`, `PC_COMPAT_UPSCALER_QUALITY`).
2. On the first non-`DllMain` allocation/query into `xmem.dll`, `boxpcxs` calls `BoxPcXsLoadTitleHooksFromEnv()` (avoiding Windows loader-lock deadlocks).
3. `xmem.dll` invokes `installCpuIsaPatches` and `installXMemProbes`, and registers the `ffx` hook table via `amd_fidelityfx_loader_xbox.dll!PcCompatFfxRegisterTitleHooks` when loaded; `d3d12_xs.dll` queries `queryStreamingPageGlobals` for streaming-page classification.
4. Hooks resolve the active title image through `boxpcxs/common/runtime_context.h` (supporting both standalone and `boxpcxs-host.exe` launches) and validate PE bounds and SHA-256 / byte fingerprints before modifying executable pages, failing closed on mismatched builds.

## Implemented Hooks (Build 1.0.2.1)

| Source File | Target RVAs | Purpose |
| --- | --- | --- |
| `vicebox_title_hooks.cpp` | `0x4DEB430`, `0x56A2A60`, `0x6843770`, `0x75E6FF0` | Exports `BoxPcXsGetTitleHooksV1` and implements `reserveDisplayMemory` against the title's startup display arena |
| `vicebox_cpu_isa_hooks.cpp` | `0x4E8AA10..0x4E8ABC0` (`CLZERO`, 433 B), `0x4FB0AD0..0x4FB0E83` (`MONITORX`/`MWAITX`, 4 sites), 19x `SSE4a` `INSERTQ` sites | Replaces Zen2-only leaf/wait/SSE4a hotspots in memory via `BoxPcXsCpuIsaHostApiV1` (AVX2 `VMOVNTDQ`/SSE2 fallback and trampoline page) |
| `vicebox_ffx_hooks.cpp` | `0x7e93f0` (`GetDefaultUpscalerMode`), `0x28ef680` (`GetRenderResolution`), `0x1d488a0` (RT pool alloc), `0x99FECF8`/`0x99FECFC` (render resolution globals), `0x71BFB08`/`0x9E1DAC0..0x9E1DAD0` (streaming-page globals) | Enables FSR selection on PC using `BoxPcXsFfxHostApiV1` (`PC_COMPAT_UPSCALER_MODE` / `PC_COMPAT_UPSCALER_QUALITY`), expands the demand-backed RT pool (`0x3C00` pages XSX / `0x2000` pages XSS, override via `PC_COMPAT_FSR_RT_POOL_MB`), provides SEH-guarded live render-resolution read/write, and supplies `queryStreamingPageGlobals` |
| `vicebox_xmem_audit.cpp` | `0x221B7D0`, `0x71BFB08`, `0x931E0`, `0xE8890` | Opt-in `buddy_free` diagnostic probe (enabled via `PC_COMPAT_XMEM_AUDIT_BUDDY_FREE=1`) |
| `vicebox_fps_hooks.cpp` | `0x1E0FC62`, `0x224359A`, `0x2241FDB` | Opt-in 30 FPS cap unlock & simulation minimum-step rate hook (**disabled by default**; set `VICEBOX_UNLOCK_FPS=1`/`unlimited` for no limit or `VICEBOX_UNLOCK_FPS=<N>` for `2..1000` FPS, e.g. `60` or `120`; atomically verifies PE build + SHA-256 + opcodes across all 3 sites and fails closed on mismatch) |

## Build

```powershell
pwsh -NoProfile -ExecutionPolicy Bypass -File .\title_hooks\build.ps1 -Jobs 6
```

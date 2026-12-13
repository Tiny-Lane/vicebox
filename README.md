# vicebox

Title-specific runtime hooks, declarative runner configuration, and WPF launcher GUI for **Americas** (`game_scarlett_master.exe` v1.0.2.1, Xbox Series X|S / Scarlett) built on top of [boxpcxs](https://github.com/Tiny-Lane/boxpcxs) and [boxpcxs-runner](https://github.com/Tiny-Lane/boxpcxs-runner).

The original title directory (`game_scarlett_master.exe` v1.0.2.1, `layout_*_xs.xml`, `*.rpf`, `*.ttpf`) is treated as strictly read-only: launching delegates to `boxpcxs-runner/mapped/launch_mapped.ps1` via `runner-manifest.json`, staging symlinks onto `G:` and applying PE/SHA-256 fingerprint-verified in-memory patches without modifying files on disk. This repository contains no game assets or copyrighted binaries.

## Repository Layout

| Directory / File | Output / Role |
| --- | --- |
| `runner-manifest.json` | Declarative Americas v1.0.2.1 launch, mapped-package, and passive playtest configuration consumed by `boxpcxs-runner` |
| `title_hooks/` | `vicebox_title_hooks.dll` implementing `BoxPcXsTitleHooksV1` for `game_scarlett_master.exe` v1.0.2.1 (CPU ISA hot-patches, FSR/RT-pool hooks, streaming-page globals, display memory reservation, opt-in XMem audit probe) |
| `config/` | Runtime settings template (`pc_compat_settings.ini`) and input scenario schedules (`scenarios/opening_and_gameplay.json`) |
| `launcher_gui/` | WPF (.NET 9) launcher and settings editor (`PcCompatLauncher.exe`), invoking `boxpcxs-runner` with `runner-manifest.json` |
| `tools/Resolve-BoxPcXsRoot.ps1` | Resolves generic compatibility layer root (`$env:BOXPCXS_ROOT` -> `..\boxpcxs`) |
| `tools/Resolve-BoxPcXsRunnerRoot.ps1` | Resolves generic runner framework root (`$env:BOXPCXS_RUNNER_ROOT` -> `..\boxpcxs-runner`) |
| `tools/diag/trace_roomshell_14.py` | Reads the verified title's live camera candidates and checks opening geometry fingerprints |
| `docs/` | Title-specific documentation ([docs/TITLE_HOOKS.md](docs/TITLE_HOOKS.md)) |

## Expected Workspace Layout

By default, `runner-manifest.json` expects `vicebox`, `boxpcxs`, and `boxpcxs-runner` checked out as siblings under `<title_root>/project/` (or set `$env:BOXPCXS_ROOT` / `$env:BOXPCXS_RUNNER_ROOT` and override `mapped.game_root`):

```text
<title_root>/                  # Read-only Americas v1.0.2.1 directory (game_scarlett_master.exe, shaders.rpf, layout_*_xs.xml, ...)
  project/
    boxpcxs/                   # Generic Scarlett -> Windows x64 compatibility DLLs + boxpcxs-host.exe
    boxpcxs-runner/            # Mapped launcher, diagnostics and playtests
    vicebox/                   # This repository
```

## Build

Requires PowerShell 7 (`pwsh`), Visual Studio x64 C++20 toolchain, Ninja, .NET 9 SDK (for `launcher_gui`), and sibling `boxpcxs` + `boxpcxs-runner` checkouts (or `$env:BOXPCXS_ROOT` / `$env:BOXPCXS_RUNNER_ROOT`).

```powershell
# Build vicebox_title_hooks.dll, boxpcxs-runner diag/launch_diag.exe, and PcCompatLauncher.exe
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_all.ps1 -Jobs 6

# Skip WPF launcher
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_all.ps1 -SkipLauncher -Jobs 6
```

## Launch and playtest

The launcher and CLI use `runner-manifest.json`. Native pipeline libraries live in `cache/native_pso/`. XSX testing uses upscaling off and a fresh native library. Check `scene3d_presented`, actual GPU submissions and `telemetry.txt.close_fail.txt` before reporting FPS.

The XSX diagnostic run in `runner/build/xsx_20261214/indexed-bind/` used a fresh pipeline directory and the D3D12 debug layer. It created 101 of 2,689 compute PSOs, up from 87 in `bind-map/`. The latest completed telemetry interval recorded 10,841 native compute dispatches, no draws, no indirect work and no 3D frames. The 18,658 presents cannot be used as a 3D benchmark. Always check the separate failure file. For example, `gather-sparse/` recorded two failed closes after its final periodic snapshot.

Two inlined GDKX bind sites can fault before the command list sees the PSO. Both load the output field at `R13 + 0x120` into RDX, then read the two cache blocks at offsets 0x10 and 0x20. Match the output address within each process to identify the program. A fault RVA alone does not identify a shader.

| Run | First fault RVA | Matching PSO output | Translation boundary |
| --- | --- | --- | --- |
| `indexed-bind` | `0x248C30D` | `0xD109E3A60` | `CS_DefragHeap_ProcessFreeRequests` (`85d895d5`) uses 12 KiB LDS, 1,024 threads, barriers and loops. |
| `bind-map` | `0x248C700` | `0xD0A117F20` | `CS_Prop_BatchCull` (`ecbd5adb`) uses two descriptor tables and a DWORD at b500. Word 59 loads a descriptor with a dynamic resource heap offset. |

Both creations returned `DXGI_ERROR_UNSUPPORTED` and null. `CS_Emit_AppendClearCountBuffer` (`f5cf727e`) created and bound successfully in `indexed-bind`.

Mapped launches and playtests use ViceBox's `cache/bcpack_v3/` for persistent
BCPack results. Keep `data.bin` and `index.bin` together when relocating an
existing cache. The launcher accepts an absolute path override via
`PC_COMPAT_XCRDAPI_BCPACK_CACHE_DIR`.

The WPF launcher and `-Action play` share the manifest INI, work directory and required runtime files. The launcher starts the mapped session directly. Diagnostics, timeout, input and the native PSO directory use `[Launcher]`. The title defaults to `PC_COMPAT_BENCHMARK_UPSCALER_OFF=1` and `[Upscaler] upscalerMode=Off`. To opt into FSR, set the environment override to `0` and select `FSR`.

Launcher **Stop** asks the diagnostic runner to close the title. Runner waits for the title to exit, restores staged original DLLs, and unmaps the drive. After an interrupted session, run `pwsh -NoProfile -File ..\boxpcxs-runner\mapped\launch_mapped.ps1 -Manifest .\runner-manifest.json -CleanupOnly` to clean that manifest's stale staging files and matching mapping.

```powershell
# Playable launch using shared launcher settings
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action play

# Direct diagnostic / hosted launch
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action launch -NativeHost -TimeoutSeconds 150

# Automated playtest via boxpcxs-host.exe
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action test -NativeHost -Duration 150

# Read-only analysis of an existing verification directory
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action analyze -AnalyzeDir .\runner\build\<verify_dir>
```

To configure Gaming Services local-provider override for standalone tests, run `..\boxpcxs\tools\Setup-LocalGamingServices.ps1`.

### Opening Scene Diagnostics

Run `python .\tools\diag\trace_roomshell_14.py cameras --run <active-verify-dir>` during a hosted playtest to record camera candidates in `opening-cameras.jsonl`. The `live-scan` command also searches the title process for the verified geometry fingerprints and records matching addresses.

## Licensing

ViceBox uses [Apache-2.0](LICENSE).

## Further Documentation

- [docs/TITLE_HOOKS.md](docs/TITLE_HOOKS.md) -- Americas v1.0.2.1 hook inventory and ABI contract

## Companion Repositories

- [Tiny-Lane/boxpcxs](https://github.com/Tiny-Lane/boxpcxs) -- generic C++20 Xbox Series X|S (Scarlett / GDKX) to Windows x64 runtime compatibility layer
- [Tiny-Lane/boxpcxs-runner](https://github.com/Tiny-Lane/boxpcxs-runner) -- target-agnostic runner, mapped-package launcher, diagnostic collector and automated test framework
- [Tiny-Lane/xbox-voxel-demo](https://github.com/Tiny-Lane/xbox-voxel-demo) -- deterministic Windows/Xbox Scarlett 3D voxel workload and stress benchmark
- [Tiny-Lane/xbox-voxel-demo-runner](https://github.com/Tiny-Lane/xbox-voxel-demo-runner) -- declarative `runner-manifest.json` and cooperative `BoxPcXsTitleHooksV1` adapter for `xbox-voxel-demo`

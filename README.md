# vicebox

Title-specific runtime hooks, declarative runner configuration, WPF launcher GUI, and offline shader transcoder for **Americas** (`game_scarlett_master.exe` v1.0.2.1, Xbox Series X|S / Scarlett) built on top of [boxpcxs](https://github.com/Tiny-Lane/boxpcxs) and [boxpcxs-runner](https://github.com/Tiny-Lane/boxpcxs-runner).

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
| `tools/shader_cache_transcoder/` | Standalone offline Rust shader transcoder emitting neutral `PCSHPK01` (`*.pcshp`) caches (GPL-3.0 isolated, never linked by C++ runtime) |
| `docs/` | Title-specific documentation ([docs/TITLE_HOOKS.md](docs/TITLE_HOOKS.md)) |

## Expected Workspace Layout

By default, `runner-manifest.json` expects `vicebox`, `boxpcxs`, and `boxpcxs-runner` checked out as siblings under `<title_root>/project/` (or set `$env:BOXPCXS_ROOT` / `$env:BOXPCXS_RUNNER_ROOT` and override `mapped.game_root`):

```text
<title_root>/                  # Read-only Americas v1.0.2.1 directory (game_scarlett_master.exe, shaders.rpf, layout_*_xs.xml, ...)
  project/
    boxpcxs/                   # Generic Scarlett -> Windows x64 compatibility DLLs + boxpcxs-host.exe
    boxpcxs-runner/            # Generic mapped launcher, diag, playtest, and PSO precompiler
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

## Launch, Playtest & Prewarm (via `boxpcxs-runner`)

`../boxpcxs-runner` uses `./runner-manifest.json` for launch, playtest, telemetry, and PSO prewarming. Generate the shader pack before launching or prewarming against a clean cache. The manifest uses `cache/translated_shaders_rtx4070/` for both the pack and the generated PSO cache. See the [shader transcoder guide](tools/shader_cache_transcoder/README.md).

Mapped launches and playtests use ViceBox's `cache/bcpack_v3/` for persistent
BCPack results. Keep `data.bin` and `index.bin` together when relocating an
existing cache. The launcher accepts an absolute path override via
`PC_COMPAT_XCRDAPI_BCPACK_CACHE_DIR`.

```powershell
# One-click playable launch (NoDebugger + NoDebugLayer + NoTrace + KB/Mouse pass-through)
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action play

# Direct diagnostic / hosted launch
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action launch -NativeHost -TimeoutSeconds 150

# Automated playtest via boxpcxs-host.exe
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action test -NativeHost -Duration 150

# Read-only analysis of an existing verification directory
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action analyze -AnalyzeDir .\runner\build\<verify_dir>

# Offline Compute / Graphics PSO prewarming
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action precompile -NativeHost -PrecompileArgs @('-KnownCompute', '-StaticOnly', '-Processes', '4', '-Jobs', '2', '-BatchSize', '40')
pwsh -NoProfile -File ..\boxpcxs-runner\run.ps1 -Manifest .\runner-manifest.json -Action precompile -NativeHost -PrecompileArgs @('-Graphics', '-Processes', '6', '-BatchSize', '12')
```

To configure Gaming Services local-provider override for standalone tests, run `..\boxpcxs\tools\Setup-LocalGamingServices.ps1`.

## Licensing

Root C++, C#, and PowerShell components in this repository are licensed under [Apache-2.0](LICENSE). `tools/shader_cache_transcoder/` is an isolated offline CLI tool licensed separately under [GPL-3.0-or-later](tools/shader_cache_transcoder/LICENSE); see [NOTICE](NOTICE) for full multi-license boundaries.

## Further Documentation

- [docs/TITLE_HOOKS.md](docs/TITLE_HOOKS.md) -- Americas v1.0.2.1 hook inventory and ABI contract
- [tools/shader_cache_transcoder/README.md](tools/shader_cache_transcoder/README.md) -- offline `PCSHPK01` shader pack format and build

## Companion Repositories

- [Tiny-Lane/boxpcxs](https://github.com/Tiny-Lane/boxpcxs) -- generic C++20 Xbox Series X|S (Scarlett / GDKX) to Windows x64 runtime compatibility layer
- [Tiny-Lane/boxpcxs-runner](https://github.com/Tiny-Lane/boxpcxs-runner) -- target-agnostic runner, mapped-package launcher, diagnostic collector, offline PSO precompiler, and automated test framework
- [Tiny-Lane/xbox-voxel-demo](https://github.com/Tiny-Lane/xbox-voxel-demo) -- deterministic Windows/Xbox Scarlett 3D voxel workload and stress benchmark
- [Tiny-Lane/xbox-voxel-demo-runner](https://github.com/Tiny-Lane/xbox-voxel-demo-runner) -- declarative `runner-manifest.json` and cooperative `BoxPcXsTitleHooksV1` adapter for `xbox-voxel-demo`

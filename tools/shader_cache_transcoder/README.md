# Offline Shader Cache Transcoder (`pc_compat_shader_transcoder`)

Standalone offline tool that translates local Xbox Series X|S shader containers (`shaders.rpf`, `game_scarlett_master.exe`, `XboxBvhBuilder.dll`, `amd_fidelityfx_upscaler_xbox.dll` - strictly read-only) into SM 6.6 Desktop DXIL packaged in a compact neutral single-file indexed cache (`PCSHPK01`).

## Scope & Isolation

- Contains **only** the `victory-shader` translator crate (`crates/victory-shader/`, GPL-3.0-or-later, see `LICENSE`) and our thin offline batch packer (`src/main.rs`).
- Contains **zero** runtime, GPU, HLE, loader, or game-specific crates from the reference archive.
- Strictly decoupled from `d3d12_xs`: this tool runs offline to emit a neutral binary cache file (`*.pcshp`) that `d3d12_xs` loads on demand without linking or embedding GPL source.

## Wave32 correctness backports

The bundled translator retains the existing PCSH v2/v3 runtime ABI. It includes
selected Wave32 correctness improvements: a group-counter
thread-ID allocation path for multi-wave native Wave32 compute groups (disable
for A/B with `VICTORY_THREAD_TICKET=0`) and the exact-digest water tile slot
rewrite (`VICTORY_WATER_TILE_SLOTS=0` disables it). The paired Wave64 path and
non-power-of-two raw-view partition are retained. These switches affect DXIL;
regenerate the pack when changing them. They do not require a PCSH format bump.

For a separate RTX 4070 candidate using the existing raw/half-view layout:

```powershell
pwsh -NoProfile -File .\build_and_translate.ps1 -OutDir ..\..\runner\build\shader_candidate_fork_wave32 -RawViewsBase 500000 -HalfViews -RectGs -AutoLinkMeshSuffix -Jobs 8
```

Do not treat automatically linked mesh/PS pairs as interchangeable merely by
suffix. The current linker checks live interface compatibility, and existing
runtime-observed pairs should be checked before replacing the active pack.

## Usage

```powershell
# Build only (offline, uses local cargo cache):
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_and_translate.ps1 -BuildOnly

# Translate all local shaders for RTX 4070 (wave32, non-RDNA, 1M view heap cap, dxil.dll validated):
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_and_translate.ps1

# Example for AMD RDNA GPU (wave64, RDNA float ops):
pwsh -NoProfile -ExecutionPolicy Bypass -File .\build_and_translate.ps1 -MaxWave 64 -Rdna -PackName shaders_rdna.pcshp
```

Supply `-OutDir` to build a separate pack and point
`PC_COMPAT_D3D12_TRANSLATED_SHADER_PACK` to it for a comparison run.
`-Jobs` controls both Cargo and shader translation parallelism.
`failures.tsv` lists each failed shader by SHA-256, source, symbol and error.
Match its SHA-256 column against the runtime shader audit to identify the
reason for a particular pack miss. With `VICTORY_DESC_WHY=1`, descriptor-data
failures also report the tracked root parameter and the live descriptor dword
consumers. If no valid records remain, the transcoder writes the reports,
returns a failure exit code, and leaves any existing pack unchanged.

With `PC_COMPAT_D3D12_SHADER_AUDIT=1`, the runtime writes a `*.mesh_pairs.tsv`
manifest for mesh pipelines whose standalone stage is absent from the pack.
Pass that manifest to `-MeshPairs` to link the observed mesh and pixel stages
offline. Each row contains tab-separated source SHA-256 values. An all-zero
pixel hash identifies a depth-only pipeline. Before and after output pruning,
each live arbitrary pixel input must match a mesh output semantic, component
type and written components. The interface suffix is only a candidate hint,
not proof of compatibility. Linked stages are individually validated with DXIL
and indexed together by `SHA256("PCSH-MESH-PAIR-1" || mesh || pixel)`.

Optional offline generation flags:
- `-RawViewsBase <N>` / `-RawViews <N>` (`--raw-views-base` / `--raw-views`):
  enables raw-twin buffer descriptor addressing starting at slot `N` (0 disables).
  When `-ViewHeapLimit` is omitted, it defaults to `N - 1` (e.g. `500000` with
  `view_heap_limit=499999` for a 1,000,000-slot NVIDIA Tier 2 heap, or `2097152`
  with `view_heap_limit=2097151` for a 4,194,304-slot AMD Tier 3 heap).
  Split-heap packs also enable target bit 7. Byte 3 of a bounded Compute table
  span can carry the possible DWORD offsets of its raw UAV operations modulo
  32 bytes. The proof uses optimized DXIL, includes every touched component
  and is absent for unknown or narrow accesses and size queries. A matching
  runtime can use the original native buffer for a raw twin whose partial
  last DWORD is unreachable.
- `-NoAutoLinkMeshDepth` (`--no-auto-link-mesh-depth`): disables automatic
  depth-only (`pixel_sha = 0`) linked entries for >32 KiB mesh shaders (enabled
  by default whenever `--validate` is active).
- `-AutoLinkMeshSuffix` (`--auto-link-mesh-suffix`): links each >32 KiB mesh
  shader with every standalone pixel shader sharing its `_<hash8>_Wrapped`
  interface suffix (requires `--validate`).
- `-RectGs` (`--rect-gs`): synthesizes and validates SM 6.6 `RECTLIST` geometry
  shaders (`stage=2`) for standalone translated vertex shaders, keyed by the
  vertex shader's source SHA-256.
- `-RectPairs <tsv>` (`--rect-pairs`): synthesizes `RECTLIST` geometry shaders
  for observed `vs_sha\tps_sha` pairs (forwarding `SV_PrimitiveID` when read by
  the pixel shader), keyed by `SHA256("PCSH-RECT-PAIR-1" || vs || ps)`.
- `-HalfViews` (`--half-views`): lowers 16-bit half-float table places as
  unsigned integer views (`bit9` in `featureMask`, `bit2` in `targetFlags`),
  embeds canonical `(root_slot, dword_offset)` entries in `PCSH` v3 records
  for affected shaders, and exports `half_views.tsv`
  (`sha256\tstage\tslot\tdword_offset\tsource\tsymbol`) for runtimes that
  reinterpret 16-bit float/signed buffer SRVs and UAVs as unsigned integer views.
- `-NoBvhEmptyBranch` (`--no-bvh-empty-branch`): disables the default
  `bvh_empty_branch` user-data lowering (`bit10` in `featureMask`, `bit3` in
  `targetFlags`).
- `-FilterHashes <file>` (`--filter-hashes`): restricts translation to containers
  whose SHA-256 appears in `<file>` (for targeted audit verification). A
  `blake3:` token followed by 16 hexadecimal digits also matches the
  container's BLAKE3 prefix, as used by the facial LDS diagnostics.
  Explicit `--mesh-pairs` and `--rect-pairs` also retain both referenced shader
  containers, so filtering cannot remove the other stage of an observed pair.

## Output Format (`PCSHPK01` + `PCSH` v2 / v3)

All integers are little-endian.

### Pack Header (48 bytes)
- `magic[8]`: `"PCSHPK01"`
- `version` (u32): `1`
- `entryCount` (u32): number of sorted index records
- `targetFlags` (u32): `bit0=rdna`, `bit1=dxil_validated`, `bit2=half_views` (when `--half-views` is set), `bit3=bvh_empty_branch` (enabled by default unless `--no-bvh-empty-branch`), `bit4=precise_direct_heap` (always set by current transcoder), `bit5=resource_kind_class` (5-bit direct-heap resource kinds and per-table access flags), `bits8..15=maxWave`
- `viewHeapLimit` (u32): clamped null view slot (e.g. `999999` for in-place, or `499999` when `--raw-views-base 500000`)
- `rawViewsBase` (u32): `0` for in-place heap descriptors, or base slot `N` when `--raw-views-base <N>` is enabled
- `reserved` (u32): `0`
- `indexOffset` (u64): `48`
- `payloadOffset` (u64): start of 4-byte-aligned `PCSH` records

### Index Entry (68 bytes each, sorted by `(stage, sourceSha256)`)
Enables O(log N) binary search in ~1.66 MiB RAM and on-demand `ReadFile` per PSO:
- `sourceSha256[32]`: SHA-256 of original Xbox DXBC container
- `sourceDxbcHash[16]`: original DXBC header digest (`bytes[4..20]`)
- `stage` (u32): `0=PS`, `1=VS`, `2=GS`, `5=CS`, `13=MS`
- `featureMask` (u32): `bit0`=SLOT_STRIDES(`t255`), `bit1`=SLOT_TABLE_STRIDES(`t252`), `bit2`=SLOT_MEMORY/FAULTS(`t254`/`u253`), `bit3`=SPECIAL_USER_DATA, `bit4`=ROOT_INDEXED_VIEWS, `bit5`=DIRECT_HEAP_INDEXING, `bit6`=STATIC_SAMPLERS, `bit7`=ROOT_DESCRIPTORS, `bit8`=WAVE_OPS, `bit9`=HALF_VIEWS, `bit10`=BVH_EMPTY_BRANCH, `bit11`=PRECISE_DIRECT_HEAP_CLASS, `bit12`=DIRECT_RESOURCE_HEAP_READ, `bit13`=DIRECT_RESOURCE_HEAP_UAV, `bit14`=DIRECT_SAMPLER_HEAP, `bit15`=DIRECT_RESOURCE_HEAP_BUFFER_READ, `bit16`=DIRECT_RESOURCE_HEAP_TEXTURE_READ, `bit17`=DIRECT_RESOURCE_HEAP_BUFFER_UAV, `bit18`=DIRECT_RESOURCE_HEAP_TEXTURE_UAV, `bit19`=SLOT_VIEW_ADDRESSES(`t251`), `bit20`=HW_RT_RAYQUERY, `bit21`=SLOT_MEMORY_READ_ONLY.
  Bit 21 certifies that the compute shader performs no stores or atomics
  through the title page directory. The shader can report faults through
  `u253` and write through other UAV bindings, including ones backed by title
  pages. With bit 2 set and bit 21 clear, writes through the page directory
  remain possible.
- `recordOffset` (u64): file offset to `PCSH` record
- `recordSize` (u32): byte length of `PCSH` record

### `PCSH` v2 Record (108-byte header + binding metadata + DXIL + table spans)
1. 108-byte header (`PCSH`, version=2, stage, targetFlags, viewHeapLimit, rawViewsBase, userDataDwords, counts, dxilByteSize, sourceSha256[32], sourceDxbcHash[16], featureMask)
2. `UserData[userDataCount]` (16 B each: `u32 index, u8 slot, u8 rootKind, u16 pad, u32 otherCode, u32 dword`)
3. `StaticSampler[staticSamplerCount]` (40 B each)
4. `u8 rootCbvs[]`, `u8 rootSrvs[]`, `u8 rootUavs[]` (padded to 4-byte boundary)
5. `RootIndexedView[rootIndexedViewCount]` (12 B each)
6. `u8 dxil[dxilByteSize]` (SM 6.6 DXIL container)
7. Table spans in ascending root slot order, delimited by the indexed record size
   (8 B each: `u8 slot, u8 hasCbv, u8 accessFlags, u8 reserved, u32 descriptorCount`).
   When `targetFlags` bit 5 (`resource_kind_class`) is set, `accessFlags` encodes
   per-table live resource usage (`bit0`=CLASSIFIED, `bit1`=CBV, `bit2`=BUFFER_SRV,
   `bit3`=TEXTURE_SRV, `bit4`=BUFFER_UAV, `bit5`=TEXTURE_UAV, `bit6`=DYNAMIC_SPAN).
   A span covers live, statically bounded view accesses in 32-byte slots.
   Dynamic indexing uses the root-signature span or root-indexed view metadata.

### `PCSH` v3 Record (emitted only when `half_views` is non-empty)
Identical through step 6 (`u8 dxil[dxilByteSize]`), followed by:
7. 8-byte trailer header: `u32 tableSpanCount`, `u32 halfViewCount` (`> 0`)
8. `tableSpanCount` table span entries (8 B each, strictly ascending by `slot`)
9. `halfViewCount` half-view place entries (8 B each: `u8 rootSlot, u8 0, u16 0, u32 dwordOffset`, strictly ascending by `(rootSlot, dwordOffset)`)

`PCSHPK01` pack headers remain version 1, while the runtime strictly requires `PCSH` record versions v2-v4 (v1 records are rejected).

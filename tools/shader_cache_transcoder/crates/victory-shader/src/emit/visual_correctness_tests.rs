//! End-to-end DXIL validation and GPU/WARP execution tests for visual
//! correctness fixes: HDR pixel export clamping (`VICTORY_HDR_CLAMP`), RDNA2
//! dword-aligned VMEM byte offsets (`VICTORY_VMEM_ALIGN4`), explicit `MODE[3:2]`
//! f16 rounding tracking (`round16`), LDS out-of-bounds clamping
//! (`VICTORY_LDS_BOUNDS`), and unconditional thread-0 constant LDS setup
//! (`VICTORY_LDS_FIRST_INIT`).

use super::bitcode::{Attr, Term};
use super::container::SigElement;
use super::host::{Draw, Host, Stride, View};
use super::lower::lower_lds_tests::{
    TEST_LDS_BOUNDS, TEST_LDS_BOUNDS_EXEMPT, TEST_LDS_FIRST_INIT, TEST_LDS_MESH_FREE,
};
use super::lower::{
    TEST_HDR_CLAMP, TEST_VMEM_ALIGN4, blake3_hash16, lds_clamped, lds_clamped_mesh, lds_mesh_free,
    with_program,
};
use super::shader::Shader;
use super::valu_tests::ONE_AT_A_TIME;
use super::waterfall_tests::run;
use super::{HostShader, container, emit, lower, validator};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

fn validate_dxil(dxil: &[u8]) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil.to_vec())
            .expect("DXIL validation failed");
    }
}

/// Minimal pass-through vertex shader copying `POSITION` (`float4`) to `SV_Position`.
fn passthrough_vs() -> HostShader {
    let mut s = Shader::new(false);
    let b = s.entry;
    let f32t = s.t.f32;
    for col in 0..4u8 {
        let args = [
            s.m.i32(0),
            s.m.i32(0),
            s.m.i8(col),
            s.m.undef(s.t.i32),
        ];
        let v = s.op(b, "loadInput.f32", Attr::ReadNone, f32t, 4, &args);
        let out_args = [s.m.i32(0), s.m.i32(0), s.m.i8(col), v];
        s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &out_args);
    }
    s.inputs.push(SigElement {
        name: "POSITION".into(),
        index: 0,
        kind: 0,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    });
    s.outputs.push(SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 4,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    });
    s.m.terminate(b, Term::Ret);
    let dxil = s.finish();
    validate_dxil(&dxil);
    HostShader {
        stage: HwStage::Vs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        direct_heap: Default::default(),
        table_access: Default::default(),
        tlas_bindings: Vec::new(),
        hw_rt_ray_query: false,
        slot_memory_read_only: false,
        raw_uav_tail_masks: Default::default(),
    }
}

fn build_cs(
    words: &[u32],
    threads: [u32; 3],
    lds_blocks: u32,
    srv: bool,
) -> Result<HostShader, ShaderError> {
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let mut used = Vec::new();
    if srv {
        used.push(UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
    }
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    // rsrc2: user_sgpr_count=2 (bits 5:1), lds_size in bits 23:15 (128 dwords/unit).
    let rsrc2 = (2 << 1) | ((lds_blocks & 0x1FF) << 15);
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used,
        io: StageIo::Cs(ComputeIo { rsrc2, threads }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    validate_dxil(&lowered.dxil);
    Ok(HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        direct_heap: lowered.direct_heap,
        table_access: lowered.table_access,
        tlas_bindings: lowered.tlas_bindings,
        hw_rt_ray_query: lowered.hw_rt_ray_query,
        slot_memory_read_only: lowered.slot_memory_read_only,
        raw_uav_tail_masks: lowered.raw_uav_tail_masks,
    })
}

fn build_ps(words: &[u32]) -> Result<HostShader, ShaderError> {
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    };
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let shader = emit(&c, &native, &p, &st, &io, &res)?;
    validate_dxil(&shader.dxil);
    Ok(shader)
}

/// Pixel float colour outputs clamp finite > 65024 / < -65024 and map NaN to 0
/// when `VICTORY_HDR_CLAMP` is enabled, while passing finite values through when off.
#[test]
fn hdr_export_clamps_finite_inf_and_nan_on_gpu() {
    let words = [
        // v0 = +100000.0, v1 = -100000.0, v2 = qNaN, v3 = 1.5
        0x7E00_02FF,
        100_000.0f32.to_bits(),
        0x7E02_02FF,
        (-100_000.0f32).to_bits(),
        0x7E04_02FF,
        0x7FC0_0001,
        0x7E06_02FF,
        1.5f32.to_bits(),
        // exp mrt0, v0, v1, v2, v3 done vm
        0xF800_180F,
        0x0302_0100,
        0xBF81_0000, // s_endpgm
    ];

    TEST_HDR_CLAMP.set(Some(true));
    let clamped_ps = build_ps(&words).expect("clamped ps translates");
    TEST_HDR_CLAMP.set(Some(false));
    let unclamped_ps = build_ps(&words).expect("unclamped ps translates");
    TEST_HDR_CLAMP.set(None);

    let vs = passthrough_vs();
    let tri: [f32; 12] = [
        -1.0, -1.0, 0.0, 1.0,
        3.0, -1.0, 0.0, 1.0,
        -1.0, 3.0, 0.0, 1.0,
    ];

    let _lock = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0usize;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        for (mode, ps, want) in [
            ("clamped", &clamped_ps, [65024.0f32, -65024.0, 0.0, 1.5]),
            ("unclamped", &unclamped_ps, [100_000.0f32, -100_000.0, 0.0, 1.5]),
        ] {
            let (root, pso) = host.pipeline(&vs, ps).expect("pipeline");
            let texels = host
                .draw(
                    &root,
                    &pso,
                    &Draw {
                        roots: vec![],
                        textures: &[],
                        samplers: &[],
                        vertices: &tri,
                        stride: 16,
                        size: (4, 4),
                        mesh_groups: 0,
                    },
                )
                .expect("draw");
            assert_eq!(texels[0], want, "{label} ({mode})");
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP adapter ran");
}

/// Dword-or-wider raw `buffer_load_dword` and `buffer_store_dword` clear bits 1:0
/// of dynamic byte offsets per RDNA2 DWORD alignment mode (`VICTORY_VMEM_ALIGN4`).
#[test]
fn vmem_align4_clears_low_two_bits_on_raw_load_and_store_on_gpu() {
    // 8 threads: lane t reads raw SRV at dynamic byte offset `t` (0..7) and stores
    // into raw UAV at dynamic byte offset `t * 4 + 2` (intentionally misaligned).
    let words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0201, // s_load_dwordx4 s[8:11], s[2:3], 0
        0xFA00_0000,
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        0x7E02_0300, // v_mov_b32 v1, v0
        0xE030_1000, // buffer_load_dword v2, v1, s[8:11], 0 offen
        0x8002_0201,
        0xD746_0003, // v_lshl_add_u32 v3, v0, 2, 2
        0x0209_0500,
        0xE070_1000, // buffer_store_dword v2, v3, s[20:23], 0 offen
        0x8005_0203,
        0xBF81_0000, // s_endpgm
    ];
    TEST_VMEM_ALIGN4.set(Some(true));
    let shader = build_cs(&words, [8, 1, 1], 0, true).expect("align4 cs translates");
    TEST_VMEM_ALIGN4.set(None);

    let src = [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    let views = [
        View::Buffer {
            data: &src,
            stride: Stride::Raw,
        },
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::RawUav(8),
    ];
    let results = run(&shader, &views);
    assert!(!results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in results {
        assert_eq!(
            got,
            vec![
                0x1122_3344,
                0x1122_3344,
                0x1122_3344,
                0x1122_3344,
                0x5566_7788,
                0x5566_7788,
                0x5566_7788,
                0x5566_7788,
            ],
            "{label}: unaligned dword load/store should mask off low 2 address bits"
        );
    }
}

/// Explicit `s_round_mode` writes targeting `MODE[3:2]` select nearest-even (`0`)
/// vs toward-zero (`3`) for `v_cvt_f16_f32` on both GPU and WARP.
#[test]
fn round16_honors_s_round_mode_nearest_and_toward_zero_on_gpu() {
    // 1.0 + 3/4 of an f16 ULP (= 1.000732421875):
    //   nearest-even -> 0x3C01
    //   toward-zero  -> 0x3C00
    let val_bits = 1.000_732_421_875f32.to_bits();
    let words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        0x7E02_02FF, // v_mov_b32 v1, val_bits
        val_bits,
        0xBFA4_0000, // s_round_mode 0x0 (f16 nearest-even: MODE[3:2] = 0)
        0x7E04_1501, // v_cvt_f16_f32 v2, v1
        0xBFA4_000C, // s_round_mode 0xC (f16 toward-zero: MODE[3:2] = 3)
        0x7E06_1501, // v_cvt_f16_f32 v3, v1
        0xE070_0000, // buffer_store_dword v2, off, s[20:23], 0 offset:0
        0x8005_0200,
        0xE070_0004, // buffer_store_dword v3, off, s[20:23], 0 offset:4
        0x8005_0300,
        0xBF81_0000, // s_endpgm
    ];
    let shader = build_cs(&words, [1, 1, 1], 0, false).expect("round16 cs translates");
    let views = [
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::RawUav(2),
    ];
    let results = run(&shader, &views);
    assert!(!results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in results {
        assert_eq!(got[0] & 0xFFFF, 0x3C01, "{label}: MODE[3:2]=0 must round to nearest-even");
        assert_eq!(got[1] & 0xFFFF, 0x3C00, "{label}: MODE[3:2]=3 must round toward zero");
    }
}

/// Out-of-bounds LDS accesses read 0 and drop writes/atomics without clobbering
/// the last valid dword (`VICTORY_LDS_BOUNDS`).
#[test]
fn lds_bounds_clamps_oob_reads_to_zero_and_drops_oob_writes_on_gpu() {
    // lds_blocks = 1 => 128 dwords = 512 bytes (valid byte offsets 0..508; 512 is OOB).
    let words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        0x7E02_02FF, // v_mov_b32 v1, 508 (last valid dword 127)
        508,
        0x7E04_02FF, // v_mov_b32 v2, 0x1111_2222
        0x1111_2222,
        0xD834_0000, // ds_write_b32 v1, v2
        0x0000_0201,
        0xD746_0003, // v_lshl_add_u32 v3, v0, 2, 512 (dynamic OOB byte 512)
        0x03FD_0500,
        512,
        0x7E08_02FF, // v_mov_b32 v4, 0xDEAD_BEEF
        0xDEAD_BEEF,
        0xD834_0000, // ds_write_b32 v3, v4 (OOB: must drop!)
        0x0000_0403,
        0xD880_0000, // ds_add_rtn_u32 v5, v3, v4 (OOB: must drop and return 0!)
        0x0500_0403,
        0xD8D8_0000, // ds_read_b32 v6, v1 (in-bounds: must still be 0x1111_2222)
        0x0600_0001,
        0xD8D8_0000, // ds_read_b32 v7, v3 (OOB: must return 0)
        0x0700_0003,
        0xE070_0000, // buffer_store_dword v6 -> UAV[0]
        0x8005_0600,
        0xE070_0004, // buffer_store_dword v7 -> UAV[1]
        0x8005_0700,
        0xE070_0008, // buffer_store_dword v5 -> UAV[2]
        0x8005_0500,
        0x7E10_02FF, // v_mov_b32 v8, 32768 (past host capacity)
        32768,
        0xD834_0000, // ds_write_b32 v8, v4 (must drop)
        0x0000_0408,
        0xD8D8_0000, // ds_read_b32 v9, v8 (must return 0)
        0x0900_0008,
        0xE070_000C, // buffer_store_dword v9 -> UAV[3]
        0x8005_0900,
        0xBF81_0000, // s_endpgm
    ];

    TEST_LDS_BOUNDS.set(Some(true));
    let shader = build_cs(&words, [1, 1, 1], 1, false).expect("lds_bounds cs translates");
    let repaired = with_program("38a65783327c30b6", || {
        build_cs(&words, [1, 1, 1], 1, false).expect("face LDS extent repair translates")
    });
    TEST_LDS_BOUNDS.set(None);

    let views = [
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::RawUav(4),
    ];
    let results = run(&shader, &views);
    assert!(!results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in results {
        assert_eq!(got[0], 0x1111_2222, "{label}: OOB LDS write must not clobber last valid dword");
        assert_eq!(got[1], 0, "{label}: OOB LDS read must return 0");
        assert_eq!(got[2], 0, "{label}: OOB LDS atomic must return 0");
        assert_eq!(got[3], 0, "{label}: address past host capacity must return 0");
    }
    // The same shader under the legacy face exemption must really allocate
    // the inferred extra dword, including the lane-derived address at 512.
    // The address beyond the host limit is still invalid; no scratch alias.
    let repaired_results = run(&repaired, &views);
    assert!(!repaired_results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in repaired_results {
        assert_eq!(got[0], 0x1111_2222, "{label}: original LDS remains intact");
        assert_eq!(got[1], 0xBD5B_7DDE, "{label}: repaired LDS write and atomic are visible");
        assert_eq!(got[2], 0xDEAD_BEEF, "{label}: repaired atomic returns old value");
        assert_eq!(got[3], 0, "{label}: exemption cannot access past host capacity");
    }
}

/// Thread-0 constant LDS initialization under `v_cmpx_eq_u32 exec, 0, v0` runs
/// even when thread 0 was masked off earlier (`VICTORY_LDS_FIRST_INIT`), preventing
/// other threads in the group from reading stale LDS contents.
#[test]
fn lds_first_thread_init_runs_when_thread_zero_masked_off_on_gpu() {
    let words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        // Pre-fill lds[0] = 0xBAAD_F00D
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_02FF, // v_mov_b32 v2, 0xBAAD_F00D
        0xBAAD_F00D,
        0xD834_0000, // ds_write_b32 v1, v2
        0x0000_0201,
        0xBF8A_0000, // s_barrier
        // Save exec_lo in s4, then mask off thread 0 (exec &= (v0 != 0))
        0xBE84_037E, // s_mov_b32 s4, exec_lo
        0x7DAA_0080, // v_cmpx_ne_u32 exec, 0, v0
        // Thread-0 constant init: v_cmpx_eq_u32 exec, 0, v0; ds_write_b32 v1(0), v3(42)
        0x7E06_02AA, // v_mov_b32 v3, 42
        0x7DA4_0080, // v_cmpx_eq_u32 exec, 0, v0
        0xD834_0000, // ds_write_b32 v1, v3
        0x0000_0301,
        // Restore exec and sync
        0xBEFE_0304, // s_mov_b32 exec_lo, s4
        0xBF8A_0000, // s_barrier
        // Lane 1 reads lds[0] and writes UAV[0]
        0x7DA4_0081, // v_cmpx_eq_u32 exec, 1, v0
        0xD8D8_0000, // ds_read_b32 v4, v1
        0x0400_0001,
        0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0 offset:0
        0x8005_0400,
        0xBF81_0000, // s_endpgm
    ];

    TEST_LDS_FIRST_INIT.set(Some(true));
    let fixed = build_cs(&words, [4, 1, 1], 1, false).expect("first_init=on translates");
    TEST_LDS_FIRST_INIT.set(Some(false));
    let raw = build_cs(&words, [4, 1, 1], 1, false).expect("first_init=off translates");
    TEST_LDS_FIRST_INIT.set(None);

    let views = [
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::Buffer {
            data: &[0u32],
            stride: Stride::Raw,
        },
        View::RawUav(2),
    ];
    let fixed_res = run(&fixed, &views);
    let raw_res = run(&raw, &views);
    assert!(!fixed_res.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in fixed_res {
        assert_eq!(got[0], 42, "{label}: first-thread LDS init must execute even when lane 0 was masked off");
    }
    for (label, got) in raw_res {
        assert_eq!(got[0], 0xBAAD_F00D, "{label}: with first-init off, masked lane 0 leaves stale LDS value");
    }
}

/// Pure-Rust BLAKE3-256 first-16-hex-char prefix matches official BLAKE3 test vectors
/// across empty, sub-block, single-chunk, 2-chunk, and 3-chunk unbalanced inputs.
#[test]
fn blake3_hash16_matches_official_vectors() {
    assert_eq!(blake3_hash16(b""), "af1349b9f5f9a1a6");
    assert_eq!(blake3_hash16(b"abc"), "6437b3ac38465133");
    let seq = |len: usize| -> Vec<u8> { (0..len).map(|i| (i % 251) as u8).collect() };
    assert_eq!(blake3_hash16(&seq(1)), "2d3adedff11b61f1");
    assert_eq!(blake3_hash16(&seq(1024)), "42214739f095a406");
    assert_eq!(blake3_hash16(&seq(1025)), "d00278ae47eb27b3");
    assert_eq!(blake3_hash16(&seq(2048)), "e776b6028c7cd22a");
    assert_eq!(blake3_hash16(&seq(3072)), "b98cb0ff3623be03");
}

/// Facial compute shaders (via `with_program` BLAKE3 hash) and mesh shaders
/// (`lds_mesh_free` default on) are exempt from LDS bounds clamping, while
/// non-exempt compute shaders retain strict clamping.
#[test]
fn lds_bounds_exempts_face_programs_and_mesh_shaders_by_default() {
    let cs_words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        0xD746_0001, // v_lshl_add_u32 v1, v0, 2, 0
        0x0201_0500,
        0xD8D8_0000, // ds_read_b32 v2, v1
        0x0200_0001,
        0xE070_0000, // buffer_store_dword v2 -> UAV[0]
        0x8005_0200,
        0xBF81_0000, // s_endpgm
    ];

    TEST_LDS_BOUNDS.set(Some(true));
    TEST_LDS_BOUNDS_EXEMPT.set(None);
    TEST_LDS_MESH_FREE.set(None);

    // 1. Default built-in face compute shader hash skips LDS bounds clamping.
    let face_clamped = with_program("38a65783327c30b6", || {
        let _ = build_cs(&cs_words, [1, 1, 1], 1, false).expect("face cs translates");
        lds_clamped()
    });
    assert_eq!(face_clamped, 0, "face compute shader must be exempt from LDS clamping");

    // 2. Non-exempt compute shader keeps LDS bounds clamping.
    let other_clamped = with_program("1111111111111111", || {
        let _ = build_cs(&cs_words, [1, 1, 1], 1, false).expect("other cs translates");
        lds_clamped()
    });
    assert!(other_clamped > 0, "non-exempt compute shader must keep LDS clamping");

    // 3. Nested with_program & panic unwind restore outer program identity.
    with_program("38a65783327c30b6", || {
        let caught = std::panic::catch_unwind(|| {
            with_program("2222222222222222", || -> () {
                panic!("simulated failure");
            })
        });
        assert!(caught.is_err());
        let _ = build_cs(&cs_words, [1, 1, 1], 1, false).expect("outer face cs translates");
        assert_eq!(lds_clamped(), 0, "outer face exemption must survive inner panic");
    });

    // 4. Mesh shaders default to unclamped (`lds_mesh_free() == true`), and clamp when disabled.
    assert!(lds_mesh_free(), "VICTORY_LDS_MESH_FREE must default to true");
    let ms_words: [u32; 5] = [
        0xD746_0001, // v_lshl_add_u32 v1, v0, 2, 0
        0x0201_0500,
        0xD8D8_0000, // ds_read_b32 v2, v1
        0x0200_0001,
        0xBF81_0000, // s_endpgm
    ];
    let build_ms = || {
        let native = NativeProgram {
            stage: HwStage::Ms,
            wave64: false,
            vgprs: 32,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Ms(crate::native::MeshIo {
                threads: 32,
                lds_bytes: 512,
                max_vertices: 3,
                max_primitives: 1,
                topology: 2,
                outputs: Vec::new(),
                clip_cntl: 0,
            }),
            code: ms_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ms ir");
        let st = structure::structure(&p).expect("ms structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("ms res");
        let io = io::raise(&p, &native).expect("ms io");
        lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("ms lower")
    };
    let (free_clamped, free_is_mesh) = with_program("1111111111111111", || {
        let _ = build_ms();
        (lds_clamped(), lds_clamped_mesh())
    });
    assert_eq!(free_clamped, 0, "mesh shader must skip LDS bounds clamping by default");
    assert!(!free_is_mesh);

    TEST_LDS_MESH_FREE.set(Some(false));
    let (clamped_cnt, clamped_is_mesh) = with_program("1111111111111111", || {
        let _ = build_ms();
        (lds_clamped(), lds_clamped_mesh())
    });
    assert!(clamped_cnt > 0 && clamped_is_mesh, "disabling lds_mesh_free must clamp mesh LDS");

    TEST_LDS_BOUNDS.set(None);
    TEST_LDS_MESH_FREE.set(None);
}

/// `ds_bpermute_b32` runs cleanly on Wave64 shaders targeting a Wave32 host
/// (within each 32-lane half per RDNA2 ISA 10.4.4) and yields 0 for inactive
/// source lanes instead of NVIDIA undefined WaveReadLaneAt garbage.
#[test]
fn ds_bpermute_zeros_inactive_lanes_in_wave64_on_wave32_host_on_gpu() {
    let words: [u32; 16] = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        // v1 = v0 + 100 (per-lane payload)
        0x4A02_00FF, // v_add_nc_u32 v1, 100, v0
        100,
        // v2 = (v0 ^ 1) << 2 (byte address of neighbor lane within half)
        0x3A04_0081, // v_xor_b32 v2, 1, v0
        0x3404_0482, // v_lshlrev_b32 v2, 2, v2
        // v4 = v0 & 31 (lane within 32-lane half)
        0x3608_009F, // v_and_b32 v4, 31, v0
        // Mask off lane 1 of each 32-lane half (lanes 1 and 33 become INACTIVE).
        0x7DAA_0881, // v_cmpx_ne_u32 exec, 1, v4
        // ds_bpermute_b32 v3, v2, v1 (opcode 0xB3 => 0xD800_0000 | (0xB3 << 18) = 0xDACC_0000)
        0xDACC_0000, // ds_bpermute_b32 v3, v2, v1
        0x0300_0102,
        // Store v3 to UAV[v0 * 4]
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xE070_1000, // buffer_store_dword v3, v5, s[20:23], 0 offen
        0x8005_0305,
        0xBF81_0000, // s_endpgm
    ];

    let prev_wave = lower::host_max_wave();
    lower::set_host_max_wave(32);
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("st");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("res");
    let io = io::raise(&p, &native).expect("io");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("wave64 ds_bpermute cs translates on wave32 host");
    lower::set_host_max_wave(prev_wave);
    validate_dxil(&lowered.dxil);
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        direct_heap: Default::default(),
        table_access: Default::default(),
        tlas_bindings: Vec::new(),
        hw_rt_ray_query: false,
        slot_memory_read_only: false,
        raw_uav_tail_masks: Default::default(),
    };
    let views = [
        View::Buffer { data: &[0u32], stride: Stride::Raw },
        View::Buffer { data: &[0u32], stride: Stride::Raw },
        View::RawUav(64),
    ];
    let results = run(&shader, &views);
    assert!(!results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in results {
        assert_eq!(got[0], 0, "{label}: lane 0 reading inactive lane 1 must yield 0");
        assert_eq!(got[2], 103, "{label}: lane 2 reading active lane 3 must yield 103");
        assert_eq!(got[3], 102, "{label}: lane 3 reading active lane 2 must yield 102");
        assert_eq!(got[32], 0, "{label}: upper-half lane 32 reading inactive lane 33 must yield 0");
        assert_eq!(got[34], 135, "{label}: upper-half lane 34 reading active lane 35 must yield 135");
        assert_eq!(got[35], 134, "{label}: upper-half lane 35 reading active lane 34 must yield 134");
    }
}

/// `ds_swizzle_b32` yields 0 when reading from an inactive source lane instead
/// of returning NVIDIA undefined WaveReadLaneAt data.
#[test]
fn ds_swizzle_zeros_inactive_source_lanes_on_gpu() {
    let words = [
        0xBE82_0300, // s_mov_b32 s2, s0
        0xBE83_0380, // s_mov_b32 s3, 0
        0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64
        0xFA00_0040,
        // v1 = v0 + 500
        0x4A02_00FF, // v_add_nc_u32 v1, 500, v0
        500,
        // Mask off lane 1 (lanes 0, 2, 3 remain active; lane 1 is inactive).
        0x7DAA_0081, // v_cmpx_ne_u32 exec, 1, v0
        // ds_swizzle_b32 v3, v1 offset:0x041F (and=31, or=0, xor=1 -> neighbor lane ^ 1)
        0xD8D4_041F,
        0x0300_0001,
        // Store v3 to UAV[v0 * 4]
        0x340A_0082, // v_lshlrev_b32 v5, 2, v0
        0xE070_1000, // buffer_store_dword v3, v5, s[20:23], 0 offen
        0x8005_0305,
        0xBF81_0000, // s_endpgm
    ];

    let shader = build_cs(&words, [32, 1, 1], 0, false).expect("ds_swizzle cs translates");
    let views = [
        View::Buffer { data: &[0u32], stride: Stride::Raw },
        View::Buffer { data: &[0u32], stride: Stride::Raw },
        View::RawUav(32),
    ];
    let results = run(&shader, &views);
    assert!(!results.is_empty(), "neither hardware nor WARP ran");
    for (label, got) in results {
        assert_eq!(got[0], 0, "{label}: lane 0 swizzling inactive lane 1 must yield 0 (got={:?})", &got[..8]);
        assert_eq!(got[2], 503, "{label}: lane 2 swizzling active lane 3 must yield 503 (got={:?})", &got[..8]);
        assert_eq!(got[3], 502, "{label}: lane 3 swizzling active lane 2 must yield 502 (got={:?})", &got[..8]);
    }
}

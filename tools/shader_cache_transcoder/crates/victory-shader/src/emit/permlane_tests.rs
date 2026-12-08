//! Synthetic row permutations on hosts supporting waves of at least 32 lanes.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS1, D3D12_FEATURE_DATA_D3D12_OPTIONS1,
};

use super::bitcode::{Attr, Bin, Term, pred};
use super::host::{Dispatch, Host, Root, View};
use super::shader::{Shader, flags};
use super::{DirectHeapUsage, HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const THREADS: u32 = 128;
const OLD: u32 = 42;
const BASE: u32 = 0x1234_0000;

fn wave_options(host: &Host) -> D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: options is the correctly sized output for this feature query.
    unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .expect("wave capabilities");
    }
    options
}

fn native(cross: bool, fi: bool, bc: bool, alias: bool, wave64: bool) -> NativeProgram {
    let mov = |dst: u32, src: u32| 0x7E00_0200 | dst << 17 | src;
    let smov = |dst: u32, src: u32| 0xBE80_0300 | dst << 16 | src;
    let mut words = vec![
        smov(5, 128),
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25,   // s_load_dwordx4 s[8:11], s[4:5], 0
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0 (output byte offset)
        0x4A0A_00FF,
        BASE, // v_add_nc_u32 v5, BASE, v0
        mov(6, if alias { 256 + 5 } else { 128 + OLD }),
    ];
    words.push(if wave64 { 0xBEFE_0402 } else { smov(126, 2) }); // exec = s[2:3] / s2
    words.extend([
        0xD400_0006
            | (if cross { 0x378 } else { 0x377 }) << 16
            | u32::from(fi) << 11
            | u32::from(bc) << 12,
        (256 + if alias { 6 } else { 5 }) | (1 << 18),
    ]); // v_permlane[x]16_b32 v6, v5/v6, s0, s1
    words.push(if wave64 { 0xBEFE_04C1 } else { smov(126, 193) }); // restore EXEC
    words.extend([
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 6 << 8 | 7, // buffer_store_dword v6, v7, s[8:11], 0 offen
        0xBF81_0000,
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [THREADS, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered(native: &NativeProgram, host_wave: u32) -> Result<HostShader, ShaderError> {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, native).expect("io");
    let was = lower::TEST_HOST_WAVE.replace(Some(host_wave));
    let result = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_HOST_WAVE.set(was);
    let result = result?;
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: result.dxil,
        user_data: result.user_data,
        samplers: result.samplers,
        static_samplers: Vec::new(),
        root_cbvs: result.root_cbvs,
        root_srvs: result.root_srvs,
        root_uavs: result.root_uavs,
        root_indexed_views: res.root_indexed_views,
        half_views: Vec::new(),
        direct_heap: result.direct_heap,
        table_access: result.table_access,
        tlas_bindings: result.tlas_bindings,
        hw_rt_ray_query: result.hw_rt_ray_query,
        slot_memory_read_only: result.slot_memory_read_only,
        raw_uav_tail_masks: result.raw_uav_tail_masks,
    };
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation");
            assert_eq!(copy[4..20], shader.dxil[4..20], "container hash");
        }
        Err(e) => eprintln!("DXIL validator unavailable: {e}"),
    }
    Ok(shader)
}

#[test]
fn permlane_ignores_upper_opsel_bits() {
    // RDNA2 ISA 12.12: OP_SEL[2:3] have no meaning for 32-bit v_permlane[x]16_b32;
    // console shaders set OP_SEL = 0b1001 (FI=1, OP_SEL[3]=1) and must lower cleanly.
    for (cross, extra_opsel, fi, bc) in [
        (true, 1u32 << 3, true, false),
        (false, 3u32 << 2, false, true),
    ] {
        let mut prog = native(cross, fi, bc, false, true);
        let mut words: Vec<u32> = prog
            .code
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let target_op = if cross { 0x378 } else { 0x377 };
        let word = words
            .iter_mut()
            .find(|w| (**w >> 26) == 0x35 && ((**w >> 16) & 0x3FF) == target_op)
            .expect("permlane opcode");
        *word |= extra_opsel << 11;
        prog.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shader = lowered(&prog, 32).expect("permlane with upper OP_SEL bits should lower");
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
    }
}

#[test]
fn permlane_fetch_inactive_outside_the_host_branch_is_rejected() {
    let mut native = native(true, true, false, false, false);
    let mut words: Vec<u32> = native
        .code
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    // Skip the permutation when EXEC is empty. Structurisation turns this
    // into a host lane branch, so FI cannot read lanes that took the skip.
    words.insert(8, 0xBF88_0002); // s_cbranch_execz +2 (to the EXEC restore)
    native.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(matches!(
        lowered(&native, 32),
        Err(ShaderError::Unsupported {
            what: "a permlane fetch from lanes outside the host branch",
            ..
        })
    ));
}

/// Direct DXIL control for the translated row tests. Each lane reads a different
/// lane selected at runtime and writes its observed wave width and readback.
#[test]
fn wave32_hardware_reports_width_and_supports_dynamic_lane_reads() {
    check_wave32_lane_reads(false, false);
}

#[test]
#[ignore = "explicit diagnostic for WARP dynamic WaveReadLaneAt miscompilation"]
fn wave32_warp_reports_width_and_supports_dynamic_lane_reads() {
    check_wave32_lane_reads(true, false);
}

#[test]
#[ignore = "standalone WARP fixed-source broadcast experiment"]
fn wave32_warp_supports_lane_reads_with_fixed_broadcasts() {
    check_wave32_lane_reads(true, true);
}

fn check_wave32_lane_reads(warp: bool, broadcast: bool) {
    const WAVE: u32 = 32;
    const FIXED_PICK: u32 = 13;
    let backend = if warp { "WARP" } else { "hardware" };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !warp && std::env::var_os("VICTORY_WARP").is_some_and(|value| value == "1") {
        eprintln!("hardware probe requires the hardware adapter; skipped with VICTORY_WARP=1");
        return;
    }
    let Ok(host) = Host::new(warp) else {
        eprintln!("no SM 6.6 {backend} device; skipped");
        return;
    };
    let waves = wave_options(&host);
    if !waves.WaveOps.as_bool()
        || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&WAVE)
    {
        eprintln!("{backend} cannot run WaveSize(32); skipped");
        return;
    }

    let mut s = Shader::new(false);
    s.threads = Some([THREADS, 1, 1]);
    s.wave_size = Some(WAVE);
    s.flags |= flags::WAVE_OPS;
    let b = s.entry;
    let ty = s.t.i32;
    let width = s.op(b, "waveGetLaneCount", Attr::ReadNone, ty, 112, &[]);
    let lane = s.op(b, "waveGetLaneIndex", Attr::ReadOnly, ty, 111, &[]);
    let k5 = s.m.i32(5);
    let k7 = s.m.i32(7);
    let k31 = s.m.i32(WAVE - 1);
    let base = s.m.i32(BASE);
    let pick = s.m.bin(b, Bin::Mul, lane, k5);
    let pick = s.m.bin(b, Bin::Add, pick, k7);
    let pick = s.m.bin(b, Bin::And, pick, k31);
    let value = s.m.bin(b, Bin::Add, lane, base);
    let read = if broadcast {
        // Every lane participates here, so every constant source is active.
        let mut result = value;
        for source in 0..WAVE {
            let source = s.m.i32(source);
            let read = s.op(
                b,
                "waveReadLaneAt.i32",
                Attr::NoUnwind,
                ty,
                117,
                &[value, source],
            );
            let selected = s.m.cmp(b, pred::EQ, pick, source);
            result = s.m.select(b, selected, read, result);
        }
        result
    } else {
        s.op(
            b,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            ty,
            117,
            &[value, pick],
        )
    };
    let fixed = s.m.i32(FIXED_PICK);
    let fixed_read = s.op(
        b,
        "waveReadLaneAt.i32",
        Attr::NoUnwind,
        ty,
        117,
        &[value, fixed],
    );
    let flat = s.op(
        b,
        "flattenedThreadIdInGroup.i32",
        Attr::ReadNone,
        ty,
        96,
        &[],
    );
    let stride = s.m.i32(16);
    let address = s.m.bin(b, Bin::Mul, flat, stride);
    let slot = s.m.i32(0);
    let uav = s.heap_handle_at(
        b,
        slot,
        false,
        false,
        (11 | 0x1000, 0),
        true,
        DirectHeapUsage {
            resource_heap_buffer_uav: true,
            ..Default::default()
        },
        &[],
    );
    let unused = s.m.undef(ty);
    let mask = s.m.i8(0xF);
    let align = s.m.i32(4);
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        s.t.void,
        140,
        &[
            uav, address, unused, width, lane, fixed_read, read, mask, align,
        ],
    );
    s.m.terminate(b, Term::Ret);
    let (mut dxil, direct_heap, table_access, _) = s.finish_with_usage();
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut dxil)
            .expect("native wave probe DXIL validation");
    }
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        direct_heap,
        table_access,
        tlas_bindings: Vec::new(),
        hw_rt_ray_query: false,
        slot_memory_read_only: false,
        raw_uav_tail_masks: Default::default(),
    };
    let (root, pso) = host
        .compute_pipeline(&shader)
        .expect("native Wave32 pipeline");
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![0]))],
                views: &[View::RawUav(4 * THREADS)],
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .expect("native Wave32 dispatch");
    let mut seen = [0u32; WAVE as usize];
    let mut wrong = Vec::new();
    for (thread, words) in out[0].chunks_exact(4).enumerate() {
        let lane = words[1];
        if lane < WAVE {
            seen[lane as usize] += 1;
        }
        let pick = (5 * lane + 7) & (WAVE - 1);
        if words[0] != WAVE || lane >= WAVE || words[2..] != [BASE + FIXED_PICK, BASE + pick] {
            wrong.push((thread, words));
        }
    }
    assert!(
        wrong.is_empty(),
        "{backend} Wave32: wrong [width, lane, fixed read, dynamic read] in {} threads, first four {:x?}",
        wrong.len(),
        &wrong[..wrong.len().min(4)]
    );
    assert_eq!(seen, [THREADS / WAVE; WAVE as usize]);
    eprintln!(
        "{backend} Wave32: all {THREADS} threads read both fixed and dynamic lanes at width {WAVE}"
    );
}

#[test]
fn permlane_split_wave64_uses_each_halfs_exec_word() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 hardware device; skipped");
        return;
    };
    let waves = wave_options(&host);
    if !waves.WaveOps.as_bool() || !(waves.WaveLaneCountMin..=waves.WaveLaneCountMax).contains(&32)
    {
        eprintln!("hardware cannot run WaveSize(32); skipped");
        return;
    }
    let shader =
        lowered(&native(true, false, true, false, true), 32).expect("lower split Wave64 permlane");
    let (root, pso) = host
        .compute_pipeline(&shader)
        .expect("split Wave64 permlane pipeline");
    for masks in [[0x0001_0021u32, 0x0084_0014], [0, 0x0002_0002]] {
        // The identity selectors in the opcode read the same column in the other row.
        let constants = [0x7654_3210, 0xFEDC_BA98, masks[0], masks[1]];
        let mut ud = vec![0; shader.user_data_dwords() as usize];
        for u in &shader.user_data {
            if u.root == RootType::Constants {
                ud[u.index as usize] = constants[u.dword as usize];
            }
        }
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views: &[View::RawUav(THREADS)],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .expect("dispatch split Wave64 permlane");
        let active = |t: u32| masks[((t >> 5) & 1) as usize] & (1 << (t & 31)) != 0;
        for t in 0..THREADS {
            let src = t ^ 16;
            let want = if !active(t) {
                OLD
            } else if active(src) {
                BASE + src
            } else {
                0
            };
            assert_eq!(
                out[0][t as usize], want,
                "EXEC masks {masks:x?}, thread {t}"
            );
        }
    }
    eprintln!("split Wave64 permlane: all 128 threads match the asymmetric EXEC oracle");
}

#[test]
fn permlane_rows_and_inactive_sources() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    // WARP miscompiles dynamic `WaveReadLaneAt` across 8-lane sub-waves (see
    // `wave32_warp_reports_width_and_supports_dynamic_lane_reads` above); run
    // hardware by default and include WARP only when explicitly requested via
    // `VICTORY_WARP=1`.
    let backends: &[(&str, bool)] = if std::env::var_os("VICTORY_WARP").is_some_and(|v| v == "1") {
        &[("hardware", false), ("WARP", true)]
    } else {
        &[("hardware", false)]
    };
    for &(backend, warp) in backends {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {backend}; skipped");
            continue;
        };
        let options = wave_options(&host);
        eprintln!(
            "{backend} waves {}..{}",
            options.WaveLaneCountMin, options.WaveLaneCountMax
        );
        if options.WaveLaneCountMax < 32 {
            eprintln!("{backend} cannot hold two 16-lane rows; GPU checks skipped");
            continue;
        }
        ran += 1;
        eprintln!("permlane: testing row and EXEC cases on {backend}");
        for wave64 in [false, true] {
            if options.WaveLaneCountMin > if wave64 { 64 } else { 32 } {
                eprintln!("{backend} does not support the requested console wave size; skipped");
                continue;
            }
            for cross in [false, true] {
                for fi in [false, true] {
                    for bc in [false, true] {
                        for alias in [false, true] {
                            let shader = lowered(
                                &native(cross, fi, bc, alias, wave64),
                                options.WaveLaneCountMax,
                            )
                            .expect("lower permlane");
                            let (root, pso) =
                                host.compute_pipeline(&shader).expect("permlane pipeline");
                            for selectors in [
                                [0x7654_3210u32, 0xFEDC_BA98], // identity
                                [0x89AB_CDEF, 0x0123_4567],    // reverse
                                [0, 0],                        // broadcast lane 0
                                [u32::MAX, u32::MAX],          // broadcast lane 15
                                [0xF10E_2D3C, 0x4B5A_6978],    // arbitrary; both selector words
                            ] {
                                for mask in [u32::MAX, 0x5555_5555, 0xFFFF_0000, 1, 0] {
                                    let constants = [selectors[0], selectors[1], mask, mask];
                                    let mut ud = vec![0; shader.user_data_dwords() as usize];
                                    for u in &shader.user_data {
                                        ud[u.index as usize] = if u.root == RootType::Constants {
                                            constants[u.dword as usize]
                                        } else {
                                            0
                                        };
                                    }
                                    let out = host
                                        .dispatch(
                                            &root,
                                            &pso,
                                            &Dispatch {
                                                roots: vec![(0, Root::Constants(ud))],
                                                views: &[View::RawUav(THREADS)],
                                                samplers: &[],
                                                groups: [1, 1, 1],
                                            },
                                        )
                                        .expect("dispatch permlane");
                                    for t in 0..THREADS {
                                        let pos = t % 16;
                                        let packed =
                                            u64::from(selectors[0]) | u64::from(selectors[1]) << 32;
                                        let pick = (packed >> (4 * pos)) as u32 & 15;
                                        let src = ((t & !15) ^ if cross { 16 } else { 0 }) | pick;
                                        let old = if alias { BASE + t } else { OLD };
                                        let want = if mask >> (t % 32) & 1 == 0 {
                                            old
                                        } else if fi || mask >> (src % 32) & 1 != 0 {
                                            BASE + src
                                        } else if bc {
                                            0
                                        } else {
                                            old
                                        };
                                        let got = out[0][t as usize];
                                        assert_eq!(
                                            got, want,
                                            "{backend} wave64={wave64} cross={cross} fi={fi} bc={bc} alias={alias} selectors={selectors:x?} mask={mask:x} lane={t}"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!("permlane: all row and EXEC cases passed on {backend}");
    }
    if ran == 0 {
        eprintln!("no SM 6.6 device with 32-lane rows; GPU checks skipped");
    }
}

//! Pure-CPU unit tests for exact direct descriptor-heap classification.
//! None of these tests open a D3D12 device or execute GPU shaders.

use std::collections::BTreeMap;

use super::{
    DirectHeapUsage, HostShader, SLOT_MEMORY, TABLE_ACCESS_BUFFER_SRV, TABLE_ACCESS_BUFFER_UAV,
    TABLE_ACCESS_CBV, TABLE_ACCESS_TEXTURE_SRV, TABLE_ACCESS_TEXTURE_UAV, classify_table_props,
    emit, link,
};
use crate::dxbc::{Container, FourCC};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const SFI0_RESOURCE_HEAP: u64 = 0x0200_0000;
const SFI0_SAMPLER_HEAP: u64 = 0x0400_0000;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    0xBF06_0000 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cselect_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x0A << 23) | ((sdst as u32 & 0x7F) << 16) | ((src1 as u32) << 8) | src0 as u32
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | (simm16 as u16 as u32)
}

const fn s_load_dwordx4(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn s_load_dwordx8(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (0x001 << 9) | (src0 as u32 & 0x1FF)
}

const fn buffer_load_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x0C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn buffer_atomic_add(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x32 << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn s_buffer_load_dword(dst: u8, srsrc: u8, byte_off: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x08 << 18 | (dst as u32) << 6 | (srsrc as u32 >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

// MIMG image_load (op=0x000, unorm=1, dmask=0x1, dim=SQ_RSRC_IMG_2D=1)
const fn image_load_2d(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0xF000_1108,
        (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

// MIMG image_store (op=0x008, unorm=1, dmask=0xF, dim=SQ_RSRC_IMG_2D=1)
const fn image_store_2d(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0xF020_1F08,
        (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8) | (vaddr as u32),
    ]
}

fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

fn used_table(kind: ResourceType, table_offset_dwords: u32, dwords: u8, user_data: u8, slot: u8) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data,
        slot,
    }
}

fn compile_cs(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    user_sgprs: u32,
) -> HostShader {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: user_sgprs << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let empty = Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    emit(&empty, &native, &p, &st, &io, &res).expect("emit")
}

fn sfi0_flags(dxil: &[u8]) -> u64 {
    let c = Container::parse(dxil).expect("DXIL container");
    let part = c.part(FourCC::SFI0).expect("SFI0");
    u64::from_le_bytes(part.data[..8].try_into().unwrap())
}

#[test]
fn direct_heap_usage_bits_roundtrip() {
    for bits in 0..32u8 {
        let usage = DirectHeapUsage::from_bits(bits);
        assert_eq!(usage.to_bits(), bits);
        assert_eq!(usage.resource_heap_buffer_read, (bits & 0x01) != 0);
        assert_eq!(usage.resource_heap_texture_read, (bits & 0x02) != 0);
        assert_eq!(usage.resource_heap_buffer_uav, (bits & 0x04) != 0);
        assert_eq!(usage.resource_heap_texture_uav, (bits & 0x08) != 0);
        assert_eq!(usage.sampler_heap, (bits & 0x10) != 0);
        assert_eq!(usage.resource_heap_read(), (bits & 0x03) != 0);
        assert_eq!(usage.resource_heap_uav(), (bits & 0x0C) != 0);
    }
}

#[test]
fn classify_props_covers_known_kinds_and_fails_closed_on_unknown() {
    // Non-UAV buffer & CBV kinds (10..=13)
    for kind in 10..=13u32 {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind);
        assert_eq!(dh.to_bits(), 0x01, "kind={kind}");
        let expected_table = if kind == 13 {
            TABLE_ACCESS_CBV
        } else {
            TABLE_ACCESS_BUFFER_SRV
        };
        assert_eq!(classify_table_props(kind), expected_table, "kind={kind}");
    }
    // Non-UAV texture & RTAS kinds (1..=9, 16)
    for kind in (1..=9u32).chain(std::iter::once(16)) {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind);
        assert_eq!(dh.to_bits(), 0x02, "kind={kind}");
        assert_eq!(classify_table_props(kind), TABLE_ACCESS_TEXTURE_SRV, "kind={kind}");
    }
    // Unknown non-UAV kinds fail closed (both buffer & texture read; all non-UAV table bits)
    for kind in [0u32, 14, 15, 17, 255] {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind);
        assert_eq!(dh.to_bits(), 0x01 | 0x02, "unknown non-UAV kind={kind}");
        assert_eq!(
            classify_table_props(kind),
            TABLE_ACCESS_CBV | TABLE_ACCESS_BUFFER_SRV | TABLE_ACCESS_TEXTURE_SRV,
            "unknown non-UAV kind={kind}"
        );
    }
    // UAV buffer kinds (10..=12 with 0x1000)
    for kind in 10..=12u32 {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind | 0x1000);
        assert_eq!(dh.to_bits(), 0x04, "uav kind={kind}");
        assert_eq!(classify_table_props(kind | 0x1000), TABLE_ACCESS_BUFFER_UAV, "uav kind={kind}");
    }
    // UAV texture kinds (1..=9 with 0x1000)
    for kind in 1..=9u32 {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind | 0x1000);
        assert_eq!(dh.to_bits(), 0x08, "uav kind={kind}");
        assert_eq!(classify_table_props(kind | 0x1000), TABLE_ACCESS_TEXTURE_UAV, "uav kind={kind}");
    }
    // Unknown UAV kinds fail closed (both buffer & texture UAV)
    for kind in [0u32, 13, 14, 15, 16, 255] {
        let dh = DirectHeapUsage::classify_resource_heap_props(kind | 0x1000);
        assert_eq!(dh.to_bits(), 0x04 | 0x08, "unknown UAV kind={kind}");
        assert_eq!(
            classify_table_props(kind | 0x1000),
            TABLE_ACCESS_BUFFER_UAV | TABLE_ACCESS_TEXTURE_UAV,
            "unknown UAV kind={kind}"
        );
    }
}

#[test]
fn table_only_srv_and_uav_have_no_title_direct_heap() {
    let mut words = Vec::new();
    // s[2:3] = Table base (s0, 0)
    words.push(s_mov_b32(2, 0));
    words.push(s_mov_b32(3, 0x80));
    words.extend(s_load_dwordx4(8, 2, 0)); // table SRV at byte 0
    words.extend(s_load_dwordx4(12, 2, 32)); // table UAV at byte 32
    words.extend(buffer_load_dword(0, 8, 0));
    words.extend(buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![param(RootType::Table, 0, 1, 0)],
        vec![
            used_table(ResourceType::Srv, 0, 4, 0, 0),
            used_table(ResourceType::Uav, 8, 4, 0, 0),
        ],
        1,
    );
    assert_ne!(sfi0_flags(&shader.dxil) & SFI0_RESOURCE_HEAP, 0);
    assert_eq!(shader.direct_heap, DirectHeapUsage::default());
    assert_eq!(
        shader.table_access,
        BTreeMap::from([(0, TABLE_ACCESS_BUFFER_SRV | TABLE_ACCESS_BUFFER_UAV)])
    );
}

#[test]
fn table_access_separates_cbv_texture_srv_texture_uav_and_excludes_sampler_table() {
    // s0 = Table 0 (texture SRV), s1 = Table 1 (CBV), s2 = Table 2 (sampler), s3 = Table 3 (texture UAV)
    let mut words = vec![
        s_mov_b32(4, 0),
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 1),
        s_mov_b32(7, 0x80),
        s_mov_b32(8, 2),
        s_mov_b32(9, 0x80),
        s_mov_b32(10, 3),
        s_mov_b32(11, 0x80),
    ];
    words.extend(s_load_dwordx8(12, 4, 0)); // Table 0 texture SRV s[12:19]
    words.extend(s_load_dwordx4(20, 6, 0)); // Table 1 CBV s[20:23]
    words.extend(s_load_dwordx4(24, 8, 0)); // Table 2 sampler s[24:27]
    words.extend(s_load_dwordx8(28, 10, 0)); // Table 3 texture UAV s[28:35]
    words.extend(s_buffer_load_dword(36, 20, 0)); // CBV load -> s36
    words.push(v_mov_b32(2, 36)); // v2 = s36
    words.push(v_mov_b32(3, 0x80)); // v3 = 0
    // image_sample_lz v[12:15], v[2:3], s[12:19], s[24:27] dmask:0xf dim:2D
    // rsrc = s12 -> 12>>2 = 3; samp = s24 -> 24>>2 = 6
    words.extend([0xF09C_0F08, (6 << 21) | (3 << 16) | (12 << 8) | 2]);
    words.extend(image_store_2d(12, 2, 28)); // store to Table 3 texture UAV
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
            param(RootType::Table, 3, 1, 3),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 8, 0, 0),
            used_table(ResourceType::Cbv, 0, 4, 1, 1),
            used_table(ResourceType::Sampler, 0, 4, 2, 2),
            used_table(ResourceType::Uav, 0, 8, 3, 3),
        ],
        4,
    );
    assert_eq!(shader.direct_heap, DirectHeapUsage::default());
    assert_eq!(
        shader.table_access,
        BTreeMap::from([
            (0, TABLE_ACCESS_TEXTURE_SRV),
            (1, TABLE_ACCESS_CBV),
            (3, TABLE_ACCESS_TEXTURE_UAV),
        ]),
        "sampler-only table slot 2 must be omitted while slots 0, 1, 3 retain exact kinds"
    );
}

#[test]
fn resource_heap_srv_read_sets_only_buffer_read_flag() {
    // s0 = ResourceHeap, s1 = Table
    let mut words = vec![
        s_mov_b32(2, 0),
        s_mov_b32(3, 0x80),
        s_mov_b32(4, 1),
        s_mov_b32(5, 0x80),
    ];
    words.extend(s_load_dwordx4(8, 2, 0)); // ResourceHeap SRV
    words.extend(s_load_dwordx4(12, 4, 0)); // Table UAV
    words.extend(buffer_load_dword(0, 8, 0));
    words.extend(buffer_store_dword(0, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        2,
    );
    assert_eq!(
        shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: true,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: false,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert!(shader.direct_heap.resource_heap_read());
    assert!(!shader.direct_heap.resource_heap_uav());
    assert_eq!(shader.table_access, BTreeMap::from([(1, TABLE_ACCESS_BUFFER_UAV)]));
}

#[test]
fn resource_heap_texture_read_sets_only_texture_read_flag() {
    // s0 = ResourceHeap (2D texture SRV), s1 = Table (buffer UAV)
    let mut words = vec![
        s_mov_b32(2, 0),
        s_mov_b32(3, 0x80),
        s_mov_b32(4, 1),
        s_mov_b32(5, 0x80),
    ];
    words.extend(s_load_dwordx8(8, 2, 0)); // ResourceHeap texture SRV s[8:15]
    words.extend(s_load_dwordx4(16, 4, 0)); // Table buffer UAV s[16:19]
    words.push(v_mov_b32(2, 0x80)); // x = 0
    words.push(v_mov_b32(3, 0x80)); // y = 0
    words.extend(image_load_2d(0, 2, 8));
    words.extend(buffer_store_dword(0, 16, 0));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        2,
    );
    assert_eq!(
        shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: true,
            resource_heap_buffer_uav: false,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert!(shader.direct_heap.resource_heap_read());
    assert!(!shader.direct_heap.resource_heap_uav());
    assert_eq!(shader.table_access, BTreeMap::from([(1, TABLE_ACCESS_BUFFER_UAV)]));
}

#[test]
fn resource_heap_uav_store_and_atomic_set_buffer_uav_flag() {
    // Store case
    let mut store_words = Vec::new();
    store_words.push(s_mov_b32(2, 0));
    store_words.push(s_mov_b32(3, 0x80));
    store_words.extend(s_load_dwordx4(8, 2, 0));
    store_words.push(v_mov_b32(0, 0x81)); // v0 = 1
    store_words.extend(buffer_store_dword(0, 8, 0));
    store_words.push(S_ENDPGM);
    let store_shader = compile_cs(
        &store_words,
        vec![param(RootType::ResourceHeap, 0, 1, 0)],
        Vec::new(),
        1,
    );
    assert_eq!(
        store_shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: true,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert!(store_shader.table_access.is_empty());

    // Atomic case
    let mut atomic_words = Vec::new();
    atomic_words.push(s_mov_b32(2, 0));
    atomic_words.push(s_mov_b32(3, 0x80));
    atomic_words.extend(s_load_dwordx4(8, 2, 0));
    atomic_words.push(v_mov_b32(0, 0x81)); // v0 = 1
    atomic_words.extend(buffer_atomic_add(0, 8, 0));
    atomic_words.push(S_ENDPGM);
    let atomic_shader = compile_cs(
        &atomic_words,
        vec![param(RootType::ResourceHeap, 0, 1, 0)],
        Vec::new(),
        1,
    );
    assert_eq!(
        atomic_shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: true,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert!(atomic_shader.table_access.is_empty());
}

#[test]
fn resource_heap_texture_uav_store_sets_only_texture_uav_flag() {
    let mut words = vec![s_mov_b32(2, 0), s_mov_b32(3, 0x80)];
    words.extend(s_load_dwordx8(8, 2, 0)); // ResourceHeap texture UAV s[8:15]
    words.push(v_mov_b32(0, 0x81)); // data.x = 1
    words.push(v_mov_b32(1, 0x81)); // data.y = 1
    words.push(v_mov_b32(2, 0x81)); // data.z = 1
    words.push(v_mov_b32(3, 0x81)); // data.w = 1
    words.push(v_mov_b32(4, 0x80)); // x = 0
    words.push(v_mov_b32(5, 0x80)); // y = 0
    words.extend(image_store_2d(0, 4, 8));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![param(RootType::ResourceHeap, 0, 1, 0)],
        Vec::new(),
        1,
    );
    assert_eq!(
        shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: false,
            resource_heap_texture_uav: true,
            sampler_heap: false,
        }
    );
    assert!(!shader.direct_heap.resource_heap_read());
    assert!(shader.direct_heap.resource_heap_uav());
    assert!(shader.table_access.is_empty());
}

#[test]
fn sampler_heap_sets_only_sampler_flag() {
    // s0 = Table (img SRV at 0, UAV at 64), s1 = SamplerHeap
    let mut words = vec![
        s_mov_b32(4, 0),
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 1),
        s_mov_b32(7, 0x80),
    ];
    words.extend(s_load_dwordx8(12, 4, 0)); // Table texture SRV s[12:19]
    words.extend(s_load_dwordx4(8, 6, 0)); // SamplerHeap sampler s[8:11]
    words.extend(s_load_dwordx4(20, 4, 64)); // Table UAV s[20:23]
    words.push(v_mov_b32(2, 0x80)); // u = 0.0
    words.push(v_mov_b32(3, 0x80)); // v = 0.0
    // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
    words.extend([0xF09C_0F08, 0x0043_0C02]);
    words.extend(buffer_store_dword(12, 20, 0));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::SamplerHeap, 1, 1, 1),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 8, 0, 0),
            used_table(ResourceType::Uav, 16, 4, 0, 0),
        ],
        2,
    );
    assert_ne!(sfi0_flags(&shader.dxil) & SFI0_SAMPLER_HEAP, 0);
    assert_eq!(
        shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: false,
            resource_heap_texture_uav: false,
            sampler_heap: true,
        }
    );
    assert_eq!(
        shader.table_access,
        BTreeMap::from([(0, TABLE_ACCESS_TEXTURE_SRV | TABLE_ACCESS_BUFFER_UAV)])
    );
}

#[test]
fn mixed_table_and_resource_heap_select_and_phi_preserve_direct_heap() {
    // 1. Source::Select mixing Table (s1) and ResourceHeap (s2) via s_cselect_b32
    let mut sel_words = vec![
        s_mov_b32(4, 1), // Table base
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 2), // ResourceHeap base
        s_mov_b32(7, 0x80),
    ];
    sel_words.extend(s_load_dwordx4(8, 4, 0)); // Table SRV s[8:11]
    sel_words.extend(s_load_dwordx4(12, 6, 0)); // ResourceHeap SRV s[12:15]
    sel_words.extend(s_load_dwordx4(20, 4, 32)); // Table UAV s[20:23]
    sel_words.push(s_cmp_eq_u32(0, 0x80)); // scc = (s0 == 0)
    for k in 0..4u8 {
        sel_words.push(s_cselect_b32(16 + k, 8 + k, 12 + k));
    }
    sel_words.extend(buffer_load_dword(0, 16, 0));
    sel_words.extend(buffer_store_dword(0, 20, 0));
    sel_words.push(S_ENDPGM);

    let sel_shader = compile_cs(
        &sel_words,
        vec![
            param(RootType::Constants, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
            param(RootType::ResourceHeap, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 4, 1, 1),
            used_table(ResourceType::Uav, 8, 4, 1, 1),
        ],
        3,
    );
    assert_eq!(
        sel_shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: true,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: false,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert_eq!(
        sel_shader.table_access,
        BTreeMap::from([(1, TABLE_ACCESS_BUFFER_SRV | TABLE_ACCESS_BUFFER_UAV)])
    );

    // 2. Source::Phi mixing Table (s1) and ResourceHeap (s2) for UAV store
    let mut phi_words = vec![
        s_mov_b32(4, 1), // Table base
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 2), // ResourceHeap base
        s_mov_b32(7, 0x80),
        s_cmp_eq_u32(0, 0x80), // scc = (s0 == 0)
        s_cbranch_scc1(3), // skip 2-word s_load + 1-word s_branch
    ];
    phi_words.extend(s_load_dwordx4(8, 4, 0)); // Table UAV
    phi_words.push(s_branch(2)); // skip 2-word s_load
    phi_words.extend(s_load_dwordx4(8, 6, 0)); // ResourceHeap UAV
    phi_words.push(v_mov_b32(0, 0x81));
    phi_words.extend(buffer_store_dword(0, 8, 0));
    phi_words.push(S_ENDPGM);

    let phi_shader = compile_cs(
        &phi_words,
        vec![
            param(RootType::Constants, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
            param(RootType::ResourceHeap, 2, 1, 2),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        3,
    );
    assert_eq!(
        phi_shader.direct_heap,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: true,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert_eq!(
        phi_shader.table_access,
        BTreeMap::from([(1, TABLE_ACCESS_BUFFER_UAV)])
    );

    // 3. Source::Select across TWO distinct tables marks BOTH table slots.
    let mut two_table_words = vec![
        s_mov_b32(4, 1), // Table slot 1
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 2), // Table slot 2
        s_mov_b32(7, 0x80),
    ];
    two_table_words.extend(s_load_dwordx4(8, 4, 0)); // Table 1 SRV
    two_table_words.extend(s_load_dwordx4(12, 6, 0)); // Table 2 SRV
    two_table_words.extend(s_load_dwordx4(20, 4, 32)); // Table 1 UAV
    two_table_words.push(s_cmp_eq_u32(0, 0x80));
    for k in 0..4u8 {
        two_table_words.push(s_cselect_b32(16 + k, 8 + k, 12 + k));
    }
    two_table_words.extend(buffer_load_dword(0, 16, 0));
    two_table_words.extend(buffer_store_dword(0, 20, 0));
    two_table_words.push(S_ENDPGM);

    let two_table_shader = compile_cs(
        &two_table_words,
        vec![
            param(RootType::Constants, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 4, 1, 1),
            used_table(ResourceType::Uav, 8, 4, 1, 1),
            used_table(ResourceType::Srv, 0, 4, 2, 2),
        ],
        3,
    );
    assert_eq!(two_table_shader.direct_heap, DirectHeapUsage::default());
    assert_eq!(
        two_table_shader.table_access,
        BTreeMap::from([
            (1, TABLE_ACCESS_BUFFER_SRV | TABLE_ACCESS_BUFFER_UAV),
            (2, TABLE_ACCESS_BUFFER_SRV),
        ])
    );
}

#[test]
fn dead_resource_heap_branch_eliminated_by_opt_clears_direct_heap() {
    // Compare 0 == 0 so the ResourceHeap branch is provably dead and pruned by opt.
    let mut words = vec![
        s_mov_b32(4, 0), // Table base
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 1), // ResourceHeap base
        s_mov_b32(7, 0x80),
        s_cmp_eq_u32(0x80, 0x80), // always true
        s_cbranch_scc1(7), // skip 6 words of dead ResourceHeap work + 1-word s_branch
    ];
    // Dead arm (6 words + 1-word branch = 7 words):
    words.extend(s_load_dwordx4(8, 6, 0)); // 2 words: ResourceHeap descriptor
    words.extend(buffer_load_dword(0, 8, 0)); // 2 words: ResourceHeap read
    words.extend(buffer_store_dword(0, 8, 0)); // 2 words: ResourceHeap UAV write
    words.push(s_branch(5)); // 1 word: skip live arm
    // Live arm (5 words):
    words.extend(s_load_dwordx4(12, 4, 0)); // 2 words: Table UAV
    words.push(v_mov_b32(1, 0x81)); // 1 word
    words.extend(buffer_store_dword(1, 12, 0)); // 2 words
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::ResourceHeap, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 0, 0)],
        2,
    );
    assert_ne!(sfi0_flags(&shader.dxil) & SFI0_RESOURCE_HEAP, 0);
    assert_eq!(
        shader.direct_heap,
        DirectHeapUsage::default(),
        "dead ResourceHeap branch must be cleared by opt"
    );
    assert_eq!(
        shader.table_access,
        BTreeMap::from([(0, TABLE_ACCESS_BUFFER_UAV)])
    );
}

#[test]
fn dead_table_branch_eliminated_by_opt_clears_table_access() {
    // Table slot 1 is read only inside a provably dead branch; live branch uses Table slot 0.
    let mut words = vec![
        s_mov_b32(4, 0), // Table 0 base
        s_mov_b32(5, 0x80),
        s_mov_b32(6, 1), // Table 1 base (dead arm only)
        s_mov_b32(7, 0x80),
        s_cmp_eq_u32(0x80, 0x80), // always true
        s_cbranch_scc1(5), // skip 4 words of dead Table 1 work + 1-word s_branch
    ];
    words.extend(s_load_dwordx4(8, 6, 0)); // 2 words
    words.extend(buffer_store_dword(0, 8, 0)); // 2 words
    words.push(s_branch(5)); // 1 word
    words.extend(s_load_dwordx4(12, 4, 0)); // 2 words
    words.push(v_mov_b32(1, 0x81)); // 1 word
    words.extend(buffer_store_dword(1, 12, 0)); // 2 words
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![
            used_table(ResourceType::Uav, 0, 4, 0, 0),
            used_table(ResourceType::Uav, 0, 4, 1, 1),
        ],
        2,
    );
    assert_eq!(shader.direct_heap, DirectHeapUsage::default());
    assert_eq!(
        shader.table_access,
        BTreeMap::from([(0, TABLE_ACCESS_BUFFER_UAV)]),
        "dead table slot 1 must have no surviving access bits after opt"
    );
}

#[test]
fn slot_memory_without_resource_heap_has_empty_direct_heap() {
    // s0..s1 = 64-bit arbitrary GPU address (via Constants), s2 = Table UAV
    let mut words = Vec::new();
    words.push(s_mov_b32(4, 2));
    words.push(s_mov_b32(5, 0x80));
    words.extend(s_load_dwordx4(8, 4, 0)); // Table UAV
    words.push(v_mov_b32(2, 0)); // v2 = s0 (addr lo)
    words.push(v_mov_b32(3, 1)); // v3 = s1 (addr hi)
    words.extend([0xDC30_8000, 0x007D_0002]); // global_load_dword v0, v[2:3], off
    words.extend(buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let shader = compile_cs(
        &words,
        vec![
            param(RootType::Constants, 0, 2, 0),
            param(RootType::Table, 2, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 2, 1)],
        3,
    );
    assert!(shader.root_srvs.contains(&SLOT_MEMORY));
    assert_ne!(sfi0_flags(&shader.dxil) & SFI0_RESOURCE_HEAP, 0);
    assert_eq!(shader.direct_heap, DirectHeapUsage::default());
}

#[test]
fn link_bindings_match_includes_direct_heap() {
    let base = HostShader {
        stage: HwStage::Ms,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        direct_heap: DirectHeapUsage::default(),
        table_access: BTreeMap::from([(0, TABLE_ACCESS_BUFFER_SRV | TABLE_ACCESS_TEXTURE_SRV)]),
        tlas_bindings: Vec::new(),
        hw_rt_ray_query: false,
        slot_memory_read_only: false,
        raw_uav_tail_masks: Default::default(),
    };
    let mut other = base.clone();
    assert!(link::bindings_match(&base, &other));
    // Shrinking table_access via DCE during linking is allowed.
    other.table_access.insert(0, TABLE_ACCESS_BUFFER_SRV);
    assert!(link::bindings_match(&base, &other));
    other.table_access.clear();
    assert!(link::bindings_match(&base, &other));
    // Adding a new kind or a new table slot is rejected.
    other.table_access.insert(0, TABLE_ACCESS_BUFFER_UAV);
    assert!(!link::bindings_match(&base, &other));
    other.table_access = base.table_access.clone();
    other.table_access.insert(2, TABLE_ACCESS_CBV);
    assert!(!link::bindings_match(&base, &other));
    // Direct-heap subset check: adding a new bit is rejected, shrinking is allowed.
    other.table_access = base.table_access.clone();
    other.direct_heap.resource_heap_buffer_read = true;
    assert!(!link::bindings_match(&base, &other));
    let mut superset_base = base.clone();
    superset_base.direct_heap.resource_heap_buffer_read = true;
    superset_base.direct_heap.resource_heap_texture_read = true;
    assert!(link::bindings_match(&superset_base, &other));
}

#[test]
fn shader_gvn_merge_preserves_resource_heap_origin_and_masks_flags() {
    use super::bitcode::{Attr, Term};
    use super::shader::Shader;

    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let idx = s.m.i32(4);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let mask = s.m.i8(1);
    let align = s.m.i32(4);
    let undef = s.m.undef(s.t.i32);
    let void = s.t.void;

    // First handle is a Table UAV (empty direct-heap origin).
    let h_table = s.heap_handle_at(
        b,
        idx,
        false,
        false,
        (11 | 0x1000, 0),
        true,
        DirectHeapUsage::default(),
        &[(0, TABLE_ACCESS_BUFFER_UAV)],
    );
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[h_table, zero, undef, one, undef, undef, undef, mask, align],
    );

    // Second identical handle is a ResourceHeap UAV; GVN merges it into `h_table`,
    // and must preserve the ResourceHeap UAV origin bit.
    let h_direct = s.heap_handle_at(
        b,
        idx,
        false,
        false,
        (11 | 0x1000, 0),
        true,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: true,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        },
        &[(3, TABLE_ACCESS_TEXTURE_UAV)],
    );
    s.op(
        b,
        "rawBufferStore.i32",
        Attr::NoUnwind,
        void,
        140,
        &[h_direct, zero, undef, one, undef, undef, undef, mask, align],
    );
    s.m.terminate(b, Term::Ret);

    let (dxil, usage, table_access, _) = s.finish_with_usage();
    assert_ne!(sfi0_flags(&dxil) & SFI0_RESOURCE_HEAP, 0);
    assert_eq!(sfi0_flags(&dxil) & SFI0_SAMPLER_HEAP, 0);
    assert_eq!(
        usage,
        DirectHeapUsage {
            resource_heap_buffer_read: false,
            resource_heap_texture_read: false,
            resource_heap_buffer_uav: true,
            resource_heap_texture_uav: false,
            sampler_heap: false,
        }
    );
    assert_eq!(
        table_access,
        BTreeMap::from([(0, TABLE_ACCESS_BUFFER_UAV), (3, TABLE_ACCESS_TEXTURE_UAV)])
    );
}

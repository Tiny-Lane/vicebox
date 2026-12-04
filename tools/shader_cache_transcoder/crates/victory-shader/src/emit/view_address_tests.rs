//! Unit and DXIL-validation tests for dynamic `ResourceHeap` and dynamic-offset
//! `RootType::Table` buffer-descriptor address reads (`SLOT_VIEW_ADDRESSES`,
//! `t251, space1`). None of these tests open a D3D12 device; on Windows they
//! validate every emitted DXIL container with Microsoft `dxil.dll`.

use super::{
    HostShader, SLOT_MEMORY, SLOT_VIEW_ADDRESSES, TABLE_ACCESS_BUFFER_SRV, USER_VIEW_ADDRESS, emit,
};
use crate::dxbc::Container;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_0: u32 = 0xBF8C_0070;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0300 | ((sdst as u32) << 16) | (src0 as u32)
}

const fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_addc_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8200_0000 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_and_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8700_0000 | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_lshl_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x1E << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_lshr_b32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | (0x20 << 23) | ((sdst as u32) << 16) | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_andn2_wrexec_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_4700 | ((sdst as u32) << 16) | (src0 as u32)
}

const fn s_cbranch_execnz(simm16: i16) -> u32 {
    0xBF89_0000 | (simm16 as u16 as u32)
}

const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    0xBF06_0000 | ((src1 as u32) << 8) | (src0 as u32)
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

const fn s_branch(simm16: i16) -> u32 {
    0xBF82_0000 | (simm16 as u16 as u32)
}

const fn s_load_dword(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        (0x3D << 26) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn s_load_dwordx4(dst: u8, base: u8, byte_off: u32) -> [u32; 2] {
    [
        (0x3D << 26) | (0x02 << 18) | ((dst as u32) << 6) | ((base as u32) >> 1),
        (125 << 25) | (byte_off & 0x1F_FFFF),
    ]
}

const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0200 | ((vdst as u32) << 17) | ((src0 as u32) & 0x1FF)
}

const fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
    0x7E00_0400 | ((sdst as u32) << 17) | (0x100 + vsrc as u32)
}

const fn v_cmpx_eq_u32(src0: u8, vsrc1: u8) -> u32 {
    0x7DA4_0000 | ((vsrc1 as u32) << 9) | (src0 as u32)
}

const fn v_lshlrev_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x1A << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
}

const fn v_lshrrev_b32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x16 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
}

const fn v_add_nc_u32(vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (0x25 << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | ((src0 as u32) & 0x1FF)
}

const fn v_lshl_add_u32(vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0xD746_0000 | (vdst as u32),
        ((src2 as u32 & 0x1FF) << 18) | ((src1 as u32 & 0x1FF) << 9) | (src0 as u32 & 0x1FF),
    ]
}

const fn v_add_co_u32(vdst: u8, sdst_carry: u8, src0: u16, src1: u16) -> [u32; 2] {
    [
        0xD70F_0000 | ((sdst_carry as u32) << 8) | (vdst as u32),
        ((src1 as u32 & 0x1FF) << 9) | (src0 as u32 & 0x1FF),
    ]
}

const fn v_add_co_ci_u32(
    vdst: u8,
    sdst_carry: u8,
    src0: u16,
    src1: u16,
    src2_carry: u8,
) -> [u32; 2] {
    [
        0xD528_0000 | ((sdst_carry as u32) << 8) | (vdst as u32),
        ((src2_carry as u32 & 0x7F) << 18)
            | ((src1 as u32 & 0x1FF) << 9)
            | (src0 as u32 & 0x1FF),
    ]
}

const fn global_load_dword(vdst: u8, vaddr: u8, saddr: u8) -> [u32; 2] {
    [
        0xDC30_8000,
        ((vdst as u32) << 24) | ((saddr as u32) << 16) | (vaddr as u32),
    ]
}

const fn global_load_dwordx4(vdst: u8, vaddr: u8, saddr: u8) -> [u32; 2] {
    [
        0xDC38_8000,
        ((vdst as u32) << 24) | ((saddr as u32) << 16) | (vaddr as u32),
    ]
}

const fn buffer_load_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        (0x38 << 26) | (0x0C << 18) | (byte_off as u32 & 0xFFF),
        (0x80 << 24) | (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8),
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        (0x38 << 26) | (0x1C << 18) | (byte_off as u32 & 0xFFF),
        (0x80 << 24) | (((srsrc as u32 >> 2) & 0x1F) << 16) | ((vdata as u32) << 8),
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

fn used_table(
    kind: ResourceType,
    table_offset_dwords: u32,
    dwords: u8,
    user_data: u8,
    slot: u8,
) -> UsedResource {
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

fn try_compile_cs(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    user_sgprs: u32,
) -> Result<HostShader, ShaderError> {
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
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let empty = Container {
        digest: [0; 16],
        version: (1, 0),
        parts: Vec::new(),
    };
    emit(&empty, &native, &p, &st, &io, &res)
}

fn compile_and_validate_cs(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    user_sgprs: u32,
) -> HostShader {
    let shader = try_compile_cs(words, layout, used, user_sgprs).expect("emit must succeed");
    #[cfg(windows)]
    {
        let mut v = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        )
        .expect("dxil.dll must be available for DXIL validation");
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    shader
}

/// 1. Dynamic `ResourceHeap` `s_load_dwordx4` with 64-bit carry (`s_add_u32` +
///    `s_addc_u32(0, hi)`) read only as a 64-bit pointer into `SLOT_MEMORY`.
#[test]
fn resource_heap_dynamic_view_address_with_64bit_carry_lowers_to_slot_view_addresses() {
    let mut words = Vec::new();
    // s0 = ResourceHeap, s1 = dynamic slot index (root constant), s2 = output UAV table
    words.push(s_lshl_b32(4, 1, 0x80 + 5)); // s4 = s1 << 5
    words.push(s_lshr_b32(5, 1, 0x80 + 27)); // s5 = s1 >> 27
    words.push(s_add_u32(4, 0, 4)); // s4 = s0 + (s1 << 5)
    words.push(s_addc_u32(5, 0x80, 5)); // s5 = 0 + (s1 >> 27) + carry
    words.extend(s_load_dwordx4(8, 4, 0)); // s[8:11] = descriptor at dynamic heap slot
    words.push(s_mov_b32(6, 2)); // s6 = output table
    words.push(s_mov_b32(7, 0x80)); // s7 = 0
    words.extend(s_load_dwordx4(12, 6, 0)); // s[12:15] = output UAV descriptor
    words.push(S_WAITCNT_0);
    // Mask high address bits and dereference title VA through global_load_dword (SLOT_MEMORY).
    words.push(s_and_b32(9, 9, 0xFF));
    words.push(0x0000_FFFF);
    words.push(v_mov_b32(2, 8)); // v2 = lo
    words.push(v_mov_b32(3, 9)); // v3 = hi & 0xFFFF
    words.extend(global_load_dword(4, 2, 125)); // v4 = *(uint32_t*)va
    words.push(S_WAITCNT_0);
    words.extend(buffer_store_dword(4, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_and_validate_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 2, 2)],
        3,
    );

    assert!(
        shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "dynamic ResourceHeap view address must bind SLOT_VIEW_ADDRESSES (251), got {:?}",
        shader.root_srvs
    );
    assert!(
        shader.root_srvs.contains(&SLOT_MEMORY),
        "dereferencing descriptor VA must bind SLOT_MEMORY (254), got {:?}",
        shader.root_srvs
    );
    assert!(
        !shader
            .user_data
            .iter()
            .any(|u| matches!(u.root, RootType::Other(k) if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1)),
        "dynamic ResourceHeap lookup must not emit USER_VIEW_ADDRESS user data"
    );
}

/// 2. Dynamic-offset `RootType::Table` (`s_load_dwordx4` and sub-descriptor `+4`
///    `s_load_dword` with 64-bit carry) lowers via `SLOT_VIEW_ADDRESSES` and marks
///    table access, while static `RootType::Table` preserves `USER_VIEW_ADDRESS`
///    without binding `SLOT_VIEW_ADDRESSES`.
#[test]
fn dynamic_table_view_address_and_subdword_hi_preserve_static_table_abi() {
    // Part A: Dynamic RootType::Table (slot 3) with 64-bit carry + sub-dword (+4) read.
    let mut dyn_words = Vec::new();
    dyn_words.push(s_lshl_b32(4, 1, 0x80 + 5)); // s4 = s1 << 5
    dyn_words.push(s_lshr_b32(5, 1, 0x80 + 27)); // s5 = s1 >> 27
    dyn_words.push(s_add_u32(4, 0, 4)); // s4 = table_base + (s1 << 5)
    dyn_words.push(s_addc_u32(5, 0x80, 5)); // s5 = 0 + (s1 >> 27) + carry
    dyn_words.extend(s_load_dwordx4(8, 4, 0)); // full buffer descriptor (reads lo)
    dyn_words.extend(s_load_dword(16, 4, 4)); // single dword at +4 (reads hi directly)
    dyn_words.push(s_mov_b32(6, 2)); // output UAV table
    dyn_words.push(s_mov_b32(7, 0x80));
    dyn_words.extend(s_load_dwordx4(12, 6, 0));
    dyn_words.push(S_WAITCNT_0);
    dyn_words.push(s_add_u32(17, 8, 16)); // combine lo (s8) + hi (s16)
    dyn_words.push(v_mov_b32(4, 17));
    dyn_words.extend(buffer_store_dword(4, 12, 0));
    dyn_words.push(S_ENDPGM);

    let dyn_shader = compile_and_validate_cs(
        &dyn_words,
        vec![
            param(RootType::Table, 0, 1, 3),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 4, 0, 3),
            used_table(ResourceType::Uav, 0, 4, 2, 2),
        ],
        3,
    );

    assert!(
        dyn_shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "dynamic Table view address must bind SLOT_VIEW_ADDRESSES, got {:?}",
        dyn_shader.root_srvs
    );
    assert_eq!(
        dyn_shader.table_access.get(&3).copied().unwrap_or(0) & TABLE_ACCESS_BUFFER_SRV,
        TABLE_ACCESS_BUFFER_SRV,
        "dynamic Table view address must classify slot 3 as TABLE_ACCESS_BUFFER_SRV, got {:?}",
        dyn_shader.table_access
    );
    assert!(
        !dyn_shader
            .user_data
            .iter()
            .any(|u| matches!(u.root, RootType::Other(k) if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1)),
        "dynamic Table must not use static USER_VIEW_ADDRESS"
    );

    // Part B: Static RootType::Table (slot 3) contrast — MUST preserve USER_VIEW_ADDRESS ABI.
    let mut static_words = Vec::new();
    static_words.push(s_mov_b32(4, 0));
    static_words.push(s_mov_b32(5, 0x80));
    static_words.extend(s_load_dwordx4(8, 4, 0));
    static_words.push(s_mov_b32(6, 2));
    static_words.push(s_mov_b32(7, 0x80));
    static_words.extend(s_load_dwordx4(12, 6, 0));
    static_words.push(S_WAITCNT_0);
    static_words.push(s_add_u32(17, 8, 9));
    static_words.push(v_mov_b32(4, 17));
    static_words.extend(buffer_store_dword(4, 12, 0));
    static_words.push(S_ENDPGM);

    let static_shader = compile_and_validate_cs(
        &static_words,
        vec![
            param(RootType::Table, 0, 1, 3),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 4, 0, 3),
            used_table(ResourceType::Uav, 0, 4, 2, 2),
        ],
        3,
    );

    assert!(
        !static_shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "static Table must keep USER_VIEW_ADDRESS without binding SLOT_VIEW_ADDRESSES"
    );
    assert!(
        static_shader
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_VIEW_ADDRESS) && u.slot == 3),
        "static Table must emit USER_VIEW_ADDRESS"
    );
    assert!(
        static_shader
            .user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_VIEW_ADDRESS + 1) && u.slot == 3),
        "static Table must emit USER_VIEW_ADDRESS + 1"
    );
}

/// 3. EXEC-masked waterfall loop with non-uniform VGPR `v_lshl_add_u32` onto
///    `ResourceHeap` reading descriptor address words only as data.
#[test]
fn waterfall_exec_masked_resource_heap_view_address_and_v_lshl_add_u32() {
    let mut words = Vec::new();
    // s0 = ResourceHeap, s1 = output UAV table, v0 = thread ID (non-uniform per lane)
    words.push(s_mov_b32(6, 1));
    words.push(s_mov_b32(7, 0x80));
    words.extend(s_load_dwordx4(12, 6, 0)); // s[12:15] = output UAV descriptor
    words.push(S_WAITCNT_0);
    // Compute per-lane byte address into ResourceHeap via fused v_lshl_add_u32:
    // v2 = (v0 << 5) + s0
    words.extend(v_lshl_add_u32(2, 0x100, 0x80 + 5, 0));
    words.push(v_mov_b32(4, 0x80)); // v4 = 0 (result lo)
    words.push(v_mov_b32(5, 0x80)); // v5 = 0 (result hi)
    words.push(s_mov_b32(23, 0x7E)); // s23 = exec_lo (save)
    words.push(s_mov_b32(21, 0x7E)); // s21 = exec_lo (remaining lanes)
    let loop_head = words.len();
    words.push(v_readfirstlane_b32(4, 2)); // s4 = first active lane's heap byte addr
    words.push(v_cmpx_eq_u32(4, 2)); // exec_lo &= (s4 == v2)
    words.push(s_mov_b32(5, 0x80)); // s5 = 0
    words.extend(s_load_dwordx4(8, 4, 0)); // s[8:11] = descriptor read only as data
    words.push(S_WAITCNT_0);
    words.push(v_mov_b32(4, 8)); // v4 = lo for active lanes
    words.push(v_mov_b32(5, 9)); // v5 = hi for active lanes
    words.push(s_andn2_wrexec_b32(21, 21)); // s21 = exec_lo = s21 & ~exec_lo
    let branch_pos = words.len();
    let rel = (loop_head as isize - (branch_pos as isize + 1)) as i16;
    words.push(s_cbranch_execnz(rel));
    words.push(s_mov_b32(0x7E, 23)); // restore exec_lo
    words.push(v_add_nc_u32(4, 0x105, 4)); // v4 = v4 + v5
    words.extend(buffer_store_dword(4, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_and_validate_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        2,
    );

    assert!(
        shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "waterfall ResourceHeap address read must bind SLOT_VIEW_ADDRESSES, got {:?}",
        shader.root_srvs
    );
}

/// 4. Per-lane non-uniform VGPR `global_load_dwordx4` from `ResourceHeap` with
///    64-bit vector carry (`v_add_co_u32` + `v_add_co_ci_u32(0, hi)`) read as pointer.
#[test]
fn per_lane_global_load_resource_heap_view_address_with_vector_64bit_carry() {
    let mut words = Vec::new();
    // s0 = ResourceHeap, s1 = output UAV table, v0 = thread ID
    words.push(s_mov_b32(6, 1));
    words.push(s_mov_b32(7, 0x80));
    words.extend(s_load_dwordx4(12, 6, 0));
    words.push(S_WAITCNT_0);
    // 64-bit per-lane heap address: v[2:3] = (s0, 0) + ((uint64_t)v0 << 5)
    words.push(v_lshlrev_b32(2, 0x80 + 5, 0)); // v2 = v0 << 5
    words.push(v_lshrrev_b32(3, 0x80 + 27, 0)); // v3 = v0 >> 27
    words.extend(v_add_co_u32(2, 8, 0, 0x102)); // v2, s8 = s0 + v2
    words.extend(v_add_co_ci_u32(3, 8, 0x80, 0x103, 8)); // v3, s8 = 0 + v3 + carry(s8)
    words.extend(global_load_dwordx4(4, 2, 125)); // v[4:7] = per-lane descriptor
    words.push(S_WAITCNT_0);
    // Dereference v[4:5] as 64-bit title memory pointer -> SLOT_MEMORY.
    words.extend(global_load_dword(8, 4, 125));
    words.push(S_WAITCNT_0);
    words.extend(buffer_store_dword(8, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_and_validate_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        2,
    );

    assert!(
        shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "per-lane global_load_dwordx4 from ResourceHeap must bind SLOT_VIEW_ADDRESSES, got {:?}",
        shader.root_srvs
    );
    assert!(
        shader.root_srvs.contains(&SLOT_MEMORY),
        "dereferencing per-lane descriptor pointer must bind SLOT_MEMORY, got {:?}",
        shader.root_srvs
    );
}

/// 5. Dual-use dynamic `ResourceHeap` descriptor used BOTH as a `buffer_load_dword`
///    resource AND whose 64-bit address words `(s8, s9)` are read as data.
#[test]
fn dual_use_dynamic_resource_heap_buffer_and_address_lowers_both() {
    let mut words = Vec::new();
    // s0 = ResourceHeap, s1 = dynamic index, s2 = output UAV table
    words.push(s_lshl_b32(4, 1, 0x80 + 5));
    words.push(s_add_u32(4, 0, 4));
    words.push(s_mov_b32(5, 0x80));
    words.extend(s_load_dwordx4(8, 4, 0)); // s[8:11] = dynamic ResourceHeap descriptor
    words.push(s_mov_b32(6, 2));
    words.push(s_mov_b32(7, 0x80));
    words.extend(s_load_dwordx4(12, 6, 0)); // s[12:15] = output UAV descriptor
    words.push(S_WAITCNT_0);
    // Use s[8:11] as a real buffer SRV...
    words.extend(buffer_load_dword(4, 8, 0));
    words.push(S_WAITCNT_0);
    // ...AND also read its address words s8, s9 as data!
    words.push(s_add_u32(16, 8, 9));
    words.push(v_add_nc_u32(4, 16, 4));
    words.extend(buffer_store_dword(4, 12, 0));
    words.push(S_ENDPGM);

    let shader = compile_and_validate_cs(
        &words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 2, 2)],
        3,
    );

    assert!(
        shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "dual-use dynamic ResourceHeap must bind SLOT_VIEW_ADDRESSES, got {:?}",
        shader.root_srvs
    );
    assert!(
        shader.direct_heap.resource_heap_buffer_read,
        "dual-use buffer_load_dword must still classify ResourceHeap buffer read"
    );
}

/// 6. Negative & fail-closed controls:
///    - `SamplerHeap`, sampler-only `Table`, and texture-only `Table` read as data MUST fail.
///    - Pure `ResourceHeap` buffer loads (`s_load_dwordx4` or per-lane `global_load_dwordx4`)
///      whose dwords are NOT read as data MUST NOT bind `SLOT_VIEW_ADDRESSES`.
#[test]
fn negative_controls_fail_closed_and_pure_descriptors_skip_slot_view_addresses() {
    // Shared body: dynamic offset into s0, read s[8:11], store s8 to output UAV s[12:15].
    let mut data_read_words = Vec::new();
    data_read_words.push(s_lshl_b32(4, 1, 0x80 + 5));
    data_read_words.push(s_add_u32(4, 0, 4));
    data_read_words.push(s_mov_b32(5, 0x80));
    data_read_words.extend(s_load_dwordx4(8, 4, 0));
    data_read_words.push(s_mov_b32(6, 2));
    data_read_words.push(s_mov_b32(7, 0x80));
    data_read_words.extend(s_load_dwordx4(12, 6, 0));
    data_read_words.push(S_WAITCNT_0);
    data_read_words.push(v_mov_b32(4, 8));
    data_read_words.extend(buffer_store_dword(4, 12, 0));
    data_read_words.push(S_ENDPGM);

    // A: SamplerHeap read as data must fail closed.
    let err_sampler_heap = try_compile_cs(
        &data_read_words,
        vec![
            param(RootType::SamplerHeap, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 2, 2)],
        3,
    );
    assert!(
        err_sampler_heap.is_err(),
        "SamplerHeap descriptor read as data must fail closed"
    );

    // B: Sampler-only dynamic Table read as data must fail closed.
    let err_sampler_table = try_compile_cs(
        &data_read_words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Sampler, 0, 4, 0, 0),
            used_table(ResourceType::Uav, 0, 4, 2, 2),
        ],
        3,
    );
    assert!(
        err_sampler_table.is_err(),
        "sampler-only dynamic Table read as data must fail closed"
    );

    // C: Texture-only (8-dword) dynamic Table read as data must fail closed.
    let err_tex_table = try_compile_cs(
        &data_read_words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 8, 0, 0),
            used_table(ResourceType::Uav, 0, 4, 2, 2),
        ],
        3,
    );
    assert!(
        err_tex_table.is_err(),
        "texture-only (8-dword) dynamic Table read as data must fail closed"
    );

    // D: Pure bindless ResourceHeap buffer_load_dword (dwords NOT read as data)
    //    must NOT bind SLOT_VIEW_ADDRESSES.
    let mut pure_words = Vec::new();
    pure_words.push(s_lshl_b32(4, 1, 0x80 + 5));
    pure_words.push(s_add_u32(4, 0, 4));
    pure_words.push(s_mov_b32(5, 0x80));
    pure_words.extend(s_load_dwordx4(8, 4, 0));
    pure_words.push(s_mov_b32(6, 2));
    pure_words.push(s_mov_b32(7, 0x80));
    pure_words.extend(s_load_dwordx4(12, 6, 0));
    pure_words.push(S_WAITCNT_0);
    pure_words.extend(buffer_load_dword(4, 8, 0));
    pure_words.push(S_WAITCNT_0);
    pure_words.extend(buffer_store_dword(4, 12, 0));
    pure_words.push(S_ENDPGM);

    let pure_shader = compile_and_validate_cs(
        &pure_words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 2, 2)],
        3,
    );
    assert!(
        !pure_shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "pure bindless buffer load must not spuriously bind SLOT_VIEW_ADDRESSES, got {:?}",
        pure_shader.root_srvs
    );

    // E: Pure Source::Fetched per-lane global_load_dwordx4 (used only via a real
    //    waterfall loop over buffer_load_dword, NOT read as data) must NOT bind
    //    SLOT_VIEW_ADDRESSES.
    let mut fetched_words = Vec::new();
    fetched_words.push(s_mov_b32(6, 1));
    fetched_words.push(s_mov_b32(7, 0x80));
    fetched_words.extend(s_load_dwordx4(12, 6, 0));
    fetched_words.push(s_mov_b32(4, 0)); // s4 = ResourceHeap
    fetched_words.push(s_mov_b32(5, 0x80)); // s5 = 0
    fetched_words.push(v_lshlrev_b32(2, 0x80 + 5, 0)); // v2 = v0 << 5
    fetched_words.extend(global_load_dwordx4(4, 2, 4)); // v[4:7] = fetched descriptor
    fetched_words.push(S_WAITCNT_0);
    fetched_words.push(s_mov_b32(20, 0x7E)); // s20 = exec_lo
    let wf_loop = fetched_words.len();
    fetched_words.push(v_readfirstlane_b32(8, 4));
    fetched_words.push(v_readfirstlane_b32(9, 5));
    fetched_words.push(v_readfirstlane_b32(10, 6));
    fetched_words.push(v_readfirstlane_b32(11, 7));
    fetched_words.extend([0xD4E2_0016, 0x0002_0808]); // v_cmp_eq_u64_e64 s22, s[8:9], v[4:5]
    fetched_words.extend([0xD4E2_0018, 0x0002_0C0A]); // v_cmp_eq_u64_e64 s24, s[10:11], v[6:7]
    fetched_words.push(s_and_b32(22, 22, 24)); // s22 &= s24
    fetched_words.push(0xBE96_3C16); // s_and_saveexec_b32 s22, s22
    fetched_words.extend(buffer_load_dword(8, 8, 0));
    fetched_words.push(S_WAITCNT_0);
    fetched_words.push(0x897E_167E); // s_xor_b32 exec_lo, exec_lo, s22
    let wf_branch = fetched_words.len();
    let wf_rel = (wf_loop as isize - (wf_branch as isize + 1)) as i16;
    fetched_words.push(s_cbranch_execnz(wf_rel));
    fetched_words.push(s_mov_b32(0x7E, 20)); // restore exec_lo
    fetched_words.extend(buffer_store_dword(8, 12, 0));
    fetched_words.push(S_ENDPGM);

    let fetched_shader = compile_and_validate_cs(
        &fetched_words,
        vec![
            param(RootType::ResourceHeap, 0, 1, 0),
            param(RootType::Table, 1, 1, 1),
        ],
        vec![used_table(ResourceType::Uav, 0, 4, 1, 1)],
        2,
    );
    assert!(
        !fetched_shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "pure Source::Fetched descriptor load must not spuriously bind SLOT_VIEW_ADDRESSES, got {:?}",
        fetched_shader.root_srvs
    );
}

/// 7. Regression test for RDNA2 SGPR reuse across CFG branches: a dual-use
///    static `RootType::Table` buffer descriptor (`s[8:11]`) whose dead dword 1
///    (`s9`) merges at a join phi with live data written to `s9` on another
///    branch MUST NOT emit `USER_VIEW_ADDRESS` (which would poison the dead phi
///    edge with a non-zero GPU VA high dword instead of `0`).
#[test]
fn dual_use_static_table_dead_dword_phi_does_not_emit_user_view_address() {
    let mut words = Vec::new();
    // s0 = static Table (slot 0, 4-dword buffer SRV), s1 = branch flag, s2 = output UAV table
    words.push(s_mov_b32(6, 2));
    words.push(s_mov_b32(7, 0x80));
    words.extend(s_load_dwordx4(12, 6, 0));
    words.push(S_WAITCNT_0);
    words.push(s_cmp_eq_u32(1, 0x80)); // scc = (s1 == 0)
    let br_else = words.len();
    words.push(0);
    // Path A (s1 != 0): load static buffer descriptor s[8:11] and use it ONLY as buffer SRV.
    words.push(s_mov_b32(4, 0));
    words.push(s_mov_b32(5, 0x80));
    words.extend(s_load_dwordx4(8, 4, 0));
    words.push(S_WAITCNT_0);
    words.extend(buffer_load_dword(4, 8, 0));
    words.push(S_WAITCNT_0);
    let br_join = words.len();
    words.push(0);
    // Path B (s1 == 0): reuse physical SGPR s9 for live integer data (7).
    let path_b = words.len();
    words.push(s_mov_b32(9, 0x80 + 7));
    words.push(v_mov_b32(4, 0x80));
    // Join: reads s9 -> SSA phi(dead desc dword 1 on Path A, live 7 on Path B).
    let join = words.len();
    words.push(v_add_nc_u32(4, 9, 4));
    words.extend(buffer_store_dword(4, 12, 0));
    words.push(S_ENDPGM);
    words[br_else] = s_cbranch_scc1((path_b as isize - (br_else as isize + 1)) as i16);
    words[br_join] = s_branch((join as isize - (br_join as isize + 1)) as i16);

    let shader = compile_and_validate_cs(
        &words,
        vec![
            param(RootType::Table, 0, 1, 0),
            param(RootType::Constants, 1, 1, 1),
            param(RootType::Table, 2, 1, 2),
        ],
        vec![
            used_table(ResourceType::Srv, 0, 4, 0, 0),
            used_table(ResourceType::Uav, 0, 4, 2, 2),
        ],
        3,
    );

    assert!(
        !shader
            .user_data
            .iter()
            .any(|u| matches!(u.root, RootType::Other(k) if k == USER_VIEW_ADDRESS || k == USER_VIEW_ADDRESS + 1)),
        "dead descriptor dword reused in a phi must not emit USER_VIEW_ADDRESS, got {:?}",
        shader.user_data
    );
    assert!(
        !shader.root_srvs.contains(&SLOT_VIEW_ADDRESSES),
        "dead descriptor dword reused in a phi must not bind SLOT_VIEW_ADDRESSES, got {:?}",
        shader.root_srvs
    );
}

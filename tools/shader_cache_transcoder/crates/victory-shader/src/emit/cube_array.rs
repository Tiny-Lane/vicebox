//! `TextureCubeArray` vs `TextureCube` classification for GFX10 `dim:CUBE` image ops.
//!
//! RDNA2 MIMG instructions use `dim == 3` for both single cube maps and cube-map
//! arrays. The compiler distinguishes cube-map arrays in two ways:
//! - Sample/gather face coordinates encode `face_id + 8.0 * array_slice` (in f32
//!   or packed f16 under `a16`).
//! - `image_get_resinfo` reads channel 2 (`dmask & 4`) to obtain `6 * NumCubes`.
//!
//! Any `dim == 3` image site that shares its underlying resource descriptor with
//! a detected cube-array site is classified as `TextureCubeArray` (`kind = 9`) so
//! slice-0 samples and `image_get_resinfo` calls match the array view dimension.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::resource::{Address, Resources, Role, Site, Source};

const F16_EIGHT: u32 = 0x4800;
const F16_MAX_FINITE: u32 = 0x7BFF;

struct ValueAnalyzer<'a> {
    defs: HashMap<Value, &'a Inst>,
    phis: HashMap<Value, &'a [Value]>,
}

impl<'a> ValueAnalyzer<'a> {
    fn operand_val(inst: &Inst, op: &Operand) -> Option<Value> {
        match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)),
            _ => None,
        }
    }

    fn operand_bits(&self, inst: &Inst, op: &Operand, depth: u8) -> Option<u32> {
        match *op {
            Operand::Literal(bits) => Some(bits),
            Operand::Const(code) => crate::resource::inline(code),
            Operand::Scalar { code: NULL, .. } => Some(0),
            _ => self.value_bits(Self::operand_val(inst, op)?, depth),
        }
    }

    fn value_bits(&self, val: Value, depth: u8) -> Option<u32> {
        if depth >= 16 {
            return None;
        }
        if let Some(args) = self.phis.get(&val) {
            let mut it = args
                .iter()
                .copied()
                .filter(|&a| a != val)
                .map(|a| self.value_bits(a, depth + 1));
            let first = it.next()??;
            return it.all(|x| x == Some(first)).then_some(first);
        }
        let inst = *self.defs.get(&val)?;
        match (&inst.fields, inst.name()) {
            (Fields::Sop { imm: Some(imm), .. }, "s_movk_i32") => {
                Some(i32::from(*imm as i16) as u32)
            }
            (Fields::Sop { src, .. }, "s_mov_b32") => {
                self.operand_bits(inst, src.first()?, depth + 1)
            }
            (Fields::Valu(vf), "v_mov_b32")
                if vf.sdwa.is_none() && vf.dpp.is_none() && !vf.clamp && vf.omod == 0 =>
            {
                let mut bits = self.operand_bits(inst, vf.src.first()?, depth + 1)?;
                if (vf.abs & 1) != 0 {
                    bits &= 0x7FFF_FFFF;
                }
                if (vf.neg & 1) != 0 {
                    bits ^= 0x8000_0000;
                }
                Some(bits)
            }
            _ => None,
        }
    }

    fn const_f32(&self, inst: &Inst, idx: usize) -> Option<f32> {
        let Fields::Valu(vf) = &inst.fields else {
            return None;
        };
        if vf.sdwa.is_some() || vf.dpp.is_some() {
            return None;
        }
        let mut bits = self.operand_bits(inst, vf.src.get(idx)?, 0)?;
        if ((vf.abs >> idx) & 1) != 0 {
            bits &= 0x7FFF_FFFF;
        }
        if ((vf.neg >> idx) & 1) != 0 {
            bits ^= 0x8000_0000;
        }
        Some(f32::from_bits(bits))
    }

    fn const_f16_bits(&self, inst: &Inst, idx: usize) -> Option<u32> {
        let Fields::Valu(vf) = &inst.fields else {
            return None;
        };
        if vf.sdwa.is_some() || vf.dpp.is_some() {
            return None;
        }
        let op = vf.src.get(idx)?;
        let mut half = match *op {
            Operand::Const(c @ 240..=248) => {
                const INLINE_F16: [u32; 9] = [
                    0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
                ];
                INLINE_F16[usize::from(c - 240)]
            }
            _ => {
                let raw = self.operand_bits(inst, op, 0)?;
                let shift = if ((vf.opsel >> idx) & 1) != 0 { 16 } else { 0 };
                (raw >> shift) & 0xFFFF
            }
        };
        if ((vf.abs >> idx) & 1) != 0 {
            half &= 0x7FFF;
        }
        if ((vf.neg >> idx) & 1) != 0 {
            half ^= 0x8000;
        }
        Some(half)
    }

    fn face_carries_slice(
        &self,
        val: Value,
        half: Option<bool>,
        seen: &mut HashSet<(Value, Option<bool>)>,
    ) -> bool {
        if !seen.insert((val, half)) {
            return false;
        }
        if let Some(bits) = self.value_bits(val, 0) {
            return match half {
                None => {
                    let f = f32::from_bits(bits);
                    f.is_finite() && f >= 8.0
                }
                Some(hi) => {
                    let h = (bits >> if hi { 16 } else { 0 }) & 0xFFFF;
                    (F16_EIGHT..=F16_MAX_FINITE).contains(&h)
                }
            };
        }
        if let Some(args) = self.phis.get(&val) {
            return args
                .iter()
                .any(|&a| self.face_carries_slice(a, half, seen));
        }
        let Some(&inst) = self.defs.get(&val) else {
            return false;
        };
        let Fields::Valu(vf) = &inst.fields else {
            return false;
        };
        if vf.sdwa.is_some() || vf.dpp.is_some() {
            return false;
        }
        let name = inst.name();
        let src_has_slice = |k: usize, h: Option<bool>, seen: &mut HashSet<_>| {
            vf.src
                .get(k)
                .and_then(|op| Self::operand_val(inst, op))
                .is_some_and(|v| self.face_carries_slice(v, h, seen))
        };
        if name == "v_mov_b32" && !vf.clamp && vf.omod == 0 && vf.abs == 0 && vf.neg == 0 {
            return src_has_slice(0, half, seen);
        }
        if name == "v_cndmask_b32" && vf.abs == 0 && vf.neg == 0 {
            return src_has_slice(0, half, seen) || src_has_slice(1, half, seen);
        }

        if let Some(hi) = half {
            let dst_hi = ((vf.opsel >> 3) & 1) != 0;
            return match name {
                "v_cvt_f16_f32" if dst_hi == hi => src_has_slice(0, None, seen),
                "v_cvt_pkrtz_f16_f32" => src_has_slice(usize::from(hi), None, seen),
                "v_pack_b32_f16" if vf.abs == 0 && vf.neg == 0 => {
                    let k = usize::from(hi);
                    src_has_slice(k, Some(((vf.opsel >> k) & 1) != 0), seen)
                }
                "v_fma_f16" | "v_mad_f16" | "v_fmac_f16" | "v_mac_f16" | "v_fmamk_f16"
                | "v_fmaak_f16" | "v_mul_f16"
                    if dst_hi == hi && !vf.clamp =>
                {
                    [0, 1]
                        .into_iter()
                        .any(|k| self.const_f16_bits(inst, k) == Some(F16_EIGHT))
                }
                "v_add_f16" if dst_hi == hi && !vf.clamp => [0, 1].into_iter().any(|k| {
                    self.const_f16_bits(inst, k)
                        .is_some_and(|h| (F16_EIGHT..=F16_MAX_FINITE).contains(&h))
                        || src_has_slice(k, Some(((vf.opsel >> k) & 1) != 0), seen)
                }),
                _ => false,
            };
        }

        const OMOD_SCALE: [f32; 4] = [1.0, 2.0, 4.0, 0.5];
        let scale = OMOD_SCALE[usize::from(vf.omod & 3)];
        match name {
            "v_cvt_f32_f16" if !vf.clamp && vf.omod == 0 && vf.abs == 0 && vf.neg == 0 => {
                src_has_slice(0, Some((vf.opsel & 1) != 0), seen)
            }
            "v_mul_f32" | "v_mul_legacy_f32" if !vf.clamp => [0, 1]
                .into_iter()
                .any(|k| self.const_f32(inst, k).is_some_and(|f| f * scale == 8.0)),
            "v_add_f32" if !vf.clamp && vf.omod == 0 => [0, 1].into_iter().any(|k| {
                self.const_f32(inst, k)
                    .is_some_and(|f| f.is_finite() && f >= 8.0)
                    || (((vf.abs >> k) & 1) == 0
                        && ((vf.neg >> k) & 1) == 0
                        && src_has_slice(k, None, seen))
            }),
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" | "v_fmac_f32" | "v_mad_f32"
            | "v_madak_f32" | "v_madmk_f32" | "v_mac_f32" | "v_mad_legacy_f32"
            | "v_mac_legacy_f32"
                if !vf.clamp =>
            {
                let mul_by_8 = [0, 1]
                    .into_iter()
                    .any(|k| self.const_f32(inst, k).is_some_and(|f| f * scale == 8.0));
                if mul_by_8 {
                    return true;
                }
                if vf.omod != 0 {
                    return false;
                }
                let addend = if matches!(name, "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32") {
                    vf.dst.as_ref().and_then(|d| Self::operand_val(inst, d))
                } else if (vf.abs & 4) == 0 && (vf.neg & 4) == 0 {
                    vf.src.get(2).and_then(|op| Self::operand_val(inst, op))
                } else {
                    None
                };
                addend.is_some_and(|a| self.face_carries_slice(a, None, seen))
            }
            "v_fma_mix_f32" if !vf.clamp && vf.omod == 0 => [0, 1].into_iter().any(|k| {
                let Some(op) = vf.src.get(k) else {
                    return false;
                };
                let Some(raw) = self.operand_bits(inst, op, 0) else {
                    return false;
                };
                let neg = ((vf.neg >> k) & 1) != 0;
                let abs = ((vf.neg_hi >> k) & 1) != 0;
                if ((vf.opsel_hi >> k) & 1) != 0 {
                    let shift = if ((vf.opsel >> k) & 1) != 0 { 16 } else { 0 };
                    let mut h = (raw >> shift) & 0xFFFF;
                    if abs {
                        h &= 0x7FFF;
                    }
                    if neg {
                        h ^= 0x8000;
                    }
                    h == F16_EIGHT
                } else {
                    let mut x = raw;
                    if abs {
                        x &= 0x7FFF_FFFF;
                    }
                    if neg {
                        x ^= 0x8000_0000;
                    }
                    f32::from_bits(x) == 8.0
                }
            }),
            _ => false,
        }
    }
}

/// Identifies every `dim == 3` (`CUBE`) MIMG site in `p` whose texture view is
/// a `TextureCubeArray` (`kind = 9`) rather than a plain `TextureCube` (`kind = 5`).
pub(super) fn detect_cube_array_sites(p: &Program, res: &Resources) -> HashSet<Site> {
    let mut defs = HashMap::new();
    let mut phis = HashMap::new();
    let mut live_vals = HashSet::new();
    for blk in &p.blocks {
        for phi in &blk.phis {
            phis.insert(phi.value, phi.args.as_slice());
        }
        for inst in &blk.insts {
            for &(_, r) in &inst.reads {
                live_vals.insert(r);
            }
            for &(_, w) in &inst.writes {
                defs.insert(w, inst);
            }
        }
    }
    let mut work: Vec<Value> = live_vals.iter().copied().collect();
    while let Some(v) = work.pop() {
        if let Some(args) = phis.get(&v) {
            for &a in *args {
                if phis.contains_key(&a) && live_vals.insert(a) {
                    work.push(a);
                }
            }
        }
    }

    let analyzer = ValueAnalyzer { defs, phis };
    let scalar_map: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let desc_map: HashMap<Site, &Source> = res
        .descriptors
        .iter()
        .filter(|d| d.role == Role::Resource)
        .map(|d| (d.site, &d.source))
        .collect();

    let mut cube_sites: Vec<(Site, Option<&Source>, bool)> = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            let Fields::Image {
                data,
                addr,
                dmask,
                dim: 3,
                a16,
                ..
            } = &inst.fields
            else {
                continue;
            };
            let name = inst.name();
            let site = (b, i);
            let mut is_array = false;
            if name.starts_with("image_sample") || name.starts_with("image_gather") {
                let mut prefix_words = 0usize;
                let mut has_derivs = false;
                if let Some(suffix) = name
                    .strip_prefix("image_sample")
                    .or_else(|| name.strip_prefix("image_gather4"))
                {
                    for tok in suffix.split('_') {
                        match tok {
                            "o" | "b" | "c" => prefix_words += 1,
                            "d" | "cd" => has_derivs = true,
                            _ => {}
                        }
                    }
                }
                let mut addr_regs = Vec::new();
                for op in addr {
                    if let Operand::Vector { reg, dwords } = *op {
                        addr_regs.extend((0..dwords).map(|k| reg + k));
                    }
                }
                let deriv_regs = if has_derivs {
                    if *a16 { 1 } else { 2 }
                } else {
                    0
                };
                let coord_base = prefix_words + 2 * deriv_regs;
                let (face_idx, half) = if *a16 {
                    (coord_base + 1, Some(false))
                } else {
                    (coord_base + 2, None)
                };
                if let Some(&r) = addr_regs.get(face_idx)
                    && let Some(face_val) = inst.read(Reg::V(r))
                {
                    is_array = analyzer.face_carries_slice(face_val, half, &mut HashSet::new());
                }
            } else if name == "image_get_resinfo" {
                let eff_mask = if *dmask == 0 { 1 } else { *dmask };
                if (eff_mask & 4) != 0
                    && let Operand::Vector { reg, .. } = *data
                {
                    let ch2_slot = (eff_mask & 3).count_ones() as u8;
                    is_array = inst
                        .write(Reg::V(reg + ch2_slot))
                        .is_some_and(|v| live_vals.contains(&v));
                }
            }
            cube_sites.push((site, desc_map.get(&site).copied(), is_array));
        }
    }

    let resolve_leaf = |src: &Source| match src {
        Source::Loaded { load, first } => scalar_map.get(load).map(|a| {
            (
                false,
                Address {
                    offset: a.offset.wrapping_add(4 * u32::from(*first)),
                    ..*a
                },
            )
        }),
        Source::Fetched { load, first } => scalar_map.get(load).map(|a| {
            (
                true,
                Address {
                    offset: a.offset.wrapping_add(4 * u32::from(*first)),
                    ..*a
                },
            )
        }),
        _ => None,
    };
    let shares_descriptor = |a: &Source, b: &Source| {
        a.leaves().into_iter().any(|la| {
            b.leaves().into_iter().any(|lb| {
                la == lb || resolve_leaf(la).is_some() && resolve_leaf(la) == resolve_leaf(lb)
            })
        })
    };

    // Transitive propagation across sites sharing a cube descriptor.
    let mut marked: Vec<bool> = cube_sites.iter().map(|&(_, _, direct)| direct).collect();
    loop {
        let mut changed = false;
        for idx in 0..cube_sites.len() {
            if marked[idx] {
                continue;
            }
            let Some(src) = cube_sites[idx].1 else {
                continue;
            };
            if (0..cube_sites.len()).any(|other| {
                marked[other]
                    && cube_sites[other]
                        .1
                        .is_some_and(|os| shares_descriptor(src, os))
            }) {
                marked[idx] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    cube_sites
        .into_iter()
        .zip(marked)
        .filter_map(|((site, _, _), is_arr)| is_arr.then_some(site))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::detect_cube_array_sites;
    use crate::emit::validator::Validator;
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{Container, emit, io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    fn build_cs(body: &[u32]) -> NativeProgram {
        let head: [u32; 14] = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF40C_0202,
            0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0
            0xF408_0403,
            0xFA00_0000, // s_load_dwordx4 s[16:19], s[6:7], 0
            0xF408_0502,
            0xFA00_0040, // s_load_dwordx4 s[20:23], s[4:5], 64
            0x7E02_02FF,
            0x3FC0_0000, // v_mov_b32 v1, 1.5
            0x7E04_02FF,
            0x3FC0_0000, // v_mov_b32 v2, 1.5
        ];
        let tail: [u32; 3] = [
            0xE070_0000,
            0x8005_0400, // buffer_store_dword v4, off, s[20:23], 0
            S_ENDPGM,
        ];
        let words: Vec<u32> = head.iter().chain(body).chain(&tail).copied().collect();
        NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 16,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Sampler,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 1,
                    slot: 1,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [32, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn classify_and_validate(body: &[u32]) -> usize {
        let native = build_cs(body);
        let p = ir::build(&native.code, false, native.vgprs).expect("ir");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, HwStage::Cs, Some(&st)).expect("resource");
        let io_data = io::raise(&p, &native).expect("io");
        let detected = detect_cube_array_sites(&p, &res).len();
        let empty = Container {
            digest: [0; 16],
            version: (1, 0),
            parts: Vec::new(),
        };
        let mut sh = emit::emit(&empty, &native, &p, &st, &io_data, &res).expect("emit");
        let mut val = Validator::load(None).expect("dxil.dll");
        val.validate(&mut sh.dxil).expect("dxil validation");
        detected
    }

    #[test]
    fn detects_cube_array_encodings_resinfo_and_propagates_descriptor() {
        // 1. Constant face >= 8.0 (layer 1, face 2 = 10.0)
        assert_eq!(
            classify_and_validate(&[
                0x7E06_02FF,
                0x4120_0000, // v_mov_b32 v3, 10.0
                0xF09C_0118,
                0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
            ]),
            1
        );

        // 2. SGPR 8.0 in v_fma_f32 + shared-descriptor image_get_resinfo (both sites marked)
        assert_eq!(
            classify_and_validate(&[
                0xBE98_03FF,
                0x4100_0000, // s_mov_b32 s24, 8.0
                0x7E06_0282, // v_mov_b32 v3, 2
                0xD54B_0003,
                0x04CE_3000, // v_fma_f32 v3, v0, s24, v3
                0xF09C_0118,
                0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
                0xF40C_0702,
                0xFA00_0000, // s_load_dwordx8 s[28:35], s[4:5], 0
                0x7E0A_0280, // v_mov_b32 v5, 0
                0xF038_0418,
                0x0007_0605, // image_get_resinfo v6, v5, s[28:35] dmask:4 dim:CUBE
                0x1008_0C04, // v_add_f32 v4, v4, v6
            ]),
            2
        );

        // 3. v_mul_f32 with omod *2 (4.0 * 2 = 8.0) + v_add_f32
        assert_eq!(
            classify_and_validate(&[
                0xD508_0003,
                0x0801_EC00, // v_mul_f32 v3, v0, 4.0 mul:2
                0x0606_06F4, // v_add_f32 v3, 2.0, v3
                0xF09C_0118,
                0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
            ]),
            1
        );

        // 4. a16 packed coordinates (v_cvt_pkrtz_f16_f32 + v_cvt_f16_f32 of 8.0 * slice + face)
        assert_eq!(
            classify_and_validate(&[
                0x5E02_0501, // v_cvt_pkrtz_f16_f32 v1, v1, v2
                0x7E06_02F4, // v_mov_b32 v3, 2.0
                0x5606_00FF,
                0x4100_0000, // v_fmac_f32 v3, 8.0, v0
                0x7E04_1503, // v_cvt_f16_f32 v2, v3
                0xF09C_0118,
                0x4082_0401, // image_sample_lz v4, v[1:2], s[8:15], s[16:19] dmask:1 dim:CUBE a16
            ]),
            1
        );

        // 5. Plain TextureCube (face = 1.0 + 2.0 = 3.0 < 8.0) must NOT be misclassified
        assert_eq!(
            classify_and_validate(&[
                0x7E06_02F2, // v_mov_b32 v3, 1.0
                0x0606_06F4, // v_add_f32 v3, 2.0, v3
                0xF09C_0118,
                0x0082_0401, // image_sample_lz v4, v[1:3], s[8:15], s[16:19] dmask:1 dim:CUBE
            ]),
            0
        );
    }
}

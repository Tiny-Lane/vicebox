//! Static constant-trip loop bound analysis for TDR iteration-cap floors.
//!
//! Lowering guards every loop back edge with a stage-dependent iteration cap so
//! uninitialized or corrupted runtime counters cannot hang the host GPU. When a
//! loop's induction variable is initialized to a compile-time constant, stepped
//! by a non-zero constant each iteration, and tested against a constant bound
//! (up to [`MAX_STATIC_TRIPS`]), raising the cap floor to `trips + 1` prevents
//! legitimate fixed-count loops from terminating early while still preserving a
//! strict finite bound.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// Maximum statically proved trip count honored as an iteration-cap floor.
pub(super) const MAX_STATIC_TRIPS: u32 = 65_536;

#[derive(Clone, Copy)]
enum CmpKind {
    Eq,
    Ne,
    LtS,
    LeS,
    GtS,
    GeS,
    LtU,
    LeU,
    GtU,
    GeU,
}

impl CmpKind {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "s_cmp_eq_i32" | "s_cmp_eq_u32" | "s_cmpk_eq_i32" | "s_cmpk_eq_u32" => Some(Self::Eq),
            "s_cmp_lg_i32" | "s_cmp_lg_u32" | "s_cmpk_lg_i32" | "s_cmpk_lg_u32" => Some(Self::Ne),
            "s_cmp_lt_i32" | "s_cmpk_lt_i32" => Some(Self::LtS),
            "s_cmp_le_i32" | "s_cmpk_le_i32" => Some(Self::LeS),
            "s_cmp_gt_i32" | "s_cmpk_gt_i32" => Some(Self::GtS),
            "s_cmp_ge_i32" | "s_cmpk_ge_i32" => Some(Self::GeS),
            "s_cmp_lt_u32" | "s_cmpk_lt_u32" => Some(Self::LtU),
            "s_cmp_le_u32" | "s_cmpk_le_u32" => Some(Self::LeU),
            "s_cmp_gt_u32" | "s_cmpk_gt_u32" => Some(Self::GtU),
            "s_cmp_ge_u32" | "s_cmpk_ge_u32" => Some(Self::GeU),
            _ => None,
        }
    }

    fn swap_operands(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::LtS => Self::GtS,
            Self::LeS => Self::GeS,
            Self::GtS => Self::LtS,
            Self::GeS => Self::LeS,
            Self::LtU => Self::GtU,
            Self::LeU => Self::GeU,
            Self::GtU => Self::LtU,
            Self::GeU => Self::LeU,
        }
    }

    fn eval(self, lhs: u32, rhs: u32) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::LtS => (lhs as i32) < (rhs as i32),
            Self::LeS => (lhs as i32) <= (rhs as i32),
            Self::GtS => (lhs as i32) > (rhs as i32),
            Self::GeS => (lhs as i32) >= (rhs as i32),
            Self::LtU => lhs < rhs,
            Self::LeU => lhs <= rhs,
            Self::GtU => lhs > rhs,
            Self::GeU => lhs >= rhs,
        }
    }
}

/// Computes static constant trip counts by loop header block index.
pub(super) fn constant_trips(p: &Program, rpo: &[usize]) -> HashMap<usize, u32> {
    let mut defs: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                defs.insert(v, (b, i));
            }
        }
    }

    let mut out = HashMap::new();
    for (h, block) in p.blocks.iter().enumerate() {
        if rpo.get(h).copied().unwrap_or(usize::MAX) == usize::MAX {
            continue;
        }
        let latches: Vec<usize> = block
            .preds
            .iter()
            .copied()
            .filter(|&q| {
                let rq = rpo.get(q).copied().unwrap_or(usize::MAX);
                rq != usize::MAX && rq >= rpo[h]
            })
            .collect();
        if latches.is_empty() {
            continue;
        }
        let mut best: Option<u32> = None;
        for latch in latches {
            if let Some(trips) = analyze_latch(p, rpo, &defs, h, latch) {
                best = Some(best.map_or(trips, |cur| cur.max(trips)));
            }
        }
        if let Some(trips) = best {
            out.insert(h, trips);
        }
    }
    out
}

fn analyze_latch(
    p: &Program,
    rpo: &[usize],
    defs: &HashMap<Value, (usize, usize)>,
    header: usize,
    latch: usize,
) -> Option<u32> {
    let Exit::Branch { taken, not_taken } = p.blocks[latch].exit else {
        return None;
    };
    let branch_inst = p.blocks[latch].insts.last()?;
    let continue_on_scc1 = match (branch_inst.name(), taken == header, not_taken == header) {
        ("s_cbranch_scc1", true, false) => true,
        ("s_cbranch_scc0", true, false) => false,
        ("s_cbranch_scc1", false, true) => false,
        ("s_cbranch_scc0", false, true) => true,
        _ => return None,
    };

    let scc = branch_inst.read(Reg::Scc)?;
    let &(cb, ci) = defs.get(&scc)?;
    let cmp_inst = &p.blocks[cb].insts[ci];
    let mut cmp_kind = CmpKind::from_name(cmp_inst.name())?;

    let Fields::Sop { src, imm, .. } = &cmp_inst.fields else {
        return None;
    };
    let (lhs_val, rhs_val) = match (src.as_slice(), *imm) {
        ([a, b], None) => (operand_ref(cmp_inst, a), operand_ref(cmp_inst, b)),
        ([a], Some(k)) => (
            operand_ref(cmp_inst, a),
            Some(OpRef::Const(i32::from(k as i16) as u32)),
        ),
        _ => return None,
    };
    let (lhs_ref, rhs_ref) = (lhs_val?, rhs_val?);

    // One side must be a compile-time constant bound and the other the loop induction value.
    let (tested_val, bound) = match (
        resolve_op_const(p, defs, lhs_ref, 8),
        resolve_op_const(p, defs, rhs_ref, 8),
    ) {
        (None, Some(bound)) => (lhs_ref.as_value()?, bound),
        (Some(bound), None) => {
            cmp_kind = cmp_kind.swap_operands();
            (rhs_ref.as_value()?, bound)
        }
        _ => return None,
    };

    // Match the tested value against either a header phi (pre-step test) or its
    // constant-step update feeding the header phi's back edge (post-step test).
    for phi in &p.blocks[header].phis {
        if !matches!(phi.reg, Reg::S(_)) {
            continue;
        }
        let mut init: Option<u32> = None;
        let mut back_val: Option<Value> = None;
        let mut ok = true;
        for (&pred, &arg) in p.blocks[header].preds.iter().zip(&phi.args) {
            let rp = rpo.get(pred).copied().unwrap_or(usize::MAX);
            if rp == usize::MAX {
                continue;
            }
            if rp < rpo[header] {
                let Some(k) = eval_const(p, defs, arg, 8) else {
                    ok = false;
                    break;
                };
                if let Some(prev) = init
                    && prev != k
                {
                    ok = false;
                    break;
                }
                init = Some(k);
            } else {
                if let Some(prev) = back_val
                    && prev != arg
                {
                    ok = false;
                    break;
                }
                back_val = Some(arg);
            }
        }
        if !ok {
            continue;
        }
        let (Some(init), Some(back_val)) = (init, back_val) else {
            continue;
        };
        let Some(step) = constant_step(p, defs, phi.value, back_val) else {
            continue;
        };
        if step == 0 {
            continue;
        }
        let tests_post = if tested_val == back_val {
            true
        } else if tested_val == phi.value {
            false
        } else {
            continue;
        };
        return simulate_trips(init, step, bound, cmp_kind, continue_on_scc1, tests_post);
    }
    None
}

fn simulate_trips(
    init: u32,
    step: u32,
    bound: u32,
    cmp: CmpKind,
    continue_on_scc1: bool,
    tests_post: bool,
) -> Option<u32> {
    let mut cur = init;
    for trip in 1..=MAX_STATIC_TRIPS {
        let next = cur.wrapping_add(step);
        let tested = if tests_post { next } else { cur };
        let scc = cmp.eval(tested, bound);
        let keep_going = if continue_on_scc1 { scc } else { !scc };
        if !keep_going {
            return Some(trip);
        }
        cur = next;
    }
    None
}

/// Returns `step` (mod 2^32) if `next == phi.wrapping_add(step)` via scalar add/sub.
fn constant_step(
    p: &Program,
    defs: &HashMap<Value, (usize, usize)>,
    phi: Value,
    mut next: Value,
) -> Option<u32> {
    // Follow simple scalar copies back to the step instruction.
    for _ in 0..4 {
        let &(b, i) = defs.get(&next)?;
        let inst = &p.blocks[b].insts[i];
        if inst.name() == "s_mov_b32"
            && let Fields::Sop { src, .. } = &inst.fields
            && let Some(OpRef::Val(v)) = src.first().and_then(|o| operand_ref(inst, o))
        {
            next = v;
            continue;
        }
        let Fields::Sop { src, imm, .. } = &inst.fields else {
            return None;
        };
        return match inst.name() {
            "s_addk_i32" => {
                let src0 = operand_ref(inst, src.first()?)?.as_value()?;
                let k = i32::from((*imm)? as i16) as u32;
                (src0 == phi).then_some(k)
            }
            "s_add_i32" | "s_add_u32" => {
                let a = operand_ref(inst, src.first()?)?;
                let b = operand_ref(inst, src.get(1)?)?;
                if a.as_value() == Some(phi) {
                    resolve_op_const(p, defs, b, 8)
                } else if b.as_value() == Some(phi) {
                    resolve_op_const(p, defs, a, 8)
                } else {
                    None
                }
            }
            "s_sub_i32" | "s_sub_u32" => {
                let a = operand_ref(inst, src.first()?)?;
                let b = operand_ref(inst, src.get(1)?)?;
                if a.as_value() == Some(phi) {
                    resolve_op_const(p, defs, b, 8).map(|k| 0u32.wrapping_sub(k))
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    None
}

#[derive(Clone, Copy)]
enum OpRef {
    Const(u32),
    Val(Value),
}

impl OpRef {
    fn as_value(self) -> Option<Value> {
        match self {
            Self::Val(v) => Some(v),
            Self::Const(_) => None,
        }
    }
}

fn inline_const(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-(i32::from(code) - 192)) as u32),
        _ => None,
    }
}

fn operand_ref(inst: &Inst, op: &Operand) -> Option<OpRef> {
    match *op {
        Operand::Const(c) => inline_const(c).map(OpRef::Const),
        Operand::Literal(k) => Some(OpRef::Const(k)),
        Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map(OpRef::Val),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(OpRef::Val),
        Operand::Attr { .. } => None,
    }
}

fn resolve_op_const(
    p: &Program,
    defs: &HashMap<Value, (usize, usize)>,
    op: OpRef,
    depth: u8,
) -> Option<u32> {
    match op {
        OpRef::Const(k) => Some(k),
        OpRef::Val(v) => eval_const(p, defs, v, depth),
    }
}

fn eval_const(
    p: &Program,
    defs: &HashMap<Value, (usize, usize)>,
    val: Value,
    depth: u8,
) -> Option<u32> {
    if depth == 0 {
        return None;
    }
    let &(b, i) = defs.get(&val)?;
    let inst = &p.blocks[b].insts[i];
    if inst.writes.first().is_none_or(|w| w.1 != val) {
        return None;
    }
    let Fields::Sop { src, imm, .. } = &inst.fields else {
        return None;
    };
    let next_depth = depth - 1;
    let op = |idx: usize| -> Option<u32> {
        let r = operand_ref(inst, src.get(idx)?)?;
        resolve_op_const(p, defs, r, next_depth)
    };
    match inst.name() {
        "s_mov_b32" => op(0),
        "s_movk_i32" => Some(i32::from((*imm)? as i16) as u32),
        "s_addk_i32" => Some(op(0)?.wrapping_add(i32::from((*imm)? as i16) as u32)),
        "s_mulk_i32" => Some(op(0)?.wrapping_mul(i32::from((*imm)? as i16) as u32)),
        "s_add_u32" | "s_add_i32" => Some(op(0)?.wrapping_add(op(1)?)),
        "s_sub_u32" | "s_sub_i32" => Some(op(0)?.wrapping_sub(op(1)?)),
        "s_mul_i32" => Some(op(0)?.wrapping_mul(op(1)?)),
        "s_lshl_b32" => Some(op(0)?.wrapping_shl(op(1)? & 31)),
        "s_lshr_b32" => Some(op(0)?.wrapping_shr(op(1)? & 31)),
        "s_and_b32" => Some(op(0)? & op(1)?),
        "s_or_b32" => Some(op(0)? | op(1)?),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    #[test]
    fn counts_up_and_down_constant_loops() {
        // s_mov_b32 s0, 0
        // loop:
        //   s_add_i32 s0, s0, 1
        //   s_cmp_lt_u32 s0, 512
        //   s_cbranch_scc1 loop (-3 dwords: 0xFFFD)
        // s_endpgm
        let words: [u32; 7] = [
            0xBE80_0380, // s_mov_b32 s0, 0
            0x8100_8100, // s_add_i32 s0, s0, 1
            0xBF0A_FF00, // s_cmp_lt_u32 s0, literal
            512,
            0xBF85_FFFC, // s_cbranch_scc1 -4 (back to s_add_i32)
            0xBF81_0000, // s_endpgm
            0xBF81_0000,
        ];
        let code: Vec<u8> = words[..6].iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 4).expect("ir::build");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            rpo[b] = idx;
        }
        let trips = constant_trips(&p, &rpo);
        assert_eq!(trips.values().copied().collect::<Vec<_>>(), vec![512]);
    }

    #[test]
    fn counts_down_loop_with_signed_step() {
        // s_mov_b32 s0, 300
        // loop:
        //   s_add_i32 s0, s0, -1
        //   s_cmp_lg_u32 s0, 0
        //   s_cbranch_scc1 loop
        // s_endpgm
        let words: [u32; 6] = [
            0xBE80_03FF, // s_mov_b32 s0, literal
            300,
            0x8100_C100, // s_add_i32 s0, s0, -1
            0xBF07_8000, // s_cmp_lg_u32 s0, 0
            0xBF85_FFFD, // s_cbranch_scc1 -3
            0xBF81_0000, // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 4).expect("ir::build");
        let order = ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            rpo[b] = idx;
        }
        let trips = constant_trips(&p, &rpo);
        assert_eq!(trips.values().copied().collect::<Vec<_>>(), vec![300]);
    }
}

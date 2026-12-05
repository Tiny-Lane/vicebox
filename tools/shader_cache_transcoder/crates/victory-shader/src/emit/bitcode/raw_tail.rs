//! DWORD footprints of raw UAV operations through descriptor tables.

use std::collections::BTreeMap;

use super::{Bin, Module, Op, Term, V, for_each_operand};

const OFFSETS: u32 = u32::MAX; // One bit for each possible byte offset mod 32.
const DWORD_OFFSETS: u32 = 0x1111_1111;
type Guard = Option<(V, bool)>;

impl Module {
    pub(crate) fn raw_uav_tail_masks(&self) -> BTreeMap<u8, u8> {
        let handles: BTreeMap<_, _> = self
            .table_origins
            .iter()
            .filter_map(|(&i, slots)| {
                let (kind, _) = self.handle_annotation(V::Inst(i))?;
                ((kind & 0x10ff) == 0x100b).then_some((i, slots))
            })
            .collect();
        if handles.is_empty() {
            return BTreeMap::new();
        }

        let reached = self.reached();
        let mut incoming = vec![None; self.blocks.len()];
        incoming[0] = Some(None);
        let mut edge = |dst: usize, guard: Guard| {
            // Only an unambiguous incoming edge establishes a local fact.
            incoming[dst] = Some(if incoming[dst].is_none() { guard } else { None });
        };
        for (block, _) in self.blocks.iter().zip(&reached).filter(|(_, yes)| **yes) {
            match block.term {
                Some(Term::Br(dst)) => edge(dst, None),
                Some(Term::CondBr(cond, yes, no)) => {
                    edge(yes, Some((cond, true)));
                    edge(no, Some((cond, false)));
                }
                _ => {}
            }
        }

        let mut masks = BTreeMap::new();
        for (b, block) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            let guard = incoming[b].flatten();
            for &i in block.phis.iter().chain(&block.body) {
                let op = &self.insts[i as usize].op;
                for_each_operand(op, |v| {
                    let V::Inst(h) = v else { return };
                    let Some(slots) = handles.get(&h) else { return };
                    let mask = self.raw_uav_dwords(op, v, guard).unwrap_or(0);
                    for &(slot, _) in slots.iter() {
                        masks
                            .entry(slot)
                            .and_modify(|old| {
                                if *old == 0 || mask == 0 {
                                    *old = 0;
                                } else {
                                    *old |= mask;
                                }
                            })
                            .or_insert(mask);
                    }
                });
            }
        }
        masks.retain(|_, mask| *mask != 0 && *mask != u8::MAX);
        masks
    }

    fn raw_uav_dwords(&self, op: &Op, handle: V, guard: Guard) -> Option<u8> {
        let Op::Call(f, args) = op else { return None };
        if args.get(1) != Some(&handle) {
            return None;
        }
        let (offset, element_offset, components) = match self.funcs[*f as usize].name.as_str() {
            "dx.op.rawBufferLoad.f32" | "dx.op.rawBufferLoad.i32" => (
                *args.get(2)?,
                *args.get(3)?,
                self.int_value(*args.get(4)?)? as u8,
            ),
            "dx.op.rawBufferStore.i32" | "dx.op.rawBufferStore.f32" => (
                *args.get(2)?,
                *args.get(3)?,
                self.int_value(*args.get(8)?)? as u8,
            ),
            "dx.op.atomicBinOp.i32" => (*args.get(3)?, *args.get(4)?, 1),
            "dx.op.atomicCompareExchange.i32" => (*args.get(2)?, *args.get(3)?, 1),
            // A size query or any other escape of this handle can observe
            // the lost DWORD even when its loads and stores cannot reach it.
            _ => return None,
        };
        let V::Const(i) = element_offset else {
            return None;
        };
        if !matches!(self.consts[i as usize].1, super::Const::Undef)
            || !(1..=15).contains(&components)
        {
            return None;
        }
        let bytes = self.byte_residues(offset, guard, 8);
        if bytes & !DWORD_OFFSETS != 0 {
            return None;
        }
        let mut words = 0u8;
        for i in 0..8 {
            if bytes & (1 << (i * 4)) != 0 {
                words |= components.rotate_left(i);
            }
        }
        Some(words)
    }

    /// Overapproximates the low five bits. Unknowns are the full set and a
    /// guarded atomic can select only the address value on the taken edge.
    fn byte_residues(&self, v: V, guard: Guard, depth: u8) -> u32 {
        if let Some(value) = self.int_value(v) {
            return 1 << (value as u32 & 31);
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return OFFSETS;
        };
        let offsets = |v| self.byte_residues(v, guard, depth);
        match self.insts[i as usize].op {
            Op::Select(cond, set, clear) => match guard {
                Some((g, yes)) if g == cond => offsets(if yes { set } else { clear }),
                _ => offsets(set) | offsets(clear),
            },
            Op::Bin(Bin::Shl, a, b) => match self.int_value(b) {
                Some(5..=31) => 1,
                Some(shift @ 0..=4) => combine_residues(offsets(a), 1 << shift, |a, b| a << b),
                _ => OFFSETS,
            },
            Op::Bin(bin, a, b) => {
                let f: fn(u32, u32) -> u32 = match bin {
                    Bin::Add => u32::wrapping_add,
                    Bin::Sub => u32::wrapping_sub,
                    Bin::Mul => u32::wrapping_mul,
                    Bin::And => |a, b| a & b,
                    Bin::Or => |a, b| a | b,
                    Bin::Xor => |a, b| a ^ b,
                    _ => return OFFSETS,
                };
                combine_residues(offsets(a), offsets(b), f)
            }
            _ => OFFSETS,
        }
    }
}

fn combine_residues(mut a: u32, b: u32, f: impl Fn(u32, u32) -> u32) -> u32 {
    if a == OFFSETS && b == OFFSETS {
        return OFFSETS;
    }
    let mut out = 0;
    while a != 0 {
        let x = a.trailing_zeros();
        a &= a - 1;
        let mut b = b;
        while b != 0 {
            let y = b.trailing_zeros();
            b &= b - 1;
            out |= 1 << (f(x, y) & 31);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::{
        DirectHeapUsage, TABLE_ACCESS_BUFFER_UAV,
        bitcode::{Attr, pred},
        shader::Shader,
    };

    #[test]
    fn guarded_atomic_uses_only_taken_address_and_size_queries_revoke_proof() {
        for (guarded, query, expected) in [
            (true, false, Some(0b11)),
            (false, false, None),
            (true, true, None),
        ] {
            let mut shader = Shader::new(false);
            let entry = shader.entry;
            let run = shader.m.new_block();
            let done = shader.m.new_block();
            let zero = shader.m.i32(0);
            let one = shader.m.i32(1);
            let four = shader.m.i32(4);
            let five = shader.m.i32(5);
            let undef = shader.m.undef(shader.t.i32);
            let group = shader.op(
                entry,
                "groupId.i32",
                Attr::ReadNone,
                shader.t.i32,
                94,
                &[zero],
            );
            let guard = shader.m.cmp(entry, pred::NE, group, zero);
            let stride32 = shader.m.bin(entry, Bin::Shl, group, five);
            let offset = shader.m.select(entry, guard, stride32, group);
            let next = shader.m.bin(entry, Bin::Add, offset, four);
            let h = shader.heap_handle_at(
                entry,
                one,
                false,
                false,
                (0x100b, 0),
                true,
                DirectHeapUsage::default(),
                &[(1, TABLE_ACCESS_BUFFER_UAV)],
            );
            shader.m.terminate(
                entry,
                if guarded {
                    Term::CondBr(guard, run, done)
                } else {
                    Term::Br(run)
                },
            );
            for byte in [offset, next] {
                shader.op(
                    run,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    shader.t.i32,
                    78,
                    &[h, zero, byte, undef, undef, one],
                );
            }
            if query {
                let dims = shader
                    .m
                    .named_struct("dx.types.Dimensions", vec![shader.t.i32; 4]);
                shader.op(run, "getDimensions", Attr::ReadOnly, dims, 72, &[h, undef]);
            }
            shader.m.terminate(run, Term::Br(done));
            shader.m.terminate(done, Term::Ret);
            assert_eq!(shader.m.raw_uav_tail_masks().get(&1).copied(), expected);
        }
    }
}

//! Forward dataflow tracking of explicit 16-bit float rounding mode writes
//! (`s_round_mode` and `s_setreg_*` targeting `MODE[3:2]`).
//!
//! When a shader never modifies `MODE[3:2]`, `analyze_block_entries` returns
//! `None` in a single linear scan with no allocations so lowering retains its
//! default conversion path at zero cost.

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, reverse_postorder};

/// Effective 16-bit float rounding state from `MODE[3:2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Round16Mode {
    /// No explicit write to `MODE[3:2]` reaches this point.
    Default,
    /// Constant 2-bit rounding mode written to `MODE[3:2]`
    /// (0 = nearest-even, 1 = +inf, 2 = -inf, 3 = toward-zero).
    Explicit(u8),
    /// Conflicting paths or non-literal write to `MODE[3:2]`.
    Dynamic,
}

/// Computes the 16-bit rounding mode immediately after executing `inst`.
pub(super) fn step_mode(inst: &Inst, current: Round16Mode) -> Round16Mode {
    match (inst.name(), &inst.fields) {
        ("s_round_mode", Fields::Sopp { imm }) => {
            Round16Mode::Explicit(((imm >> 2) & 3) as u8)
        }
        (
            "s_setreg_imm32_b32" | "s_setreg_b32",
            Fields::Sop {
                src,
                imm: Some(hwreg),
                ..
            },
        ) => {
            let reg_id = hwreg & 0x3F;
            let bit_off = (hwreg >> 6) & 0x1F;
            let bit_len = ((hwreg >> 11) & 0x1F) + 1;
            // HW_REG_MODE is id 1; f16/f64 rounding mode occupies bits [3:2].
            if reg_id != 1 || bit_off >= 4 || bit_off + bit_len <= 2 {
                return current;
            }
            match src.first() {
                Some(&Operand::Literal(lit)) if bit_off <= 2 && bit_off + bit_len >= 4 => {
                    Round16Mode::Explicit(((lit >> (2 - bit_off)) & 3) as u8)
                }
                _ => Round16Mode::Dynamic,
            }
        }
        _ => current,
    }
}

/// Computes per-block entry rounding modes if any instruction writes `MODE[3:2]`.
/// Returns `None` when the program never writes `MODE[3:2]`.
pub(super) fn analyze_block_entries(program: &Program) -> Option<Vec<Round16Mode>> {
    let touches_mode = program
        .blocks
        .iter()
        .flat_map(|blk| &blk.insts)
        .any(|inst| step_mode(inst, Round16Mode::Default) != Round16Mode::Default);
    if !touches_mode {
        return None;
    }

    let order = reverse_postorder(&program.blocks);
    let mut entry_modes: Vec<Option<Round16Mode>> = vec![None; program.blocks.len()];
    if !entry_modes.is_empty() {
        entry_modes[0] = Some(Round16Mode::Default);
    }

    loop {
        let mut changed = false;
        for &b in &order {
            let Some(mut mode) = entry_modes[b] else {
                continue;
            };
            for inst in &program.blocks[b].insts {
                mode = step_mode(inst, mode);
            }
            for succ in program.blocks[b].exit.successors() {
                let merged = match entry_modes[succ] {
                    None => mode,
                    Some(prev) if prev == mode => continue,
                    Some(_) => Round16Mode::Dynamic,
                };
                if entry_modes[succ] != Some(merged) {
                    entry_modes[succ] = Some(merged);
                    changed = true;
                }
            }
        }
        if !changed {
            return Some(
                entry_modes
                    .into_iter()
                    .map(|m| m.unwrap_or(Round16Mode::Dynamic))
                    .collect(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir;

    #[test]
    fn setreg_mode_and_cfg_join_track_round16_mode() {
        // s_setreg_imm32_b32 hwreg(HW_REG_MODE=1, off=2, len=2), 3 => hwreg = 1 | (2<<6) | (1<<11) = 0x0881
        // SOPK opcode 0x15 (s_setreg_imm32_b32): 0xB000_0000 | (0x15 << 23) | 0x0881 = 0xBA80_0881
        // s_cbranch_scc0 +1 (skip s_round_mode 0) -> join block has Explicit(3) vs Explicit(0) => Dynamic!
        let words = [
            0xBA80_0881u32, // s_setreg_imm32_b32 MODE[3:2], 3 (toward-zero)
            3,
            0xBF84_0001,    // s_cbranch_scc0 +1 (skip next instruction)
            0xBFA4_0000,    // s_round_mode 0 (nearest-even)
            0xBF81_0000,    // s_endpgm
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p = ir::build(&code, false, 4).expect("ir::build");
        let entries = analyze_block_entries(&p).expect("mode writes detected");
        assert_eq!(entries[0], Round16Mode::Default);
        let after_setreg = step_mode(&p.blocks[0].insts[0], Round16Mode::Default);
        assert_eq!(after_setreg, Round16Mode::Explicit(3));
        assert!(
            entries.iter().any(|&m| m == Round16Mode::Dynamic),
            "conflicting branch modes must join to Dynamic: {entries:?}"
        );
    }
}

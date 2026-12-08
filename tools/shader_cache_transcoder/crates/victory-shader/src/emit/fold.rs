//! Wave64 folding policy and wave-wide branch selection for compute shaders on
//! 32-lane hosts.
//!
//! On the console's RDNA2 GPU, every conditional branch is scalar (`s_cbranch_*`),
//! so all lanes of a wave stay converged at LDS accesses and group barriers
//! (`s_barrier`). When control-flow structurisation converts lane-mask branches
//! into per-lane branches on a 32-lane host:
//!
//! - Divergent paths within one wave may execute out of lockstep and race on LDS.
//! - Group barriers inside per-lane regions lose their group-sync bit (`fence_only`).
//! - Programs that mask lanes out via `s_cbranch_execz` and later re-enable all
//!   lanes (`EXEC = -1`) lose the lanes that already branched away per-lane.
//!
//! This module detects those patterns and supplies wave-wide branch sets and
//! paired-lane Wave64-to-Wave32 folding policy (`VICTORY_WAVE_FOLDED=0` disables).

use std::collections::HashSet;

use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Exit, Inst, Program};
use crate::native::{HwStage, NativeProgram};
use crate::structure::{self, Atom, LaneExit, Structured};
use crate::ShaderError;

/// Conservative VGPR budget for eager paired-lane doubling (two console lanes per
/// host lane plus two temporary registers within a 255-VGPR per-thread cap).
const HOST_MAX_VGPRS: u32 = 255;
const FOLD_TEMP_VGPRS: u32 = 2;

/// Whether Wave64 folding / wave-wide LDS+barrier convergence is enabled
/// (`VICTORY_WAVE_FOLDED`, default ON; set `=0` to disable).
pub(super) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FOLDED.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_FOLDED").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    pub(super) static TEST_FOLDED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `inst` accesses shared memory (LDS), excluding register-level lane
/// shuffles (`ds_swizzle*`, `ds_permute*`, `ds_bpermute*`).
fn is_lds_access(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Ds { .. })
        && !inst.name().starts_with("ds_swizzle")
        && !inst.name().contains("permute")
}

/// Whether `inst` is a thread-group barrier (`s_barrier`).
fn is_barrier(inst: &Inst) -> bool {
    matches!(inst.fields, Fields::Sopp { .. }) && inst.name() == "s_barrier"
}

/// Whether `p` contains any real LDS memory access.
pub(super) fn uses_lds(p: &Program) -> bool {
    p.blocks.iter().any(|b| b.insts.iter().any(is_lds_access))
}

/// Whether `p` contains any real LDS access or thread-group barrier (`s_barrier`).
pub(super) fn uses_lds_or_barrier(p: &Program) -> bool {
    p.blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| is_lds_access(i) || is_barrier(i)))
}

/// Whether `p` contains an instruction outside a recognized whole-wave section
/// (`wave::sections`) that re-enables every lane in `EXEC`
/// (`s_or_saveexec_b* ..., -1` or `s_mov_b* exec, -1`). When a program exits
/// lanes via `s_cbranch_execz` and later restores all lanes for a cross-lane
/// reduction, taking EXEC branches per-lane drops those lanes permanently.
pub(super) fn widens_exec(p: &Program) -> bool {
    let is_all_ones = |op: &Operand| {
        matches!(op, Operand::Const(193) | Operand::Literal(u32::MAX))
    };
    p.blocks.iter().enumerate().any(|(b, blk)| {
        let mut sections: Option<std::collections::HashMap<usize, super::wave::Section>> = None;
        blk.insts.iter().enumerate().any(|(i, inst)| {
            let Fields::Sop { dst, src, .. } = &inst.fields else {
                return false;
            };
            if !src.iter().any(is_all_ones) {
                return false;
            }
            let name = inst.name();
            let writes_exec = matches!(dst, Some(Operand::Scalar { code: EXEC, .. }));
            let widens = name.contains("saveexec")
                || (writes_exec && (name.starts_with("s_mov_") || name.starts_with("s_or_")));
            if !widens {
                return false;
            }
            let secs = sections.get_or_insert_with(|| super::wave::sections(p, b));
            !secs.contains_key(&i)
        })
    })
}

/// Every block closed by an EXEC branch (`s_cbranch_execz` / `s_cbranch_execnz`).
pub(super) fn exec_branches(p: &Program) -> HashSet<usize> {
    p.blocks
        .iter()
        .enumerate()
        .filter(|(_, blk)| {
            matches!(blk.exit, Exit::Branch { .. })
                && blk
                    .insts
                    .last()
                    .is_some_and(|i| matches!(i.name(), "s_cbranch_execz" | "s_cbranch_execnz"))
        })
        .map(|(idx, _)| idx)
        .collect()
}

/// Every lane-mask branch in `p` that must execute wave-wide when the program
/// uses LDS or thread-group barriers (`s_barrier`).
pub(super) fn wave_wide_branches(p: &Program, st: &Structured) -> HashSet<usize> {
    if !uses_lds_or_barrier(p) {
        return HashSet::new();
    }
    let limit = p.blocks.len().min(st.wave_any.len());
    (0..limit)
        .filter(|&b| st.wave_any[b].is_some())
        .collect()
}

/// Union of lane-mask branches that must stay wave-wide for LDS/barrier
/// synchronization and EXEC branches required when `EXEC` is later widened.
pub(super) fn required_wave_wide(p: &Program, st: &Structured) -> HashSet<usize> {
    let mut wide = wave_wide_branches(p, st);
    if widens_exec(p) {
        let exec_brs: Vec<usize> = exec_branches(p)
            .into_iter()
            .filter(|&b| st.wave_any.get(b).copied().flatten().is_some())
            .collect();
        if exec_brs.len() <= 32 {
            wide.extend(exec_brs);
        }
    }
    wide
}

/// Blocks containing real LDS accesses or `s_barrier` that lie inside a per-lane
/// branch region under `st`.
pub(super) fn divergent_lds_or_barrier_blocks(p: &Program, st: &Structured) -> Vec<usize> {
    if !uses_lds_or_barrier(p) {
        return Vec::new();
    }
    let all = super::lower::all_lane_blocks_of(st);
    p.blocks
        .iter()
        .enumerate()
        .filter(|(b, blk)| {
            blk.insts.iter().any(|i| is_lds_access(i) || is_barrier(i))
                && all.as_ref().is_none_or(|v| !v.get(*b).copied().unwrap_or(false))
        })
        .map(|(b, _)| b)
        .collect()
}

/// Lane-mask branches that must stay wave-wide on a native Wave32 compute
/// shader: branches enclosing divergent LDS/`s_barrier` blocks (or all lane-mask
/// branches in compact shaders with divergent LDS/barriers) plus EXEC branches
/// when `EXEC` is later widened back to all lanes.
pub(super) fn wave32_required_wide(p: &Program, st: &Structured) -> HashSet<usize> {
    let mut wide = HashSet::new();
    let div = divergent_lds_or_barrier_blocks(p, st);
    if !div.is_empty() {
        let all_mask_brs = wave_wide_branches(p, st);
        if all_mask_brs.len() <= 32 {
            wide.extend(all_mask_brs);
        } else if let Some(around) = super::lower::branches_around(st, &div) {
            wide.extend(around);
        }
    }
    if widens_exec(p) {
        let exec_brs: Vec<usize> = exec_branches(p)
            .into_iter()
            .filter(|&b| st.wave_any.get(b).copied().flatten().is_some())
            .collect();
        if exec_brs.len() <= 32 {
            wide.extend(exec_brs);
        }
    }
    wide
}

/// Structurises `p` with `seed` (and any newly exposed divergent Wave32
/// LDS/barrier/EXEC branches) taken wave-wide until reaching a fixpoint.
pub(super) fn structure_wave32_wide_fixpoint(
    p: &Program,
    seed: &HashSet<usize>,
) -> Result<Structured, ShaderError> {
    let mut wide = seed.clone();
    let max_iters = p.blocks.len().saturating_add(1).min(32);
    for _ in 0..max_iters {
        let st = structure::structure_wide(p, &wide)?;
        let extra = wave32_required_wide(p, &st);
        if extra.is_subset(&wide) {
            return Ok(st);
        }
        wide.extend(extra);
    }
    structure::structure_wide(p, &wide)
}

/// Minimal wave-wide branch set enclosing live divergent LDS/`s_barrier` blocks
/// outside `excluded` (e.g. blocks eliminated by HW-RT `RayQuery` lifting),
/// without widening branches inside `excluded`.
pub(super) fn wave32_required_wide_excluding(
    p: &Program,
    st: &Structured,
    excluded: &HashSet<usize>,
) -> HashSet<usize> {
    let div: Vec<usize> = divergent_lds_or_barrier_blocks(p, st)
        .into_iter()
        .filter(|b| !excluded.contains(b))
        .collect();
    if div.is_empty() {
        return HashSet::new();
    }
    let Some(around) = super::lower::branches_around(st, &div) else {
        return HashSet::new();
    };
    around
        .into_iter()
        .filter(|b| !excluded.contains(b))
        .collect()
}

/// Fixpoint variant of [`structure_wave32_wide_fixpoint`] that only widens
/// branches enclosing live divergent LDS/`s_barrier` blocks outside `excluded`.
pub(super) fn structure_wave32_wide_excluding_fixpoint(
    p: &Program,
    seed: &HashSet<usize>,
    excluded: &HashSet<usize>,
) -> Result<Structured, ShaderError> {
    let mut wide = seed.clone();
    let max_iters = p.blocks.len().saturating_add(1).min(32);
    for _ in 0..max_iters {
        let st = structure::structure_wide(p, &wide)?;
        let extra = wave32_required_wide_excluding(p, &st, excluded);
        if extra.is_subset(&wide) {
            return Ok(st);
        }
        wide.extend(extra);
    }
    structure::structure_wide(p, &wide)
}

/// Whether `p` has any `s_barrier` inside a per-lane branch region under `st`
/// (which would otherwise lose its thread-group sync bit in `fence_only`).
pub(super) fn has_divergent_barrier(p: &Program, st: &Structured) -> bool {
    let has_any = p.blocks.iter().any(|b| b.insts.iter().any(is_barrier));
    if !has_any {
        return false;
    }
    let all = super::lower::all_lane_blocks_of(st);
    p.blocks.iter().enumerate().any(|(b, blk)| {
        blk.insts.iter().any(is_barrier)
            && all.as_ref().is_none_or(|v| !v.get(b).copied().unwrap_or(false))
    })
}

/// Whether doubling `native`'s VGPRs for two console lanes per host lane fits
/// within the 255-VGPR per-thread ceiling without heavy register spilling.
pub(super) fn fits_host_regs(native: &NativeProgram) -> bool {
    u32::from(native.vgprs) * 2 + FOLD_TEMP_VGPRS <= HOST_MAX_VGPRS
}

/// Whether a Wave64 compute program should be routed directly to paired-lane
/// folding before per-lane lowering:
/// - whenever `EXEC` is widened back to all lanes across an EXEC branch, OR
/// - whenever an `s_barrier` sits inside a per-lane branch (`fence_only` risk), OR
/// - whenever LDS accesses coexist with lane-mask branches and doubled VGPRs fit
///   within the host register file.
pub(super) fn should_fold_eagerly(
    native: &NativeProgram,
    p: &Program,
    st: &Structured,
) -> bool {
    if native.stage != HwStage::Cs || !native.wave64 {
        return false;
    }
    if required_wave_wide(p, st).is_empty() {
        return false;
    }
    if widens_exec(p) || has_divergent_barrier(p, st) {
        return true;
    }
    uses_lds(p) && fits_host_regs(native)
}

/// Structurises `p` with every non-uniform branch taken wave-wide until no
/// per-lane branch remains (used by paired-lane Wave64-to-Wave32 lowering).
pub(super) fn structure_all_lane_branches(p: &Program) -> Result<Structured, ShaderError> {
    let mut wide = HashSet::new();
    let max_iters = p.blocks.len().saturating_add(1);
    for _ in 0..max_iters {
        let st = structure::structure_wide(p, &wide)?;
        let more: Vec<usize> = (0..st.exits.len())
            .filter(|b| !wide.contains(b))
            .filter(|&b| {
                matches!(
                    st.exits[b],
                    LaneExit::Branch { when, .. }
                        if !st
                            .bools
                            .support(when)
                            .iter()
                            .all(|a| matches!(a, Atom::Uniform(_)))
                )
            })
            .collect();
        if more.is_empty() {
            return Ok(st);
        }
        wide.extend(more);
    }
    structure::structure_wide(p, &wide)
}

//! Lane divergence, uniformity and LDS synchronization analysis for DXIL lowering.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Program, Reg, Value};
use crate::resource::Resources;
use crate::structure::{Atom, Bool, LaneExit, Structured};
use super::{LDS_LOOSE, MASK_ELSEWHERE, NEEDS};

/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(super) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(super) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n).map(|b| if succ[b].is_empty() { let mut v = vec![0; words]; v[b / 64] |= 1 << (b % 64); v } else { full.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        let whole_wave = st.wide.contains(&d) && !st.host_wide.contains(&d);
        if whole_wave || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue; // a whole-wave or uniform branch: every lane of the console wave agrees
        }
        // Blocks reachable from the lane branch that do not strictly post-dominate it.
        // Do not stop at `b == d`: `pdom[d]` reflexively contains `d`, so stopping there
        // would hide divergent loop latches/exits (`d -> ... -> d`) from `all_lane_blocks`.
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || (b != d && pdom[d][b / 64] >> (b % 64) & 1 == 1) {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(in crate::emit) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(in crate::emit) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// Restores the thread-local needs list after an auxiliary lowering attempt is discarded.
pub(in crate::emit) fn set_needs(blocks: Vec<usize>) {
    NEEDS.replace(blocks);
}

/// Per-lane branches inside natural loops that are not already wave-wide and have a known
/// wave-wide sense ([`Structured::wave_any`]). Keeping these host-wave-wide prevents early
/// loop exits from splitting a host wave across post-loop wave operations.
pub(in crate::emit) fn per_lane_loop_branches(p: &Program, st: &Structured) -> HashSet<usize> {
    let n = p.blocks.len().min(st.exits.len());
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in order.iter().enumerate() {
        rpo[b] = idx;
    }
    let mut in_loop = vec![false; n];
    for h in 0..n {
        if rpo[h] == usize::MAX {
            continue;
        }
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| q < n && rpo[q] != usize::MAX && rpo[q] >= rpo[h])
            .collect();
        if latches.is_empty() {
            continue;
        }
        let mut body = vec![false; n];
        body[h] = true;
        let mut stack = latches;
        while let Some(cur) = stack.pop() {
            if cur >= n || body[cur] {
                continue;
            }
            body[cur] = true;
            for &pred in &p.blocks[cur].preds {
                if pred < n && !body[pred] && rpo[pred] != usize::MAX {
                    stack.push(pred);
                }
            }
        }
        for (slot, member) in in_loop.iter_mut().zip(body) {
            *slot |= member;
        }
    }
    let mut out = HashSet::new();
    for (b, exit) in st.exits.iter().enumerate().take(n) {
        if !in_loop[b] || st.wide.contains(&b) {
            continue;
        }
        let LaneExit::Branch { when, .. } = *exit else { continue };
        if st.wave_any.get(b).copied().flatten().is_none() {
            continue;
        }
        if st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue;
        }
        out.insert(b);
    }
    out
}

pub(super) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
pub(super) fn lane_uniform(p: &Program, st: &Structured, all: &[bool], ordered_lds: bool) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut same: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            if st.guards[b][i].is_some() {
                continue; // lanes outside EXEC keep another value
            }
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords: 1 }),
                    gds: false,
                    ..
                } if ordered_lds && name == "ds_read_b32" => {
                    if inst.read(Reg::V(*reg)).is_some_and(|a| same.contains(&a)) {
                        same.extend(inst.writes.iter().map(|w| w.1));
                    }
                    continue;
                }
                _ => continue,
            };
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    // every dword of the operand the instruction reads from that register on
                    let read: Vec<Value> =
                        inst.reads.iter().filter(|r| matches!(r.0, Reg::V(x) if x >= reg)).map(|r| r.1).collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values made it
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).is_none_or(|x| !is_mask(x) || same.contains(&x))
                }
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// The paired form: scalar values each console lane has its own of in the lowering, a waterfall
/// loop's first-lane reads (the lane's own dword, `resource::Waterfall`) and what scalar code
/// and joins make of them.
pub(super) fn lane_scalars(p: &Program, res: &Resources) -> HashSet<Value> {
    let mut own: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    if own.is_empty() {
        return own;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = own.len();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) && phi.args.iter().any(|a| own.contains(a)) {
                    own.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && inst.reads.iter().any(|r| own.contains(&r.1))
                {
                    own.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if own.len() == before {
            return own;
        }
    }
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`super::super::group_sync`]).
pub(super) fn meeting_mode() -> u32 {
    if super::super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
pub(super) fn lds_meetings(p: &crate::ir::Program, st: &Structured, all: &[bool]) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    if (0..n).any(|r| reads[r] && writes[r]) && !LDS_LOOSE.get() {
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
pub(super) fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Computes natural loops closed by `LaneExit::Jump` back-edges that have a
/// dominating exiting `LaneExit::Branch` inside the loop body.
///
/// Capping such loops at the dominating exiting branch instead of branching to
/// `abort_block` (`ret void`) on the `LaneExit::Jump` latch keeps every lane on
/// the normal loop-exit path so downstream `s_barrier` and
/// `single_warp_lds_sync` group barriers do not need to be downgraded to
/// fence-only barriers.
///
/// Returns `(capped_jump_headers, loop_exit_caps)` where `loop_exit_caps` maps
/// each exiting branch block `E` to `Vec<(header_H, exit_target)>`.
pub(super) fn find_capped_jump_loops(
    p: &Program,
    st: &Structured,
    order: &[usize],
    rpo: &[usize],
    is_live: impl Fn(usize) -> bool,
) -> (HashSet<usize>, HashMap<usize, Vec<(usize, usize)>>) {
    let n = p.blocks.len().min(st.exits.len());
    let mut capped_headers = HashSet::new();
    let mut exit_caps: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    if n == 0 || order.is_empty() {
        return (capped_headers, exit_caps);
    }
    let idom = crate::ir::idoms(&p.blocks, order, rpo);
    let dominates = |a: usize, mut b: usize| -> bool {
        if a >= n || b >= n || idom[a] == usize::MAX || idom[b] == usize::MAX {
            return false;
        }
        while b != a {
            let next = idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
        true
    };
    let is_back = |from: usize, to: usize| -> bool {
        from < n && to < n && rpo[from] != usize::MAX && rpo[to] <= rpo[from]
    };

    for &h in order {
        if h >= n || !is_live(h) || idom[h] == usize::MAX {
            continue;
        }
        let all_latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| is_back(q, h))
            .collect();
        if all_latches.is_empty() {
            continue;
        }
        // Require every back-edge predecessor to be live and dominated by H
        // (reducible natural loop with no RayQuery-lifted back-edge).
        if all_latches.iter().any(|&q| !is_live(q) || !dominates(h, q)) {
            continue;
        }
        let jump_latches: Vec<usize> = all_latches
            .iter()
            .copied()
            .filter(|&q| matches!(st.exits[q], LaneExit::Jump(t) if t == h))
            .collect();
        if jump_latches.is_empty() {
            continue;
        }
        let mut body = vec![false; n];
        body[h] = true;
        let mut stack = all_latches;
        let mut reducible = true;
        while let Some(cur) = stack.pop() {
            if cur >= n || body[cur] {
                continue;
            }
            if !dominates(h, cur) {
                reducible = false;
                break;
            }
            body[cur] = true;
            for &pred in &p.blocks[cur].preds {
                if pred < n && !body[pred] && rpo[pred] != usize::MAX {
                    stack.push(pred);
                }
            }
        }
        if !reducible {
            continue;
        }
        // Choose the earliest RPO block in body(H) (typically H itself) whose
        // conditional exit dominates every Jump latch and leaves body(H) on a
        // forward edge without conflicting with an existing back-edge cap.
        let chosen = order.iter().copied().find(|&e| {
            if e >= n || !body[e] || !is_live(e) {
                return false;
            }
            if !jump_latches.iter().all(|&l| dominates(e, l)) {
                return false;
            }
            let LaneExit::Branch {
                taken, not_taken, ..
            } = st.exits[e]
            else {
                return false;
            };
            if is_back(e, taken) || is_back(e, not_taken) {
                return false;
            }
            let t_in = taken < n && body[taken];
            let f_in = not_taken < n && body[not_taken];
            t_in != f_in
        });
        if let Some(e) = chosen {
            let LaneExit::Branch {
                taken, not_taken, ..
            } = st.exits[e]
            else {
                unreachable!()
            };
            let exit_target = if taken < n && body[taken] {
                not_taken
            } else {
                taken
            };
            capped_headers.insert(h);
            exit_caps.entry(e).or_default().push((h, exit_target));
        }
    }
    (capped_headers, exit_caps)
}


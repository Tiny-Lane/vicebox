//! SM 6.6 DXR 1.1 `RayQuery` lifting for RDNA2 hardware BVH traversal loops.
//!
//! Console shaders traverse acceleration structures by issuing per-node
//! `image_bvh64_intersect_ray` or `image_bvh_intersect_ray` tests inside a
//! software stack loop and then reading instance/triangle metadata from title
//! memory via `global_load_dword*`. When an entire traversal loop, its TLAS
//! source, its live-outs, and all post-loop BVH memory accesses can be proven,
//! this module replaces the loop with native SM 6.6 `RayQuery` intrinsics
//! (`TraceRayInline` / `Proceed` / `Committed*` / `Candidate*`) bound to a
//! synthetic root SRV `RaytracingAccelerationStructure` (`t230..=t241`,
//! `space 1`). Any unproven loop or consumer fails closed cleanly to the
//! software node-test fallback in `intersect.rs`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU8, Ordering};

use super::super::bitcode::{Attr, Bin, Term, V, pred};
use super::super::shader::{SLOT_TLAS_BASE, SLOT_TLAS_MAX, flags, rq_op};
use super::{Lower, Parts, Stop, Val, unsupported};
use crate::gfx10::{Fields, Operand};
use crate::ir::{EXEC, Inst, Program, Reg, VCC, Value};
use crate::native::RootType;
use crate::resource::{Resources, Site};
use crate::structure::{Atom, Bool, Bools, LaneExit};

static HW_RT_OVERRIDE: AtomicU8 = AtomicU8::new(2);

/// Overrides `VICTORY_HW_RT` for subsequent translations in this process.
pub fn set_hw_rt(on: bool) {
    HW_RT_OVERRIDE.store(u8::from(on), Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt`], for its thread only.
    pub(in crate::emit) static TEST_HW_RT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    /// A test's choice for [`hw_rt_heap_tlas`], for its thread only.
    pub(in crate::emit) static TEST_HW_RT_HEAP_TLAS: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

thread_local! {
    /// Internal fail-closed fallback override when retrying a shader without HW RT.
    static FORCE_DISABLE_HW_RT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with HW `RayQuery` lifting disabled on the current thread.
pub(in crate::emit) fn without_hw_rt<R>(f: impl FnOnce() -> R) -> R {
    let prev = FORCE_DISABLE_HW_RT.replace(true);
    let r = f();
    FORCE_DISABLE_HW_RT.set(prev);
    r
}

/// Whether SM 6.6 `RayQuery` lifting is enabled (`VICTORY_HW_RT`, default on;
/// set `VICTORY_HW_RT=0` to force software BVH traversal).
pub fn hw_rt() -> bool {
    if FORCE_DISABLE_HW_RT.get() {
        return false;
    }
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT.get() {
        return on;
    }
    match HW_RT_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT").is_none_or(|v| v != "0"))
}

/// Whether dynamic heap-sourced TLAS lifting is allowed (`VICTORY_HW_RT_HEAP_TLAS=1`).
/// Gated off by default so dynamic heap TLAS loops fail closed to software BVH
/// until the host mirrors dynamic heap descriptors as native RTAS views.
pub fn hw_rt_heap_tlas() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_HEAP_TLAS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_HEAP_TLAS").is_some_and(|v| v == "1"))
}

const RAY_FLAG_FORCE_OPAQUE: u32 = 0x01;
const RAY_FLAG_FORCE_NON_OPAQUE: u32 = 0x02;
const RAY_FLAG_ACCEPT_FIRST_HIT: u32 = 0x04;
const RAY_FLAG_CULL_BACK: u32 = 0x10;
const RAY_FLAG_CULL_FRONT: u32 = 0x20;
const RAY_FLAG_CULL_OPAQUE: u32 = 0x40;
const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x80;

/// A ray operand: either a 32-bit constant bit-pattern or an IR value dominating
/// the lifted loop header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RayVal {
    Const(u32),
    Value(Value),
}

/// Which `RayQuery` attribute a replaced `global_load_dword*` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AttrField {
    /// Instance node `+48` (`0x30`): `InstanceID` (bits 0..23).
    InstanceId,
    /// Instance node `+52` (`0x34`): `InstanceContributionToHitGroupIndex` (bits 0..23).
    InstanceContribution,
    /// Instance node `+112` (`0x70`): `InstanceIndex`.
    InstanceIndex,
    /// Instance node `+0..+47`: `ObjectToWorld3x4(row, col)` (f32 bits).
    ObjectToWorld { row: u8, col: u8 },
    /// Instance node `+64..+111`: `WorldToObject3x4(row, col)` (f32 bits).
    WorldToObject { row: u8, col: u8 },
    /// Triangle node `+48` (`0x30`): `GeometryIndex << 8`.
    GeometryIndexShl8,
    /// Triangle node `+52/+56/+60`: `PrimitiveIndex`.
    PrimitiveIndex,
    /// Synthetic BLAS header word `[blas_base + 60]` (`0x00FF_FFFF`: unquantized, OBB index 0).
    SynthBlasHeader,
    /// Synthetic RDNA2 triangle ID word `[tri_node + 60]` (`0x0909_0909`: maps P0->0, P1->12, P2->24).
    SynthTriId,
    /// Synthetic orthonormal triangle vertex component (`comp`: 0=x, 1=y, 2=z) at byte offset
    /// `off` (`0 => (0,0,0), 12 => t1, 24 => t2`, `cross(t1, t2) = unit normal`).
    SynthTriVertexComp { off: RayVal, comp: u8 },
}

/// Which lifted query (or merged set of queries) supplies a replaced BVH load.
#[derive(Debug, Clone)]
pub(super) enum AttrSource {
    /// Single lifted query index into `Plan::queries`.
    Single(usize),
    /// Merged across multiple lifted queries; `selector` holds the winning
    /// `query_id = q_idx + 1` (or `0` on miss).
    Merged {
        selector: Value,
        queries: Vec<usize>,
    },
}

/// A replaced BVH metadata `global_load_*` instruction.
#[derive(Debug, Clone)]
pub(super) struct AttrLoad {
    pub source: AttrSource,
    pub candidate: bool,
    pub header_dominates: bool,
    pub fields: Vec<AttrField>,
}

/// Classification of a live-out SSA value defined inside a lifted BVH loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LiveOutKind {
    CommittedRayT { init: RayVal },
    CommittedBaryU { init: RayVal },
    CommittedBaryV { init: RayVal },
    CommittedFrontFace { init: RayVal },
    CommittedTriPtr { init: RayVal },
    CommittedInstPtr { init: RayVal },
    IterOverflow,
    IterCounter,
    CallbackAccum(usize),
    Passthrough(RayVal),
    /// Loop-internal scratch value only referenced downstream as a dead tied-dst
    /// operand of a guarded write whose real uses all share that same guard.
    DeadScratch,
}

/// How the end of a non-opaque candidate callback decides to commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CommitCond {
    /// Commit when `val == target` (`v_cmp_eq_u32 target, val`).
    EqConst { val: Value, target: u32 },
    /// Commit when `val != target` (`v_cmp_ne_u32 target, val`).
    NeConst { val: Value, target: u32 },
}

/// One loop-carried accumulator updated inside a candidate callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CallbackAccum {
    /// Header phi SSA value inside the BVH loop (outer header in Template A, inner header in Template B).
    pub header_phi: Value,
    /// Optional outer-loop header phi in Template B when `header_phi` is in the inner loop header.
    pub outer_phi: Option<Value>,
    /// Initial value before entering the BVH loop.
    pub init: RayVal,
    /// Value available at `cb.end_stop` (before commit-select bookkeeping).
    pub back_val: RayVal,
    /// Value entering `merge_blk` from `cb_end` (may be a commit `v_cndmask_b32` at `>= end_stop`).
    pub merge_back_val: Value,
    /// When true, `back_val` replaces `header_phi` only when `do_commit` holds.
    pub on_commit_only: bool,
}

/// Non-opaque candidate callback subgraph lowered inside `while (q.Proceed())`.
#[derive(Debug, Clone)]
pub(super) struct Callback {
    /// Entry IR block of the callback.
    pub entry: usize,
    /// Final IR block of the callback (just before the opaque/non-opaque merge).
    pub end: usize,
    /// All IR blocks belonging to the callback, in RPO order (empty for inline callbacks).
    pub blocks: Vec<usize>,
    /// Instruction index in `end` at which commit-select bookkeeping begins
    /// (instructions `>= end_stop` are replaced by `CommitNonOpaqueTriangleHit`).
    pub end_stop: usize,
    /// When `Some(commit_on_front_face)`, the callback is a branchless inline predicated
    /// non-opaque front-face `min(accums[0], cand_ray_t)` tracker (`blocks` is empty).
    pub inline_ff_min_t: Option<bool>,
    /// Candidate values seeded before `entry`.
    pub cand_ray_t: Option<Value>,
    pub cand_bary_u: Option<Value>,
    pub cand_bary_v: Option<Value>,
    pub cand_front_face: Option<Value>,
    pub cand_inst_ptr: Option<Value>,
    pub cand_tri_ptr: Option<Value>,
    /// Values inside the callback that must be seeded with the current committed state.
    pub committed_ray_t_phi: Option<Value>,
    /// Optional `(phi, init)` inside the callback tracking committed `HitKind` (`0xFE`/`0xFF` or `init` on miss).
    pub committed_front_face_phi: Option<(Value, RayVal)>,
    /// Whether the callback uses `v_readfirstlane_b32` on instance-derived data
    /// (Template B wave-uniform assumption -> wrap in `CandidateInstanceIndex` waterfall).
    pub needs_instance_waterfall: bool,
    /// Condition at `end` for `q.CommitNonOpaqueTriangleHit()`.
    pub commit_cond: CommitCond,
    /// Whether committing a candidate also terminates traversal (`q.Abort()`).
    pub abort_on_commit: bool,
    /// Loop-carried accumulators updated by callback blocks.
    pub accums: Vec<CallbackAccum>,
    /// Extra inner-scope values read by `CB_blocks` that are constant/known at `entry`
    /// (e.g. `s_and_saveexec` masks or constant copies from traversal blocks).
    pub seeded_consts: Vec<(Value, RayVal)>,
}

/// One lifted BVH traversal loop.
#[derive(Debug, Clone)]
pub(super) struct LiftedQuery {
    /// Index of this query in `Plan::queries` (`query_id = idx + 1`).
    pub id: usize,
    /// Synthetic root SRV TLAS slot (`230..=241`, `space 1`).
    pub tlas_slot: u8,
    /// Loop header IR block where `RayQuery` emission replaces the loop.
    pub header: usize,
    /// Target post-loop IR block to branch to after `RayQuery` finishes.
    pub exit_target: usize,
    /// Canonical IR predecessor block of `exit_target` whose `tail` is bound to
    /// the emitted `RayQuery` exit block (other skipped preds keep `tail = None`).
    pub canonical_exit_pred: usize,
    /// Ray origin `(x, y, z)` in world space (f32 bits).
    pub origin: [RayVal; 3],
    /// Ray direction `(x, y, z)` in world space (f32 bits).
    pub direction: [RayVal; 3],
    /// Ray `TMin` (f32 bits).
    pub t_min: RayVal,
    /// Ray `TMax` (f32 bits).
    pub t_max: RayVal,
    /// 8-bit instance inclusion mask.
    pub instance_mask: RayVal,
    /// Compile-time constant DXR ray flags for `allocateRayQuery`.
    pub const_ray_flags: u32,
    /// Optional dynamic DXR cull-flag source (bits 4..5 = `0x30`, dominating `header`).
    pub dyn_cull_flags: Option<Value>,
    /// Optional dynamic DXR opaque-flag source (bits 0..1 = `0x03`, dominating `header`).
    pub dyn_opaque_flags: Option<Value>,
    /// Optional dynamic DXR skip-opaque-flag source (bits 6..7 = `0xC0`, dominating `header`).
    pub dyn_skip_opaque_flags: Option<Value>,
    /// Optional non-opaque candidate callback subgraph.
    pub callback: Option<Callback>,
    /// All live-out IR values defined in the skipped loop blocks and their roles.
    pub live_outs: Vec<(Value, LiveOutKind)>,
    /// All IR blocks belonging to this loop + skipped exit stubs (excluding `callback.blocks`).
    pub skipped_blocks: HashSet<usize>,
}

/// Complete `RayQuery` lifting plan for a program.
#[derive(Debug, Default)]
pub(super) struct Plan {
    /// Synthetic root SRV TLAS bindings: `(tlas_slot 230..=241, table_root_slot, table_dword)`.
    pub tlas_bindings: Vec<(u8, u8, u32)>,
    /// Lifted queries in program order.
    pub queries: Vec<LiftedQuery>,
    /// Map from lifted loop header IR block to query index in `queries`.
    pub by_header: HashMap<usize, usize>,
    /// IR blocks completely skipped by `Lower::run` (all loop blocks other than `header`
    /// plus skipped Template B exit stubs; callback blocks are lowered inside `header`).
    pub skipped_blocks: HashSet<usize>,
    /// Individual instructions eliminated because their values are dead or replaced
    /// (e.g. pre-loop TLAS root loads, intermediate `BLAS_BASE_SHR8` loads at `inst+60`).
    pub eliminated_sites: HashSet<Site>,
    /// Pre-loop TLAS header loads replaced with a compile-time constant (e.g. `1` for
    /// Template B empty-TLAS check so HW `RayQuery` is never bypassed).
    pub const_replacements: HashMap<Site, u32>,
    /// BVH metadata `global_load_*` instructions replaced by `RayQuery` state intrinsics.
    pub attr_loads: HashMap<Site, AttrLoad>,
    /// Diagnostic rejection reasons (populated for testing/auditing).
    #[cfg(test)]
    pub rejections: Vec<(usize, String)>,
}

impl Plan {
    /// Returns whether instruction `(b, i)` is eliminated by this plan (excluding live callback ops).
    pub fn is_live_site(&self, b: usize, i: usize) -> bool {
        if self.eliminated_sites.contains(&(b, i))
            || self.const_replacements.contains_key(&(b, i))
            || self.attr_loads.contains_key(&(b, i))
        {
            return false;
        }
        for q in &self.queries {
            if q.skipped_blocks.contains(&b) {
                return false;
            }
            if let Some(ref cb) = q.callback {
                if b == cb.end && i >= cb.end_stop {
                    return false;
                }
            }
        }
        true
    }

    /// Returns whether `b` is the canonical exit predecessor of any lifted query.
    pub fn is_canonical_exit_pred(&self, b: usize) -> bool {
        self.queries.iter().any(|q| q.canonical_exit_pred == b)
    }

    /// Returns whether any loop was lifted.
    pub fn has_lifted_loops(&self) -> bool {
        !self.queries.is_empty()
    }
}

/// Where an SSA value is defined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Def {
    Input(Reg),
    Phi(usize, usize),
    Inst(usize, usize, Reg),
}

/// Where an SSA value is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Use {
    Phi(usize, usize, usize),
    Inst(usize, usize),
}

/// Def-use index over a program's SSA values.
struct DefUse {
    def: HashMap<Value, Def>,
    uses: HashMap<Value, Vec<Use>>,
}

impl DefUse {
    fn build(p: &Program) -> Self {
        let mut def = HashMap::new();
        let mut uses: HashMap<Value, Vec<Use>> = HashMap::new();
        for &(r, v) in &p.inputs {
            def.insert(v, Def::Input(r));
        }
        for (b, blk) in p.blocks.iter().enumerate() {
            for (pi, phi) in blk.phis.iter().enumerate() {
                def.insert(phi.value, Def::Phi(b, pi));
                for (ai, &arg) in phi.args.iter().enumerate() {
                    uses.entry(arg).or_default().push(Use::Phi(b, pi, ai));
                }
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                for &(r, w) in &inst.writes {
                    def.insert(w, Def::Inst(b, ii, r));
                }
                for &(_, r) in &inst.reads {
                    uses.entry(r).or_default().push(Use::Inst(b, ii));
                }
            }
        }
        Self { def, uses }
    }

    fn def_block(&self, v: Value) -> Option<usize> {
        match self.def.get(&v)? {
            Def::Input(_) => Some(0),
            Def::Phi(b, _) | Def::Inst(b, _, _) => Some(*b),
        }
    }
}

/// Control-flow and dominance information for a program.
struct Cfg {
    rpo: Vec<usize>,
    idom: Vec<usize>,
}

impl Cfg {
    fn build(p: &Program) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (idx, &b) in order.iter().enumerate() {
            rpo[b] = idx;
        }
        let idom = crate::ir::idoms(&p.blocks, &order, &rpo);
        Self { rpo, idom }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if a >= self.idom.len() || b >= self.idom.len() || self.rpo[b] == usize::MAX {
            return false;
        }
        loop {
            if b == a {
                return true;
            }
            let next = self.idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
    }

    /// Collects all natural loops in `p`, keyed by header block.
    fn natural_loops(&self, p: &Program) -> Vec<NatLoop> {
        let n = p.blocks.len();
        let mut loops = Vec::new();
        for h in 0..n {
            if self.rpo[h] == usize::MAX {
                continue;
            }
            let latches: Vec<usize> = p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&pred| pred < n && self.rpo[pred] != usize::MAX && self.dominates(h, pred))
                .collect();
            if latches.is_empty() {
                continue;
            }
            let mut blocks = HashSet::new();
            blocks.insert(h);
            let mut stack = latches.clone();
            while let Some(cur) = stack.pop() {
                if blocks.insert(cur) {
                    for &pred in &p.blocks[cur].preds {
                        if pred < n && self.rpo[pred] != usize::MAX && !blocks.contains(&pred) {
                            stack.push(pred);
                        }
                    }
                }
            }
            let entries: Vec<usize> = p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|pred| !blocks.contains(pred) && self.rpo[*pred] != usize::MAX)
                .collect();
            let mut exits_set = BTreeSet::new();
            for &b in &blocks {
                for succ in p.blocks[b].exit.successors() {
                    if !blocks.contains(&succ) {
                        exits_set.insert(succ);
                    }
                }
            }
            loops.push(NatLoop {
                header: h,
                latches,
                blocks,
                entries,
                exits: exits_set.into_iter().collect(),
            });
        }
        loops
    }
}

#[derive(Debug, Clone)]
struct NatLoop {
    header: usize,
    latches: Vec<usize>,
    blocks: HashSet<usize>,
    entries: Vec<usize>,
    exits: Vec<usize>,
}

/// Discovered BVH traversal loop region (Template A single-loop or Template B outer+inner).
#[derive(Debug, Clone)]
struct BvhRegion {
    outer: NatLoop,
    inner: Option<NatLoop>,
    bvh_sites: Vec<(Site, bool)>, // (site, is_bvh64)
}

/// Finds maximal direct-BVH natural loops in `p`.
///
/// An outer user loop (e.g. multi-ray loop) that does not directly own an
/// `image_bvh*` instruction is excluded; a Template B outer TLAS loop directly
/// owns the TLAS `image_bvh_intersect_ray` and encloses the inner BLAS loop.
fn find_bvh_regions(p: &Program, cfg: &Cfg) -> Vec<BvhRegion> {
    let mut bvh_sites = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            let name = inst.name();
            if name == "image_bvh64_intersect_ray" {
                bvh_sites.push(((b, i), true));
            } else if name == "image_bvh_intersect_ray" {
                bvh_sites.push(((b, i), false));
            }
        }
    }
    if bvh_sites.is_empty() {
        return Vec::new();
    }
    let loops = cfg.natural_loops(p);
    // Map each BVH site to its innermost enclosing natural loop index.
    let mut direct_owner: HashMap<usize, Vec<(Site, bool)>> = HashMap::new();
    for &(site, wide) in &bvh_sites {
        let innermost = loops
            .iter()
            .enumerate()
            .filter(|(_, lp)| lp.blocks.contains(&site.0))
            .min_by_key(|(_, lp)| lp.blocks.len())
            .map(|(idx, _)| idx);
        if let Some(idx) = innermost {
            direct_owner.entry(idx).or_default().push((site, wide));
        }
    }
    // Keep only direct-owner loops that are NOT nested inside another direct-owner loop.
    let owner_indices: Vec<usize> = direct_owner.keys().copied().collect();
    let mut regions = Vec::new();
    for &idx in &owner_indices {
        let lp = &loops[idx];
        let enclosed_by_direct = owner_indices.iter().any(|&other| {
            other != idx
                && loops[other].blocks.contains(&lp.header)
                && loops[other].blocks.len() > lp.blocks.len()
        });
        if enclosed_by_direct {
            continue;
        }
        // Check if this loop encloses any inner direct-owner loop(s) (Template B).
        let inners: Vec<usize> = owner_indices
            .iter()
            .copied()
            .filter(|&other| {
                other != idx
                    && lp.blocks.contains(&loops[other].header)
                    && loops[other].blocks.len() < lp.blocks.len()
            })
            .collect();
        let inner = if inners.len() == 1 {
            Some(loops[inners[0]].clone())
        } else {
            None
        };
        let sites: Vec<(Site, bool)> = bvh_sites
            .iter()
            .copied()
            .filter(|&((b, _), _)| lp.blocks.contains(&b))
            .collect();
        regions.push(BvhRegion {
            outer: lp.clone(),
            inner,
            bvh_sites: sites,
        });
    }
    regions.sort_by_key(|r| r.outer.header);
    regions
}

/// Resolves an operand to a constant u32 if it is an inline constant or literal.
fn operand_const(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) => match c {
            128..=192 => Some(u32::from(c - 128)),
            193..=208 => Some((-(c as i32 - 192)) as u32),
            240 => Some(0.5f32.to_bits()),
            241 => Some((-0.5f32).to_bits()),
            242 => Some(1.0f32.to_bits()),
            243 => Some((-1.0f32).to_bits()),
            244 => Some(2.0f32.to_bits()),
            245 => Some((-2.0f32).to_bits()),
            246 => Some(4.0f32.to_bits()),
            247 => Some((-4.0f32).to_bits()),
            248 => Some((1.0f32 / std::f32::consts::TAU).to_bits()),
            _ => None,
        },
        Operand::Literal(k) => Some(k),
        _ => None,
    }
}

/// Traces backward from `v` through simple moves/bitops/shifts/phis to find any
/// `s_load_dwordx4` / `global_load_dwordx4` descriptor load site whose address is
/// tracked in `res.scalar` as a `RootType::Table` (or `ResourceHeap`) entry.
fn trace_tlas_table_loads(
    p: &Program,
    du: &DefUse,
    res: &Resources,
    layout: &[crate::native::RootParam],
    seeds: &[Value],
) -> Vec<(Site, bool, u8, u32, bool)> {
    let scalar_map: HashMap<Site, crate::resource::Address> = res.scalar.iter().copied().collect();
    let mut visited = HashSet::new();
    let mut work: Vec<Value> = seeds.to_vec();
    let mut found = BTreeSet::new();
    while let Some(v) = work.pop() {
        if !visited.insert(v) {
            continue;
        }
        match du.def.get(&v) {
            Some(&Def::Phi(b, pi)) => {
                for &arg in &p.blocks[b].phis[pi].args {
                    work.push(arg);
                }
            }
            Some(&Def::Inst(b, ii, _)) => {
                let inst = &p.blocks[b].insts[ii];
                let name = inst.name();
                if matches!(inst.fields, Fields::Smem { .. } | Fields::Flat { .. }) {
                    if let Some(&addr) = scalar_map.get(&(b, ii)) {
                        if let Some(rp) = layout.get(addr.param) {
                            if matches!(rp.root, RootType::Table | RootType::ResourceHeap)
                                && addr.offset % 32 == 0
                            {
                                found.insert((
                                    (b, ii),
                                    rp.root == RootType::Table,
                                    rp.slot,
                                    (addr.offset / 32) * 8,
                                    addr.dynamic.is_some(),
                                ));
                                continue;
                            }
                        }
                    }
                    // Could be loading TLAS header or BLAS ptr from TLAS address; keep tracing its address reads!
                    for &(r, rv) in &inst.reads {
                        if !matches!(r, Reg::S(126 | 127) | Reg::Scc) {
                            work.push(rv);
                        }
                    }
                    continue;
                }
                if matches!(
                    name,
                    "s_mov_b32"
                        | "s_mov_b64"
                        | "v_mov_b32"
                        | "v_readfirstlane_b32"
                        | "v_readlane_b32"
                        | "v_cndmask_b32"
                        | "s_cselect_b32"
                        | "s_and_b32"
                        | "s_or_b32"
                        | "s_lshr_b64"
                        | "s_lshl_b64"
                        | "v_lshlrev_b64"
                        | "v_lshrrev_b64"
                        | "v_add_co_u32"
                        | "v_add_co_ci_u32"
                        | "s_add_u32"
                        | "s_addc_u32"
                ) {
                    // Only trace actual source operands (ignore tied-dst reads on VALU).
                    let src_regs: Vec<Reg> = match &inst.fields {
                        Fields::Sop { src, .. } => src
                            .iter()
                            .flat_map(|op| match *op {
                                Operand::Scalar { code, dwords } if code <= 105 => {
                                    (0..dwords).map(|k| Reg::S(code + k)).collect::<Vec<_>>()
                                }
                                _ => Vec::new(),
                            })
                            .collect(),
                        Fields::Valu(vf) => vf
                            .src
                            .iter()
                            .take(if name == "v_cndmask_b32" { 2 } else { vf.src.len() })
                            .flat_map(|op| match *op {
                                Operand::Scalar { code, dwords } if code <= 105 => {
                                    (0..dwords).map(|k| Reg::S(code + k)).collect::<Vec<_>>()
                                }
                                Operand::Vector { reg, dwords } => {
                                    (0..dwords).map(|k| Reg::V(reg + k)).collect::<Vec<_>>()
                                }
                                _ => Vec::new(),
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    for r in src_regs {
                        if let Some(rv) = inst.read(r) {
                            work.push(rv);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    found.into_iter().collect()
}

/// Returns the real source registers read by `inst` (excluding EXEC, SCC, and
/// tied-dst VGPR reads used only for predicated merging).
fn real_src_reads(p: &Program, inst: &crate::ir::Inst) -> Vec<Value> {
    let regs = crate::ir::operand_reads(p, inst);
    let mut out = Vec::new();
    for r in regs {
        if matches!(r, Reg::S(126 | 127)) {
            continue;
        }
        if let Some(v) = inst.read(r) {
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    out
}

/// Lane predicate conditions that hold on CFG edge `pred -> succ`.
fn edge_conditions(
    st: &crate::structure::Structured,
    pred: usize,
    succ: usize,
) -> Vec<(crate::structure::Bool, bool)> {
    let mut conds = Vec::with_capacity(2);
    if st.reach[pred] != crate::structure::Bool::TRUE {
        conds.push((st.reach[pred], true));
    }
    if let crate::structure::LaneExit::Branch {
        when,
        taken,
        not_taken,
    } = st.exits[pred]
    {
        if taken != not_taken {
            let is_wide = st.wide.contains(&pred);
            let wave_any = st.wave_any.get(pred).copied().flatten();
            if succ == taken {
                if !is_wide || wave_any.is_none() || wave_any == Some(false) {
                    conds.push((when, true));
                }
            } else if succ == not_taken {
                if !is_wide || wave_any.is_none() || wave_any == Some(true) {
                    conds.push((when, false));
                }
            }
        }
    }
    conds
}

/// Precomputed loop membership per block (each entry lists indices of natural loops containing `b`),
/// plus lazy per-`Bool` support/loop caches so BDD support is traversed at most once per `Bool`.
struct LoopIndex {
    block_loops: Vec<Vec<u16>>,
    support_cache: RefCell<HashMap<Bool, Vec<Atom>>>,
    bool_loops_cache: RefCell<HashMap<Bool, Option<Vec<u16>>>>,
}

impl LoopIndex {
    fn build(num_blocks: usize, loops: &[NatLoop]) -> Self {
        let mut block_loops = vec![Vec::new(); num_blocks];
        for (li, lp) in loops.iter().enumerate() {
            if let Ok(idx) = u16::try_from(li) {
                for &b in &lp.blocks {
                    if b < num_blocks {
                        block_loops[b].push(idx);
                    }
                }
            }
        }
        Self {
            block_loops,
            support_cache: RefCell::new(HashMap::new()),
            bool_loops_cache: RefCell::new(HashMap::new()),
        }
    }

    fn bool_support(&self, st: &crate::structure::Structured, bv: Bool) -> Vec<Atom> {
        let mut cache = self.support_cache.borrow_mut();
        cache.entry(bv).or_insert_with(|| st.bools.support(bv)).clone()
    }

    /// Returns `Some(loops)` listing all natural loops defining any atom of `bv`, or `None` if
    /// an atom has no `def_block` (e.g. an input or untracked value).
    fn bool_immutable_at(&self, st: &crate::structure::Structured, du: &DefUse, bv: Bool, target_blk: usize) -> bool {
        let target_loops = &self.block_loops[target_blk];
        if target_loops.is_empty() || bv == Bool::TRUE || bv == Bool::FALSE {
            return true;
        }
        let mut bl_cache = self.bool_loops_cache.borrow_mut();
        let entry = bl_cache.entry(bv).or_insert_with(|| {
            let atoms = self.bool_support(st, bv);
            let mut lps: Vec<u16> = Vec::new();
            for atom in atoms {
                let v = match atom {
                    Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => v,
                    Atom::Constant(_) => continue,
                };
                let db = du.def_block(v)?;
                for &l in &self.block_loops[db] {
                    if !lps.contains(&l) {
                        lps.push(l);
                    }
                }
            }
            Some(lps)
        });
        match entry {
            Some(lps) => !target_loops.iter().any(|l| lps.contains(l)),
            None => false,
        }
    }
}

/// Returns true iff no atom appearing in `conds` is defined inside a natural loop that also
/// contains `target_blk` (guaranteeing those SSA atoms cannot change value on any path after
/// `target_blk` within the same enclosing loop iteration).
fn conds_immutable_at(
    st: &crate::structure::Structured,
    du: &DefUse,
    loop_idx: &LoopIndex,
    target_blk: usize,
    conds: &[(crate::structure::Bool, bool)],
) -> bool {
    if loop_idx.block_loops[target_blk].is_empty() {
        return true;
    }
    for &(bv, _) in conds {
        if !loop_idx.bool_immutable_at(st, du, bv, target_blk) {
            return false;
        }
    }
    true
}

/// Returns true iff every non-constant SSA atom of `bv` is defined at or before `src_blk`
/// in RPO (`rpo[db] <= rpo[src_blk] <= rpo[dst_blk]`) and cannot be re-executed by re-entering
/// a loop containing `db` between `src_blk` and `dst_blk`. Sound for forward-only paths
/// (where every back-edge resets `DemandCtx` to `TOP`), including atoms defined in completed
/// earlier inner loops or non-dominating predecessor branches.
fn bool_valid_forward(
    st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    loop_idx: &LoopIndex,
    bv: crate::structure::Bool,
    src_blk: usize,
    dst_blk: usize,
) -> bool {
    if bv == crate::structure::Bool::TRUE || bv == crate::structure::Bool::FALSE {
        return true;
    }
    if cfg.rpo[src_blk] > cfg.rpo[dst_blk] {
        return false;
    }
    loop_idx.bool_support(st, bv).into_iter().all(|atom| {
        let av = match atom {
            crate::structure::Atom::Lane(v)
            | crate::structure::Atom::Uniform(v)
            | crate::structure::Atom::Phi(v)
            | crate::structure::Atom::Quad(v)
            | crate::structure::Atom::Opaque(v) => v,
            crate::structure::Atom::Constant(_) => return true,
        };
        match du.def.get(&av).copied() {
            Some(Def::Input(_)) => true,
            Some(Def::Phi(db, _) | Def::Inst(db, _, _)) => {
                cfg.rpo[db] <= cfg.rpo[src_blk]
                    && loop_idx.block_loops[db].iter().all(|l| {
                        !loop_idx.block_loops[dst_blk].contains(l)
                            || loop_idx.block_loops[src_blk].contains(l)
                    })
            }
            None => false,
        }
    })
}

/// Demand context for backward BDD-precise liveness in `live_outs_of_region`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DemandCtx {
    blk: usize,
    reach: crate::structure::Bool,
    guard: Option<crate::structure::Bool>,
    negs: [Option<crate::structure::Bool>; 12],
}

impl DemandCtx {
    const TOP: Self = Self {
        blk: usize::MAX,
        reach: crate::structure::Bool::TRUE,
        guard: None,
        negs: [None; 12],
    };

    fn at(
        blk: usize,
        reach: crate::structure::Bool,
        guard: Option<crate::structure::Bool>,
    ) -> Self {
        Self {
            blk,
            reach,
            guard,
            negs: [None; 12],
        }
    }

    fn with_neg(mut self, ng: crate::structure::Bool) -> Self {
        let mut len = 0;
        while len < self.negs.len() && self.negs[len].is_some() {
            if self.negs[len] == Some(ng) {
                return self;
            }
            len += 1;
        }
        if len < self.negs.len() {
            self.negs[len] = Some(ng);
            self.negs[..=len].sort_unstable();
        } else if let Some(last) = self.negs[self.negs.len() - 1]
            && ng < last
        {
            let last_idx = self.negs.len() - 1;
            self.negs[last_idx] = Some(ng);
            self.negs.sort_unstable();
        }
        self
    }

    /// Fast bounded BDD feasibility check for `self /\ extra`:
    /// runs ONE `meet_fast_with_negs` call (`budget = 2048`, O(1) on `B && !B`,
    /// `len <= 1`, and repeated top-level queries across all VGPR PHIs in a block),
    /// falling back to `base` / single-neg checks ONLY when full conjunction exhausts budget.
    fn meet_with(
        &self,
        bools: &crate::structure::Bools,
        extra: &[(crate::structure::Bool, bool)],
        meets: &mut crate::structure::FastMeets,
    ) -> bool {
        let mut base = Vec::with_capacity(extra.len() + 2);
        base.extend_from_slice(extra);
        if self.reach != crate::structure::Bool::TRUE {
            base.push((self.reach, true));
        }
        if let Some(g) = self.guard {
            base.push((g, true));
        }
        let mut negs_buf = [crate::structure::Bool::FALSE; 12];
        let mut neg_len = 0usize;
        for ng in self.negs.into_iter().flatten() {
            negs_buf[neg_len] = ng;
            neg_len += 1;
        }
        bools.meet_fast_with_negs(&base, &negs_buf[..neg_len], 2048, meets)
    }

    /// Returns true iff `self` is a mathematical superset of `other` (every lane in
    /// `other` is also in `self`, preventing exponential `2^k` `negs`-subset blowup).
    fn subsumes(&self, other: &Self) -> bool {
        if *self == Self::TOP {
            return true;
        }
        self.blk == other.blk
            && (self.reach == crate::structure::Bool::TRUE || self.reach == other.reach)
            && (self.guard.is_none() || self.guard == other.guard)
            && self
                .negs
                .iter()
                .flatten()
                .all(|n| other.negs.iter().flatten().any(|o| o == n))
    }
}

/// Returns valid header-active lane masks (`hc`) for `region` whose SSA atoms are
/// defined outside `region` at or before `header` in RPO (immutable throughout `region`).
fn region_header_active_masks(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region: &HashSet<usize>,
) -> Vec<crate::structure::Bool> {
    let mut header_active: Vec<crate::structure::Bool> = Vec::with_capacity(3);
    if st.reach[header] != crate::structure::Bool::TRUE {
        header_active.push(st.reach[header]);
    }
    if let Some(exec_phi) = p.blocks[header]
        .phis
        .iter()
        .find(|ph| matches!(ph.reg, Reg::S(c) if c == EXEC || c == EXEC + 1))
        && let Some(epos) = p.blocks[header].preds.iter().position(|&pr| pr == entry_pred)
    {
        if let Some(&entry_mask) = st.masks.get(&exec_phi.args[epos])
            && entry_mask != crate::structure::Bool::TRUE
            && entry_mask != crate::structure::Bool::FALSE
            && !header_active.contains(&entry_mask)
        {
            header_active.push(entry_mask);
        }
        if let Some(mask_args) = st.phi_masks.get(&exec_phi.value) {
            let em = mask_args[epos];
            if em != crate::structure::Bool::TRUE && !header_active.contains(&em) {
                header_active.push(em);
            }
        }
    }
    header_active.retain(|&hc| {
        st.bools.support(hc).into_iter().all(|atom| {
            let av = match atom {
                crate::structure::Atom::Lane(v)
                | crate::structure::Atom::Uniform(v)
                | crate::structure::Atom::Phi(v)
                | crate::structure::Atom::Quad(v)
                | crate::structure::Atom::Opaque(v) => v,
                crate::structure::Atom::Constant(_) => return true,
            };
            match du.def.get(&av).copied() {
                Some(Def::Input(_)) => true,
                Some(Def::Phi(db, _) | Def::Inst(db, _, _)) => {
                    !region.contains(&db) && cfg.rpo[db] <= cfg.rpo[header]
                }
                None => false,
            }
        })
    });
    header_active
}

/// Proves via greatest-fixpoint induction over lane-mask `Atom::Phi`s inside `region`
/// that NO instruction inside `region` can ever write `reg` on any inactive (`!hc`) lane.
#[allow(clippy::too_many_arguments)]
fn region_reg_untouched_when_inactive(
    p: &Program,
    st: &crate::structure::Structured,
    meets: &mut crate::structure::FastMeets,
    region: &HashSet<usize>,
    hc: crate::structure::Bool,
    reg: Reg,
    proven_sub_hc_cache: &mut HashMap<
        crate::structure::Bool,
        HashMap<Value, crate::structure::Bool>,
    >,
    reg_untouched_cache: &mut HashMap<(crate::structure::Bool, Reg), bool>,
) -> bool {
    *reg_untouched_cache.entry((hc, reg)).or_insert_with(|| {
        let proven_sub_hc = proven_sub_hc_cache.entry(hc).or_insert_with(|| {
            // Greatest fixpoint over lane-mask `Atom::Phi`s inside `region`:
            // keep every phi whose incoming edges `(q -> rb)` satisfy
            // `(!hc && /\_{p in cand} !p_b && edge(q -> rb) && phi_mask) == UNSAT`.
            // By strong induction on dynamic steps inside `region`, `!hc => !ep_b`
            // holds for every surviving phi, while EXEC widenings (`s_mov exec, -1`)
            // or exit-merge EXEC restores fail closed and are removed.
            let mut cand_phis: Vec<(usize, Value, crate::structure::Bool)> = Vec::new();
            for &rb in region {
                for phi in &p.blocks[rb].phis {
                    if st.phi_masks.contains_key(&phi.value)
                        && let Some(&ep_b) = st.masks.get(&phi.value)
                        && ep_b != crate::structure::Bool::TRUE
                        && ep_b != crate::structure::Bool::FALSE
                    {
                        cand_phis.push((rb, phi.value, ep_b));
                    }
                }
            }
            loop {
                let cand_map: HashMap<Value, crate::structure::Bool> =
                    cand_phis.iter().map(|&(_, pv, pb)| (pv, pb)).collect();
                let prev_len = cand_phis.len();
                cand_phis.retain(|&(rb, pv, _)| {
                    let Some(edge_masks) = st.phi_masks.get(&pv) else {
                        return false;
                    };
                    let preds = &p.blocks[rb].preds;
                    if edge_masks.len() != preds.len() {
                        return false;
                    }
                    preds.iter().enumerate().all(|(pi, &q)| {
                        let em = edge_masks[pi];
                        let mut terms = edge_conditions(st, q, rb);
                        if em != crate::structure::Bool::TRUE {
                            terms.push((em, true));
                        }
                        let mut extra_negs: Vec<crate::structure::Bool> = Vec::new();
                        for &(tb, _) in &terms {
                            for atom in st.bools.support(tb) {
                                if let crate::structure::Atom::Phi(av) = atom
                                    && let Some(&pb) = cand_map.get(&av)
                                    && !extra_negs.contains(&pb)
                                {
                                    extra_negs.push(pb);
                                }
                            }
                        }
                        terms.push((hc, false));
                        for pb in extra_negs {
                            terms.push((pb, false));
                        }
                        !st.bools.meet_fast(&terms, 4096, meets)
                    })
                });
                if cand_phis.len() == prev_len {
                    break;
                }
            }
            cand_phis.into_iter().map(|(_, pv, pb)| (pv, pb)).collect()
        });
        for &rb in region {
            for (ii, inst) in p.blocks[rb].insts.iter().enumerate() {
                if !inst.writes.iter().any(|&(wr, _)| wr == reg) {
                    continue;
                }
                let mut terms = Vec::with_capacity(6);
                if st.reach[rb] != crate::structure::Bool::TRUE {
                    terms.push((st.reach[rb], true));
                }
                if let Some(gd) = st.guards[rb][ii] {
                    terms.push((gd, true));
                }
                let mut extra_negs: Vec<crate::structure::Bool> = Vec::new();
                for &(tb, _) in &terms {
                    for atom in st.bools.support(tb) {
                        if let crate::structure::Atom::Phi(av) = atom
                            && let Some(&pb) = proven_sub_hc.get(&av)
                            && !extra_negs.contains(&pb)
                        {
                            extra_negs.push(pb);
                        }
                    }
                }
                terms.push((hc, false));
                for pb in extra_negs {
                    terms.push((pb, false));
                }
                if st.bools.meet_fast(&terms, 4096, meets) {
                    return false;
                }
            }
        }
        true
    })
}

/// Computes SSA values defined in `region` that are genuinely needed outside
/// `region` (reaching a side-effecting instruction, branch condition, or
/// non-tied-dst operand outside `region`, OR explicitly listed in `extra_roots`).
///
/// Uses a forward cone-of-influence filter from `region` plus demand-context-sensitive
/// BDD feasibility (`st.bools.meet_fast`) to prove when a guarded VGPR write's `old`
/// value is mathematically unobservable and when an incoming phi edge is infeasible
/// for every lane that actually consumes the phi.
#[allow(clippy::too_many_arguments)]
fn live_outs_of_region(
    p: &Program,
    st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    phi_mask_users: &HashMap<Value, Vec<Value>>,
    meets: &mut crate::structure::FastMeets,
    header: usize,
    entry_pred: usize,
    region: &HashSet<usize>,
    other_ignored: &HashSet<usize>,
    extra_roots: &[(Value, DemandCtx)],
) -> (
    Vec<(Value, Reg)>,
    Vec<(Value, Reg)>,
    HashSet<Value>,
    HashMap<Value, Vec<DemandCtx>>,
) {
    // Forward cone of influence from all SSA values defined in `region`.
    // Any value outside `cone` has zero directed def-use or phi-mask path back to `region`,
    // so skipping it in backward propagation is 100% exact and avoids O(|IR|) blowup on
    // multi-thousand-block shaders with dozens of BVH loops.
    let mut cone: HashSet<Value> = HashSet::new();
    let mut cwork: Vec<Value> = Vec::new();
    for &b in region {
        for phi in &p.blocks[b].phis {
            if cone.insert(phi.value) {
                cwork.push(phi.value);
            }
        }
        for inst in &p.blocks[b].insts {
            for &(_, w) in &inst.writes {
                if cone.insert(w) {
                    cwork.push(w);
                }
            }
        }
    }
    while let Some(v) = cwork.pop() {
        for u in du.uses.get(&v).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, _) => {
                    if !region.contains(&pb) && !other_ignored.contains(&pb) {
                        let pv = p.blocks[pb].phis[pi].value;
                        if cone.insert(pv) {
                            cwork.push(pv);
                        }
                    }
                }
                Use::Inst(ub, ui) => {
                    if !region.contains(&ub) && !other_ignored.contains(&ub) {
                        for &(_, w) in &p.blocks[ub].insts[ui].writes {
                            if cone.insert(w) {
                                cwork.push(w);
                            }
                        }
                    }
                }
            }
        }
        if let Some(pms) = phi_mask_users.get(&v) {
            for &pm in pms {
                if cone.insert(pm) {
                    cwork.push(pm);
                }
            }
        }
    }

    const MAX_CTX_PER_VAL: usize = 32;
    let mut real_live: HashSet<Value> = HashSet::new();
    let mut seen_ctx: HashMap<Value, Vec<DemandCtx>> = HashMap::new();
    let mut work: Vec<(Value, DemandCtx)> = Vec::new();

    let push = |v: Value,
                ctx: DemandCtx,
                cone: &HashSet<Value>,
                real_live: &mut HashSet<Value>,
                seen_ctx: &mut HashMap<Value, Vec<DemandCtx>>,
                work: &mut Vec<(Value, DemandCtx)>| {
        if !cone.contains(&v) {
            return;
        }
        real_live.insert(v);
        let entry = seen_ctx.entry(v).or_default();
        if entry.iter().any(|e| e.subsumes(&ctx)) {
            return;
        }
        entry.retain(|e| !ctx.subsumes(e));
        if entry.len() >= MAX_CTX_PER_VAL {
            entry.clear();
            entry.push(DemandCtx::TOP);
            work.push((v, DemandCtx::TOP));
        } else {
            entry.push(ctx);
            work.push((v, ctx));
        }
    };

    for &(r, r_ctx) in extra_roots {
        push(r, r_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
    }
    let is_effect = |inst: &crate::ir::Inst| {
        let n = inst.name();
        matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !n.starts_with("global_load_")
            || n.contains("store")
            || n.contains("atomic")
            || n == "s_barrier"
            || (matches!(inst.fields, Fields::Ds { .. })
                && !(n.starts_with("ds_read") || n.starts_with("ds_swizzle") || n.contains("permute")))
            || n.starts_with("image_bvh")
            || n.starts_with("v_cmpx_")
            || n.starts_with("s_cbranch_")
    };
    let push_bool = |bv: crate::structure::Bool,
                     ctx: DemandCtx,
                     cone: &HashSet<Value>,
                     real_live: &mut HashSet<Value>,
                     seen_ctx: &mut HashMap<Value, Vec<DemandCtx>>,
                     work: &mut Vec<(Value, DemandCtx)>| {
        for atom in st.bools.support(bv) {
            match atom {
                crate::structure::Atom::Lane(v)
                | crate::structure::Atom::Uniform(v)
                | crate::structure::Atom::Phi(v)
                | crate::structure::Atom::Quad(v)
                | crate::structure::Atom::Opaque(v) => {
                    push(v, ctx, cone, real_live, seen_ctx, work);
                }
                crate::structure::Atom::Constant(_) => {}
            }
        }
    };

    for (b, blk) in p.blocks.iter().enumerate() {
        if region.contains(&b) || other_ignored.contains(&b) {
            continue;
        }
        let b_ctx = DemandCtx::at(b, st.reach[b], None);
        if let crate::structure::LaneExit::Branch { when, .. } = st.exits[b] {
            push_bool(when, b_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            if is_effect(inst) {
                let i_ctx = DemandCtx::at(b, st.reach[b], st.guards[b][ii]);
                for v in real_src_reads(p, inst) {
                    push(v, i_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                }
            }
        }
        for g in &st.guards[b] {
            if let Some(bv) = *g {
                push_bool(bv, b_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
            }
        }
    }

    const MAX_WORK_POPS: usize = 131_072;
    const MAX_REGION_SPLITS: usize = 1 << 21;
    let start_splits = meets.total_splits();
    let mut work_pops: usize = 0;
    let mut tied_seeds: Vec<Value> = Vec::new();
    while let Some((v, ctx)) = work.pop() {
        work_pops += 1;
        if work_pops > MAX_WORK_POPS || meets.total_splits().saturating_sub(start_splits) > MAX_REGION_SPLITS {
            for &cv in &cone {
                real_live.insert(cv);
                seen_ctx.insert(cv, vec![DemandCtx::TOP]);
            }
            work.clear();
            break;
        }
        if let Some(args) = st.phi_masks.get(&v) {
            if let Some(Def::Phi(b, _)) = du.def.get(&v).copied() {
                if !region.contains(&b) && !other_ignored.contains(&b) {
                    let b_ctx = DemandCtx::at(b, st.reach[b], None);
                    for &arg in args {
                        push_bool(arg, b_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                    }
                }
            }
        }
        let Some(d) = du.def.get(&v).copied() else {
            continue;
        };
        match d {
            Def::Input(_) => {}
            Def::Phi(b, pi) => {
                if region.contains(&b) || other_ignored.contains(&b) {
                    continue;
                }
                let blk = &p.blocks[b];
                let dom_ctx = ctx.blk != usize::MAX && cfg.dominates(b, ctx.blk);
                for (pred_idx, &arg) in blk.phis[pi].args.iter().enumerate() {
                    if !cone.contains(&arg) {
                        continue;
                    }
                    let pred = blk.preds[pred_idx];
                    let is_forward = cfg.rpo[pred] < cfg.rpo[b];
                    let pred_widened_in_emit = st.reach[pred] != crate::structure::Bool::TRUE
                        && (emit_st.reach[pred] == crate::structure::Bool::TRUE
                            || emit_st.guards[pred]
                                .iter()
                                .enumerate()
                                .any(|(gi, g)| g.is_some() && st.guards[pred][gi].is_none()));
                    let make_widened_ctx = |c: DemandCtx, pr: crate::structure::Bool| -> DemandCtx {
                        if pr != crate::structure::Bool::TRUE
                            && bool_valid_forward(st, cfg, du, loop_idx, pr, pred, c.blk)
                        {
                            c.with_neg(pr)
                        } else if pr != crate::structure::Bool::TRUE
                            && bool_valid_forward(st, cfg, du, loop_idx, pr, pred, pred)
                        {
                            DemandCtx::at(pred, crate::structure::Bool::TRUE, None).with_neg(pr)
                        } else {
                            c
                        }
                    };
                    // On `s_cbranch_execz` `taken` (`waveAllTrue(!em)`) and `s_cbranch_execnz`
                    // `not_taken` (`!waveAnyTrue(em)`), EVERY lane in the wave (active + inactive,
                    // even when `src` is in `emit_st.wide`) satisfies `!em` on `src -> dst`.
                    let exec_neg_on_edge = |src: usize, dst: usize| -> Option<(usize, crate::structure::Bool)> {
                        let crate::structure::LaneExit::Branch {
                            taken, not_taken, ..
                        } = st.exits[src]
                        else {
                            return None;
                        };
                        if taken == not_taken {
                            return None;
                        }
                        let last_inst = p.blocks[src].insts.last()?;
                        if !matches!(
                            (last_inst.name(), dst == taken, dst == not_taken),
                            ("s_cbranch_execz", true, _) | ("s_cbranch_execnz", _, true)
                        ) {
                            return None;
                        }
                        let em = last_inst
                            .read(Reg::S(EXEC))
                            .and_then(|ev| st.masks.get(&ev).copied())
                            .filter(|&m| {
                                m != crate::structure::Bool::TRUE
                                    && m != crate::structure::Bool::FALSE
                            })?;
                        Some((src, em))
                    };
                    let exec_branch_neg: Option<(usize, crate::structure::Bool)> = if is_forward {
                        exec_neg_on_edge(pred, b).or_else(|| {
                            if p.blocks[pred].preds.len() == 1 {
                                let q = p.blocks[pred].preds[0];
                                if cfg.rpo[q] < cfg.rpo[pred]
                                    && !region.contains(&q)
                                    && !other_ignored.contains(&q)
                                    && loop_idx.block_loops[q] == loop_idx.block_loops[pred]
                                {
                                    return exec_neg_on_edge(q, pred);
                                }
                            }
                            None
                        })
                    } else {
                        None
                    };
                    // Prune immediately whenever the universal wave-wide zero-EXEC edge
                    // (`!em` for 100% of lanes) contradicts `ctx`.
                    if let Some((esrc, em)) = exec_branch_neg
                        && ctx.blk != usize::MAX
                        && bool_valid_forward(st, cfg, du, loop_idx, em, esrc, ctx.blk)
                        && !ctx.meet_with(&st.bools, &[(em, false)], meets)
                    {
                        tied_seeds.push(arg);
                        continue;
                    }
                    // Exact RDNA2 `if/else` flip handling for `pred -> merge` MUST run before
                    // `pred_widened_in_emit` pushes `arg` (`pred`'s PHI) onto `work` and
                    // bypasses it. Because `pred` executes `s_andn2 exec, saved_exec, exec`
                    // followed by `s_cbranch_execz merge`, ZERO lanes active at `if_pred`
                    // (`pr_if == true`) can ever traverse `if_pred -> pred -> merge` (even
                    // when `pred` is wide): only `!pr_if` lanes can when `if_pred` is widened.
                    if is_forward
                        && let Some((if_pred, then_pred, merge)) = else_flip_info(p, pred)
                        && merge == b
                        && let Some(Def::Phi(epb, epi)) = du.def.get(&arg).copied()
                        && epb == pred
                    {
                        let pblk = &p.blocks[pred];
                        let then_widened = st.reach[then_pred] != crate::structure::Bool::TRUE
                            && (emit_st.reach[then_pred] == crate::structure::Bool::TRUE
                                || emit_st.guards[then_pred]
                                    .iter()
                                    .enumerate()
                                    .any(|(gi, g)| g.is_some() && st.guards[then_pred][gi].is_none()));
                        let then_contra = ctx.blk != usize::MAX
                            && cfg.rpo[then_pred] <= cfg.rpo[ctx.blk]
                            && st.reach[then_pred] != crate::structure::Bool::TRUE
                            && bool_valid_forward(
                                st,
                                cfg,
                                du,
                                loop_idx,
                                st.reach[then_pred],
                                then_pred,
                                ctx.blk,
                            )
                            && !ctx.meet_with(&st.bools, &[(st.reach[then_pred], true)], meets);
                        let then_pruned = !then_widened && then_contra;
                        let mut then_ctx = if ctx.blk != usize::MAX
                            && cfg.rpo[then_pred] <= cfg.rpo[ctx.blk]
                            && (then_widened
                                || ctx.reach != crate::structure::Bool::TRUE
                                || ctx.guard.is_some()
                                || ctx.negs[0].is_some())
                        {
                            if then_widened && then_contra {
                                ctx.with_neg(st.reach[then_pred])
                            } else if !then_widened
                                && ctx.guard.is_none()
                                && st.reach[then_pred] != crate::structure::Bool::TRUE
                                && bool_valid_forward(
                                    st,
                                    cfg,
                                    du,
                                    loop_idx,
                                    st.reach[then_pred],
                                    then_pred,
                                    ctx.blk,
                                )
                            {
                                DemandCtx {
                                    guard: Some(st.reach[then_pred]),
                                    ..ctx
                                }
                            } else {
                                ctx
                            }
                        } else if then_widened {
                            DemandCtx::at(then_pred, crate::structure::Bool::TRUE, None)
                        } else {
                            DemandCtx::at(then_pred, st.reach[then_pred], None)
                        };
                        if let Some((esrc, em)) = exec_branch_neg
                            && then_ctx.blk != usize::MAX
                            && bool_valid_forward(st, cfg, du, loop_idx, em, esrc, then_ctx.blk)
                        {
                            then_ctx = then_ctx.with_neg(em);
                        }
                        let if_widened = st.reach[if_pred] != crate::structure::Bool::TRUE
                            && (emit_st.reach[if_pred] == crate::structure::Bool::TRUE
                                || emit_st.guards[if_pred]
                                    .iter()
                                    .enumerate()
                                    .any(|(gi, g)| g.is_some() && st.guards[if_pred][gi].is_none()));
                        let pr_if = p.blocks[if_pred]
                            .insts
                            .iter()
                            .rev()
                            .find(|i| {
                                matches!(
                                    i.name(),
                                    "s_and_saveexec_b32"
                                        | "s_and_saveexec_b64"
                                        | "s_or_saveexec_b32"
                                        | "s_or_saveexec_b64"
                                )
                            })
                            .and_then(|i| i.read(Reg::S(EXEC)))
                            .and_then(|ev| st.masks.get(&ev).copied())
                            .filter(|&m| {
                                m != crate::structure::Bool::TRUE
                                    && m != crate::structure::Bool::FALSE
                            })
                            .unwrap_or(st.reach[if_pred]);
                        let if_pruned = !if_widened
                            || (pr_if != crate::structure::Bool::TRUE
                                && ctx.blk != usize::MAX
                                && bool_valid_forward(
                                    st, cfg, du, loop_idx, pr_if, if_pred, ctx.blk,
                                )
                                && !ctx.meet_with(&st.bools, &[(pr_if, false)], meets));
                        let if_ctx = if pr_if != crate::structure::Bool::TRUE
                            && ctx.blk != usize::MAX
                            && bool_valid_forward(st, cfg, du, loop_idx, pr_if, if_pred, ctx.blk)
                        {
                            ctx.with_neg(pr_if)
                        } else if pr_if != crate::structure::Bool::TRUE
                            && bool_valid_forward(st, cfg, du, loop_idx, pr_if, if_pred, if_pred)
                        {
                            DemandCtx::at(if_pred, crate::structure::Bool::TRUE, None)
                                .with_neg(pr_if)
                        } else {
                            ctx
                        };
                        for (ep_idx, &earg) in pblk.phis[epi].args.iter().enumerate() {
                            if pblk.preds[ep_idx] == then_pred {
                                if then_pruned {
                                    tied_seeds.push(earg);
                                } else {
                                    push(
                                        earg,
                                        then_ctx,
                                        &cone,
                                        &mut real_live,
                                        &mut seen_ctx,
                                        &mut work,
                                    );
                                }
                            } else if pblk.preds[ep_idx] == if_pred {
                                if if_pruned {
                                    tied_seeds.push(earg);
                                } else {
                                    push(
                                        earg,
                                        if_ctx,
                                        &cone,
                                        &mut real_live,
                                        &mut seen_ctx,
                                        &mut work,
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    if ctx.blk != usize::MAX && is_forward && cfg.rpo[pred] <= cfg.rpo[ctx.blk] {
                        let edge = edge_conditions(st, pred, b);
                        let edge_len = edge.len();
                        let edge_valid = !edge.is_empty()
                            && edge
                                .iter()
                                .all(|&(ev, _)| bool_valid_forward(st, cfg, du, loop_idx, ev, pred, ctx.blk));
                        if edge_valid {
                            if !ctx.meet_with(&st.bools, &edge, meets) {
                                let mut branch_pruned = false;
                                if pred_widened_in_emit
                                    && !emit_st.wide.contains(&pred)
                                    && let crate::structure::LaneExit::Branch {
                                        when,
                                        taken,
                                        not_taken,
                                    } = st.exits[pred]
                                    && taken != not_taken
                                    && let Some(last_inst) = p.blocks[pred].insts.last()
                                {
                                    let last_name = last_inst.name();
                                    if matches!(last_name, "s_cbranch_execz" | "s_cbranch_execnz")
                                        && let Some(em) = last_inst
                                            .read(Reg::S(EXEC))
                                            .and_then(|ev| st.masks.get(&ev).copied())
                                            .filter(|&m| {
                                                m != crate::structure::Bool::TRUE
                                                    && m != crate::structure::Bool::FALSE
                                            })
                                    {
                                        // `!emit_st.wide.contains(&pred)` means `Lower` emits a
                                        // per-lane branch on `em` for all lanes (active + inactive).
                                        let em_dir = match (last_name, b == taken, b == not_taken) {
                                            ("s_cbranch_execz", true, _) => Some(false),
                                            ("s_cbranch_execz", _, true) => Some(true),
                                            ("s_cbranch_execnz", true, _) => Some(true),
                                            ("s_cbranch_execnz", _, true) => Some(false),
                                            _ => None,
                                        };
                                        if let Some(dir) = em_dir
                                            && bool_valid_forward(
                                                st, cfg, du, loop_idx, em, pred, ctx.blk,
                                            )
                                            && !ctx.meet_with(&st.bools, &[(em, dir)], meets)
                                        {
                                            branch_pruned = true;
                                        }
                                    } else if matches!(
                                        last_name,
                                        "s_cbranch_vccz"
                                            | "s_cbranch_vccnz"
                                            | "s_cbranch_scc0"
                                            | "s_cbranch_scc1"
                                    ) && st.bools.support(when).into_iter().all(|atom| {
                                        let av = match atom {
                                            crate::structure::Atom::Lane(av)
                                            | crate::structure::Atom::Uniform(av)
                                            | crate::structure::Atom::Phi(av)
                                            | crate::structure::Atom::Quad(av)
                                            | crate::structure::Atom::Opaque(av) => av,
                                            crate::structure::Atom::Constant(_) => return true,
                                        };
                                        du.def_block(av) == Some(pred)
                                    }) {
                                        let branch_dir = if b == taken {
                                            Some(true)
                                        } else if b == not_taken {
                                            Some(false)
                                        } else {
                                            None
                                        };
                                        if let Some(dir) = branch_dir
                                            && bool_valid_forward(
                                                st, cfg, du, loop_idx, when, pred, ctx.blk,
                                            )
                                            && !ctx.meet_with(&st.bools, &[(when, dir)], meets)
                                        {
                                            branch_pruned = true;
                                        }
                                    }
                                }
                                if !pred_widened_in_emit || branch_pruned {
                                    tied_seeds.push(arg);
                                    continue;
                                }
                                let pr = st.reach[pred];
                                let pr_contradicted = edge_len == 1
                                    || (pr != crate::structure::Bool::TRUE
                                        && bool_valid_forward(st, cfg, du, loop_idx, pr, pred, ctx.blk)
                                        && !ctx.meet_with(&st.bools, &[(pr, true)], meets));
                                let mut widened_ctx = if pr_contradicted {
                                    make_widened_ctx(ctx, pr)
                                } else {
                                    ctx
                                };
                                if let Some((esrc, em)) = exec_branch_neg
                                    && widened_ctx.blk != usize::MAX
                                    && bool_valid_forward(
                                        st,
                                        cfg,
                                        du,
                                        loop_idx,
                                        em,
                                        esrc,
                                        widened_ctx.blk,
                                    )
                                {
                                    widened_ctx = widened_ctx.with_neg(em);
                                }
                                push(arg, widened_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                                continue;
                            }
                        }
                        if dom_ctx
                            && ctx.reach == st.reach[ctx.blk]
                            && let Some((branch_blk, arm_val)) =
                                const_phi_arm_contradiction(p, cfg, du, b, pred_idx, ctx.blk)
                        {
                            let all_lanes_contradicted = !emit_st.wide.contains(&branch_blk)
                                && value_const_u32_unguarded(p, st, emit_st, du, arm_val).is_some();
                            if !pred_widened_in_emit || all_lanes_contradicted {
                                tied_seeds.push(arg);
                                continue;
                            }
                            let widened_ctx = make_widened_ctx(ctx, st.reach[pred]);
                            push(arg, widened_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                            continue;
                        }
                    }
                    let mut child_ctx = if dom_ctx && is_forward {
                        ctx
                    } else if is_forward {
                        if ctx.blk != usize::MAX && cfg.rpo[pred] <= cfg.rpo[ctx.blk] {
                            if pred_widened_in_emit {
                                let pr = st.reach[pred];
                                if pr != crate::structure::Bool::TRUE
                                    && bool_valid_forward(st, cfg, du, loop_idx, pr, pred, ctx.blk)
                                    && !ctx.meet_with(&st.bools, &[(pr, true)], meets)
                                {
                                    ctx.with_neg(pr)
                                } else {
                                    ctx
                                }
                            } else if ctx.reach != crate::structure::Bool::TRUE
                                || ctx.guard.is_some()
                                || ctx.negs[0].is_some()
                            {
                                if ctx.guard.is_none()
                                    && st.reach[pred] != crate::structure::Bool::TRUE
                                    && bool_valid_forward(
                                        st,
                                        cfg,
                                        du,
                                        loop_idx,
                                        st.reach[pred],
                                        pred,
                                        ctx.blk,
                                    )
                                {
                                    DemandCtx {
                                        guard: Some(st.reach[pred]),
                                        ..ctx
                                    }
                                } else {
                                    ctx
                                }
                            } else {
                                DemandCtx::at(pred, st.reach[pred], None)
                            }
                        } else if pred_widened_in_emit {
                            DemandCtx::at(pred, crate::structure::Bool::TRUE, None)
                        } else {
                            DemandCtx::at(pred, st.reach[pred], None)
                        }
                    } else {
                        DemandCtx::TOP
                    };
                    if let Some((esrc, em)) = exec_branch_neg
                        && child_ctx.blk != usize::MAX
                        && bool_valid_forward(st, cfg, du, loop_idx, em, esrc, child_ctx.blk)
                    {
                        child_ctx = child_ctx.with_neg(em);
                    }
                    push(arg, child_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                }
            }
            Def::Inst(b, ii, reg) => {
                if region.contains(&b) || other_ignored.contains(&b) {
                    continue;
                }
                let inst = &p.blocks[b].insts[ii];
                let blk_widened = st.reach[b] != crate::structure::Bool::TRUE
                    && emit_st.reach[b] == crate::structure::Bool::TRUE;
                let widened_emit_guard = matches!(reg, Reg::V(_))
                    && ((st.guards[b][ii].is_none() && emit_st.guards[b][ii].is_some())
                        || (blk_widened && st.guards[b][ii].is_some()));
                let widened_gd = if st.guards[b][ii].is_none() {
                    inst.read(Reg::S(EXEC))
                        .and_then(|ev| st.masks.get(&ev).copied())
                        .filter(|&m| {
                            m != crate::structure::Bool::TRUE && m != crate::structure::Bool::FALSE
                        })
                        .unwrap_or(st.reach[b])
                } else {
                    st.reach[b]
                };
                let widened_gd_valid_at_ctx = widened_emit_guard
                    && widened_gd != crate::structure::Bool::TRUE
                    && ctx.blk != usize::MAX
                    && (ctx.blk == b
                        || bool_valid_forward(st, cfg, du, loop_idx, widened_gd, b, ctx.blk));
                let need_active_srcs = if widened_gd_valid_at_ctx {
                    ctx.meet_with(&st.bools, &[(widened_gd, true)], meets)
                } else {
                    true
                };
                if need_active_srcs {
                    let inst_ctx = DemandCtx::at(b, st.reach[b], st.guards[b][ii]);
                    for rv in real_src_reads(p, inst) {
                        push(rv, inst_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                    }
                }
                if matches!(reg, Reg::V(_))
                    && let Some(old) = inst.read(reg)
                    && cone.contains(&old)
                {
                    if let Some(gd) = st.guards[b][ii] {
                        let is_waterfall_overwrite = is_waterfall_self_loop(p, b)
                            && matches!(du.def.get(&old), Some(&Def::Phi(pb, pi))
                                if pb == b
                                    && p.blocks[pb].phis[pi].reg == reg
                                    && p.blocks[pb].phis[pi].args.contains(&v));
                        let same_block_same_guard = ctx.blk == b
                            && ctx.guard == Some(gd)
                            && (!blk_widened || ctx.reach == st.reach[b]);
                        let reach_always_holds = !blk_widened
                            || (widened_gd_valid_at_ctx
                                && !ctx.meet_with(&st.bools, &[(widened_gd, false)], meets));
                        let gd_valid = ctx.blk != usize::MAX
                            && (ctx.blk == b
                                || bool_valid_forward(st, cfg, du, loop_idx, gd, b, ctx.blk));
                        let old_unobservable = is_waterfall_overwrite
                            || same_block_same_guard
                            || (reach_always_holds
                                && gd_valid
                                && !ctx.meet_with(&st.bools, &[(gd, false)], meets));
                        if old_unobservable {
                            tied_seeds.push(old);
                        } else {
                            let base_ctx = if ctx.blk != usize::MAX && cfg.rpo[b] <= cfg.rpo[ctx.blk]
                            {
                                ctx
                            } else if blk_widened {
                                DemandCtx::at(b, crate::structure::Bool::TRUE, None)
                            } else {
                                DemandCtx::at(b, st.reach[b], None)
                            };
                            let old_ctx = if reach_always_holds
                                && bool_valid_forward(st, cfg, du, loop_idx, gd, b, base_ctx.blk)
                            {
                                base_ctx.with_neg(gd)
                            } else {
                                base_ctx
                            };
                            push(old, old_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                        }
                    } else if emit_st.guards[b][ii].is_some() {
                        // In wave-wide / paired lowering (`emit_st`), `Lower` executes block `b`
                        // for the whole wave when any lane is active (`waveAllTrue` skip), so
                        // `!st.reach[b]` lanes also flow through `b -> join` and observe `old`
                        // via `select(guard, new, old)`. Keep `old` live on `!st.reach[b]` lanes
                        // whenever `ctx` can observe `!st.reach[b]`; only demote to `tied_seeds`
                        // (`DeadScratch`) when `ctx` proves `!st.reach[b]` is unobservable.
                        let gd = widened_gd;
                        let same_block_active =
                            ctx.blk == b && (ctx.reach == gd || ctx.reach == st.reach[b]);
                        let old_unobservable = gd != crate::structure::Bool::TRUE
                            && (same_block_active
                                || (widened_gd_valid_at_ctx
                                    && !ctx.meet_with(&st.bools, &[(gd, false)], meets)));
                        if old_unobservable {
                            tied_seeds.push(old);
                        } else {
                            let old_ctx = if widened_gd_valid_at_ctx {
                                ctx.with_neg(gd)
                            } else if gd != crate::structure::Bool::TRUE
                                && bool_valid_forward(st, cfg, du, loop_idx, gd, b, b)
                            {
                                DemandCtx::at(b, crate::structure::Bool::TRUE, None).with_neg(gd)
                            } else {
                                DemandCtx::TOP
                            };
                            push(old, old_ctx, &cone, &mut real_live, &mut seen_ctx, &mut work);
                        }
                    }
                }
            }
        }
    }

    // Collect values reachable ONLY through same-guard tied-dst `old` fallbacks (so
    // `Lower::fill_phis` still sees a defined `0` for any downstream `data_phis`).
    let mut tied_live: HashSet<Value> = HashSet::new();
    let mut twork: Vec<Value> = tied_seeds;
    while let Some(v) = twork.pop() {
        if real_live.contains(&v) || !tied_live.insert(v) {
            continue;
        }
        let Some(d) = du.def.get(&v).copied() else {
            continue;
        };
        match d {
            Def::Input(_) => {}
            Def::Phi(b, pi) => {
                if !region.contains(&b) && !other_ignored.contains(&b) {
                    for &arg in &p.blocks[b].phis[pi].args {
                        twork.push(arg);
                    }
                }
            }
            Def::Inst(b, ii, reg) => {
                if !region.contains(&b) && !other_ignored.contains(&b) {
                    if matches!(reg, Reg::V(_))
                        && (st.guards[b][ii].is_some() || emit_st.guards[b][ii].is_some())
                    {
                        if let Some(old) = p.blocks[b].insts[ii].read(reg) {
                            twork.push(old);
                        }
                    }
                }
            }
        }
    }

    let mut real_out = Vec::new();
    let mut tied_out = Vec::new();
    for &b in region {
        for phi in &p.blocks[b].phis {
            if matches!(phi.reg, Reg::S(126 | 127) | Reg::Scc) {
                continue;
            }
            if real_live.contains(&phi.value) {
                real_out.push((phi.value, phi.reg));
            } else if tied_live.contains(&phi.value) {
                tied_out.push((phi.value, phi.reg));
            }
        }
        for inst in &p.blocks[b].insts {
            for &(reg, w) in &inst.writes {
                if matches!(reg, Reg::S(126 | 127) | Reg::Scc) {
                    continue;
                }
                if real_live.contains(&w) {
                    real_out.push((w, reg));
                } else if tied_live.contains(&w) {
                    tied_out.push((w, reg));
                }
            }
        }
    }
    real_out.sort_by_key(|&(v, _)| v.0);
    real_out.dedup_by_key(|&mut (v, _)| v.0);
    tied_out.sort_by_key(|&(v, _)| v.0);
    tied_out.dedup_by_key(|&mut (v, _)| v.0);

    // Identify VGPR live-outs that are observed ONLY on lanes inactive at loop entry
    // (`!hc` where `hc` holds for every write to `reg` inside `region`). Those lanes
    // never execute any write to `reg` inside `region`, so `v` is bit-identical to the
    // register's pre-loop entry value (`Passthrough(init)`).
    let header_active = region_header_active_masks(p, st, cfg, du, header, entry_pred, region);

    let mut inactive_only: HashSet<Value> = HashSet::new();
    if !header_active.is_empty() {
        let mut reg_untouched_cache: HashMap<(crate::structure::Bool, Reg), bool> = HashMap::new();
        let mut proven_sub_hc_cache: HashMap<
            crate::structure::Bool,
            HashMap<Value, crate::structure::Bool>,
        > = HashMap::new();
        for &(v, reg) in &real_out {
            if !matches!(reg, Reg::V(_)) {
                continue;
            }
            let Some(ctxs) = seen_ctx.get(&v) else {
                continue;
            };
            if ctxs.is_empty() {
                continue;
            }
            for &hc in &header_active {
                let only_inactive_demand = ctxs.iter().all(|ctx| {
                    if ctx.blk == usize::MAX
                        || cfg.rpo[ctx.blk] < cfg.rpo[header]
                        || !bool_valid_forward(st, cfg, du, loop_idx, hc, header, ctx.blk)
                    {
                        return false;
                    }
                    !ctx.meet_with(&st.bools, &[(hc, true)], meets)
                });
                if !only_inactive_demand {
                    continue;
                }
                if region_reg_untouched_when_inactive(
                    p,
                    st,
                    meets,
                    region,
                    hc,
                    reg,
                    &mut proven_sub_hc_cache,
                    &mut reg_untouched_cache,
                ) {
                    inactive_only.insert(v);
                    break;
                }
            }
        }
    }

    let mut live_ctxs: HashMap<Value, Vec<DemandCtx>> = HashMap::with_capacity(real_out.len());
    for &(v, _) in &real_out {
        if let Some(ctxs) = seen_ctx.remove(&v) {
            live_ctxs.insert(v, ctxs);
        }
    }

    (real_out, tied_out, inactive_only, live_ctxs)
}

/// Returns true iff `b` is a single-block RDNA2 non-uniform descriptor waterfall loop
/// (`preds` contains `b`, `exit` loops to `b`, starts with `v_readfirstlane_b32` + `v_cmpx_eq_u32`,
/// ends with `s_andn2_wrexec_*` + `s_cbranch_execnz`), in which every active lane executes the loop
/// body once before exiting `b`.
fn is_waterfall_self_loop(p: &Program, b: usize) -> bool {
    let blk = &p.blocks[b];
    if !blk.preds.contains(&b) {
        return false;
    }
    let loops_to_self = matches!(
        blk.exit,
        crate::ir::Exit::Branch { taken, not_taken } if taken == b && not_taken != b
    );
    if !loops_to_self {
        return false;
    }
    let has_readfirst = blk.insts.iter().any(|i| i.name() == "v_readfirstlane_b32");
    let has_cmpx_eq = blk.insts.iter().any(|i| matches!(i.name(), "v_cmpx_eq_u32" | "v_cmpx_eq_u64"));
    let has_wrexec = blk
        .insts
        .iter()
        .any(|i| matches!(i.name(), "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64"));
    // Ensure there is no secondary inner exec narrowing inside `b`.
    let exec_narrow_count = blk
        .insts
        .iter()
        .filter(|i| i.name().starts_with("v_cmpx_") || i.name().starts_with("s_and_saveexec_"))
        .count();
    has_readfirst && has_cmpx_eq && has_wrexec && exec_narrow_count == 1
}

/// If `b` is an RDNA2 `if/else` flip block (`preds = [if_pred, then_pred]`, writes `EXEC` via
/// `s_andn2_b32/b64 exec <- [saved, exec]`, exits via `Branch { taken: merge, not_taken: else_body }`,
/// and `if_pred` skips directly to `b` via `Branch { taken: b, .. }`), returns
/// `Some((if_pred, then_pred, merge))`.
fn else_flip_info(p: &Program, b: usize) -> Option<(usize, usize, usize)> {
    let blk = &p.blocks[b];
    if blk.preds.len() != 2 {
        return None;
    }
    let crate::ir::Exit::Branch { taken: merge, not_taken } = blk.exit else {
        return None;
    };
    if merge == b || not_taken == b {
        return None;
    }
    let has_andn2_exec = blk.insts.iter().any(|i| {
        matches!(i.name(), "s_andn2_b32" | "s_andn2_b64")
            && matches!(&i.fields, Fields::Sop { dst: Some(Operand::Scalar { code: 126, .. }), .. })
    });
    let has_cbranch_execz = blk.insts.iter().any(|i| i.name() == "s_cbranch_execz");
    if !has_andn2_exec || !has_cbranch_execz {
        return None;
    }
    let p0 = blk.preds[0];
    let p1 = blk.preds[1];
    let p0_skips = matches!(p.blocks[p0].exit, crate::ir::Exit::Branch { taken, .. } if taken == b);
    let p1_skips = matches!(p.blocks[p1].exit, crate::ir::Exit::Branch { taken, .. } if taken == b);
    match (p0_skips, p1_skips) {
        (true, false) => Some((p0, p1, merge)),
        (false, true) => Some((p1, p0, merge)),
        _ => None,
    }
}

/// Analyzes `parts` and builds a fail-closed `RayQuery` lifting plan.
/// Whether per-region diagnostic logs are enabled (`VICTORY_HW_RT_WHY=1`).
fn why_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_WHY").is_some_and(|v| v != "0"))
}

pub(super) fn analyze(parts: &Parts) -> Plan {
    if parts.native.stage != crate::native::HwStage::Cs {
        return Plan::default();
    }
    let p = parts.p;
    let cfg = Cfg::build(p);
    let loops = cfg.natural_loops(p);
    let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
    let regions = find_bvh_regions(p, &cfg);
    if regions.is_empty() {
        return Plan::default();
    }
    // Wave-wide / paired lowering (`parts.st.wide` non-empty) clears per-lane reach/edge
    // predicates so control flow moves wave-wide; perform BDD dataflow/liveness analysis on
    // the exact per-lane `structure(p)` while validating `exit_target` mask phis and tied-dst
    // guards against `parts.st`.
    let lane_st = if !parts.st.wide.is_empty() {
        crate::structure::structure(p).ok()
    } else {
        None
    };
    let analysis_st = lane_st.as_ref().unwrap_or(parts.st);
    let du = DefUse::build(p);
    let mut phi_mask_users: HashMap<Value, Vec<Value>> = HashMap::new();
    for (&pm_val, args) in &analysis_st.phi_masks {
        for &bv in args {
            for atom in analysis_st.bools.support(bv) {
                match atom {
                    crate::structure::Atom::Lane(av)
                    | crate::structure::Atom::Uniform(av)
                    | crate::structure::Atom::Phi(av)
                    | crate::structure::Atom::Quad(av)
                    | crate::structure::Atom::Opaque(av) => {
                        phi_mask_users.entry(av).or_default().push(pm_val);
                    }
                    crate::structure::Atom::Constant(_) => {}
                }
            }
        }
    }
    let mut shared_meets = crate::structure::FastMeets::default();
    let mut plan = Plan::default();

    struct PendingQuery {
        region_idx: usize,
        tlas_key: (u8, u32),
        tlas_load: Site,
        query: LiftedQuery,
        region_blocks: HashSet<usize>,
        tri_ptr_defs: HashSet<Value>,
        inst_ptr_defs: HashSet<Value>,
        cb_attr_loads: HashMap<Site, AttrLoad>,
        cb_eliminated: HashSet<Site>,
        // Cached analysis artifacts for fixed-point live-out classification:
        hit_t: Value,
        bary_u: Option<Value>,
        bary_v: Option<Value>,
        front_face: Option<Value>,
        tmax_phis: HashSet<Value>,
        is_template_a: bool,
        meta_loads: Vec<(Site, [Value; 4])>,
        tri_node_ptr: Value,
    }

    let mut pending: Vec<PendingQuery> = Vec::new();
    let mut rejected_regions: Vec<(usize, String)> = Vec::new();

    for (ri, region) in regions.iter().enumerate() {
        match analyze_region_structure(parts, analysis_st, &cfg, &du, region) {
            Ok(cand) => {
                pending.push(PendingQuery {
                    region_idx: ri,
                    tlas_key: cand.tlas_key,
                    tlas_load: cand.tlas_load,
                    query: cand.query,
                    region_blocks: cand.region_blocks,
                    tri_ptr_defs: HashSet::new(),
                    inst_ptr_defs: HashSet::new(),
                    cb_attr_loads: cand.cb_attr_loads,
                    cb_eliminated: cand.cb_eliminated,
                    hit_t: cand.hit_t,
                    bary_u: cand.bary_u,
                    bary_v: cand.bary_v,
                    front_face: cand.front_face,
                    tmax_phis: cand.tmax_phis,
                    is_template_a: cand.is_template_a,
                    meta_loads: cand.meta_loads,
                    tri_node_ptr: cand.tri_node_ptr,
                });
            }
            Err(why) => {
                rejected_regions.push((region.outer.header, why));
            }
        }
    }

    if pending.is_empty() {
        if why_enabled() {
            eprintln!(
                "HWRT-WHY lifted=0/{} wave64={} rejs={:?}",
                regions.len(),
                parts.native.wave64,
                rejected_regions
            );
        }
        #[cfg(test)]
        {
            plan.rejections = rejected_regions;
        }
        return plan;
    }

    // Fixed-point live-out classification + post-loop BVH pointer verification.
    // Treating other surviving regions' non-callback skipped blocks as dead (while
    // explicitly seeding their ray inputs & callback external reads as live roots)
    // avoids false live-outs when dead scratch registers flow into a second BVH loop.
    let mut active: Vec<bool> = vec![true; pending.len()];
    let mut extra_live_init_roots: Vec<HashMap<Value, Vec<DemandCtx>>> =
        vec![HashMap::new(); pending.len()];
    let mut unwidened_live_init_roots: Vec<HashMap<Value, Vec<DemandCtx>>> =
        vec![HashMap::new(); pending.len()];
    let mut final_post_loads: HashMap<Site, AttrLoad> = HashMap::new();
    let mut final_post_elim: HashSet<Site> = HashSet::new();

    loop {
        // Step 1: Collect extra live roots with exact `DemandCtx` from all currently active regions.
        let mut per_region_roots: Vec<Vec<(Value, DemandCtx)>> = Vec::with_capacity(pending.len());
        let mut per_region_unwidened_roots: Vec<Vec<(Value, DemandCtx)>> =
            Vec::with_capacity(pending.len());
        for (qi, pq) in pending.iter().enumerate() {
            let mut roots: Vec<(Value, DemandCtx)> = Vec::new();
            let mut unwidened_roots: Vec<(Value, DemandCtx)> = Vec::new();
            if active[qi] {
                let h = pq.query.header;
                let h_ctx = DemandCtx::at(h, analysis_st.reach[h], None);
                for rv in pq
                    .query
                    .origin
                    .iter()
                    .chain(pq.query.direction.iter())
                    .chain([&pq.query.t_min, &pq.query.t_max, &pq.query.instance_mask])
                {
                    if let RayVal::Value(v) = *rv {
                        roots.push((v, h_ctx));
                    }
                }
                if let Some(v) = pq.query.dyn_cull_flags {
                    roots.push((v, h_ctx));
                }
                if let Some(v) = pq.query.dyn_opaque_flags {
                    roots.push((v, h_ctx));
                }
                if let Some(v) = pq.query.dyn_skip_opaque_flags {
                    roots.push((v, h_ctx));
                }
                if let Some(ref cb) = pq.query.callback {
                    let cb_ctx = DemandCtx::at(cb.entry, analysis_st.reach[cb.entry], None);
                    for acc in &cb.accums {
                        if let RayVal::Value(v) = acc.init {
                            roots.push((v, h_ctx));
                        }
                    }
                    if let Some((_, RayVal::Value(ff_iv))) = cb.committed_front_face_phi {
                        roots.push((ff_iv, cb_ctx));
                    }
                    for &(_, seeded_rv) in &cb.seeded_consts {
                        if let RayVal::Value(v) = seeded_rv {
                            roots.push((v, cb_ctx));
                        }
                    }
                }
                unwidened_roots.extend_from_slice(&roots);
                for (&iv, ctxs) in &extra_live_init_roots[qi] {
                    for &c in ctxs {
                        roots.push((iv, c));
                    }
                }
                for (&iv, ctxs) in &unwidened_live_init_roots[qi] {
                    for &c in ctxs {
                        unwidened_roots.push((iv, c));
                    }
                }
            }
            per_region_roots.push(roots);
            per_region_unwidened_roots.push(unwidened_roots);
        }

        // Step 2: Classify live-outs for every active region.
        let mut any_dropped = false;
        let mut roots_changed = false;
        for qi in 0..pending.len() {
            if !active[qi] {
                continue;
            }
            let mut other_ignored: HashSet<usize> = HashSet::new();
            let mut extra_roots: Vec<(Value, DemandCtx)> = Vec::new();
            let mut unwidened_extra_roots: Vec<(Value, DemandCtx)> = Vec::new();
            for (oj, opq) in pending.iter().enumerate() {
                if oj != qi && active[oj] {
                    other_ignored.extend(&opq.query.skipped_blocks);
                    extra_roots.extend(&per_region_roots[oj]);
                    unwidened_extra_roots.extend(&per_region_unwidened_roots[oj]);
                }
            }
            let region = &regions[pending[qi].region_idx];
            let res = classify_region_live_outs(
                parts,
                analysis_st,
                &cfg,
                &loop_idx,
                &du,
                &phi_mask_users,
                &mut shared_meets,
                region,
                &pending[qi].region_blocks,
                &other_ignored,
                &extra_roots,
                &unwidened_extra_roots,
                &pending[qi].query,
                pending[qi].hit_t,
                pending[qi].bary_u,
                pending[qi].bary_v,
                pending[qi].front_face,
                &pending[qi].tmax_phis,
                pending[qi].is_template_a,
                &pending[qi].meta_loads,
                pending[qi].tri_node_ptr,
            );
            match res {
                Ok((live_outs, inst_defs, tri_defs, live_ctxs, unwidened_live_ctxs)) => {
                    let h = pending[qi].query.header;
                    let fallback = [DemandCtx::at(h, analysis_st.reach[h], None)];
                    if propagate_live_out_init_roots(
                        &live_outs,
                        pending[qi].query.callback.as_ref(),
                        &live_ctxs,
                        unwidened_live_ctxs.as_ref(),
                        &fallback,
                        parts.st.wide != analysis_st.wide,
                        &mut extra_live_init_roots[qi],
                        &mut unwidened_live_init_roots[qi],
                    ) {
                        roots_changed = true;
                    }
                    pending[qi].query.live_outs = live_outs;
                    pending[qi].inst_ptr_defs = inst_defs;
                    pending[qi].tri_ptr_defs = tri_defs;
                }
                Err(why) => {
                    active[qi] = false;
                    rejected_regions.push((pending[qi].query.header, why));
                    any_dropped = true;
                }
            }
        }
        if any_dropped {
            if !active.iter().any(|&a| a) {
                if why_enabled() {
                    eprintln!(
                        "HWRT-WHY lifted=0/{} wave64={} rejs={:?}",
                        regions.len(),
                        parts.native.wave64,
                        rejected_regions
                    );
                }
                #[cfg(test)]
                {
                    plan.rejections = rejected_regions;
                }
                return plan;
            }
            continue;
        }
        if roots_changed {
            continue;
        }

        // Step 3: Verify all post-loop BVH pointer consumers & global_load_* sites.
        final_post_loads.clear();
        final_post_elim.clear();
        let mut all_skipped: HashSet<usize> = HashSet::new();
        for (qi, pq) in pending.iter().enumerate() {
            if active[qi] {
                all_skipped.extend(&pq.region_blocks);
            }
        }
        match verify_post_loop_consumers(
            parts,
            analysis_st,
            &cfg,
            &loop_idx,
            &du,
            &mut shared_meets,
            &pending
                .iter()
                .enumerate()
                .filter(|(qi, _)| active[*qi])
                .map(|(qi, pq)| PostQueryInfo {
                    qi,
                    tlas_load: pq.tlas_load,
                    inst_ptr_vals: &pq.inst_ptr_defs,
                    tri_ptr_vals: &pq.tri_ptr_defs,
                })
                .collect::<Vec<_>>(),
            &all_skipped,
        ) {
            Ok((loads, elim)) => {
                final_post_loads = loads;
                final_post_elim = elim;
                break;
            }
            Err((offending, why)) => {
                for qi in offending {
                    if active[qi] {
                        active[qi] = false;
                        rejected_regions.push((pending[qi].query.header, why.clone()));
                    }
                }
                if !active.iter().any(|&a| a) {
                    if why_enabled() {
                        eprintln!(
                            "HWRT-WHY lifted=0/{} wave64={} rejs={:?}",
                            regions.len(),
                            parts.native.wave64,
                            rejected_regions
                        );
                    }
                    #[cfg(test)]
                    {
                        plan.rejections = rejected_regions;
                    }
                    return plan;
                }
            }
        }
    }

    // Assign synthetic root SRV TLAS slots t230..=t241 in deterministic order.
    let max_tlas = usize::from(SLOT_TLAS_MAX - SLOT_TLAS_BASE + 1);
    let mut tlas_map: BTreeMap<(u8, u32), u8> = BTreeMap::new();
    let mut slot_next = SLOT_TLAS_BASE;
    let mut surviving_indices: Vec<usize> = Vec::new();
    for (qi, pq) in pending.iter().enumerate() {
        if !active[qi] {
            continue;
        }
        if let Some(&slot) = tlas_map.get(&pq.tlas_key) {
            let _ = slot;
            surviving_indices.push(qi);
        } else if tlas_map.len() < max_tlas {
            tlas_map.insert(pq.tlas_key, slot_next);
            slot_next += 1;
            surviving_indices.push(qi);
        } else {
            rejected_regions.push((pq.query.header, "exceeded 12 distinct TLAS slots".to_owned()));
        }
    }

    if surviving_indices.is_empty() {
        #[cfg(test)]
        {
            plan.rejections = rejected_regions;
        }
        return plan;
    }

    // Remap query indices from `pending` indices to compact `plan.queries` indices.
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    for (new_idx, &old_idx) in surviving_indices.iter().enumerate() {
        old_to_new.insert(old_idx, new_idx);
    }

    // If any query was dropped due to the 12-TLAS cap, drop any post-loop load referencing it
    // (already impossible if none were dropped; enforce fail-closed otherwise).
    if surviving_indices.len() != active.iter().filter(|&&a| a).count() {
        #[cfg(test)]
        {
            plan.rejections = rejected_regions;
        }
        return plan;
    }

    // Populate TLAS bindings sorted by slot.
    let mut bindings: Vec<(u8, u8, u32)> = tlas_map
        .iter()
        .map(|(&(table_slot, table_dword), &tlas_slot)| (tlas_slot, table_slot, table_dword))
        .collect();
    bindings.sort_by_key(|b| b.0);
    plan.tlas_bindings = bindings;

    let mut lifted_tlas_loads: HashSet<Site> = HashSet::new();
    for (new_idx, &old_idx) in surviving_indices.iter().enumerate() {
        let pq = &pending[old_idx];
        let tlas_slot = tlas_map[&pq.tlas_key];
        let mut q = pq.query.clone();
        q.id = new_idx;
        q.tlas_slot = tlas_slot;
        plan.by_header.insert(q.header, new_idx);
        for &b in &q.skipped_blocks {
            if b != q.header {
                plan.skipped_blocks.insert(b);
            }
        }
        if let Some(ref cb) = q.callback {
            for &b in &cb.blocks {
                plan.skipped_blocks.insert(b);
            }
        }
        for (&site, load) in &pq.cb_attr_loads {
            let remapped = AttrLoad {
                source: AttrSource::Single(new_idx),
                candidate: true,
                header_dominates: true,
                fields: load.fields.clone(),
            };
            plan.attr_loads.insert(site, remapped);
        }
        plan.eliminated_sites.extend(&pq.cb_eliminated);
        lifted_tlas_loads.insert(pq.tlas_load);
        plan.queries.push(q);
    }

    for (site, mut load) in final_post_loads {
        load.source = match load.source {
            AttrSource::Single(old_qi) => {
                let new_qi = old_to_new[&old_qi];
                load.header_dominates = cfg.dominates(plan.queries[new_qi].header, site.0);
                AttrSource::Single(new_qi)
            }
            AttrSource::Merged { selector, queries } => {
                load.header_dominates = false;
                AttrSource::Merged {
                    selector,
                    queries: queries.into_iter().map(|old_qi| old_to_new[&old_qi]).collect(),
                }
            }
        };
        plan.attr_loads.insert(site, load);
    }
    plan.eliminated_sites.extend(final_post_elim);

    // Eliminate or const-replace pre-loop `[TLAS + 48]` root header loads when
    // the loops consuming or guarded by them have been lifted.
    collect_preloop_tlas_header_loads(parts, &cfg, &du, &regions, &lifted_tlas_loads, &mut plan);

    if why_enabled() {
        eprintln!(
            "HWRT-WHY lifted={}/{} wave64={} tlas={:?} rejs={:?}",
            plan.queries.len(),
            regions.len(),
            parts.native.wave64,
            plan.tlas_bindings,
            rejected_regions
        );
    }
    #[cfg(test)]
    {
        plan.rejections = rejected_regions;
    }
    plan
}

struct RegionCandidate {
    tlas_key: (u8, u32),
    tlas_load: Site,
    query: LiftedQuery,
    region_blocks: HashSet<usize>,
    cb_attr_loads: HashMap<Site, AttrLoad>,
    cb_eliminated: HashSet<Site>,
    hit_t: Value,
    bary_u: Option<Value>,
    bary_v: Option<Value>,
    front_face: Option<Value>,
    tmax_phis: HashSet<Value>,
    is_template_a: bool,
    meta_loads: Vec<(Site, [Value; 4])>,
    tri_node_ptr: Value,
}

/// Checks if instruction `inst` writes a constant u32 (via `s_mov_b32`, `v_mov_b32`,
/// `s_movk_i32`, `s_brev_b32`, etc.).
fn inst_const_u32(inst: &crate::ir::Inst) -> Option<u32> {
    match (inst.name(), &inst.fields) {
        ("s_mov_b32", Fields::Sop { src, .. }) => src.first().and_then(operand_const),
        ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => Some((*imm as i16 as i32) as u32),
        ("s_brev_b32", Fields::Sop { src, .. }) => src.first().and_then(operand_const).map(|k| k.reverse_bits()),
        ("v_mov_b32", Fields::Valu(vf)) => vf.src.first().and_then(operand_const),
        ("v_bfi_b32", Fields::Valu(vf)) => {
            let a = vf.src.first().and_then(operand_const)?;
            let b = vf.src.get(1).and_then(operand_const)?;
            let c = vf.src.get(2).and_then(operand_const)?;
            Some((a & b) | (!a & c))
        }
        _ => None,
    }
}

/// Evaluates `v` to a constant u32 if it is defined by a constant-producing instruction
/// or a simple copy chain of one.
fn value_const_u32(p: &Program, du: &DefUse, mut v: Value) -> Option<u32> {
    for _ in 0..8 {
        match du.def.get(&v).copied()? {
            Def::Inst(b, ii, _) => {
                let inst = &p.blocks[b].insts[ii];
                if let Some(k) = inst_const_u32(inst) {
                    return Some(k);
                }
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    if let Some(rv) = real_src_reads(p, inst).into_iter().next() {
                        v = rv;
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Resolves operand `op` of `inst` to either a constant u32 or its read `Value`.
fn operand_ray_val(inst: &crate::ir::Inst, op: &Operand) -> Option<RayVal> {
    if let Some(k) = operand_const(op) {
        return Some(RayVal::Const(k));
    }
    match *op {
        Operand::Scalar { code, .. } if code <= 105 => inst.read(Reg::S(code)).map(RayVal::Value),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(RayVal::Value),
        _ => None,
    }
}

/// Returns the header phi's entry-edge value if `v` is a phi in `header`.
fn header_entry_val(p: &Program, du: &DefUse, header: usize, entry_pred: usize, v: Value) -> Value {
    if let Some(Def::Phi(pb, pi)) = du.def.get(&v).copied() {
        if pb == header {
            if let Some(pos) = p.blocks[pb].preds.iter().position(|&q| q == entry_pred) {
                return p.blocks[pb].phis[pi].args[pos];
            }
        }
    }
    v
}

/// Resolves a value used inside `region_blocks` back to a `RayVal` dominating `header`.
fn resolve_entry_ray_val(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
) -> Option<RayVal> {
    let mut cur = v;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        if let Some(k) = value_const_u32(p, du, cur) {
            return Some(RayVal::Const(k));
        }
        let db = du.def_block(cur)?;
        if !region_blocks.contains(&db) && cfg.dominates(db, header) {
            return Some(RayVal::Value(cur));
        }
        match du.def.get(&cur).copied()? {
            Def::Phi(pb, pi) if pb == header => {
                let pos = p.blocks[pb].preds.iter().position(|&q| q == entry_pred)?;
                cur = p.blocks[pb].phis[pi].args[pos];
            }
            Def::Inst(b, ii, _) => {
                let inst = &p.blocks[b].insts[ii];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                        if let Some(k) = inst_const_u32(inst) {
                            return Some(RayVal::Const(k));
                        }
                        cur = real_src_reads(p, inst).into_iter().next()?;
                    }
                    "v_cndmask_b32" => {
                        // In Template A B15, world ray components are restored via
                        // `v_cndmask_b32(phi, world_val, is_tlas_return)` where `phi`'s
                        // entry arg is also `world_val`.
                        let Fields::Valu(vf) = &inst.fields else {
                            return None;
                        };
                        let a = operand_ray_val(inst, vf.src.first()?)?;
                        let b_rv = operand_ray_val(inst, vf.src.get(1)?)?;
                        let ra = match a {
                            RayVal::Const(k) => Some(RayVal::Const(k)),
                            RayVal::Value(av) => {
                                let av2 = header_entry_val(p, du, header, entry_pred, av);
                                if av2 != cur {
                                    resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, av2)
                                } else {
                                    None
                                }
                            }
                        };
                        let rb = match b_rv {
                            RayVal::Const(k) => Some(RayVal::Const(k)),
                            RayVal::Value(bv) => {
                                let bv2 = header_entry_val(p, du, header, entry_pred, bv);
                                if bv2 != cur {
                                    resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, bv2)
                                } else {
                                    None
                                }
                            }
                        };
                        if let (Some(x), Some(y)) = (ra, rb) {
                            if x == y {
                                return Some(x);
                            }
                        }
                        // Also handle when the second arm dominates `header` directly and
                        // the first arm is a loop phi whose entry arg is a copy of the second arm.
                        if let RayVal::Value(bv) = b_rv {
                            let bdb = du.def_block(bv)?;
                            if !region_blocks.contains(&bdb) && cfg.dominates(bdb, header) {
                                if let RayVal::Value(av) = a {
                                    if matches!(du.def.get(&av), Some(Def::Phi(pb, _)) if *pb == header) {
                                        return Some(RayVal::Value(bv));
                                    }
                                }
                            }
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn is_guarded_vgpr_def(
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    b: usize,
    ii: usize,
    reg: Reg,
) -> bool {
    matches!(reg, Reg::V(_))
        && (analysis_st.guards[b][ii].is_some() || emit_st.guards[b][ii].is_some())
}

/// Evaluates `v` to a constant u32 ONLY when every VGPR instruction along the copy chain
/// is unguarded in both `analysis_st` and `emit_st` (safe across all lanes, including
/// inactive lanes that retain a tied-dst `old` value when a guarded write is skipped).
fn value_const_u32_unguarded(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    du: &DefUse,
    mut v: Value,
) -> Option<u32> {
    for _ in 0..8 {
        match du.def.get(&v).copied()? {
            Def::Inst(b, ii, wreg) => {
                if is_guarded_vgpr_def(analysis_st, emit_st, b, ii, wreg) {
                    return None;
                }
                let inst = &p.blocks[b].insts[ii];
                if let Some(k) = inst_const_u32(inst) {
                    return Some(k);
                }
                if matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
                    if let Some(rv) = real_src_reads(p, inst).into_iter().next() {
                        v = rv;
                        continue;
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Resolves a value used inside `region_blocks` back to a `RayVal` dominating `header`,
/// preserving guarded VGPR writes as `RayVal::Value(cur)` instead of folding them to
/// bare constants so inactive lanes retain their prior tied-dst register values.
#[allow(clippy::too_many_arguments)]
fn resolve_entry_ray_val_all_lanes(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
) -> Option<RayVal> {
    let mut cur = v;
    let mut seen = HashSet::new();
    while seen.insert(cur) {
        if let Some(k) = value_const_u32_unguarded(p, analysis_st, emit_st, du, cur) {
            return Some(RayVal::Const(k));
        }
        if matches!(du.def.get(&cur), Some(Def::Input(_))) {
            return Some(RayVal::Value(cur));
        }
        let db = du.def_block(cur)?;
        if !region_blocks.contains(&db) && cfg.dominates(db, header) {
            return Some(RayVal::Value(cur));
        }
        match du.def.get(&cur).copied()? {
            Def::Phi(pb, pi) if pb == header => {
                let pos = p.blocks[pb].preds.iter().position(|&q| q == entry_pred)?;
                cur = p.blocks[pb].phis[pi].args[pos];
            }
            Def::Inst(b, ii, wreg) => {
                if is_guarded_vgpr_def(analysis_st, emit_st, b, ii, wreg) {
                    return None;
                }
                let inst = &p.blocks[b].insts[ii];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                        if let Some(k) = inst_const_u32(inst) {
                            return Some(RayVal::Const(k));
                        }
                        cur = real_src_reads(p, inst).into_iter().next()?;
                    }
                    "v_cndmask_b32" => {
                        let Fields::Valu(vf) = &inst.fields else {
                            return None;
                        };
                        let a = operand_ray_val(inst, vf.src.first()?)?;
                        let b_rv = operand_ray_val(inst, vf.src.get(1)?)?;
                        let ra = match a {
                            RayVal::Const(k) => Some(RayVal::Const(k)),
                            RayVal::Value(av) => {
                                let av2 = header_entry_val(p, du, header, entry_pred, av);
                                if av2 != cur {
                                    resolve_entry_ray_val_all_lanes(
                                        p,
                                        analysis_st,
                                        emit_st,
                                        cfg,
                                        du,
                                        header,
                                        entry_pred,
                                        region_blocks,
                                        av2,
                                    )
                                } else {
                                    None
                                }
                            }
                        };
                        let rb = match b_rv {
                            RayVal::Const(k) => Some(RayVal::Const(k)),
                            RayVal::Value(bv) => {
                                let bv2 = header_entry_val(p, du, header, entry_pred, bv);
                                if bv2 != cur {
                                    resolve_entry_ray_val_all_lanes(
                                        p,
                                        analysis_st,
                                        emit_st,
                                        cfg,
                                        du,
                                        header,
                                        entry_pred,
                                        region_blocks,
                                        bv2,
                                    )
                                } else {
                                    None
                                }
                            }
                        };
                        if let (Some(x), Some(y)) = (ra, rb) {
                            if x == y {
                                return Some(x);
                            }
                        }
                        if let RayVal::Value(bv) = b_rv {
                            let bdb = du.def_block(bv)?;
                            if !region_blocks.contains(&bdb) && cfg.dominates(bdb, header) {
                                if let RayVal::Value(av) = a {
                                    if matches!(du.def.get(&av), Some(Def::Phi(pb, _)) if *pb == header) {
                                        return Some(RayVal::Value(bv));
                                    }
                                }
                            }
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    None
}

/// Proves that `v` is strictly loop-invariant inside `region_blocks`, resolving to a single
/// constant or pre-loop dominating value along EVERY path (including all phi incoming arms,
/// both arms of any `v_cndmask_b32`, and tied-dst `old` reads on guarded VGPR writes).
/// Unlike `resolve_entry_ray_val`, this NEVER peels a mutated loop-carried phi to its entry edge.
#[allow(clippy::too_many_arguments)]
fn resolve_loop_invariant_val(
    p: &Program,
    st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
) -> Option<RayVal> {
    let mut work = vec![v];
    let mut seen: HashSet<Value> = HashSet::new();
    let mut resolved: Option<RayVal> = None;
    let record = |resolved: &mut Option<RayVal>, rv: RayVal| -> bool {
        match *resolved {
            None => {
                *resolved = Some(rv);
                true
            }
            Some(prev) => prev == rv,
        }
    };
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if let Some(k) = value_const_u32_unguarded(p, st, emit_st, du, cur) {
            if !record(&mut resolved, RayVal::Const(k)) {
                return None;
            }
            continue;
        }
        let db = du.def_block(cur)?;
        if !region_blocks.contains(&db) && cfg.dominates(db, header) {
            if !record(&mut resolved, RayVal::Value(cur)) {
                return None;
            }
            continue;
        }
        if !region_blocks.contains(&db) {
            return None;
        }
        match du.def.get(&cur).copied()? {
            Def::Phi(pb, pi) => {
                let phi = &p.blocks[pb].phis[pi];
                if phi.args.is_empty() {
                    return None;
                }
                for &arg in &phi.args {
                    work.push(arg);
                }
            }
            Def::Inst(b, ii, wreg) => {
                let inst = &p.blocks[b].insts[ii];
                if is_guarded_vgpr_def(st, emit_st, b, ii, wreg) {
                    let old = inst.read(wreg)?;
                    work.push(old);
                }
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                        if let Some(k) = inst_const_u32(inst) {
                            if !record(&mut resolved, RayVal::Const(k)) {
                                return None;
                            }
                        } else {
                            let src = real_src_reads(p, inst).into_iter().next()?;
                            work.push(src);
                        }
                    }
                    "v_cndmask_b32" => {
                        let Fields::Valu(vf) = &inst.fields else {
                            return None;
                        };
                        let a = operand_ray_val(inst, vf.src.first()?)?;
                        let b_rv = operand_ray_val(inst, vf.src.get(1)?)?;
                        for rv in [a, b_rv] {
                            match rv {
                                RayVal::Const(k) => {
                                    if !record(&mut resolved, RayVal::Const(k)) {
                                        return None;
                                    }
                                }
                                RayVal::Value(av) => work.push(av),
                            }
                        }
                    }
                    _ => return None,
                }
            }
            Def::Input(_) => return None,
        }
    }
    resolved
}

/// Resolves all exits of `outer` to a single post-loop block, absorbing pure
/// single-pred `s_branch` exit stubs (common in Template B).
fn resolve_single_exit(p: &Program, outer: &NatLoop) -> Result<(usize, Vec<usize>), String> {
    if outer.exits.is_empty() {
        return Err("loop has no exit".to_owned());
    }
    if outer.exits.len() == 1 {
        return Ok((outer.exits[0], Vec::new()));
    }
    let mut stubs: Vec<usize> = Vec::new();
    let mut targets: BTreeSet<usize> = BTreeSet::new();
    for &ex in &outer.exits {
        let mut cur = ex;
        let mut chain = Vec::new();
        loop {
            let blk = &p.blocks[cur];
            let only_branch = blk.phis.is_empty()
                && blk.insts.iter().all(|i| matches!(i.name(), "s_branch" | "s_nop"));
            let all_preds_local = blk
                .preds
                .iter()
                .all(|pr| outer.blocks.contains(pr) || chain.contains(pr));
            if only_branch && all_preds_local {
                if let crate::ir::Exit::Jump(next) = blk.exit {
                    if !outer.blocks.contains(&next) && !chain.contains(&next) {
                        chain.push(cur);
                        cur = next;
                        continue;
                    }
                }
            }
            targets.insert(cur);
            break;
        }
        stubs.extend(chain);
    }
    if targets.len() == 1 {
        let target = *targets.iter().next().unwrap();
        // Ensure target itself was not absorbed as a stub.
        stubs.retain(|&s| s != target);
        stubs.sort_unstable();
        stubs.dedup();
        Ok((target, stubs))
    } else {
        Err(format!("multiple distinct loop exits: {:?}", targets))
    }
}

/// Extracts the VGPR operands of an `image_bvh*_intersect_ray` instruction.
fn bvh_addr_values(inst: &crate::ir::Inst, wide: bool) -> Option<Vec<Value>> {
    let Fields::Image {
        addr,
        dmask,
        a16,
        d16,
        tfe,
        lwe,
        ..
    } = &inst.fields
    else {
        return None;
    };
    if *a16 || *d16 || *tfe || *lwe || *dmask != 0xF {
        return None;
    }
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if regs.len() != if wide { 12 } else { 11 } {
        return None;
    }
    regs.into_iter().map(|r| inst.read(Reg::V(r))).collect()
}

/// Extracts the 4 output values `[t_num, t_denom, i_num, j_num]` of `image_bvh*`.
fn bvh_dst_values(inst: &crate::ir::Inst) -> Option<[Value; 4]> {
    let Fields::Image { data, .. } = &inst.fields else {
        return None;
    };
    let Operand::Vector { reg, .. } = *data else {
        return None;
    };
    Some([
        inst.write(Reg::V(reg))?,
        inst.write(Reg::V(reg + 1))?,
        inst.write(Reg::V(reg + 2))?,
        inst.write(Reg::V(reg + 3))?,
    ])
}

/// Resolves the single TLAS descriptor table load feeding the outer BVH instruction.
fn resolve_region_tlas(
    parts: &Parts,
    du: &DefUse,
    region: &BvhRegion,
    outer_bvh: (Site, bool),
    entry_pred: usize,
) -> Result<(Site, u8, u32), String> {
    let p = parts.p;
    let ((bb, ii), wide) = outer_bvh;
    let inst = &p.blocks[bb].insts[ii];
    let mut seeds = Vec::new();
    if let Fields::Image { addr, rsrc, .. } = &inst.fields {
        if wide {
            if let Some(Operand::Vector { reg, .. }) = addr.first() {
                if let Some(av) = inst.read(Reg::V(*reg)) {
                    let mut q = vec![av];
                    let mut seen = HashSet::new();
                    while let Some(cur) = q.pop() {
                        if !seen.insert(cur) {
                            continue;
                        }
                        if let Some(&Def::Inst(db, di, _)) = du.def.get(&cur) {
                            let dinst = &p.blocks[db].insts[di];
                            if dinst.name() == "v_lshlrev_b64" {
                                if let Fields::Valu(vf) = &dinst.fields {
                                    if let Some(Operand::Vector { reg: br, .. }) = vf.src.get(1) {
                                        if let Some(bv) = dinst.read(Reg::V(*br)) {
                                            if let Some(&Def::Inst(cb, ci, _)) = du.def.get(&bv) {
                                                let cinst = &p.blocks[cb].insts[ci];
                                                if cinst.name() == "v_cndmask_b32" {
                                                    if let Fields::Valu(cvf) = &cinst.fields {
                                                        if let Some(Operand::Scalar { code, .. }) = cvf.src.get(1) {
                                                            if let Some(sv) = cinst.read(Reg::S(*code)) {
                                                                seeds.push(sv);
                                                                continue;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            seeds.push(header_entry_val(p, du, region.outer.header, entry_pred, bv));
                                        }
                                    }
                                }
                                continue;
                            }
                            if matches!(dinst.name(), "v_add_co_u32" | "v_mov_b32") {
                                for rv in real_src_reads(p, dinst) {
                                    q.push(rv);
                                }
                            }
                        }
                    }
                }
            }
        } else if let Operand::Scalar { code, .. } = *rsrc {
            if let Some(v) = inst.read(Reg::S(code)) {
                let mut cur = v;
                if let Some(&Def::Inst(db, di, _)) = du.def.get(&cur) {
                    let dinst = &p.blocks[db].insts[di];
                    if dinst.name() == "s_mov_b32" {
                        if let Some(rv) = real_src_reads(p, dinst).into_iter().next() {
                            cur = rv;
                        }
                    }
                }
                seeds.push(header_entry_val(p, du, region.outer.header, entry_pred, cur));
            }
        }
    }
    let found = trace_tlas_table_loads(p, du, parts.res, &parts.native.layout, &seeds);
    if found.len() != 1 {
        return Err(format!("expected 1 TLAS source, found {}", found.len()));
    }
    let (site, is_table, slot, dword, is_dynamic) = found[0];
    if !is_table || is_dynamic {
        return Err("dynamic or heap TLAS disabled".to_owned());
    }
    Ok((site, slot, dword))
}

/// Finds all `MEMORY`-tracked `InstanceNode +48` 16-byte loads (`inst_word0..inst_word3`)
/// inside `region_blocks`.
///
/// In Template A this is `global_load_dwordx4` at `inst_addr | 48` (or `off=48`);
/// in Template B this is `s_load_dwordx4` at `inst_addr | 48` (or `off=48`).
fn find_instance_meta_loads(
    parts: &Parts,
    du: &DefUse,
    region_blocks: &HashSet<usize>,
    is_template_a: bool,
) -> Vec<(Site, [Value; 4])> {
    let p = parts.p;
    let mem_sites: HashSet<Site> = parts
        .res
        .scalar
        .iter()
        .filter(|&&(_, a)| a.param == crate::resource::MEMORY)
        .map(|&(s, _)| s)
        .collect();
    let mut candidates = Vec::new();
    for &b in region_blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if !mem_sites.contains(&(b, i)) {
                continue;
            }
            let name = inst.name();
            if is_template_a && name == "global_load_dwordx4" {
                if let Fields::Flat { dst: Some(Operand::Vector { reg, .. }), offset, .. } = inst.fields {
                    let is_off48 = offset == 48 || addr_has_or_const(p, du, inst, 48);
                    if is_off48 {
                        if let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                            inst.write(Reg::V(reg)),
                            inst.write(Reg::V(reg + 1)),
                            inst.write(Reg::V(reg + 2)),
                            inst.write(Reg::V(reg + 3)),
                        ) {
                            candidates.push(((b, i), [w0, w1, w2, w3]));
                        }
                    }
                }
            } else if !is_template_a && name == "s_load_dwordx4" {
                if let Fields::Smem { data: Some(Operand::Scalar { code, .. }), offset, .. } = inst.fields {
                    let is_off48 = offset == 48 || addr_has_or_const(p, du, inst, 48);
                    if is_off48 {
                        if let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                            inst.write(Reg::S(code)),
                            inst.write(Reg::S(code + 1)),
                            inst.write(Reg::S(code + 2)),
                            inst.write(Reg::S(code + 3)),
                        ) {
                            candidates.push(((b, i), [w0, w1, w2, w3]));
                        }
                    }
                }
            }
        }
    }
    candidates.sort_by_key(|&(s, _)| s);
    candidates
}

/// Checks if the low address operand of a flat/smem load comes from `or(_, imm)` or
/// `cndmask(_, or(_, imm), _)` (Template B instance/tri branch merges `+0` and `+48`).
fn addr_has_or_const(p: &Program, du: &DefUse, inst: &crate::ir::Inst, imm: u32) -> bool {
    let mut work: Vec<Value> = real_src_reads(p, inst);
    let mut seen = HashSet::new();
    let mut steps = 0;
    while let Some(v) = work.pop() {
        if !seen.insert(v) || steps > 24 {
            continue;
        }
        steps += 1;
        let Some(Def::Inst(db, di, _)) = du.def.get(&v).copied() else {
            continue;
        };
        let dinst = &p.blocks[db].insts[di];
        match dinst.name() {
            "v_or_b32" => {
                if let Fields::Valu(vf) = &dinst.fields {
                    if vf.src.iter().any(|op| operand_const(op) == Some(imm)) {
                        return true;
                    }
                }
            }
            "s_or_b32" => {
                if let Fields::Sop { src, .. } = &dinst.fields {
                    if src.iter().any(|op| operand_const(op) == Some(imm)) {
                        return true;
                    }
                }
            }
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" | "v_cndmask_b32" => {
                for rv in real_src_reads(p, dinst) {
                    work.push(rv);
                }
            }
            _ => {}
        }
    }
    false
}

/// Extracts the 8-bit `instance_mask` from uses of `inst_word0` (`InstanceNode +48`,
/// where bits `24..31` hold `InstanceMask`).
fn extract_instance_mask(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    inst_word0: Value,
) -> Option<RayVal> {
    // Follow simple phi/copy propagation of inst_word0 inside region_blocks.
    let mut word0_vals = vec![inst_word0];
    let mut seen = HashSet::new();
    seen.insert(inst_word0);
    let mut idx = 0;
    while idx < word0_vals.len() {
        let cur = word0_vals[idx];
        idx += 1;
        for u in du.uses.get(&cur).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, _) if region_blocks.contains(&pb) => {
                    let pv = p.blocks[pb].phis[pi].value;
                    if seen.insert(pv) {
                        word0_vals.push(pv);
                    }
                }
                Use::Inst(ub, ui) if region_blocks.contains(&ub) => {
                    let uinst = &p.blocks[ub].insts[ui];
                    if matches!(uinst.name(), "v_mov_b32" | "s_mov_b32") {
                        if let Some(&(_, w)) = uinst.writes.first() {
                            if seen.insert(w) {
                                word0_vals.push(w);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    for &w0 in &word0_vals {
        for u in du.uses.get(&w0).into_iter().flatten() {
            let Use::Inst(ub, ui) = *u else { continue };
            if !region_blocks.contains(&ub) {
                continue;
            }
            let uinst = &p.blocks[ub].insts[ui];
            let uname = uinst.name();
            match uname {
                "v_and_b32" => {
                    let Fields::Valu(vf) = &uinst.fields else { continue };
                    if vf.src.len() < 2 {
                        continue;
                    }
                    let s0 = operand_ray_val(uinst, &vf.src[0]);
                    let s1 = operand_ray_val(uinst, &vf.src[1]);
                    let other = if s0 == Some(RayVal::Value(w0)) {
                        s1
                    } else if s1 == Some(RayVal::Value(w0)) {
                        s0
                    } else {
                        continue;
                    };
                    match other {
                        Some(RayVal::Const(m)) if (m & 0x00FF_FFFF) == 0 && (m >> 24) != 0 => {
                            return Some(RayVal::Const(m >> 24));
                        }
                        Some(RayVal::Value(mv)) => {
                            if let Some(raw) = extract_shl24_source(p, cfg, du, header, entry_pred, region_blocks, mv) {
                                return Some(raw);
                            }
                        }
                        _ => {}
                    }
                }
                "s_and_b32" => {
                    let Fields::Sop { src, .. } = &uinst.fields else { continue };
                    if src.len() < 2 {
                        continue;
                    }
                    let s0 = operand_ray_val(uinst, &src[0]);
                    let s1 = operand_ray_val(uinst, &src[1]);
                    let other = if s0 == Some(RayVal::Value(w0)) {
                        s1
                    } else if s1 == Some(RayVal::Value(w0)) {
                        s0
                    } else {
                        continue;
                    };
                    match other {
                        Some(RayVal::Const(m)) if (m & 0x00FF_FFFF) == 0 && (m >> 24) != 0 => {
                            return Some(RayVal::Const(m >> 24));
                        }
                        Some(RayVal::Value(mv)) => {
                            if let Some(raw) = extract_shl24_source(p, cfg, du, header, entry_pred, region_blocks, mv) {
                                return Some(raw);
                            }
                        }
                        _ => {}
                    }
                }
                "v_lshrrev_b32" | "s_lshr_b32" => {
                    let sh = match &uinst.fields {
                        Fields::Valu(vf) => vf.src.first().and_then(operand_const),
                        Fields::Sop { src, .. } => src.get(1).and_then(operand_const),
                        _ => None,
                    };
                    let Some(k) = sh else { continue };
                    if !(24..=31).contains(&k) {
                        continue;
                    }
                    let Some(&(_, shifted)) = uinst.writes.first() else { continue };
                    // Inspect uses of `shifted = inst_word0 >> k`.
                    for su in du.uses.get(&shifted).into_iter().flatten() {
                        let Use::Inst(sb, si) = *su else { continue };
                        if !region_blocks.contains(&sb) {
                            continue;
                        }
                        let sinst = &p.blocks[sb].insts[si];
                        match sinst.name() {
                            "v_and_b32" | "s_and_b32" => {
                                let ops: &[Operand] = match &sinst.fields {
                                    Fields::Valu(vf) => &vf.src,
                                    Fields::Sop { src, .. } => src,
                                    _ => continue,
                                };
                                if ops.len() < 2 {
                                    continue;
                                }
                                let o0 = operand_ray_val(sinst, &ops[0]);
                                let o1 = operand_ray_val(sinst, &ops[1]);
                                let other = if o0 == Some(RayVal::Value(shifted)) {
                                    o1
                                } else if o1 == Some(RayVal::Value(shifted)) {
                                    o0
                                } else {
                                    continue;
                                };
                                match other {
                                    Some(RayVal::Const(m)) => {
                                        let mask = (m << (k - 24)) & 0xFF;
                                        if mask != 0 {
                                            return Some(RayVal::Const(mask));
                                        }
                                    }
                                    Some(RayVal::Value(mv)) => {
                                        if is_zero_or_one(p, du, mv) {
                                            return Some(RayVal::Const(1u32 << (k - 24)));
                                        }
                                        if k == 24 {
                                            if let Some(rv) = resolve_entry_ray_val(
                                                p, cfg, du, header, entry_pred, region_blocks, mv,
                                            ) {
                                                return Some(rv);
                                            }
                                        }
                                    }
                                    None => {}
                                }
                            }
                            "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "s_cmp_lg_u32" => {
                                let mask = (0xFFu32 << (k - 24)) & 0xFF;
                                return Some(RayVal::Const(mask));
                            }
                            _ => {}
                        }
                    }
                }
                "v_cmp_lt_u32" | "s_cmp_lt_u32" | "v_cmp_gt_u32" | "s_cmp_gt_u32" => {
                    let ops: &[Operand] = match &uinst.fields {
                        Fields::Valu(vf) => &vf.src,
                        Fields::Sop { src, .. } => src,
                        _ => continue,
                    };
                    if ops.len() < 2 {
                        continue;
                    }
                    let o0 = operand_ray_val(uinst, &ops[0]);
                    let o1 = operand_ray_val(uinst, &ops[1]);
                    // Match `C < inst_word0` (lt_u32(C, w0)) or `inst_word0 > C` (gt_u32(w0, C)).
                    let c_val = if uname.contains("_lt_") && o1 == Some(RayVal::Value(w0)) {
                        match o0 {
                            Some(RayVal::Const(c)) => Some(c),
                            Some(RayVal::Value(cv)) => value_const_u32(p, du, cv),
                            None => None,
                        }
                    } else if uname.contains("_gt_") && o0 == Some(RayVal::Value(w0)) {
                        match o1 {
                            Some(RayVal::Const(c)) => Some(c),
                            Some(RayVal::Value(cv)) => value_const_u32(p, du, cv),
                            None => None,
                        }
                    } else {
                        None
                    };
                    if let Some(c) = c_val {
                        if let Some(p2) = c.checked_add(1) {
                            if p2.is_power_of_two() && p2 >= 0x0100_0000 {
                                let bit = p2.trailing_zeros() - 24;
                                return Some(RayVal::Const((0xFFu32 << bit) & 0xFF));
                            }
                        }
                    }
                }
                "v_cmp_gt_i32" | "s_cmp_gt_i32" | "v_cmp_lt_i32" | "s_cmp_lt_i32" => {
                    // Signed `< 0` tests bit 31 = mask 0x80.
                    let ops: &[Operand] = match &uinst.fields {
                        Fields::Valu(vf) => &vf.src,
                        Fields::Sop { src, .. } => src,
                        _ => continue,
                    };
                    if ops.len() < 2 {
                        continue;
                    }
                    let o0 = operand_ray_val(uinst, &ops[0]);
                    let o1 = operand_ray_val(uinst, &ops[1]);
                    let tests_neg = (uname.contains("_gt_") && o0 == Some(RayVal::Const(0)) && o1 == Some(RayVal::Value(w0)))
                        || (uname.contains("_lt_") && o0 == Some(RayVal::Value(w0)) && o1 == Some(RayVal::Const(0)));
                    if tests_neg {
                        return Some(RayVal::Const(0x80));
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Checks if `v` is `v_cndmask_b32(0, 1, _)` or `s_cselect_b32(1, 0)` (boolean 0 or 1).
fn is_zero_or_one(p: &Program, du: &DefUse, v: Value) -> bool {
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[ii];
    match (inst.name(), &inst.fields) {
        ("v_cndmask_b32", Fields::Valu(vf)) if vf.src.len() >= 2 => {
            matches!(
                (operand_const(&vf.src[0]), operand_const(&vf.src[1])),
                (Some(0), Some(1)) | (Some(1), Some(0))
            )
        }
        ("s_cselect_b32", Fields::Sop { src, .. }) if src.len() >= 2 => {
            matches!(
                (operand_const(&src[0]), operand_const(&src[1])),
                (Some(0), Some(1)) | (Some(1), Some(0))
            )
        }
        ("v_and_b32", Fields::Valu(vf)) => vf.src.iter().any(|op| operand_const(op) == Some(1)),
        ("s_and_b32", Fields::Sop { src, .. }) => src.iter().any(|op| operand_const(op) == Some(1)),
        _ => false,
    }
}

/// Unwraps `lshl(24, raw_mask)` (or a constant shifted by 24) back to a dominating `RayVal`.
fn extract_shl24_source(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
) -> Option<RayVal> {
    if let Some(k) = value_const_u32(p, du, v) {
        if (k & 0x00FF_FFFF) == 0 && (k >> 24) != 0 {
            return Some(RayVal::Const(k >> 24));
        }
    }
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return None;
    };
    let inst = &p.blocks[b].insts[ii];
    match (inst.name(), &inst.fields) {
        ("v_lshlrev_b32", Fields::Valu(vf)) if operand_const(vf.src.first()?) == Some(24) => {
            match operand_ray_val(inst, vf.src.get(1)?)? {
                RayVal::Const(k) => Some(RayVal::Const(k & 0xFF)),
                RayVal::Value(rv) => resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, rv),
            }
        }
        ("s_lshl_b32", Fields::Sop { src, .. }) if operand_const(src.get(1)?) == Some(24) => {
            match operand_ray_val(inst, src.first()?)? {
                RayVal::Const(k) => Some(RayVal::Const(k & 0xFF)),
                RayVal::Value(rv) => resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, rv),
            }
        }
        _ => None,
    }
}

/// Extracts `(cull_flags, opaque_flags, dyn_cull_src, dyn_opaque_src, packed_flags_val)`
/// from uses of `inst_word1` (`InstanceNode +52`, bits 24..31 = `InstanceFlags`).
///
/// Supports both compile-time constant flags (`0/1/-1` cull, `0/4/8` opaque) and
/// dynamic DXR 1.1 `RayFlags` registers (`v_max_i32(-1, v_bfe_i32(ray_flags, 4, 2))`
/// and `v_cndmask_b32(inst_flags & 12, (ray_flags << 2) & 12, != 0)`).
#[allow(clippy::too_many_arguments)]
fn extract_cull_and_opaque_flags(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    inst_word1: Value,
) -> Option<(u32, u32, Option<Value>, Option<Value>, Value)> {
    let mut seeds = vec![inst_word1];
    let mut seen = HashSet::new();
    seen.insert(inst_word1);
    let mut idx = 0;
    while idx < seeds.len() {
        let cur = seeds[idx];
        idx += 1;
        for u in du.uses.get(&cur).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, _) if region_blocks.contains(&pb) => {
                    let pv = p.blocks[pb].phis[pi].value;
                    if seen.insert(pv) {
                        seeds.push(pv);
                    }
                }
                Use::Inst(ub, ui) if region_blocks.contains(&ub) => {
                    let uinst = &p.blocks[ub].insts[ui];
                    if matches!(uinst.name(), "v_mov_b32" | "s_mov_b32" | "s_lshr_b32" | "v_lshrrev_b32") {
                        if let Some(&(_, w)) = uinst.writes.first() {
                            if seen.insert(w) {
                                seeds.push(w);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut cull_parity_vals = Vec::new();
    for &s in &seeds {
        for u in du.uses.get(&s).into_iter().flatten() {
            let Use::Inst(ub, ui) = *u else { continue };
            if !region_blocks.contains(&ub) {
                continue;
            }
            let uinst = &p.blocks[ub].insts[ui];
            if matches!(uinst.name(), "v_xor_b32" | "s_xor_b32") {
                let Some(&(_, xw)) = uinst.writes.first() else { continue };
                for xu in du.uses.get(&xw).into_iter().flatten() {
                    let Use::Inst(xb, xi) = *xu else { continue };
                    let xinst = &p.blocks[xb].insts[xi];
                    if matches!(xinst.name(), "v_bfe_i32" | "s_bfe_i32") {
                        let Some(&(_, bw)) = xinst.writes.first() else { continue };
                        for bu in du.uses.get(&bw).into_iter().flatten() {
                            let Use::Inst(mb, mi) = *bu else { continue };
                            let minst = &p.blocks[mb].insts[mi];
                            if minst.name() == "v_mul_i32_i24" {
                                if let Some(&(_, mw)) = minst.writes.first() {
                                    cull_parity_vals.push(mw);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for parity in cull_parity_vals {
        for u in du.uses.get(&parity).into_iter().flatten() {
            let Use::Inst(ub, ui) = *u else { continue };
            let uinst = &p.blocks[ub].insts[ui];
            if uinst.name() != "v_mul_i32_i24" {
                continue;
            }
            let Fields::Valu(vf) = &uinst.fields else { continue };
            if vf.src.len() < 2 {
                continue;
            }
            let o0 = operand_ray_val(uinst, &vf.src[0]);
            let o1 = operand_ray_val(uinst, &vf.src[1]);
            let other = if o0 == Some(RayVal::Value(parity)) {
                o1
            } else if o1 == Some(RayVal::Value(parity)) {
                o0
            } else {
                continue;
            };
            let (cull_flag, dyn_cull) = match other {
                Some(RayVal::Const(0)) => (0, None),
                Some(RayVal::Const(1)) => (RAY_FLAG_CULL_BACK, None),
                Some(RayVal::Const(0xFFFF_FFFF)) => (RAY_FLAG_CULL_FRONT, None),
                Some(RayVal::Value(v)) => {
                    if let Some(k) = value_const_u32(p, du, v) {
                        match k {
                            0 => (0, None),
                            1 => (RAY_FLAG_CULL_BACK, None),
                            0xFFFF_FFFF => (RAY_FLAG_CULL_FRONT, None),
                            _ => return None,
                        }
                    } else if let Some(src_flags) = extract_dynamic_cull_rayflags(p, cfg, du, header, entry_pred, region_blocks, v) {
                        (0, Some(src_flags))
                    } else {
                        return None;
                    }
                }
                _ => continue,
            };
            let Some(&(_, cull_res)) = uinst.writes.first() else { continue };
            for cu in du.uses.get(&cull_res).into_iter().flatten() {
                let Use::Inst(cb, ci) = *cu else { continue };
                let cinst = &p.blocks[cb].insts[ci];
                let (opaque_op, combined) = match (cinst.name(), &cinst.fields) {
                    ("v_and_or_b32", Fields::Valu(cvf)) if cvf.src.len() >= 3 => {
                        let op = operand_ray_val(cinst, &cvf.src[2])?;
                        (op, cinst.writes.first()?.1)
                    }
                    ("v_and_b32", Fields::Valu(_)) => {
                        let aw = cinst.writes.first()?.1;
                        let mut found = None;
                        for au in du.uses.get(&aw).into_iter().flatten() {
                            let Use::Inst(ob, oi) = *au else { continue };
                            let oinst = &p.blocks[ob].insts[oi];
                            if oinst.name() == "v_or_b32" {
                                let Fields::Valu(ovf) = &oinst.fields else { continue };
                                let x0 = operand_ray_val(oinst, ovf.src.first()?);
                                let x1 = operand_ray_val(oinst, ovf.src.get(1)?);
                                let op = if x0 == Some(RayVal::Value(aw)) { x1? } else { x0? };
                                found = Some((op, oinst.writes.first()?.1));
                                break;
                            }
                        }
                        found?
                    }
                    _ => continue,
                };
                let (opaque_flag, dyn_opaque) = match opaque_op {
                    RayVal::Const(4) => (RAY_FLAG_FORCE_OPAQUE, None),
                    RayVal::Const(8) => (RAY_FLAG_FORCE_NON_OPAQUE, None),
                    RayVal::Const(0) => (0, None),
                    RayVal::Value(ov) => {
                        if let Some(k) = value_const_u32(p, du, ov) {
                            match k {
                                4 => (RAY_FLAG_FORCE_OPAQUE, None),
                                8 => (RAY_FLAG_FORCE_NON_OPAQUE, None),
                                0 => (0, None),
                                _ => return None,
                            }
                        } else if is_inst_flags_and_12(p, du, ov, &seeds) {
                            (0, None)
                        } else if let Some(src_op) = extract_dynamic_opaque_rayflags(
                            p, cfg, du, header, entry_pred, region_blocks, ov, &seeds,
                        ) {
                            (0, Some(src_op))
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                };
                let packed = find_packed_flags_val(p, du, combined).unwrap_or(combined);
                return Some((cull_flag, opaque_flag, dyn_cull, dyn_opaque, packed));
            }
        }
    }
    None
}

/// Matches `v_max_i32(-1, v_bfe_i32(ray_flags, 4, 2))` -> dominating `ray_flags` Value.
fn extract_dynamic_cull_rayflags(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
) -> Option<Value> {
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return None;
    };
    let inst = &p.blocks[b].insts[ii];
    if inst.name() != "v_max_i32" {
        return None;
    }
    let Fields::Valu(vf) = &inst.fields else { return None };
    if vf.src.first().and_then(operand_const) != Some(0xFFFF_FFFF) {
        return None;
    }
    let Some(RayVal::Value(bfe_v)) = vf.src.get(1).and_then(|op| operand_ray_val(inst, op)) else {
        return None;
    };
    let Some(Def::Inst(bb, bi, _)) = du.def.get(&bfe_v).copied() else {
        return None;
    };
    let binst = &p.blocks[bb].insts[bi];
    if binst.name() != "v_bfe_i32" {
        return None;
    }
    let Fields::Valu(bvf) = &binst.fields else { return None };
    if bvf.src.get(1).and_then(operand_const) != Some(4)
        || bvf.src.get(2).and_then(operand_const) != Some(2)
    {
        return None;
    }
    let Some(RayVal::Value(rf)) = bvf.src.first().and_then(|op| operand_ray_val(binst, op)) else {
        return None;
    };
    match resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, rf)? {
        RayVal::Value(dom_v) => Some(dom_v),
        RayVal::Const(_) => None,
    }
}

/// Matches `v_cndmask_b32(inst_flags & 12, (ray_flags << 2) & 12, != 0)` -> dominating `ray_flags` Value.
#[allow(clippy::too_many_arguments)]
fn extract_dynamic_opaque_rayflags(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
    seeds: &[Value],
) -> Option<Value> {
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return None;
    };
    let inst = &p.blocks[b].insts[ii];
    if inst.name() != "v_cndmask_b32" {
        return None;
    }
    let Fields::Valu(vf) = &inst.fields else { return None };
    let Some(RayVal::Value(a0)) = vf.src.first().and_then(|op| operand_ray_val(inst, op)) else {
        return None;
    };
    let Some(RayVal::Value(a1)) = vf.src.get(1).and_then(|op| operand_ray_val(inst, op)) else {
        return None;
    };
    if !is_inst_flags_and_12(p, du, a0, seeds) {
        return None;
    }
    // `a1 = v_and_b32(12, v_lshlrev_b32(2, ray_flags))`
    let Some(Def::Inst(ab, ai, _)) = du.def.get(&a1).copied() else {
        return None;
    };
    let ainst = &p.blocks[ab].insts[ai];
    if ainst.name() != "v_and_b32" {
        return None;
    }
    let Fields::Valu(avf) = &ainst.fields else { return None };
    if avf.src.first().and_then(operand_const) != Some(12) {
        return None;
    }
    let Some(RayVal::Value(shl_v)) = avf.src.get(1).and_then(|op| operand_ray_val(ainst, op)) else {
        return None;
    };
    let Some(Def::Inst(sb, si, _)) = du.def.get(&shl_v).copied() else {
        return None;
    };
    let sinst = &p.blocks[sb].insts[si];
    if sinst.name() != "v_lshlrev_b32" {
        return None;
    }
    let Fields::Valu(svf) = &sinst.fields else { return None };
    if svf.src.first().and_then(operand_const) != Some(2) {
        return None;
    }
    let Some(RayVal::Value(rf)) = svf.src.get(1).and_then(|op| operand_ray_val(sinst, op)) else {
        return None;
    };
    match resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, rf)? {
        RayVal::Value(dom_v) => Some(dom_v),
        RayVal::Const(_) => None,
    }
}

fn is_inst_flags_and_12(p: &Program, du: &DefUse, v: Value, seeds: &[Value]) -> bool {
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[ii];
    let ops: &[Operand] = match (inst.name(), &inst.fields) {
        ("v_and_b32", Fields::Valu(vf)) => &vf.src,
        ("s_and_b32", Fields::Sop { src, .. }) => src,
        _ => return false,
    };
    let mut has_12 = false;
    let mut has_seed = false;
    for op in ops {
        match operand_ray_val(inst, op) {
            Some(RayVal::Const(12)) => has_12 = true,
            Some(RayVal::Value(rv)) => {
                if value_const_u32(p, du, rv) == Some(12) {
                    has_12 = true;
                } else if seeds.contains(&rv) {
                    has_seed = true;
                }
            }
            _ => {}
        }
    }
    has_12 && has_seed
}

fn find_packed_flags_val(p: &Program, du: &DefUse, start: Value) -> Option<Value> {
    let mut cur = start;
    for _ in 0..6 {
        let mut next = None;
        for u in du.uses.get(&cur).into_iter().flatten() {
            let Use::Inst(b, ii) = *u else { continue };
            let inst = &p.blocks[b].insts[ii];
            if matches!(inst.name(), "v_lshlrev_b32" | "v_bfi_b32" | "v_readfirstlane_b32") {
                if let Some(&(_, w)) = inst.writes.first() {
                    next = Some(w);
                    break;
                }
            }
        }
        match next {
            Some(n) => cur = n,
            None => break,
        }
    }
    Some(cur)
}

/// Collects all SSA aliases of `root` propagated through phis and simple moves inside `region_blocks`.
fn collect_region_aliases(
    p: &Program,
    du: &DefUse,
    region_blocks: &HashSet<usize>,
    root: Value,
) -> HashSet<Value> {
    let mut seen = HashSet::new();
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        for u in du.uses.get(&v).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, _) if region_blocks.contains(&pb) => {
                    work.push(p.blocks[pb].phis[pi].value);
                }
                Use::Inst(ub, ui) if region_blocks.contains(&ub) => {
                    let inst = &p.blocks[ub].insts[ui];
                    if inst.name() == "v_mov_b32" && real_src_reads(p, inst).contains(&v) {
                        if let Some(&(_, w)) = inst.writes.first() {
                            work.push(w);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    seen
}

/// Locates the triangle hit test block `B_tri` and extracts `(B_tri, rcp_denom, hit_t, t_min)`.
fn find_triangle_hit_info(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    bvh_out: [Value; 4],
    tmax_phis: &HashSet<Value>,
) -> Result<(usize, Value, Value, RayVal), String> {
    let [t_num, t_denom, _, _] = bvh_out;
    let t_num_set = collect_region_aliases(p, du, region_blocks, t_num);
    let t_denom_set = collect_region_aliases(p, du, region_blocks, t_denom);
    // Find `rcp_denom = v_rcp_f32(t_denom_alias)` inside `region_blocks`.
    let mut hit_candidates = Vec::new();
    for &td in &t_denom_set {
        for u in du.uses.get(&td).into_iter().flatten() {
            let Use::Inst(b, ii) = *u else { continue };
            if !region_blocks.contains(&b) {
                continue;
            }
            let inst = &p.blocks[b].insts[ii];
            if inst.name() != "v_rcp_f32" || !real_src_reads(p, inst).contains(&td) {
                continue;
            }
            let Some(&(_, rcp)) = inst.writes.first() else { continue };
            for ru in du.uses.get(&rcp).into_iter().flatten() {
                let Use::Inst(mb, mi) = *ru else { continue };
                if mb != b {
                    continue;
                }
                let minst = &p.blocks[mb].insts[mi];
                if matches!(minst.name(), "v_mul_legacy_f32" | "v_mul_f32")
                    && real_src_reads(p, minst).iter().any(|rv| t_num_set.contains(rv))
                {
                    if let Some(&(_, hit_t)) = minst.writes.first() {
                        hit_candidates.push((b, rcp, hit_t));
                    }
                }
            }
        }
    }
    hit_candidates.sort_by_key(|&(b, rcp, ht)| (b, rcp.0, ht.0));
    hit_candidates.dedup();
    if hit_candidates.len() != 1 {
        return Err(format!("expected 1 hit_t computation, found {}", hit_candidates.len()));
    }
    let (tri_blk, rcp_denom, hit_t) = hit_candidates[0];

    // Extract `t_min` from the float compare on `hit_t` in `tri_blk` that is NOT against `tmax_phis`.
    let mut t_min: Option<RayVal> = None;
    for u in du.uses.get(&hit_t).into_iter().flatten() {
        let Use::Inst(cb, ci) = *u else { continue };
        if cb != tri_blk {
            continue;
        }
        let cinst = &p.blocks[cb].insts[ci];
        let cname = cinst.name();
        if !cname.starts_with("v_cmp_") || !cname.ends_with("_f32") {
            continue;
        }
        let Fields::Valu(vf) = &cinst.fields else { continue };
        if vf.src.len() < 2 {
            continue;
        }
        let o0 = operand_ray_val(cinst, &vf.src[0]);
        let o1 = operand_ray_val(cinst, &vf.src[1]);
        let other = if o0 == Some(RayVal::Value(hit_t)) {
            o1
        } else if o1 == Some(RayVal::Value(hit_t)) {
            o0
        } else {
            continue;
        };
        match other {
            Some(RayVal::Value(ov)) if tmax_phis.contains(&ov) => continue,
            Some(RayVal::Const(k)) => {
                t_min = Some(RayVal::Const(k));
                break;
            }
            Some(RayVal::Value(ov)) => {
                if let Some(rv) = resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, ov) {
                    t_min = Some(rv);
                    break;
                }
            }
            None => {}
        }
    }
    let t_min = t_min.ok_or_else(|| "could not extract t_min".to_owned())?;
    Ok((tri_blk, rcp_denom, hit_t, t_min))
}

/// Checks whether a value is computed as `v_mul_legacy_f32(rcp_denom, coord_num_alias)` (barycentric u/v).
fn find_bary_val(p: &Program, du: &DefUse, region_blocks: &HashSet<usize>, rcp_denom: Value, coord_num: Value) -> Option<Value> {
    let coord_set = collect_region_aliases(p, du, region_blocks, coord_num);
    for u in du.uses.get(&rcp_denom).into_iter().flatten() {
        let Use::Inst(b, ii) = *u else { continue };
        if !region_blocks.contains(&b) {
            continue;
        }
        let inst = &p.blocks[b].insts[ii];
        if matches!(inst.name(), "v_mul_legacy_f32" | "v_mul_f32")
            && real_src_reads(p, inst).iter().any(|rv| coord_set.contains(rv))
        {
            return inst.writes.first().map(|w| w.1);
        }
    }
    None
}

/// Finds the `HitKind` (`0xFE`/`0xFF`) value computed from `v_cmp_lt_f32(0, rcp_denom) -> v_cndmask_b32(0xff, 0xfe, _) -> v_xor_b32(_, bfe(flags, 1, 1))`.
fn find_front_face_val(p: &Program, du: &DefUse, region_blocks: &HashSet<usize>, rcp_denom: Value) -> Option<Value> {
    for u in du.uses.get(&rcp_denom).into_iter().flatten() {
        let Use::Inst(b, ii) = *u else { continue };
        if !region_blocks.contains(&b) {
            continue;
        }
        let inst = &p.blocks[b].insts[ii];
        if !matches!(inst.name(), "v_cmp_lt_f32" | "v_cmp_gt_f32") {
            continue;
        }
        let Some(&(_, cmp_w)) = inst.writes.first() else { continue };
        for cu in du.uses.get(&cmp_w).into_iter().flatten() {
            let Use::Inst(mb, mi) = *cu else { continue };
            let minst = &p.blocks[mb].insts[mi];
            if minst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(vf) = &minst.fields else { continue };
            let c0 = vf.src.first().and_then(operand_const);
            let c1 = vf.src.get(1).and_then(|op| match operand_ray_val(minst, op)? {
                RayVal::Const(k) => Some(k),
                RayVal::Value(v) => value_const_u32(p, du, v),
            });
            if matches!((c0, c1), (Some(0xFF), Some(0xFE)) | (Some(0xFE), Some(0xFF))) {
                let Some(&(_, mw)) = minst.writes.first() else { continue };
                for xu in du.uses.get(&mw).into_iter().flatten() {
                    let Use::Inst(xb, xi) = *xu else { continue };
                    let xinst = &p.blocks[xb].insts[xi];
                    if xinst.name() == "v_xor_b32" {
                        return xinst.writes.first().map(|w| w.1);
                    }
                }
                return Some(mw);
            }
        }
    }
    None
}

/// Core per-region structural analyzer for Template A (`bvh64`) and Template B (`bvh32` outer+inner).
fn analyze_region_structure(
    parts: &Parts,
    analysis_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
) -> Result<RegionCandidate, String> {
    let p = parts.p;
    let st = analysis_st;
    let header = region.outer.header;
    if region.outer.entries.len() != 1 {
        return Err(format!("expected 1 loop entry, found {}", region.outer.entries.len()));
    }
    let entry_pred = region.outer.entries[0];

    let (exit_target, exit_stubs) = resolve_single_exit(p, &region.outer)?;
    let mut region_blocks = region.outer.blocks.clone();
    region_blocks.extend(&exit_stubs);

    // Determine Template A vs Template B and identify outer/inner BVH instructions.
    let (is_template_a, outer_bvh, tri_bvh) = match &region.inner {
        None => {
            if region.bvh_sites.len() != 1 || !region.bvh_sites[0].1 {
                return Err("non-Template-A single-loop BVH region".to_owned());
            }
            (true, region.bvh_sites[0], region.bvh_sites[0])
        }
        Some(inlp) => {
            let outer_sites: Vec<(Site, bool)> = region
                .bvh_sites
                .iter()
                .copied()
                .filter(|&((b, _), _)| !inlp.blocks.contains(&b))
                .collect();
            let inner_sites: Vec<(Site, bool)> = region
                .bvh_sites
                .iter()
                .copied()
                .filter(|&((b, _), _)| inlp.blocks.contains(&b))
                .collect();
            if outer_sites.len() != 1 || inner_sites.len() != 1 || outer_sites[0].1 || inner_sites[0].1 {
                return Err("unexpected Template B BVH site layout".to_owned());
            }
            (false, outer_sites[0], inner_sites[0])
        }
    };

    // Resolve single table-sourced TLAS.
    let (tlas_load, table_slot, table_dword) =
        resolve_region_tlas(parts, du, region, outer_bvh, entry_pred)?;

    // Extract ray origin, direction, and t_max from outer BVH instruction.
    let outer_inst = &p.blocks[outer_bvh.0.0].insts[outer_bvh.0.1];
    let outer_addr = bvh_addr_values(outer_inst, outer_bvh.1)
        .ok_or_else(|| "unsupported image_bvh operand layout".to_owned())?;
    let base_idx = if outer_bvh.1 { 2 } else { 1 };
    let tmax_raw = outer_addr[base_idx];
    let orig_raw = [outer_addr[base_idx + 1], outer_addr[base_idx + 2], outer_addr[base_idx + 3]];
    let dir_raw = [outer_addr[base_idx + 4], outer_addr[base_idx + 5], outer_addr[base_idx + 6]];

    let t_max = resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, tmax_raw)
        .ok_or_else(|| "could not resolve world t_max".to_owned())?;
    let origin = [
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, orig_raw[0])
            .ok_or_else(|| "could not resolve origin.x".to_owned())?,
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, orig_raw[1])
            .ok_or_else(|| "could not resolve origin.y".to_owned())?,
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, orig_raw[2])
            .ok_or_else(|| "could not resolve origin.z".to_owned())?,
    ];
    let direction = [
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, dir_raw[0])
            .ok_or_else(|| "could not resolve dir.x".to_owned())?,
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, dir_raw[1])
            .ok_or_else(|| "could not resolve dir.y".to_owned())?,
        resolve_entry_ray_val(p, cfg, du, header, entry_pred, &region_blocks, dir_raw[2])
            .ok_or_else(|| "could not resolve dir.z".to_owned())?,
    ];

    // Collect all `t_max` header phi values (outer header + inner header in Template B).
    let mut tmax_phis = HashSet::new();
    tmax_phis.insert(tmax_raw);
    let tri_inst = &p.blocks[tri_bvh.0.0].insts[tri_bvh.0.1];
    let tri_addr = bvh_addr_values(tri_inst, tri_bvh.1)
        .ok_or_else(|| "unsupported inner image_bvh operands".to_owned())?;
    tmax_phis.insert(tri_addr[if tri_bvh.1 { 2 } else { 1 }]);
    let tri_node_ptr = tri_addr[0];

    // Extract InstanceNode +48 loads -> instance_mask, cull_flags, opaque_flags.
    let meta_loads = find_instance_meta_loads(parts, du, &region_blocks, is_template_a);
    if meta_loads.is_empty() {
        return Err("could not locate InstanceNode+48 metadata load".to_owned());
    }
    let instance_mask = meta_loads
        .iter()
        .find_map(|&(_, m)| extract_instance_mask(p, cfg, du, header, entry_pred, &region_blocks, m[0]))
        .ok_or_else(|| "could not extract instance_mask".to_owned())?;
    let (cull_flags, opaque_flags, dyn_cull_flags, dyn_opaque_flags, _packed_flags) = meta_loads
        .iter()
        .find_map(|&(_, m)| {
            extract_cull_and_opaque_flags(p, cfg, du, header, entry_pred, &region_blocks, m[1])
        })
        .ok_or_else(|| "could not extract cull/opaque ray flags".to_owned())?;

    // Extract triangle hit test info: `B_tri`, `rcp_denom`, `hit_t`, `t_min`, `bary_u`, `bary_v`, `front_face`.
    let tri_out = bvh_dst_values(tri_inst).ok_or_else(|| "missing image_bvh dst".to_owned())?;
    let (tri_blk, rcp_denom, hit_t, t_min) =
        find_triangle_hit_info(p, cfg, du, header, entry_pred, &region_blocks, tri_out, &tmax_phis)?;
    let bary_u = find_bary_val(p, du, &region_blocks, rcp_denom, tri_out[2]);
    let bary_v = find_bary_val(p, du, &region_blocks, rcp_denom, tri_out[3]);
    let front_face = find_front_face_val(p, du, &region_blocks, rcp_denom);

    let dyn_skip_opaque_flags =
        extract_dyn_skip_opaque_flags(p, cfg, du, header, entry_pred, &region_blocks);

    // Check if there is a non-opaque candidate callback (`B_dispatch -> CB_blocks -> B_commit_merge`).
    let mut cb_attr_loads: HashMap<Site, AttrLoad> = HashMap::new();
    let mut cb_eliminated: HashSet<Site> = HashSet::new();
    let (callback, has_opaque_check, opaque_accept_first) = detect_callback_and_commit_mode(
        parts,
        analysis_st,
        cfg,
        du,
        region,
        &region_blocks,
        is_template_a,
        &meta_loads,
        tlas_load,
        tri_blk,
        hit_t,
        bary_u,
        bary_v,
        front_face,
        &tmax_phis,
        &mut cb_attr_loads,
        &mut cb_eliminated,
    )?;

    let const_skip_opaque_flags = if callback.is_none() && dyn_skip_opaque_flags.is_none() {
        detect_pre_tri_const_cull_opaque(p, du, &region_blocks, tri_blk)
    } else {
        0
    };
    let mut const_ray_flags = cull_flags | opaque_flags | const_skip_opaque_flags;
    if callback.is_none() {
        // Pure opaque: ensure zero extra side-effect / texture / buffer ops in region_blocks.
        for &b in &region_blocks {
            for inst in &p.blocks[b].insts {
                let n = inst.name();
                if n.starts_with("buffer_")
                    || (n.starts_with("image_") && !n.starts_with("image_bvh"))
                    || n.starts_with("global_store")
                    || n.starts_with("global_atomic")
                    || n == "s_barrier"
                {
                    return Err(format!("pure-opaque loop contains unexpected op {n} in B{b}"));
                }
            }
        }
        // If shader commits all triangles unconditionally (no tri+48 opaque test and no
        // constant opacity culling), pass FORCE_OPAQUE.
        if !has_opaque_check
            && (const_ray_flags
                & (RAY_FLAG_FORCE_OPAQUE
                    | RAY_FLAG_FORCE_NON_OPAQUE
                    | RAY_FLAG_CULL_OPAQUE
                    | RAY_FLAG_CULL_NON_OPAQUE))
                == 0
        {
            const_ray_flags |= RAY_FLAG_FORCE_OPAQUE;
        }
        if opaque_accept_first {
            const_ray_flags |= RAY_FLAG_ACCEPT_FIRST_HIT;
        }
    } else if let Some(ref cb) = callback {
        if opaque_accept_first && cb.abort_on_commit {
            const_ray_flags |= RAY_FLAG_ACCEPT_FIRST_HIT;
        } else if opaque_accept_first && !cb.abort_on_commit && (const_ray_flags & RAY_FLAG_FORCE_NON_OPAQUE) == 0 {
            return Err("opaque aborts while callback does not".to_owned());
        }
    }

    // Determine canonical exit predecessor (live exit_target mask phis are verified in Pass 2
    // once other lifted regions' skipped blocks are known).
    let region_exit_preds: Vec<usize> = p.blocks[exit_target]
        .preds
        .iter()
        .copied()
        .filter(|pr| region_blocks.contains(pr))
        .collect();
    if region_exit_preds.is_empty() {
        return Err("exit_target has no predecessor in region".to_owned());
    }
    let canonical_exit_pred = region_exit_preds[0];
    let _ = st;

    let mut skipped_blocks = region_blocks.clone();
    if let Some(ref cb) = callback {
        for &b in &cb.blocks {
            skipped_blocks.remove(&b);
        }
    }

    Ok(RegionCandidate {
        tlas_key: (table_slot, table_dword),
        tlas_load,
        query: LiftedQuery {
            id: 0,
            tlas_slot: 0,
            header,
            exit_target,
            canonical_exit_pred,
            origin,
            direction,
            t_min,
            t_max,
            instance_mask,
            const_ray_flags,
            dyn_cull_flags,
            dyn_opaque_flags,
            dyn_skip_opaque_flags,
            callback,
            live_outs: Vec::new(),
            skipped_blocks,
        },
        region_blocks,
        cb_attr_loads,
        cb_eliminated,
        hit_t,
        bary_u,
        bary_v,
        front_face,
        tmax_phis,
        is_template_a,
        meta_loads,
        tri_node_ptr,
    })
}

/// Detects dynamic `RAY_FLAG_CULL_OPAQUE (0x40)` / `RAY_FLAG_CULL_NON_OPAQUE (0x80)` testing
/// (`v_cndmask_b32(0x80, 0x40, is_opaque) & ray_flags == 0`) inside `region_blocks`.
fn extract_dyn_skip_opaque_flags(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
) -> Option<Value> {
    for &b in region_blocks {
        for inst in &p.blocks[b].insts {
            if inst.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(vf) = &inst.fields else { continue };
            let c0 = vf.src.first().and_then(operand_const);
            let c1 = vf.src.get(1).and_then(operand_const);
            if !matches!((c0, c1), (Some(0x80), Some(0x40)) | (Some(0x40), Some(0x80))) {
                continue;
            }
            let Some(&(_, mw)) = inst.writes.first() else { continue };
            for u in du.uses.get(&mw).into_iter().flatten() {
                let Use::Inst(ub, ui) = *u else { continue };
                let uinst = &p.blocks[ub].insts[ui];
                if uinst.name() != "v_and_b32" {
                    continue;
                }
                for rv in real_src_reads(p, uinst) {
                    if rv != mw {
                        if let Some(RayVal::Value(entry_rf)) =
                            resolve_entry_ray_val(p, cfg, du, header, entry_pred, region_blocks, rv)
                        {
                            return Some(entry_rf);
                        }
                    }
                }
            }
        }
    }
    None
}

/// Checks whether `v` computes the console triangle+instance opacity expression
/// `(tri_hdr & 1) | inst_opaque_bits` (`v_and_or_b32(_, 1, _)` or `v_or_b32(v_and_b32(_, 1), _)`).
fn is_opaque_expr(p: &Program, du: &DefUse, v: Value) -> bool {
    let Some(Def::Inst(b, i, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[i];
    match (inst.name(), &inst.fields) {
        ("v_and_or_b32", Fields::Valu(vf)) => {
            vf.src.get(1).and_then(operand_const) == Some(1)
                || vf.src.first().and_then(operand_const) == Some(1)
        }
        ("v_or_b32", Fields::Valu(_)) => real_src_reads(p, inst).into_iter().any(|rv| {
            let Some(Def::Inst(ab, ai, _)) = du.def.get(&rv).copied() else {
                return false;
            };
            let ainst = &p.blocks[ab].insts[ai];
            ainst.name() == "v_and_b32"
                && matches!(
                    &ainst.fields,
                    Fields::Valu(avf)
                        if avf.src.first().and_then(operand_const) == Some(1)
                            || avf.src.get(1).and_then(operand_const) == Some(1)
                )
        }),
        _ => false,
    }
}

/// Evaluates whether a lane mask instruction computes `is_opaque == 1` (`Some(true)`)
/// or `is_opaque != 1` (`Some(false)`).
fn match_opaque_cmp_inst(p: &Program, du: &DefUse, inst: &Inst) -> Option<bool> {
    let is_eq = match inst.name() {
        "v_cmp_eq_u32" | "v_cmpx_eq_u32" => true,
        "v_cmp_ne_u32" | "v_cmpx_ne_u32" => false,
        _ => return None,
    };
    let Fields::Valu(vf) = &inst.fields else {
        return None;
    };
    let has_const_1 = vf.src.first().and_then(operand_const) == Some(1)
        || vf.src.get(1).and_then(operand_const) == Some(1);
    if !has_const_1 {
        return None;
    }
    if real_src_reads(p, inst)
        .into_iter()
        .any(|rv| is_opaque_expr(p, du, rv))
    {
        Some(is_eq)
    } else {
        None
    }
}

/// Traces a scalar lane mask SSA value back to a triangle opacity comparison.
/// Returns `Some(true)` if the mask is true for opaque triangles, `Some(false)` if
/// true for non-opaque triangles.
fn trace_opaque_cmp(p: &Program, du: &DefUse, v: Value, depth: u8) -> Option<bool> {
    if depth >= 6 {
        return None;
    }
    let Some(Def::Inst(b, i, _)) = du.def.get(&v).copied() else {
        return None;
    };
    let inst = &p.blocks[b].insts[i];
    if let Some(pol) = match_opaque_cmp_inst(p, du, inst) {
        return Some(pol);
    }
    match (inst.name(), &inst.fields) {
        ("s_not_b32" | "s_not_b64", _) => real_src_reads(p, inst)
            .into_iter()
            .find_map(|rv| trace_opaque_cmp(p, du, rv, depth + 1))
            .map(|pol| !pol),
        ("s_xor_b32" | "s_xor_b64", Fields::Sop { src, .. })
            if src.iter().any(|op| operand_const(op) == Some(0xFFFF_FFFF)) =>
        {
            real_src_reads(p, inst)
                .into_iter()
                .find_map(|rv| trace_opaque_cmp(p, du, rv, depth + 1))
                .map(|pol| !pol)
        }
        ("s_and_b32" | "s_and_b64" | "s_mov_b32" | "s_mov_b64", _) => real_src_reads(p, inst)
            .into_iter()
            .find_map(|rv| trace_opaque_cmp(p, du, rv, depth + 1)),
        _ => None,
    }
}

/// Detects a constant pre-triangle opacity-cull branch guarding `tri_blk`:
/// when a predecessor of `tri_blk` inside `region_blocks` tests
/// `is_opaque = ((tri_hdr & 1) | inst_opaque_bits) == 1` and skips `tri_blk` for
/// non-opaque triangles, returns `RAY_FLAG_CULL_NON_OPAQUE (0x80)` (or
/// `RAY_FLAG_CULL_OPAQUE (0x40)` when opaque triangles are skipped).
fn detect_pre_tri_const_cull_opaque(
    p: &Program,
    du: &DefUse,
    region_blocks: &HashSet<usize>,
    tri_blk: usize,
) -> u32 {
    for &pb in &p.blocks[tri_blk].preds {
        if !region_blocks.contains(&pb) {
            continue;
        }
        let crate::ir::Exit::Branch { taken, not_taken } = p.blocks[pb].exit else {
            continue;
        };
        if taken != tri_blk && not_taken != tri_blk {
            continue;
        }
        let skip_blk = if taken == tri_blk { not_taken } else { taken };
        if skip_blk == tri_blk || !region_blocks.contains(&skip_blk) {
            continue;
        }
        let Some(br) = p.blocks[pb].insts.last() else {
            continue;
        };
        let (cond_is_opaque, true_goes_to_tri) = match br.name() {
            "s_cbranch_execz" | "s_cbranch_execnz" => {
                let mut pol = None;
                for inst in p.blocks[pb].insts.iter().rev() {
                    if inst.write(Reg::S(EXEC)).is_none() {
                        continue;
                    }
                    pol = match inst.name() {
                        "v_cmpx_eq_u32" | "v_cmpx_ne_u32" => match_opaque_cmp_inst(p, du, inst),
                        "s_and_saveexec_b32" | "s_and_saveexec_b64" => real_src_reads(p, inst)
                            .into_iter()
                            .find_map(|rv| trace_opaque_cmp(p, du, rv, 0)),
                        "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => real_src_reads(p, inst)
                            .into_iter()
                            .find_map(|rv| trace_opaque_cmp(p, du, rv, 0))
                            .map(|b| !b),
                        _ => None,
                    };
                    break;
                }
                let t = (br.name() == "s_cbranch_execz" && not_taken == tri_blk)
                    || (br.name() == "s_cbranch_execnz" && taken == tri_blk);
                (pol, t)
            }
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let pol = p.blocks[pb]
                    .insts
                    .iter()
                    .rev()
                    .find_map(|inst| inst.write(Reg::S(VCC)))
                    .and_then(|v| trace_opaque_cmp(p, du, v, 0));
                let t = (br.name() == "s_cbranch_vccz" && not_taken == tri_blk)
                    || (br.name() == "s_cbranch_vccnz" && taken == tri_blk);
                (pol, t)
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let mut pol = None;
                for inst in p.blocks[pb].insts.iter().rev() {
                    if inst.write(Reg::Scc).is_none() {
                        continue;
                    }
                    pol = match (inst.name(), &inst.fields) {
                        (
                            "s_and_b32" | "s_and_b64" | "s_and_saveexec_b32"
                            | "s_and_saveexec_b64",
                            _,
                        ) => real_src_reads(p, inst)
                            .into_iter()
                            .find_map(|rv| trace_opaque_cmp(p, du, rv, 0)),
                        ("s_andn2_saveexec_b32" | "s_andn2_saveexec_b64", _) => {
                            real_src_reads(p, inst)
                                .into_iter()
                                .find_map(|rv| trace_opaque_cmp(p, du, rv, 0))
                                .map(|b| !b)
                        }
                        ("s_cmp_eq_u32" | "s_cmp_lg_u32", Fields::Sop { src, .. })
                            if src.iter().any(|op| operand_const(op) == Some(0)) =>
                        {
                            let invert = inst.name() == "s_cmp_eq_u32";
                            real_src_reads(p, inst)
                                .into_iter()
                                .find_map(|rv| trace_opaque_cmp(p, du, rv, 0))
                                .map(|b| if invert { !b } else { b })
                        }
                        _ => None,
                    };
                    break;
                }
                let t = (br.name() == "s_cbranch_scc0" && not_taken == tri_blk)
                    || (br.name() == "s_cbranch_scc1" && taken == tri_blk);
                (pol, t)
            }
            _ => (None, false),
        };
        if let Some(is_opq) = cond_is_opaque {
            let tri_runs_when_opaque = if true_goes_to_tri { is_opq } else { !is_opq };
            return if tri_runs_when_opaque {
                RAY_FLAG_CULL_NON_OPAQUE
            } else {
                RAY_FLAG_CULL_OPAQUE
            };
        }
    }
    0
}

/// Propagates live-out `init` value roots for one active region into the widened
/// (`extra_live_init_roots`) and exact unwidened (`unwidened_live_init_roots`) fixed-point
/// maps. When `unwidened_live_ctxs` is `Some(uw_ctxs)`, a `v_out` absent/empty in `uw_ctxs`
/// is proven dead in exact `analysis_st` and MUST NOT fall back to widened `live_ctxs`.
#[allow(clippy::too_many_arguments)]
fn propagate_live_out_init_roots(
    live_outs: &[(Value, LiveOutKind)],
    callback: Option<&Callback>,
    live_ctxs: &HashMap<Value, Vec<DemandCtx>>,
    unwidened_live_ctxs: Option<&HashMap<Value, Vec<DemandCtx>>>,
    fallback: &[DemandCtx],
    is_widened: bool,
    extra_live_init_roots: &mut HashMap<Value, Vec<DemandCtx>>,
    unwidened_live_init_roots: &mut HashMap<Value, Vec<DemandCtx>>,
) -> bool {
    let merge_roots = |map: &mut HashMap<Value, Vec<DemandCtx>>,
                       iv: Value,
                       ctxs: &[DemandCtx],
                       changed: &mut bool| {
        let entry = map.entry(iv).or_default();
        for &c in ctxs {
            if entry.iter().any(|e| e.subsumes(&c)) {
                continue;
            }
            entry.retain(|e| !c.subsumes(e));
            if entry.len() >= 32 {
                entry.clear();
                entry.push(DemandCtx::TOP);
            } else {
                entry.push(c);
            }
            *changed = true;
        }
    };
    let mut roots_changed = false;
    for &(v_out, kind) in live_outs {
        let init_rv = match kind {
            LiveOutKind::CommittedRayT { init }
            | LiveOutKind::CommittedBaryU { init }
            | LiveOutKind::CommittedBaryV { init }
            | LiveOutKind::CommittedFrontFace { init }
            | LiveOutKind::CommittedInstPtr { init }
            | LiveOutKind::CommittedTriPtr { init }
            | LiveOutKind::Passthrough(init) => Some(init),
            LiveOutKind::CallbackAccum(ai) => callback
                .and_then(|cb| cb.accums.get(ai))
                .map(|a| a.init),
            _ => None,
        };
        if let Some(RayVal::Value(iv)) = init_rv {
            let ctxs: &[DemandCtx] = live_ctxs
                .get(&v_out)
                .filter(|cs| !cs.is_empty())
                .map(|cs| cs.as_slice())
                .unwrap_or(fallback);
            merge_roots(extra_live_init_roots, iv, ctxs, &mut roots_changed);
            if is_widened {
                if let Some(uw_ctxs) = unwidened_live_ctxs {
                    if let Some(uctxs) = uw_ctxs.get(&v_out).filter(|cs| !cs.is_empty()) {
                        merge_roots(
                            unwidened_live_init_roots,
                            iv,
                            uctxs.as_slice(),
                            &mut roots_changed,
                        );
                    }
                } else {
                    merge_roots(unwidened_live_init_roots, iv, ctxs, &mut roots_changed);
                }
            }
        }
    }
    roots_changed
}

/// Pass 2: classifies all live-outs for a structurally proven region, ignoring dead
/// scratch phis in other surviving regions' skipped blocks.
#[allow(clippy::too_many_arguments)]
fn classify_region_live_outs(
    parts: &Parts,
    analysis_st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    phi_mask_users: &HashMap<Value, Vec<Value>>,
    meets: &mut crate::structure::FastMeets,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    other_ignored: &HashSet<usize>,
    extra_roots: &[(Value, DemandCtx)],
    unwidened_extra_roots: &[(Value, DemandCtx)],
    query: &LiftedQuery,
    hit_t: Value,
    bary_u: Option<Value>,
    bary_v: Option<Value>,
    front_face: Option<Value>,
    tmax_phis: &HashSet<Value>,
    is_template_a: bool,
    meta_loads: &[(Site, [Value; 4])],
    tri_node_ptr: Value,
) -> Result<
    (
        Vec<(Value, LiveOutKind)>,
        HashSet<Value>,
        HashSet<Value>,
        HashMap<Value, Vec<DemandCtx>>,
        Option<HashMap<Value, Vec<DemandCtx>>>,
    ),
    String,
> {
    let p = parts.p;
    let st = parts.st;
    let header = region.outer.header;
    let entry_pred = region.outer.entries[0];

    let (raw_live_outs, tied_live_outs, inactive_only, live_ctxs) = live_outs_of_region(
        p,
        analysis_st,
        parts.st,
        cfg,
        loop_idx,
        du,
        phi_mask_users,
        meets,
        header,
        entry_pred,
        region_blocks,
        other_ignored,
        extra_roots,
    );
    let mut live_outs = Vec::with_capacity(raw_live_outs.len() + tied_live_outs.len());
    let mut inst_ptr_defs = HashSet::new();
    let mut tri_ptr_defs = HashSet::new();

    // Precompute exact Template B outer-instance SGPR and inner-triangle VGPR node-pointer alias sets.
    let (tb_inst_aliases, tb_tri_aliases) = if !is_template_a {
        let mut ia = HashSet::new();
        if let Some(&(msite, _)) = meta_loads.first() {
            let min_inst = &p.blocks[msite.0].insts[msite.1];
            let mut work = real_src_reads(p, min_inst);
            let mut seen = HashSet::new();
            while let Some(v) = work.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(Def::Inst(db, di, _)) = du.def.get(&v).copied() {
                    let dinst = &p.blocks[db].insts[di];
                    if dinst.name() == "s_lshr_b32" {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            if src.get(1).and_then(operand_const) == Some(3) {
                                if let Some(RayVal::Value(s_inst)) = src.first().and_then(|op| operand_ray_val(dinst, op)) {
                                    ia.extend(collect_region_aliases(p, du, region_blocks, s_inst));
                                }
                            }
                        }
                    }
                    if matches!(dinst.name(), "s_add_u32" | "s_or_b32" | "s_lshl_b64" | "s_mov_b32" | "v_mov_b32" | "v_cndmask_b32" | "v_readfirstlane_b32") {
                        work.extend(real_src_reads(p, dinst));
                    }
                }
            }
        }
        // Also collect forward+backward aliases of `tri_node_ptr` inside `region_blocks`.
        let mut ta = collect_region_aliases(p, du, region_blocks, tri_node_ptr);
        if let Some(Def::Inst(db, di, _)) = du.def.get(&tri_node_ptr).copied() {
            let dinst = &p.blocks[db].insts[di];
            if dinst.name() == "v_mov_b32" {
                for rv in real_src_reads(p, dinst) {
                    ta.extend(collect_region_aliases(p, du, region_blocks, rv));
                }
            }
        }
        (ia, ta)
    } else {
        (HashSet::new(), HashSet::new())
    };

    struct UnwidenedFallbackState {
        real_set: HashSet<Value>,
        inactive_only: HashSet<Value>,
        live_ctxs: HashMap<Value, Vec<DemandCtx>>,
        header_active: Vec<crate::structure::Bool>,
        proven_sub_hc_cache:
            HashMap<crate::structure::Bool, HashMap<Value, crate::structure::Bool>>,
        reg_untouched_cache: HashMap<(crate::structure::Bool, Reg), bool>,
    }
    let mut unwidened_state: Option<UnwidenedFallbackState> = None;

    for (v, reg) in raw_live_outs {
        let inactive_passthrough = if inactive_only.contains(&v) && matches!(reg, Reg::V(_)) {
            resolve_inactive_vgpr_init(
                p,
                analysis_st,
                parts.st,
                cfg,
                du,
                header,
                entry_pred,
                region_blocks,
                v,
                reg,
            )
            .map(LiveOutKind::Passthrough)
        } else {
            None
        };
        let kind = inactive_passthrough
            .or_else(|| {
                classify_live_out(
                    p,
                    analysis_st,
                    parts.st,
                    cfg,
                    du,
                    region,
                    region_blocks,
                    header,
                    entry_pred,
                    v,
                    reg,
                    hit_t,
                    bary_u,
                    bary_v,
                    front_face,
                    tmax_phis,
                    query.callback.as_ref(),
                    is_template_a,
                    meta_loads,
                    &tb_inst_aliases,
                    &tb_tri_aliases,
                )
            })
            .or_else(|| {
                // Under branch widening (`WAVE32-FOLD` / `paired()`), every lane executes the
                // exact same sequence of active writes and reads as in unwidened `analysis_st`.
                // A VGPR live-out that only survives through widened downstream `select(exec,
                // new, old)` chains (e.g. post-query shader-binning loops) yet is dead on every
                // active `hc` lane in `analysis_st` and untouched inside `region` on every
                // inactive `!hc` lane is bit-identical to its dominating pre-region value on all
                // inactive lanes and unobservable on all active lanes (`Passthrough(init)`,
                // never zeroed as `DeadScratch`).
                if parts.st.wide == analysis_st.wide || !matches!(reg, Reg::V(_)) {
                    return None;
                }
                let uw = unwidened_state.get_or_insert_with(|| {
                    let (uw_real, _, uw_inactive, uw_ctxs) = live_outs_of_region(
                        p,
                        analysis_st,
                        analysis_st,
                        cfg,
                        loop_idx,
                        du,
                        phi_mask_users,
                        meets,
                        header,
                        entry_pred,
                        region_blocks,
                        other_ignored,
                        unwidened_extra_roots,
                    );
                    let real_set: HashSet<Value> = uw_real.into_iter().map(|(rv, _)| rv).collect();
                    let header_active = region_header_active_masks(
                        p,
                        analysis_st,
                        cfg,
                        du,
                        header,
                        entry_pred,
                        region_blocks,
                    );
                    UnwidenedFallbackState {
                        real_set,
                        inactive_only: uw_inactive,
                        live_ctxs: uw_ctxs,
                        header_active,
                        proven_sub_hc_cache: HashMap::new(),
                        reg_untouched_cache: HashMap::new(),
                    }
                });
                let dead_in_analysis = !uw.real_set.contains(&v);
                if !dead_in_analysis && !uw.inactive_only.contains(&v) {
                    return None;
                }
                let untouched = uw.header_active.iter().any(|&hc| {
                    region_reg_untouched_when_inactive(
                        p,
                        analysis_st,
                        meets,
                        region_blocks,
                        hc,
                        reg,
                        &mut uw.proven_sub_hc_cache,
                        &mut uw.reg_untouched_cache,
                    )
                });
                if !untouched {
                    return None;
                }
                let init_rv = resolve_inactive_vgpr_init(
                    p,
                    analysis_st,
                    parts.st,
                    cfg,
                    du,
                    header,
                    entry_pred,
                    region_blocks,
                    v,
                    reg,
                )?;
                Some(LiveOutKind::Passthrough(init_rv))
            })
        .ok_or_else(|| {
            let def_s = match du.def.get(&v) {
                Some(Def::Phi(pb, pi)) => format!("phi B{pb} args={:?}", p.blocks[*pb].phis[*pi].args.iter().map(|a| a.0).collect::<Vec<_>>()),
                Some(Def::Inst(ib, ii, _)) => format!("{} B{ib}.i{ii}", p.blocks[*ib].insts[*ii].name()),
                _ => "input".to_owned(),
            };
            if why_enabled() {
                // Collect up to 6 non-phi leaves inside `region_blocks` reaching `v`.
                let mut lwork = vec![v];
                let mut lseen = HashSet::new();
                let mut ldesc = Vec::new();
                while let Some(lv) = lwork.pop() {
                    if !lseen.insert(lv) {
                        continue;
                    }
                    let Some(db) = du.def_block(lv) else { continue };
                    if !region_blocks.contains(&db) {
                        if ldesc.len() < 8 {
                            ldesc.push(format!("ext:v{}@B{db}", lv.0));
                        }
                        continue;
                    }
                    match du.def.get(&lv).copied() {
                        Some(Def::Phi(pb, pi)) => {
                            for &a in &p.blocks[pb].phis[pi].args {
                                lwork.push(a);
                            }
                        }
                        Some(Def::Inst(ib, ii, _)) => {
                            let iinst = &p.blocks[ib].insts[ii];
                            let c = inst_const_u32(iinst);
                            let rs: Vec<u32> = real_src_reads(p, iinst).into_iter().map(|rv| rv.0).collect();
                            if ldesc.len() < 8 {
                                ldesc.push(format!("v{}={}@B{ib}.i{ii}(c={c:?},r={rs:?})", lv.0, iinst.name()));
                            }
                            if matches!(iinst.name(), "v_mov_b32" | "s_mov_b32" | "v_cndmask_b32") {
                                for r in real_src_reads(p, iinst) {
                                    lwork.push(r);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Trace up to 4 real post-loop Inst uses through phis.
                let mut uwork = vec![v];
                let mut useen = HashSet::new();
                let mut post_uses = Vec::new();
                while let Some(uv) = uwork.pop() {
                    if !useen.insert(uv) || post_uses.len() >= 4 {
                        continue;
                    }
                    for u in du.uses.get(&uv).into_iter().flatten() {
                        match *u {
                            Use::Inst(ub, ui) if !region_blocks.contains(&ub) => {
                                let ui_inst = &p.blocks[ub].insts[ui];
                                if real_src_reads(p, ui_inst).contains(&uv) {
                                    post_uses.push(format!("{}@B{ub}.i{ui}(v{})", ui_inst.name(), uv.0));
                                    if post_uses.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                            Use::Phi(upb, upi, _) if !region_blocks.contains(&upb) => {
                                uwork.push(p.blocks[upb].phis[upi].value);
                            }
                            _ => {}
                        }
                    }
                }
                let cb_ptrs = query.callback.as_ref().map(|c| (c.cand_inst_ptr, c.cand_tri_ptr, c.entry, c.end, c.end_stop, c.blocks.len()));
                let ctx_desc: Vec<String> = live_ctxs
                    .get(&v)
                    .into_iter()
                    .flatten()
                    .map(|c| {
                        if c.blk == usize::MAX {
                            "TOP".to_owned()
                        } else {
                            let negs: Vec<crate::structure::Bool> =
                                c.negs.iter().flatten().copied().collect();
                            format!("B{}(r={:?},g={:?},negs={negs:?})", c.blk, c.reach, c.guard)
                        }
                    })
                    .collect();
                let mut hcs: Vec<crate::structure::Bool> = Vec::new();
                if analysis_st.reach[header] != crate::structure::Bool::TRUE {
                    hcs.push(analysis_st.reach[header]);
                }
                if let Some(ep) = p.blocks[header]
                    .phis
                    .iter()
                    .find(|ph| matches!(ph.reg, Reg::S(c) if c == EXEC || c == EXEC + 1))
                    && let Some(epos) = p.blocks[header].preds.iter().position(|&pr| pr == entry_pred)
                {
                    if let Some(&entry_mask) = analysis_st.masks.get(&ep.args[epos])
                        && entry_mask != crate::structure::Bool::TRUE
                        && entry_mask != crate::structure::Bool::FALSE
                        && !hcs.contains(&entry_mask)
                    {
                        hcs.push(entry_mask);
                    }
                    if let Some(ma) = analysis_st.phi_masks.get(&ep.value) {
                        let em = ma[epos];
                        if em != crate::structure::Bool::TRUE && !hcs.contains(&em) {
                            hcs.push(em);
                        }
                    }
                }
                let mut hc_diag: Vec<String> = Vec::new();
                let mut tmp_meets = crate::structure::FastMeets::default();
                for &hc in &hcs {
                    let bad_dom: Vec<String> = analysis_st
                        .bools
                        .support(hc)
                        .into_iter()
                        .filter_map(|atom| {
                            let av = match atom {
                                crate::structure::Atom::Lane(av)
                                | crate::structure::Atom::Uniform(av)
                                | crate::structure::Atom::Phi(av)
                                | crate::structure::Atom::Quad(av)
                                | crate::structure::Atom::Opaque(av) => av,
                                crate::structure::Atom::Constant(_) => return None,
                            };
                            match du.def.get(&av).copied() {
                                Some(Def::Input(_)) => None,
                                Some(Def::Phi(db, _) | Def::Inst(db, _, _))
                                    if !region_blocks.contains(&db)
                                        && cfg.rpo[db] <= cfg.rpo[header] =>
                                {
                                    None
                                }
                                other => Some(format!("v{}@{other:?}", av.0)),
                            }
                        })
                        .collect();
                    if !bad_dom.is_empty() {
                        hc_diag.push(format!("hc={hc:?} drop_dom={bad_dom:?}"));
                        continue;
                    }
                    let mut fail_why = "pass_demand".to_owned();
                    if let Some(ctxs) = live_ctxs.get(&v) {
                        for c in ctxs {
                            if c.blk == usize::MAX || cfg.rpo[c.blk] < cfg.rpo[header] {
                                fail_why = format!("rpo@B{}", c.blk);
                                break;
                            }
                            if !bool_valid_forward(analysis_st, cfg, du, loop_idx, hc, header, c.blk) {
                                fail_why = format!("bvf@B{}", c.blk);
                                break;
                            }
                            if c.meet_with(&analysis_st.bools, &[(hc, true)], &mut tmp_meets) {
                                fail_why = format!("sat@B{}", c.blk);
                                break;
                            }
                        }
                    }
                    if fail_why == "pass_demand" {
                        // Also report first failing write site in `untouched` + proven phi count.
                        let mut cand_phis: Vec<(usize, Value, crate::structure::Bool)> = Vec::new();
                        for &rb in region_blocks {
                            for phi in &p.blocks[rb].phis {
                                if analysis_st.phi_masks.contains_key(&phi.value)
                                    && let Some(&ep_b) = analysis_st.masks.get(&phi.value)
                                    && ep_b != crate::structure::Bool::TRUE
                                    && ep_b != crate::structure::Bool::FALSE
                                {
                                    cand_phis.push((rb, phi.value, ep_b));
                                }
                            }
                        }
                        let raw_c = cand_phis.len();
                        loop {
                            let cmap: HashMap<Value, crate::structure::Bool> =
                                cand_phis.iter().map(|&(_, pv, pb)| (pv, pb)).collect();
                            let prev = cand_phis.len();
                            cand_phis.retain(|&(rb, pv, _)| {
                                let Some(ems) = analysis_st.phi_masks.get(&pv) else { return false };
                                let preds = &p.blocks[rb].preds;
                                ems.len() == preds.len()
                                    && preds.iter().enumerate().all(|(pi, &q)| {
                                        let em = ems[pi];
                                        let mut terms = edge_conditions(analysis_st, q, rb);
                                        if em != crate::structure::Bool::TRUE {
                                            terms.push((em, true));
                                        }
                                        let mut en: Vec<crate::structure::Bool> = Vec::new();
                                        for &(tb, _) in &terms {
                                            for atom in analysis_st.bools.support(tb) {
                                                if let crate::structure::Atom::Phi(av) = atom
                                                    && let Some(&pb) = cmap.get(&av)
                                                    && !en.contains(&pb)
                                                {
                                                    en.push(pb);
                                                }
                                            }
                                        }
                                        terms.push((hc, false));
                                        for pb in en {
                                            terms.push((pb, false));
                                        }
                                        !analysis_st.bools.meet_fast(&terms, 2048, &mut tmp_meets)
                                    })
                            });
                            if cand_phis.len() == prev {
                                break;
                            }
                        }
                        let pmap: HashMap<Value, crate::structure::Bool> =
                            cand_phis.iter().map(|&(_, pv, pb)| (pv, pb)).collect();
                        let mut bad_w = format!("untouched_ok(p={}/{raw_c})", pmap.len());
                        'outer_w: for &rb in region_blocks {
                            for (ii, inst) in p.blocks[rb].insts.iter().enumerate() {
                                if !inst.writes.iter().any(|&(wr, _)| wr == reg) {
                                    continue;
                                }
                                let mut terms = Vec::with_capacity(6);
                                if analysis_st.reach[rb] != crate::structure::Bool::TRUE {
                                    terms.push((analysis_st.reach[rb], true));
                                }
                                if let Some(gd) = analysis_st.guards[rb][ii] {
                                    terms.push((gd, true));
                                }
                                let mut en: Vec<crate::structure::Bool> = Vec::new();
                                for &(tb, _) in &terms {
                                    for atom in analysis_st.bools.support(tb) {
                                        if let crate::structure::Atom::Phi(av) = atom
                                            && let Some(&pb) = pmap.get(&av)
                                            && !en.contains(&pb)
                                        {
                                            en.push(pb);
                                        }
                                    }
                                }
                                terms.push((hc, false));
                                for pb in en {
                                    terms.push((pb, false));
                                }
                                if analysis_st.bools.meet_fast(&terms, 2048, &mut tmp_meets) {
                                    bad_w = format!(
                                        "touch@B{rb}.i{ii}({},r={:?},g={:?},p={}/{raw_c})",
                                        inst.name(),
                                        analysis_st.reach[rb],
                                        analysis_st.guards[rb][ii],
                                        pmap.len()
                                    );
                                    break 'outer_w;
                                }
                            }
                        }
                        fail_why = format!("pass_demand->{bad_w}");
                    }
                    hc_diag.push(format!("hc={hc:?}:{fail_why}"));
                }
                eprintln!(
                    "[HW-RT] live-out v{} ({reg:?}) H=B{header} tmplA={is_template_a} cb={cb_ptrs:?} inactive={} hcd=[{}] ctxs=[{}] hit_t={:?} bary=({bary_u:?},{bary_v:?}) ff={front_face:?} leaves=[{}] real_uses=[{}]",
                    v.0,
                    inactive_only.contains(&v),
                    hc_diag.join(";"),
                    ctx_desc.join(","),
                    hit_t,
                    ldesc.join("; "),
                    post_uses.join(", "),
                );
            }
            format!("unclassified live-out v{} ({reg:?}, def={def_s})", v.0)
        })?;
        match kind {
            LiveOutKind::CommittedInstPtr { .. } => {
                inst_ptr_defs.insert(v);
            }
            LiveOutKind::CommittedTriPtr { .. } => {
                tri_ptr_defs.insert(v);
            }
            _ => {}
        }
        live_outs.push((v, kind));
    }
    for (v, _) in tied_live_outs {
        live_outs.push((v, LiveOutKind::DeadScratch));
    }

    let exit_target = query.exit_target;
    // Verify live `exit_target` mask phis (ignoring unused mask phis that Lower never materializes).
    let canon_pos = p.blocks[exit_target]
        .preds
        .iter()
        .position(|&pr| pr == query.canonical_exit_pred)
        .unwrap();
    let mut live_mask_phis: HashSet<Value> = HashSet::new();
    let mut mwork: Vec<Value> = Vec::new();
    let seed_bool = |bv: crate::structure::Bool, set: &mut HashSet<Value>, q: &mut Vec<Value>| {
        for atom in st.bools.support(bv) {
            if let crate::structure::Atom::Phi(pv) = atom {
                if set.insert(pv) {
                    q.push(pv);
                }
            }
        }
    };
    for (b, blk) in p.blocks.iter().enumerate() {
        if region_blocks.contains(&b) || other_ignored.contains(&b) {
            continue;
        }
        for &g in &st.guards[b] {
            if let Some(bv) = g {
                seed_bool(bv, &mut live_mask_phis, &mut mwork);
            }
        }
        if let crate::structure::LaneExit::Branch { when, .. } = st.exits[b] {
            seed_bool(when, &mut live_mask_phis, &mut mwork);
        }
        for inst in &blk.insts {
            for &(_, r) in &inst.reads {
                if let Some(&bv) = st.masks.get(&r) {
                    seed_bool(bv, &mut live_mask_phis, &mut mwork);
                }
            }
        }
    }
    while let Some(pv) = mwork.pop() {
        if let Some(args) = st.phi_masks.get(&pv) {
            for &bv in args {
                seed_bool(bv, &mut live_mask_phis, &mut mwork);
            }
        }
    }
    for phi in &p.blocks[exit_target].phis {
        let is_live_mask = matches!(phi.reg, Reg::S(126 | 127)) || live_mask_phis.contains(&phi.value);
        if !is_live_mask {
            continue;
        }
        if let Some(mask_args) = st.phi_masks.get(&phi.value) {
            let bv = mask_args[canon_pos];
            for atom in st.bools.support(bv) {
                let av = match atom {
                    crate::structure::Atom::Lane(v)
                    | crate::structure::Atom::Uniform(v)
                    | crate::structure::Atom::Phi(v)
                    | crate::structure::Atom::Quad(v)
                    | crate::structure::Atom::Opaque(v) => Some(v),
                    crate::structure::Atom::Constant(_) => None,
                };
                if let Some(av) = av {
                    if du.def_block(av).is_some_and(|db| region_blocks.contains(&db)) {
                        return Err(format!("exit_target mask phi depends on loop-internal v{}", av.0));
                    }
                }
            }
        }
    }

    let region_exit_preds: Vec<usize> = p.blocks[exit_target]
        .preds
        .iter()
        .copied()
        .filter(|pr| region_blocks.contains(pr))
        .collect();
    if region_exit_preds.len() > 1 {
        let canon_pos = p.blocks[exit_target]
            .preds
            .iter()
            .position(|&pr| pr == query.canonical_exit_pred)
            .unwrap();
        let lo_map: HashMap<Value, LiveOutKind> = live_outs.iter().copied().collect();
        for phi in &p.blocks[exit_target].phis {
            if matches!(phi.reg, Reg::S(126 | 127) | Reg::Scc) {
                continue;
            }
            let canon_arg = phi.args[canon_pos];
            let canon_kind = lo_map.get(&canon_arg).copied();
            for &other_pred in &region_exit_preds {
                if other_pred == query.canonical_exit_pred {
                    continue;
                }
                let opos = p.blocks[exit_target]
                    .preds
                    .iter()
                    .position(|&pr| pr == other_pred)
                    .unwrap();
                let oarg = phi.args[opos];
                if oarg == canon_arg {
                    continue;
                }
                if let Some(ck) = canon_kind {
                    if lo_map.get(&oarg).copied() != Some(ck) {
                        return Err(format!(
                            "divergent exit_target phi v{} across region exit preds",
                            phi.value.0
                        ));
                    }
                }
            }
        }
    }

    let unwidened_live_ctxs = if let Some(s) = unwidened_state {
        Some(s.live_ctxs)
    } else if parts.st.wide != analysis_st.wide
        && !other_ignored.is_empty()
        && live_outs.iter().any(|&(_, kind)| {
            matches!(
                kind,
                LiveOutKind::CommittedRayT {
                    init: RayVal::Value(_)
                } | LiveOutKind::CommittedBaryU {
                    init: RayVal::Value(_)
                } | LiveOutKind::CommittedBaryV {
                    init: RayVal::Value(_)
                } | LiveOutKind::CommittedFrontFace {
                    init: RayVal::Value(_)
                } | LiveOutKind::CommittedInstPtr {
                    init: RayVal::Value(_)
                } | LiveOutKind::CommittedTriPtr {
                    init: RayVal::Value(_)
                } | LiveOutKind::Passthrough(RayVal::Value(_))
                    | LiveOutKind::CallbackAccum(_)
            )
        })
    {
        let (_, _, _, uw_ctxs) = live_outs_of_region(
            p,
            analysis_st,
            analysis_st,
            cfg,
            loop_idx,
            du,
            phi_mask_users,
            meets,
            header,
            entry_pred,
            region_blocks,
            other_ignored,
            unwidened_extra_roots,
        );
        Some(uw_ctxs)
    } else {
        None
    };
    Ok((
        live_outs,
        inst_ptr_defs,
        tri_ptr_defs,
        live_ctxs,
        unwidened_live_ctxs,
    ))
}

/// Detects whether the triangle hit path dispatches to a non-opaque candidate callback
/// (`B_dispatch -> CB_blocks -> B_commit_merge`) or performs pure-opaque commit, and
/// determines whether opaque hits abort traversal (`ACCEPT_FIRST_HIT`).
#[allow(clippy::too_many_arguments)]
fn detect_callback_and_commit_mode(
    parts: &Parts,
    analysis_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    is_template_a: bool,
    meta_loads: &[(Site, [Value; 4])],
    tlas_load: Site,
    tri_blk: usize,
    hit_t: Value,
    bary_u: Option<Value>,
    bary_v: Option<Value>,
    front_face: Option<Value>,
    tmax_phis: &HashSet<Value>,
    cb_attr_loads: &mut HashMap<Site, AttrLoad>,
    cb_eliminated: &mut HashSet<Site>,
) -> Result<(Option<Callback>, bool, bool), String> {
    let p = parts.p;
    let header = region.outer.header;
    let entry_pred = region.outer.entries[0];

    // Check if `tri_blk` branches to a `B_dispatch` block with an opaque/non-opaque split.
    let dispatch_blk = match p.blocks[tri_blk].exit {
        crate::ir::Exit::Branch { not_taken, .. } if region_blocks.contains(&not_taken) => {
            if is_opaque_dispatch_block(p, du, not_taken) {
                Some(not_taken)
            } else {
                None
            }
        }
        _ => None,
    };

    let Some(dispatch) = dispatch_blk else {
        // Check for an inline predicated non-opaque front-face `min(acc, hit_t)` callback
        // inside `tri_blk`'s hit block (branchless `v_cmpx_ne_u32(1, is_opaque)` ... `s_mov exec`).
        if let Some(inline_cb) = detect_inline_ff_min_t_callback(
            p,
            analysis_st,
            parts.st,
            cfg,
            du,
            region,
            region_blocks,
            tri_blk,
            hit_t,
            front_face,
            tmax_phis,
        ) {
            return Ok((Some(inline_cb), true, false));
        }
        // Pure opaque! Check if `tri_blk` sets the loop state to STOP on hit.
        let accept_first = detect_pure_opaque_accept_first(p, du, region, region_blocks, is_template_a, tri_blk);
        return Ok((None, false, accept_first));
    };

    // Callback dispatch found!
    let crate::ir::Exit::Branch {
        taken: merge_blk,
        not_taken: cb_entry,
    } = p.blocks[dispatch].exit
    else {
        return Err("callback dispatch block does not branch".to_owned());
    };
    if !region_blocks.contains(&merge_blk) || !region_blocks.contains(&cb_entry) {
        return Err("callback merge/entry outside loop".to_owned());
    }

    // Collect CB_blocks reachable from cb_entry without passing through merge_blk.
    let mut cb_set = HashSet::new();
    let mut stack = vec![cb_entry];
    while let Some(cur) = stack.pop() {
        if cur == merge_blk || !cb_set.insert(cur) {
            continue;
        }
        if !region_blocks.contains(&cur) {
            return Err(format!("callback escapes loop via B{cur}"));
        }
        for succ in p.blocks[cur].exit.successors() {
            if succ != merge_blk {
                stack.push(succ);
            }
        }
    }

    // Verify CB_blocks form a self-contained single-entry subgraph (internal waterfall
    // loops wholly inside `cb_set` with `succ != cb_entry` are lowered natively by `Lower`;
    // reject external entries or forbidden ops like nested `image_bvh*` / LDS / barrier).
    let mut cb_blocks: Vec<usize> = cb_set.iter().copied().collect();
    cb_blocks.sort_by_key(|&b| cfg.rpo[b]);
    let mut cb_ends = Vec::new();
    let mut needs_instance_waterfall = false;
    for &b in &cb_blocks {
        if b != cb_entry {
            for &pr in &p.blocks[b].preds {
                if !cb_set.contains(&pr) {
                    return Err(format!("callback block B{b} has external pred B{pr}"));
                }
            }
        }
        let mut is_self_waterfall = false;
        for succ in p.blocks[b].exit.successors() {
            if succ == merge_blk {
                cb_ends.push(b);
            } else if succ == cb_entry {
                return Err(format!("callback loops back to entry B{b} -> B{succ}"));
            } else if succ == b {
                is_self_waterfall = true;
            }
        }
        for inst in &p.blocks[b].insts {
            let n = inst.name();
            if n.starts_with("image_bvh")
                || n == "s_barrier"
                || matches!(inst.fields, Fields::Ds { .. })
                || n.starts_with("v_readlane")
                || n.starts_with("v_writelane")
                || n.starts_with("v_permlane")
                || n.starts_with("v_mbcnt")
            {
                return Err(format!("unsupported op {n} in callback B{b}"));
            }
            // A `v_readfirstlane_b32` outside an internal self-waterfall loop assumes wave-uniform
            // instance metadata (Template B outer loop), so wrap the callback in an instance waterfall.
            if n == "v_readfirstlane_b32" && !is_self_waterfall {
                needs_instance_waterfall = true;
            }
        }
    }
    cb_ends.sort_unstable();
    cb_ends.dedup();
    if cb_ends.len() != 1 || p.blocks[merge_blk].preds.len() != 2 {
        return Err(format!(
            "callback must have 1 end block and 2-pred merge (ends={cb_ends:?}, merge_preds={:?})",
            p.blocks[merge_blk].preds
        ));
    }
    let cb_end = cb_ends[0];

    // Find `end_stop` and `commit_cond` in `cb_end`: look for the `v_cmp_eq_u32` / `v_cmp_ne_u32`
    // driving `v_cndmask_b32` that selects between `tmax_phi` and `hit_t`!
    let (end_stop, commit_cond, cb_commit_mask, commit_on_true) =
        find_callback_commit_cond(p, du, cb_end, hit_t, tmax_phis)
            .ok_or_else(|| format!("could not find callback commit condition in B{cb_end}"))?;

    // Check abort_on_commit (callback) and opaque_accept_first (dispatch).
    let (opaque_accept_first, abort_on_commit) = detect_callback_abort_flags(
        p,
        du,
        region,
        region_blocks,
        is_template_a,
        dispatch,
        cb_end,
        merge_blk,
        cb_commit_mask,
    );

    // Identify candidate inst_ptr / tri_ptr values available at `dispatch` / `cb_entry`.
    let (cand_inst_ptr, cand_tri_ptr) = find_callback_candidate_ptrs(
        p,
        du,
        region,
        region_blocks,
        is_template_a,
        meta_loads,
        dispatch,
        cb_end,
        merge_blk,
        &cb_set,
        cb_commit_mask,
    );

    // Classify all `global_load_*` inside `cb_blocks` (up to `end_stop` in `cb_end`) as
    // Candidate* AttrLoads or dead `inst+60` BLAS_BASE_SHR8 loads!
    classify_callback_bvh_loads(
        parts,
        analysis_st,
        cfg,
        du,
        tlas_load,
        &cb_blocks,
        cb_end,
        end_stop,
        cand_inst_ptr,
        cand_tri_ptr,
        cb_attr_loads,
        cb_eliminated,
    )?;

    // Identify all values read by non-eliminated instructions in CB_blocks (up to `end_stop`)
    // that are defined inside `region_blocks \ cb_set`.
    let mut cand_map: HashSet<Value> = HashSet::new();
    cand_map.insert(hit_t);
    if let Some(u) = bary_u {
        cand_map.insert(u);
    }
    if let Some(v) = bary_v {
        cand_map.insert(v);
    }
    if let Some(ff) = front_face {
        cand_map.insert(ff);
    }
    if let Some(ip) = cand_inst_ptr {
        cand_map.insert(ip);
    }
    if let Some(tp) = cand_tri_ptr {
        cand_map.insert(tp);
    }

    // Collect eliminated addr-computation values inside callback (address temps only feeding cb_attr_loads / cb_eliminated).
    let mut cb_protected = HashSet::new();
    match commit_cond {
        CommitCond::EqConst { val, .. } | CommitCond::NeConst { val, .. } => {
            cb_protected.insert(val);
        }
    }
    // Also protect live callback accumulator outputs feeding `merge_blk` phis (including
    // `cb_end` `ii >= end_stop` commit-predicated `v_cndmask_b32` updates), since uses at
    // `merge_blk` or `ii >= end_stop` lie outside the lowered callback prefix.
    if let (Some(d_pos), Some(e_pos)) = (
        p.blocks[merge_blk].preds.iter().position(|&pr| pr == dispatch),
        p.blocks[merge_blk].preds.iter().position(|&pr| pr == cb_end),
    ) {
        let mut cb_live_reads: HashSet<Value> = HashSet::new();
        for &b in &cb_blocks {
            let limit = if b == cb_end { end_stop } else { p.blocks[b].insts.len() };
            for (ii, inst) in p.blocks[b].insts[..limit].iter().enumerate() {
                if cb_attr_loads.contains_key(&(b, ii)) || cb_eliminated.contains(&(b, ii)) {
                    continue;
                }
                for rv in real_src_reads(p, inst) {
                    cb_live_reads.insert(rv);
                }
            }
        }
        for phi in &p.blocks[merge_blk].phis {
            if matches!(phi.reg, Reg::S(126 | 127) | Reg::Scc) {
                continue;
            }
            let d_arg = phi.args[d_pos];
            let e_arg = phi.args[e_pos];
            if d_arg == e_arg || cand_map.contains(&d_arg) || tmax_phis.contains(&d_arg) {
                continue;
            }
            let is_cb_read_hdr = cb_live_reads.contains(&d_arg)
                && matches!(
                    du.def.get(&d_arg),
                    Some(&Def::Phi(pb, _))
                        if pb == header || region.inner.as_ref().is_some_and(|inlp| pb == inlp.header)
                );
            let mut has_post_use = is_cb_read_hdr;
            if !has_post_use {
                let mut uwork = vec![phi.value];
                let mut useen = HashSet::new();
                while let Some(cv) = uwork.pop() {
                    if !useen.insert(cv) {
                        continue;
                    }
                    for u in du.uses.get(&cv).into_iter().flatten() {
                        match *u {
                            Use::Phi(pb, pi, _) => {
                                let pv = p.blocks[pb].phis[pi].value;
                                if pv != d_arg {
                                    uwork.push(pv);
                                }
                            }
                            Use::Inst(ub, ui) => {
                                if region_blocks.contains(&ub) {
                                    continue;
                                }
                                let uinst = &p.blocks[ub].insts[ui];
                                if real_src_reads(p, uinst).contains(&cv) {
                                    has_post_use = true;
                                    break;
                                }
                                uwork.extend(guarded_tied_dst_outputs(analysis_st, uinst, ub, ui, cv));
                            }
                        }
                    }
                    if has_post_use {
                        break;
                    }
                }
            }
            if has_post_use {
                cb_protected.insert(e_arg);
                if let Some(Def::Inst(db, ii, _)) = du.def.get(&e_arg).copied()
                    && db == cb_end
                    && ii >= end_stop
                {
                    for rv in real_src_reads(p, &p.blocks[db].insts[ii]) {
                        cb_protected.insert(rv);
                    }
                }
            }
        }
    }
    let cb_loops = cfg.natural_loops(p);
    let cb_loop_idx = LoopIndex::build(p.blocks.len(), &cb_loops);
    let mut cb_meets = crate::structure::FastMeets::default();
    let cb_dead_addr = collect_callback_dead_addr_insts(
        p,
        analysis_st,
        cfg,
        &cb_loop_idx,
        du,
        &mut cb_meets,
        &cb_set,
        cb_end,
        end_stop,
        cb_attr_loads,
        cb_eliminated,
        &cb_protected,
    );
    cb_eliminated.extend(&cb_dead_addr);

    let mut accums: Vec<CallbackAccum> = Vec::new();
    let mut accum_set: HashSet<Value> = HashSet::new();
    let mut seeded_consts: Vec<(Value, RayVal)> = Vec::new();
    let mut seeded_set: HashSet<Value> = HashSet::new();
    let mut committed_ray_t_phi: Option<Value> = None;
    let mut committed_front_face_phi: Option<(Value, RayVal)> = None;

    for &b in &cb_blocks {
        let limit = if b == cb_end { end_stop } else { p.blocks[b].insts.len() };
        for (ii, inst) in p.blocks[b].insts[..limit].iter().enumerate() {
            if cb_attr_loads.contains_key(&(b, ii)) || cb_eliminated.contains(&(b, ii)) {
                continue;
            }
            for rv in real_src_reads(p, inst) {
                let Some(db) = du.def_block(rv) else { continue };
                if !region_blocks.contains(&db) || cb_set.contains(&db) {
                    continue;
                }
                if cand_map.contains(&rv) {
                    continue;
                }
                if tmax_phis.contains(&rv) {
                    committed_ray_t_phi = Some(rv);
                    continue;
                }
                if let Some(ff_v) = front_face
                    && let Some(ff_init) = check_committed_front_face_phi(
                        p,
                        analysis_st,
                        parts.st,
                        cfg,
                        du,
                        region,
                        header,
                        entry_pred,
                        region_blocks,
                        cb_end,
                        end_stop,
                        cb_commit_mask,
                        commit_on_true,
                        ff_v,
                        rv,
                    )
                {
                    committed_front_face_phi = Some((rv, ff_init));
                    continue;
                }
                // Check if `rv` is a loop-carried accumulator header phi updated inside CB_blocks FIRST,
                // so a read-modify-write accumulator is never misclassified as a loop-invariant constant.
                if let Some(acc) = check_callback_accumulator(
                    p,
                    analysis_st,
                    parts.st,
                    cfg,
                    du,
                    region,
                    header,
                    entry_pred,
                    region_blocks,
                    &cb_set,
                    cb_end,
                    end_stop,
                    cb_commit_mask,
                    commit_on_true,
                    merge_blk,
                    cb_eliminated,
                    rv,
                ) {
                    if accum_set.insert(rv) {
                        accums.push(acc);
                    }
                    continue;
                }
                // Check if `rv` is strictly loop-invariant (constant or pre-loop dominating value).
                if let Some(const_rv) = resolve_loop_invariant_val(
                    p,
                    analysis_st,
                    parts.st,
                    cfg,
                    du,
                    header,
                    region_blocks,
                    rv,
                ) {
                    if seeded_set.insert(rv) {
                        seeded_consts.push((rv, const_rv));
                    }
                    continue;
                }
                // Also allow `s_mov_b32 s <- exec` masks or simple copies of cand_* values.
                if let Some(Def::Inst(sb, si, _)) = du.def.get(&rv).copied() {
                    let sinst = &p.blocks[sb].insts[si];
                    if sinst.name() == "v_mov_b32" {
                        if let Some(src_v) = real_src_reads(p, sinst).into_iter().next() {
                            if cand_map.contains(&src_v) {
                                if seeded_set.insert(rv) {
                                    seeded_consts.push((rv, RayVal::Value(src_v)));
                                }
                                continue;
                            }
                        }
                    }
                }
                let def_desc = match du.def.get(&rv) {
                    Some(Def::Phi(pb, pi)) => format!(
                        "phi {:?} in B{pb} args={:?}",
                        p.blocks[*pb].phis[*pi].reg,
                        p.blocks[*pb].phis[*pi].args.iter().map(|a| a.0).collect::<Vec<_>>()
                    ),
                    Some(Def::Inst(ib, ii2, r)) => format!("{} ({r:?}) at B{ib}.i{ii2}", p.blocks[*ib].insts[*ii2].name()),
                    _ => "input".to_owned(),
                };
                return Err(format!(
                    "callback B{b}.i{ii} ({}) reads unproven traversal value v{} ({def_desc}) from B{db}",
                    inst.name(),
                    rv.0
                ));
            }
        }
    }

    // Also discover any accumulator written in CB_blocks whose header phi was not directly read
    // in CB_blocks (rare, e.g. write-only min/overwrite) by inspecting merge_blk's phis.
    // Only accept write-only accumulators that actually escape `region_blocks` to a live consumer!
    for phi in &p.blocks[merge_blk].phis {
        if matches!(phi.reg, Reg::S(126 | 127) | Reg::Scc) {
            continue;
        }
        let Some(d_pos) = p.blocks[merge_blk].preds.iter().position(|&pr| pr == dispatch) else {
            continue;
        };
        let Some(e_pos) = p.blocks[merge_blk].preds.iter().position(|&pr| pr == cb_end) else {
            continue;
        };
        let d_arg = phi.args[d_pos];
        let e_arg = phi.args[e_pos];
        if d_arg != e_arg
            && !accum_set.contains(&d_arg)
            && !seeded_set.contains(&d_arg)
            && !cand_map.contains(&d_arg)
            && !tmax_phis.contains(&d_arg)
        {
            let mut has_post_loop_use = false;
            let mut uwork = vec![phi.value];
            let mut useen = HashSet::new();
            while let Some(cv) = uwork.pop() {
                if !useen.insert(cv) {
                    continue;
                }
                for u in du.uses.get(&cv).into_iter().flatten() {
                    match *u {
                        Use::Phi(pb, pi, _) => {
                            let pv = p.blocks[pb].phis[pi].value;
                            if pv != d_arg {
                                uwork.push(pv);
                            }
                        }
                        Use::Inst(ub, ui) => {
                            if region_blocks.contains(&ub) {
                                continue;
                            }
                            let uinst = &p.blocks[ub].insts[ui];
                            if real_src_reads(p, uinst).contains(&cv) {
                                has_post_loop_use = true;
                                break;
                            }
                            uwork.extend(guarded_tied_dst_outputs(analysis_st, uinst, ub, ui, cv));
                        }
                    }
                }
                if has_post_loop_use {
                    break;
                }
            }
            if !has_post_loop_use {
                continue;
            }
            if let Some(acc) = check_callback_accumulator(
                p,
                analysis_st,
                parts.st,
                cfg,
                du,
                region,
                header,
                entry_pred,
                region_blocks,
                &cb_set,
                cb_end,
                end_stop,
                cb_commit_mask,
                commit_on_true,
                merge_blk,
                cb_eliminated,
                d_arg,
            ) {
                if accum_set.insert(d_arg) {
                    accums.push(acc);
                }
            }
        }
    }

    Ok((
        Some(Callback {
            entry: cb_entry,
            end: cb_end,
            blocks: cb_blocks,
            end_stop,
            inline_ff_min_t: None,
            cand_ray_t: Some(hit_t),
            cand_bary_u: bary_u,
            cand_bary_v: bary_v,
            cand_front_face: front_face,
            cand_inst_ptr,
            cand_tri_ptr,
            committed_ray_t_phi,
            committed_front_face_phi,
            needs_instance_waterfall,
            commit_cond,
            abort_on_commit,
            accums,
            seeded_consts,
        }),
        true,
        opaque_accept_first,
    ))
}

fn detect_inline_ff_min_t_callback(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    tri_blk: usize,
    hit_t: Value,
    front_face: Option<Value>,
    tmax_phis: &HashSet<Value>,
) -> Option<Callback> {
    let header = region.outer.header;
    let entry_pred = region.outer.entries[0];
    let hit_blk = match p.blocks[tri_blk].exit {
        crate::ir::Exit::Branch { not_taken, .. } if region_blocks.contains(&not_taken) => not_taken,
        _ => return None,
    };
    let blk = &p.blocks[hit_blk];
    if !matches!(blk.exit, crate::ir::Exit::Jump(_)) {
        return None;
    }
    // Must contain NO memory/side-effect ops.
    for inst in &blk.insts {
        let n = inst.name();
        if n.starts_with("buffer_")
            || n.starts_with("image_")
            || n.starts_with("global_")
            || n.starts_with("s_load")
            || n == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
        {
            return None;
        }
    }
    // Locate `v_and_or_b32(_, 1, _)` + `v_cmpx_ne_u32(1, _)` and matching `s_mov_b32 exec <- saved`.
    let has_and_or_1 = blk.insts.iter().any(|i| {
        i.name() == "v_and_or_b32"
            && matches!(&i.fields, Fields::Valu(vf) if vf.src.get(1).and_then(operand_const) == Some(1))
    });
    let cmpx_idx = blk.insts.iter().position(|i| {
        i.name() == "v_cmpx_ne_u32"
            && matches!(&i.fields, Fields::Valu(vf) if vf.src.first().and_then(operand_const) == Some(1))
    })?;
    if !has_and_or_1 {
        return None;
    }
    let restore_idx = blk.insts[cmpx_idx + 1..].iter().position(|i| {
        matches!(i.name(), "s_mov_b32" | "s_mov_b64")
            && matches!(&i.fields, Fields::Sop { dst: Some(Operand::Scalar { code: 126, .. }), .. })
    })? + cmpx_idx
        + 1;

    let ff_val = front_face?;
    let mut ff_mask: Option<Value> = None;
    let mut ff_is_eq_fe = true;
    for inst in &blk.insts[cmpx_idx + 1..restore_idx] {
        if matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_ne_u32") {
            let Fields::Valu(vf) = &inst.fields else { continue };
            if vf.src.len() < 2 {
                continue;
            }
            let a0 = operand_ray_val(inst, &vf.src[0]);
            let a1 = operand_ray_val(inst, &vf.src[1]);
            let is_ff_cmp = (a0 == Some(RayVal::Const(0xFE)) && a1 == Some(RayVal::Value(ff_val)))
                || (a1 == Some(RayVal::Const(0xFE)) && a0 == Some(RayVal::Value(ff_val)));
            if is_ff_cmp {
                ff_mask = inst.writes.first().map(|w| w.1);
                ff_is_eq_fe = inst.name() == "v_cmp_eq_u32";
                break;
            }
        }
    }
    let ff_mask = ff_mask?;

    // Find `v_min_f32(acc_phi, hit_t)` -> `min_val` inside the predicated slice.
    let mut acc_info: Option<(Value, Option<Value>, RayVal, Value)> = None;
    for inst in &blk.insts[cmpx_idx + 1..restore_idx] {
        if inst.name() != "v_min_f32" {
            continue;
        }
        let Fields::Valu(vf) = &inst.fields else { continue };
        if vf.src.len() < 2 {
            continue;
        }
        let a0 = operand_ray_val(inst, &vf.src[0]);
        let a1 = operand_ray_val(inst, &vf.src[1]);
        let acc_phi = if a0 == Some(RayVal::Value(hit_t)) {
            match a1 {
                Some(RayVal::Value(v)) => v,
                _ => continue,
            }
        } else if a1 == Some(RayVal::Value(hit_t)) {
            match a0 {
                Some(RayVal::Value(v)) => v,
                _ => continue,
            }
        } else {
            continue;
        };
        let Some(Def::Phi(pb, pi)) = du.def.get(&acc_phi).copied() else {
            continue;
        };
        let (init_arg, outer_phi) = if pb == header {
            let epos = p.blocks[pb].preds.iter().position(|&pr| pr == entry_pred)?;
            (p.blocks[pb].phis[pi].args[epos], None)
        } else if let Some(ref inlp) = region.inner
            && pb == inlp.header
        {
            let epos = p.blocks[pb].preds.iter().position(|pr| !inlp.blocks.contains(pr))?;
            let ia = p.blocks[pb].phis[pi].args[epos];
            let op = matches!(du.def.get(&ia), Some(&Def::Phi(opb, _)) if opb == header).then_some(ia);
            (ia, op)
        } else {
            continue;
        };
        let init = resolve_entry_ray_val_all_lanes(
            p,
            analysis_st,
            emit_st,
            cfg,
            du,
            header,
            entry_pred,
            region_blocks,
            init_arg,
        )?;
        let min_val = inst.writes.first()?.1;
        acc_info = Some((acc_phi, outer_phi, init, min_val));
        break;
    }
    let (acc_phi, outer_phi, init, min_val) = acc_info?;

    // Verify `v_cndmask_b32(acc_phi, min_val, ff_mask)` updates `acc_phi` AND
    // `v_cndmask_b32(hit_t, tmax_phi, ff_mask)` commits `hit_t` on the opposite predicate!
    let mut acc_upd: Option<(Value, bool)> = None;
    let mut commit_on_mask: Option<bool> = None;
    for inst in &blk.insts[cmpx_idx + 1..restore_idx] {
        if inst.name() != "v_cndmask_b32" || !real_src_reads(p, inst).contains(&ff_mask) {
            continue;
        }
        let Fields::Valu(vf) = &inst.fields else { continue };
        if vf.src.len() < 3 {
            continue;
        }
        let a0 = operand_ray_val(inst, &vf.src[0]);
        let a1 = operand_ray_val(inst, &vf.src[1]);
        if a0 == Some(RayVal::Value(acc_phi)) && a1 == Some(RayVal::Value(min_val)) {
            acc_upd = Some((inst.writes.first()?.1, true));
        } else if a0 == Some(RayVal::Value(min_val)) && a1 == Some(RayVal::Value(acc_phi)) {
            acc_upd = Some((inst.writes.first()?.1, false));
        }
        if a0 == Some(RayVal::Value(hit_t)) && matches!(a1, Some(RayVal::Value(tv)) if tmax_phis.contains(&tv)) {
            commit_on_mask = Some(false);
        } else if a1 == Some(RayVal::Value(hit_t)) && matches!(a0, Some(RayVal::Value(tv)) if tmax_phis.contains(&tv)) {
            commit_on_mask = Some(true);
        }
    }
    let (acc_upd_v, track_on_mask_true) = acc_upd?;
    let commit_on_mask_true = commit_on_mask?;
    // Commit and track-min must be complementary branches of the front-face predicate.
    if track_on_mask_true == commit_on_mask_true {
        return None;
    }
    let commit_on_front_face = commit_on_mask_true == ff_is_eq_fe;

    Some(Callback {
        entry: hit_blk,
        end: hit_blk,
        blocks: Vec::new(),
        end_stop: 0,
        inline_ff_min_t: Some(commit_on_front_face),
        cand_ray_t: Some(hit_t),
        cand_bary_u: None,
        cand_bary_v: None,
        cand_front_face: Some(ff_val),
        cand_inst_ptr: None,
        cand_tri_ptr: None,
        committed_ray_t_phi: None,
        committed_front_face_phi: None,
        needs_instance_waterfall: false,
        commit_cond: CommitCond::EqConst {
            val: ff_val,
            target: if commit_on_front_face { 0xFE } else { 0xFF },
        },
        abort_on_commit: false,
        accums: vec![CallbackAccum {
            header_phi: acc_phi,
            outer_phi,
            init,
            back_val: RayVal::Const(0),
            merge_back_val: acc_upd_v,
            on_commit_only: false,
        }],
        seeded_consts: Vec::new(),
    })
}

fn is_opaque_dispatch_block(p: &Program, du: &DefUse, b: usize) -> bool {
    let blk = &p.blocks[b];
    if !matches!(blk.exit, crate::ir::Exit::Branch { .. }) {
        return false;
    }
    // Form 1 (inline): `v_and_or_b32(_, 1, _)` + `v_cmpx_ne_u32(1, _)` in the dispatch block.
    let has_and_or_1 = blk.insts.iter().any(|i| {
        i.name() == "v_and_or_b32"
            && matches!(&i.fields, Fields::Valu(vf) if vf.src.get(1).and_then(operand_const) == Some(1))
    });
    let has_cmpx_ne_1 = blk.insts.iter().any(|i| {
        i.name() == "v_cmpx_ne_u32"
            && matches!(&i.fields, Fields::Valu(vf) if vf.src.first().and_then(operand_const) == Some(1))
    });
    if has_and_or_1 && has_cmpx_ne_1 {
        return true;
    }
    // Form 2 (hoisted): `s_and_saveexec_b32(s_xor_b32(is_opaque_mask, -1))` where `is_opaque_mask`
    // is `v_cmp_eq_u32(1, v_and_or_b32(_, 1, _))` computed in a dominating block (e.g. RTShadowTrace32HQ*).
    for inst in &blk.insts {
        if inst.name() != "s_and_saveexec_b32" {
            continue;
        }
        let Some(mask_v) = real_src_reads(p, inst).into_iter().next() else {
            continue;
        };
        let Some(Def::Inst(xb, xi, _)) = du.def.get(&mask_v).copied() else {
            continue;
        };
        let xinst = &p.blocks[xb].insts[xi];
        let is_not_op = match (xinst.name(), &xinst.fields) {
            ("s_xor_b32", Fields::Sop { src, .. }) => src.iter().any(|op| operand_const(op) == Some(0xFFFF_FFFF)),
            ("s_not_b32", _) => true,
            _ => false,
        };
        if !is_not_op {
            continue;
        }
        for rv in real_src_reads(p, xinst) {
            let Some(Def::Inst(cb, ci, _)) = du.def.get(&rv).copied() else {
                continue;
            };
            let cinst = &p.blocks[cb].insts[ci];
            if cinst.name() != "v_cmp_eq_u32" {
                continue;
            }
            let Fields::Valu(cvf) = &cinst.fields else { continue };
            if cvf.src.first().and_then(operand_const) != Some(1) {
                continue;
            }
            for crv in real_src_reads(p, cinst) {
                if let Some(Def::Inst(ab, ai, _)) = du.def.get(&crv).copied() {
                    let ainst = &p.blocks[ab].insts[ai];
                    if ainst.name() == "v_and_or_b32"
                        && matches!(&ainst.fields, Fields::Valu(avf) if avf.src.get(1).and_then(operand_const) == Some(1))
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Checks if a pure-opaque `tri_blk` writes STOP (`0` in Template A or Template B Form B,
/// `1` in Template B Form A) into the traversal termination register on a hit.
fn detect_pure_opaque_accept_first(
    p: &Program,
    du: &DefUse,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    is_template_a: bool,
    tri_blk: usize,
) -> bool {
    if !is_template_a {
        // Template B Form A: check if `tri_blk` writes constant `1` into the inner-loop abort
        // flag tested by `v_cmp_ne_u32 [0, abort_reg]` in the inner latch block.
        if let Some(ref inlp) = region.inner
            && let Some(&inner_latch) = inlp.latches.first()
        {
            let mut abort_reg = None;
            for inst in &p.blocks[inner_latch].insts {
                if inst.name() == "v_cmp_ne_u32" {
                    if let Fields::Valu(vf) = &inst.fields {
                        if vf.src.first().and_then(operand_const) == Some(0) {
                            if let Some(Operand::Vector { reg, .. }) = vf.src.get(1) {
                                abort_reg = Some(*reg);
                            }
                        }
                    }
                }
            }
            if let Some(areg) = abort_reg {
                let mut check_blks = vec![tri_blk];
                if let crate::ir::Exit::Branch { not_taken, .. } = p.blocks[tri_blk].exit {
                    if region_blocks.contains(&not_taken) {
                        check_blks.push(not_taken);
                    }
                }
                for cb in check_blks {
                    for inst in &p.blocks[cb].insts {
                        if let Some(w) = inst.write(Reg::V(areg)) {
                            if value_const_u32(p, du, w) == Some(1) {
                                return true;
                            }
                            if inst.name() == "v_cndmask_b32" {
                                if let Fields::Valu(vf) = &inst.fields {
                                    let c0 = vf.src.first().and_then(operand_const);
                                    let c1 = vf.src.get(1).and_then(operand_const);
                                    if matches!((c0, c1), (Some(1), Some(0)) | (Some(0), Some(1))) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let op_const_u32 = |inst: &Inst, op: &Operand| -> Option<u32> {
        match operand_ray_val(inst, op)? {
            RayVal::Const(k) => Some(k),
            RayVal::Value(v) => {
                if let Some(k) = value_const_u32(p, du, v) {
                    return Some(k);
                }
                if let Some(Def::Phi(pb, pi)) = du.def.get(&v).copied() {
                    let args = &p.blocks[pb].phis[pi].args;
                    let mut non_self = args.iter().copied().filter(|&a| a != v);
                    let first = value_const_u32(p, du, non_self.next()?)?;
                    if non_self.all(|a| value_const_u32(p, du, a) == Some(first)) {
                        return Some(first);
                    }
                }
                None
            }
        }
    };

    // Template A and Template B Form B: find the loop state SSA value (and register) tested
    // against `3` (continue) in the outer or inner latch blocks (or their immediate
    // predecessors inside `region_blocks`).
    let mut latch_check_blks = Vec::new();
    let inner_latches = region
        .inner
        .as_ref()
        .map(|inlp| inlp.latches.as_slice())
        .unwrap_or(&[]);
    for &lb in region.outer.latches.iter().chain(inner_latches.iter()) {
        if !latch_check_blks.contains(&lb) {
            latch_check_blks.push(lb);
        }
        for &pr in &p.blocks[lb].preds {
            if region_blocks.contains(&pr) && !latch_check_blks.contains(&pr) {
                latch_check_blks.push(pr);
            }
        }
    }
    let mut state_reg = None;
    let mut state_seeds = Vec::new();
    for lb in latch_check_blks {
        for inst in &p.blocks[lb].insts {
            if matches!(
                inst.name(),
                "v_cmpx_ne_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_u32"
            ) {
                if let Fields::Valu(vf) = &inst.fields {
                    let s0 = vf.src.first();
                    let s1 = vf.src.get(1);
                    let matched = if s0.and_then(|o| op_const_u32(inst, o)) == Some(3) {
                        s1
                    } else if s1.and_then(|o| op_const_u32(inst, o)) == Some(3) {
                        s0
                    } else {
                        None
                    };
                    if let Some(Operand::Vector { reg, .. }) = matched {
                        state_reg = Some(*reg);
                        if let Some(v) = inst.read(Reg::V(*reg)) {
                            state_seeds.push(v);
                        }
                    }
                }
            }
        }
    }
    // Trace the latch state SSA chain backward through Phis, `v_cndmask_b32`, and
    // `v_mov_b32` inside `region_blocks`: if `tri_blk` writes STOP (`0`) into that
    // chain (either via `v_cndmask_b32(0, 3)` / `(3, 0)` with inline or register
    // constants, or via `v_mov_b32(..., 0)` under a hit-narrowed EXEC mask), opaque
    // hits terminate traversal immediately.
    let mut visited = HashSet::new();
    let mut work = VecDeque::new();
    for v in state_seeds {
        if visited.insert(v) {
            work.push_back((v, 0u8));
        }
    }
    while let Some((cur_v, depth)) = work.pop_front() {
        if depth > 16 {
            continue;
        }
        let Some(def) = du.def.get(&cur_v).copied() else {
            continue;
        };
        match def {
            Def::Phi(pb, pi) if region_blocks.contains(&pb) => {
                for &arg in &p.blocks[pb].phis[pi].args {
                    if visited.insert(arg) {
                        work.push_back((arg, depth + 1));
                    }
                }
            }
            Def::Inst(ib, ii, _) if region_blocks.contains(&ib) => {
                let inst = &p.blocks[ib].insts[ii];
                if ib == tri_blk {
                    if inst.name() == "v_cndmask_b32" {
                        if let Fields::Valu(vf) = &inst.fields {
                            let c0 = vf.src.first().and_then(|o| op_const_u32(inst, o));
                            let c1 = vf.src.get(1).and_then(|o| op_const_u32(inst, o));
                            if matches!((c0, c1), (Some(0), Some(3)) | (Some(3), Some(0))) {
                                return true;
                            }
                        }
                    }
                    if value_const_u32(p, du, cur_v) == Some(0) {
                        return true;
                    }
                }
                if matches!(inst.name(), "v_cndmask_b32" | "v_mov_b32") {
                    for rv in real_src_reads(p, inst) {
                        if visited.insert(rv) {
                            work.push_back((rv, depth + 1));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    // Direct fallback when latch `state_reg` matches `tri_blk`'s `v_cndmask_b32` register.
    if is_template_a {
        for inst in &p.blocks[tri_blk].insts {
            if inst.name() == "v_cndmask_b32" {
                if let Fields::Valu(vf) = &inst.fields {
                    if let Some(Operand::Vector { reg, .. }) = vf.dst {
                        let c0 = vf.src.first().and_then(|o| op_const_u32(inst, o));
                        let c1 = vf.src.get(1).and_then(|o| op_const_u32(inst, o));
                        if state_reg.is_none_or(|sr| sr == reg)
                            && matches!((c0, c1), (Some(0), Some(3)) | (Some(3), Some(0)))
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

/// Finds `(end_stop, CommitCond, commit_mask_val, commit_on_true)` inside `cb_end`.
fn find_callback_commit_cond(
    p: &Program,
    du: &DefUse,
    cb_end: usize,
    hit_t: Value,
    tmax_phis: &HashSet<Value>,
) -> Option<(usize, CommitCond, Value, bool)> {
    let blk = &p.blocks[cb_end];
    // Find the `v_cndmask_b32` selecting between `tmax_phi` and `hit_t`.
    for inst in &blk.insts {
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(vf) = &inst.fields else { continue };
        if vf.src.len() < 3 {
            continue;
        }
        let a0 = operand_ray_val(inst, &vf.src[0]);
        let a1 = operand_ray_val(inst, &vf.src[1]);
        let commit_on_true = if matches!(a0, Some(RayVal::Value(v)) if tmax_phis.contains(&v))
            && a1 == Some(RayVal::Value(hit_t))
        {
            true
        } else if a0 == Some(RayVal::Value(hit_t))
            && matches!(a1, Some(RayVal::Value(v)) if tmax_phis.contains(&v))
        {
            false
        } else {
            continue;
        };
        let mask_val = match vf.src[2] {
            Operand::Scalar { code, .. } => inst.read(Reg::S(code))?,
            _ => continue,
        };
        let Some(Def::Inst(db, di, _)) = du.def.get(&mask_val).copied() else {
            continue;
        };
        if db != cb_end {
            continue;
        }
        let cmp = &p.blocks[db].insts[di];
        let Fields::Valu(cvf) = &cmp.fields else { continue };
        if cvf.src.len() < 2 {
            continue;
        }
        let c0 = operand_ray_val(cmp, &cvf.src[0])?;
        let c1 = operand_ray_val(cmp, &cvf.src[1])?;
        let (target, val) = match (c0, c1) {
            (RayVal::Const(k), RayVal::Value(v)) | (RayVal::Value(v), RayVal::Const(k)) => (k, v),
            _ => continue,
        };
        let is_eq = match cmp.name() {
            "v_cmp_eq_u32" => true,
            "v_cmp_ne_u32" => false,
            _ => continue,
        };
        let cond = if is_eq == commit_on_true {
            CommitCond::EqConst { val, target }
        } else {
            CommitCond::NeConst { val, target }
        };
        return Some((di, cond, mask_val, commit_on_true));
    }
    None
}

/// Checks whether opaque commit (`dispatch -> merge`) and callback commit (`cb_end -> merge`)
/// abort traversal.
#[allow(clippy::too_many_arguments)]
fn detect_callback_abort_flags(
    p: &Program,
    du: &DefUse,
    region: &BvhRegion,
    _region_blocks: &HashSet<usize>,
    is_template_a: bool,
    dispatch: usize,
    cb_end: usize,
    merge_blk: usize,
    cb_commit_mask: Value,
) -> (bool, bool) {
    let Some(d_pos) = p.blocks[merge_blk].preds.iter().position(|&pr| pr == dispatch) else {
        return (false, false);
    };
    let Some(e_pos) = p.blocks[merge_blk].preds.iter().position(|&pr| pr == cb_end) else {
        return (false, false);
    };
    if is_template_a {
        // Check if `merge_blk` has a phi for the loop-state VGPR set to 0 on commit.
        let mut state_reg = None;
        if let Some(&lb) = region.outer.latches.first() {
            for inst in &p.blocks[lb].insts {
                if inst.name() == "v_cmpx_ne_u32" {
                    if let Fields::Valu(vf) = &inst.fields {
                        if vf.src.first().and_then(operand_const) == Some(3) {
                            if let Some(Operand::Vector { reg, .. }) = vf.src.get(1) {
                                state_reg = Some(*reg);
                            }
                        }
                    }
                }
            }
        }
        let Some(sreg) = state_reg else { return (false, false) };
        for phi in &p.blocks[merge_blk].phis {
            if phi.reg == Reg::V(sreg) {
                let d_arg = phi.args[d_pos];
                let e_arg = phi.args[e_pos];
                let op_abort = value_const_u32(p, du, d_arg) == Some(0);
                let cb_abort = if let Some(Def::Inst(b, ii, _)) = du.def.get(&e_arg).copied() {
                    let inst = &p.blocks[b].insts[ii];
                    inst.name() == "v_cndmask_b32"
                        && real_src_reads(p, inst).contains(&cb_commit_mask)
                        && matches!(&inst.fields, Fields::Valu(vf) if vf.src.get(1).and_then(operand_const) == Some(0))
                } else {
                    false
                };
                return (op_abort, cb_abort);
            }
        }
        (false, false)
    } else {
        // Template B: check BOTH abort encodings in `merge_blk`:
        // Form A: inner-latch `v_cmp_ne_u32 [0, abort_reg]` (`1` = abort).
        // Form B: state register (`3` = continue, `0` = stop) like `RTShadowTrace32HQFarOnly` (`v63`).
        let Some(ref inlp) = region.inner else { return (false, false) };
        let Some(&inner_latch) = inlp.latches.first() else { return (false, false) };
        let mut abort_reg = None;
        for inst in &p.blocks[inner_latch].insts {
            if inst.name() == "v_cmp_ne_u32" {
                if let Fields::Valu(vf) = &inst.fields {
                    if vf.src.first().and_then(operand_const) == Some(0) {
                        if let Some(Operand::Vector { reg, .. }) = vf.src.get(1) {
                            abort_reg = Some(*reg);
                        }
                    }
                }
            }
        }
        if let Some(areg) = abort_reg {
            for phi in &p.blocks[merge_blk].phis {
                if phi.reg == Reg::V(areg) {
                    let d_arg = phi.args[d_pos];
                    let e_arg = phi.args[e_pos];
                    let op_abort = value_const_u32(p, du, d_arg) == Some(1);
                    let cb_abort = if let Some(Def::Inst(b, ii, _)) = du.def.get(&e_arg).copied() {
                        let inst = &p.blocks[b].insts[ii];
                        inst.name() == "v_cndmask_b32"
                            && real_src_reads(p, inst).contains(&cb_commit_mask)
                            && matches!(&inst.fields, Fields::Valu(vf) if vf.src.get(1).and_then(operand_const) == Some(1))
                    } else {
                        false
                    };
                    return (op_abort, cb_abort);
                }
            }
        }
        // Form B: `merge_blk` phi where dispatch writes `0` and `cb_end` writes `v_cndmask_b32(3, 0, cb_commit_mask)`.
        for phi in &p.blocks[merge_blk].phis {
            if !matches!(phi.reg, Reg::V(_)) {
                continue;
            }
            let d_arg = phi.args[d_pos];
            let e_arg = phi.args[e_pos];
            let op_stop = value_const_u32(p, du, d_arg) == Some(0);
            let cb_stop = if let Some(Def::Inst(b, ii, _)) = du.def.get(&e_arg).copied() {
                let inst = &p.blocks[b].insts[ii];
                inst.name() == "v_cndmask_b32"
                    && real_src_reads(p, inst).contains(&cb_commit_mask)
                    && matches!(
                        &inst.fields,
                        Fields::Valu(vf)
                            if vf.src.first().and_then(operand_const) == Some(3)
                                && vf.src.get(1).and_then(operand_const) == Some(0)
                    )
            } else {
                false
            };
            if op_stop && cb_stop {
                return (true, true);
            }
        }
        (false, false)
    }
}

/// Identifies `(cand_inst_ptr, cand_tri_ptr)` from `cb_end` commit selects AND directly
/// from the traversal blocks (`B17` in Template A, outer header node-ptr + inner `B37` in Template B)
/// so callbacks that do not commit pointers post-loop still identify both candidate pointers.
#[allow(clippy::too_many_arguments)]
fn find_callback_candidate_ptrs(
    p: &Program,
    du: &DefUse,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    is_template_a: bool,
    meta_loads: &[(Site, [Value; 4])],
    dispatch: usize,
    cb_end: usize,
    merge_blk: usize,
    cb_set: &HashSet<usize>,
    cb_commit_mask: Value,
) -> (Option<Value>, Option<Value>) {
    let mut cand_inst = None;
    let mut cand_tri = None;
    // 1. Inspect `v_cndmask_b32(_, cand_v, cb_commit_mask)` in `cb_end`.
    for inst in &p.blocks[cb_end].insts {
        if inst.name() != "v_cndmask_b32" || !real_src_reads(p, inst).contains(&cb_commit_mask) {
            continue;
        }
        let Fields::Valu(vf) = &inst.fields else { continue };
        let Some(RayVal::Value(cand_v)) = vf.src.get(1).and_then(|op| operand_ray_val(inst, op)) else {
            continue;
        };
        if matches!(vf.src[1], Operand::Scalar { .. }) {
            cand_inst = Some(cand_v);
            continue;
        }
        let mut is_tri = false;
        let mut is_inst = false;
        for u in du.uses.get(&cand_v).into_iter().flatten() {
            let Use::Inst(ub, ui) = *u else { continue };
            if !cb_set.contains(&ub) {
                continue;
            }
            let uinst = &p.blocks[ub].insts[ui];
            if uinst.name() == "v_and_b32" {
                if let Fields::Valu(uvf) = &uinst.fields {
                    if uvf.src.iter().any(|op| operand_const(op) == Some(7)) {
                        is_tri = true;
                    }
                }
            }
            if uinst.name() == "v_lshrrev_b32" {
                if let Fields::Valu(uvf) = &uinst.fields {
                    if uvf.src.first().and_then(operand_const) == Some(3) {
                        if let Some(&(_, shr)) = uinst.writes.first() {
                            if flows_to_tlas_add(p, du, shr) {
                                is_inst = true;
                            } else {
                                is_tri = true;
                            }
                        }
                    }
                }
            }
        }
        if is_tri && !is_inst {
            cand_tri = Some(cand_v);
        } else if is_inst && !is_tri {
            cand_inst = Some(cand_v);
        }
    }
    // 2. Fallback: scan every value defined outside `cb_set` (inside `region_blocks`) that is
    //    read inside `cb_set` as `lshr(3, ptr) -> lshl64(6, _)` or `ptr & 7`!
    if cand_inst.is_none() || cand_tri.is_none() {
        for &b in cb_set {
            for inst in &p.blocks[b].insts {
                if inst.name() == "v_lshrrev_b32" {
                    if let Fields::Valu(vf) = &inst.fields {
                        if vf.src.first().and_then(operand_const) == Some(3) {
                            if let Some(RayVal::Value(ptr_v)) = vf.src.get(1).and_then(|op| operand_ray_val(inst, op)) {
                                if du.def_block(ptr_v).is_some_and(|db| region_blocks.contains(&db) && !cb_set.contains(&db)) {
                                    if let Some(&(_, shr)) = inst.writes.first() {
                                        if flows_to_tlas_add(p, du, shr) {
                                            cand_inst.get_or_insert(ptr_v);
                                        } else {
                                            cand_tri.get_or_insert(ptr_v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // 3. Fallback: trace backward from `meta_loads[0]`'s address chain to find `cand_inst`
    //    (Template B `s_lshr_b32(S_inst, 3)` in outer header, or Template A `v_lshrrev_b32(3, V_inst)`
    //    when `inst_addr` was precomputed in traversal blocks outside `cb_set`).
    if cand_inst.is_none() {
        if let Some(&(msite, _)) = meta_loads.first() {
            let min_inst = &p.blocks[msite.0].insts[msite.1];
            let mut work = real_src_reads(p, min_inst);
            let mut seen = HashSet::new();
            while let Some(v) = work.pop() {
                if !seen.insert(v) {
                    continue;
                }
                if let Some(Def::Inst(db, di, _)) = du.def.get(&v).copied() {
                    let dinst = &p.blocks[db].insts[di];
                    if !is_template_a && dinst.name() == "s_lshr_b32" {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            if src.get(1).and_then(operand_const) == Some(3) {
                                if let Some(RayVal::Value(s_inst)) = src.first().and_then(|op| operand_ray_val(dinst, op)) {
                                    cand_inst = Some(s_inst);
                                    break;
                                }
                            }
                        }
                    } else if is_template_a && dinst.name() == "v_lshrrev_b32" {
                        if let Fields::Valu(vf) = &dinst.fields {
                            if vf.src.first().and_then(operand_const) == Some(3) {
                                if let Some(RayVal::Value(v_inst)) = vf.src.get(1).and_then(|op| operand_ray_val(dinst, op)) {
                                    cand_inst = Some(v_inst);
                                    break;
                                }
                            }
                        }
                    }
                    if matches!(
                        dinst.name(),
                        "s_add_u32" | "s_or_b32" | "s_lshl_b64" | "s_mov_b32"
                            | "v_add_co_u32" | "v_or_b32" | "v_lshlrev_b64"
                            | "v_mov_b32" | "v_cndmask_b32" | "v_readfirstlane_b32"
                    ) {
                        for rv in real_src_reads(p, dinst) {
                            work.push(rv);
                        }
                    }
                }
            }
        }
    }
    let _ = (region, dispatch, merge_blk);
    (cand_inst, cand_tri)
}

/// Checks if `shr3_val = ptr >> 3` is shifted left 6 and added to a scalar SGPR base (TLAS VA).
fn flows_to_tlas_add(p: &Program, du: &DefUse, shr3_val: Value) -> bool {
    for u in du.uses.get(&shr3_val).into_iter().flatten() {
        let Use::Inst(b, ii) = *u else { continue };
        let inst = &p.blocks[b].insts[ii];
        if inst.name() == "v_lshlrev_b64" {
            for &(_, w) in &inst.writes {
                for au in du.uses.get(&w).into_iter().flatten() {
                    let Use::Inst(ab, ai) = *au else { continue };
                    let ainst = &p.blocks[ab].insts[ai];
                    if ainst.name() == "v_add_co_u32" {
                        if let Fields::Valu(vf) = &ainst.fields {
                            if vf.src.iter().any(|op| matches!(op, Operand::Scalar { code, .. } if *code <= 105)) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

/// Result of tracing a BVH `global_load_*` address expression backward through `addr` and `saddr`.
struct TracedBvhAddr {
    off_accum: u32,
    found_tlas: bool,
    found_inst_ptrs: BTreeSet<usize>,
    found_tri_ptrs: BTreeSet<usize>,
    found_blas_sites: Vec<Site>,
    found_blas_qs: BTreeSet<usize>,
    saw_prim_index_formula: bool,
    saw_prim_index_delta: bool,
    tri_vert_off_val: Option<Value>,
    stops: Vec<String>,
    chain: Vec<String>,
}

/// Traces a `global_load_*` address backward through BOTH `addr` (VGPR) and `saddr` (SGPR base),
/// accumulating small byte offsets and matching TLAS, InstanceNode, TriangleNode, and BLAS-base
/// provenance. Shared between `is_inst_plus_60_load` and `classify_bvh_global_load`.
#[allow(clippy::too_many_arguments)]
fn trace_bvh_load_addr(
    p: &Program,
    st: &crate::structure::Structured,
    emit_st: Option<&crate::structure::Structured>,
    du: &DefUse,
    tlas_loads: &HashSet<Site>,
    inst_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    blas_base_loads: &HashMap<Value, (Site, BTreeSet<usize>)>,
    site: Site,
    dwords: u32,
) -> Option<TracedBvhAddr> {
    let inst = &p.blocks[site.0].insts[site.1];
    let Fields::Flat {
        addr,
        saddr,
        offset,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let base_off = u32::try_from(*offset).ok()?;
    let addr_lo = match *addr {
        Some(Operand::Vector { reg: areg, .. }) => inst.read(Reg::V(areg)),
        _ => None,
    };
    let saddr_lo = match *saddr {
        Some(Operand::Scalar { code, .. }) if code <= 105 => inst.read(Reg::S(code)),
        _ => None,
    };
    if addr_lo.is_none() && saddr_lo.is_none() {
        return None;
    }

    let mut off_accum = base_off;
    let mut seen = HashSet::new();
    let mut found_blas_sites: Vec<Site> = Vec::new();
    let mut found_blas_qs: BTreeSet<usize> = BTreeSet::new();
    let mut found_inst_ptrs: BTreeSet<usize> = BTreeSet::new();
    let mut found_tri_ptrs: BTreeSet<usize> = BTreeSet::new();
    let mut found_tlas = false;
    let mut saw_prim_index_formula = false;
    let mut saw_prim_index_delta = false;
    let mut tri_vert_off_val: Option<Value> = None;
    let mut stops: Vec<String> = Vec::new();
    let mut chain: Vec<String> = Vec::new();
    let trace_stops = why_enabled();

    let mut work: Vec<(Value, bool)> = Vec::new();
    if let Some(sv) = saddr_lo {
        work.push((sv, true));
    }
    if let Some(av) = addr_lo {
        work.push((av, true));
    }

    let push_additive = |dinst: &Inst,
                         op: &Operand,
                         allow_off: bool,
                         off_accum: &mut u32,
                         work: &mut Vec<(Value, bool)>| {
        match operand_ray_val(dinst, op) {
            Some(RayVal::Const(k)) if allow_off && k < 128 => {
                *off_accum += k;
            }
            Some(RayVal::Value(rv)) => {
                if allow_off {
                    if let Some(k) = value_const_u32(p, du, rv) {
                        if k > 0 && k < 128 {
                            *off_accum += k;
                            return;
                        }
                    }
                }
                work.push((rv, allow_off));
            }
            _ => {}
        }
    };

    while let Some((v, allow_off)) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if trace_stops && chain.len() < 16 {
            let tag = match du.def.get(&v).copied() {
                Some(Def::Inst(db, di, _)) => {
                    let di_inst = &p.blocks[db].insts[di];
                    let c = inst_const_u32(di_inst);
                    let g = u8::from(st.guards[db][di].is_some());
                    format!("v{}={}@B{db}.i{di}(c={c:?},g={g},ao={})", v.0, di_inst.name(), u8::from(allow_off))
                }
                Some(Def::Phi(pb, pi)) => format!(
                    "v{}=phi@B{pb}({:?})[{}]",
                    v.0,
                    p.blocks[pb].phis[pi].reg,
                    p.blocks[pb].phis[pi]
                        .args
                        .iter()
                        .map(|a| a.0.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ),
                Some(Def::Input(r)) => format!("v{}=in({r:?})", v.0),
                None => format!("v{}=none", v.0),
            };
            chain.push(tag);
        }
        if let Some(qs) = inst_ptr_map.get(&v) {
            found_inst_ptrs.extend(qs);
            continue;
        }
        if let Some(qs) = tri_ptr_map.get(&v) {
            found_tri_ptrs.extend(qs);
            continue;
        }
        if let Some((bsite, qs)) = blas_base_loads.get(&v) {
            if !found_blas_sites.contains(bsite) {
                found_blas_sites.push(*bsite);
            }
            found_blas_qs.extend(qs);
            continue;
        }
        if allow_off && !tri_ptr_map.is_empty() {
            if is_prim_index_offset_expr(p, st, du, v, tri_ptr_map, &mut found_tri_ptrs) {
                saw_prim_index_formula = true;
                continue;
            }
            if is_prim_index_delta_expr(p, st, du, v, tri_ptr_map, &mut found_tri_ptrs) {
                saw_prim_index_delta = true;
                continue;
            }
        }
        if allow_off && dwords == 3 && is_mul12_vertex_offset(p, du, v) {
            tri_vert_off_val = Some(v);
            continue;
        }
        let Some(def) = du.def.get(&v).copied() else {
            if trace_stops && stops.len() < 8 {
                stops.push(format!("nodef(v{})", v.0));
            }
            continue;
        };
        match def {
            Def::Inst(db, di, _) => {
                if tlas_loads.contains(&(db, di)) {
                    found_tlas = true;
                    continue;
                }
                let dinst = &p.blocks[db].insts[di];
                let dn = dinst.name();
                match dn {
                    "v_or_b32" | "s_or_b32" | "v_or3_b32"
                    | "v_add_co_u32" | "v_add_nc_u32" | "s_add_u32" | "s_add_i32" | "v_add3_u32" => {
                        let ops: &[Operand] = match &dinst.fields {
                            Fields::Valu(vf) => &vf.src,
                            Fields::Sop { src, .. } => src,
                            _ => continue,
                        };
                        for op in ops {
                            push_additive(dinst, op, allow_off, &mut off_accum, &mut work);
                        }
                    }
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let Fields::Valu(vf) = &dinst.fields else { continue };
                        let mut handled_src0 = false;
                        if allow_off
                            && !tri_ptr_map.is_empty()
                            && vf.src.get(1).and_then(operand_const) == Some(2)
                        {
                            if let Some(RayVal::Value(k_val)) =
                                vf.src.first().and_then(|op| operand_ray_val(dinst, op))
                            {
                                if trace_tri_kind_to_ptr(p, st, du, k_val, tri_ptr_map, &mut found_tri_ptrs) {
                                    saw_prim_index_delta = true;
                                    handled_src0 = true;
                                }
                            }
                        }
                        if !handled_src0 {
                            if let Some(RayVal::Value(rv)) =
                                vf.src.first().and_then(|op| operand_ray_val(dinst, op))
                            {
                                work.push((rv, false));
                            }
                        }
                        if let Some(op2) = vf.src.get(2) {
                            push_additive(dinst, op2, allow_off, &mut off_accum, &mut work);
                        }
                    }
                    "v_and_or_b32" | "v_mad_u32_u24" | "v_mad_u64_u32" => {
                        let Fields::Valu(vf) = &dinst.fields else { continue };
                        for op in vf.src.iter().take(2) {
                            if let Some(RayVal::Value(rv)) = operand_ray_val(dinst, op) {
                                work.push((rv, false));
                            }
                        }
                        if let Some(op2) = vf.src.get(2) {
                            push_additive(dinst, op2, allow_off, &mut off_accum, &mut work);
                        }
                    }
                    "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                        let Fields::Sop { src, .. } = &dinst.fields else { continue };
                        if let Some(RayVal::Value(rv)) =
                            src.first().and_then(|op| operand_ray_val(dinst, op))
                        {
                            work.push((rv, false));
                        }
                        if let Some(op1) = src.get(1) {
                            push_additive(dinst, op1, allow_off, &mut off_accum, &mut work);
                        }
                    }
                    "v_add_lshl_u32" => {
                        let Fields::Valu(vf) = &dinst.fields else { continue };
                        for op in vf.src.iter().take(2) {
                            if let Some(RayVal::Value(rv)) = operand_ray_val(dinst, op) {
                                work.push((rv, false));
                            }
                        }
                    }
                    "v_mov_b32" | "s_mov_b32" | "s_movk_i32" | "s_mov_b64" | "v_readfirstlane_b32" => {
                        let srcs = real_src_reads(p, dinst);
                        if srcs.is_empty() {
                            if let Some(k) = inst_const_u32(dinst) {
                                let is_saddr_zero_off =
                                    saddr_lo.is_some() && Some(v) == addr_lo && k == 0;
                                let is_same_blk_same_guard =
                                    db == site.0 && st.guards[db][di] == st.guards[site.0][site.1];
                                let is_guarded_clear = dn == "v_mov_b32"
                                    && matches!(k, 0 | 0xFFFF_FFFF)
                                    && (st.guards[db][di].is_some()
                                        || emit_st.is_some_and(|est| est.guards[db][di].is_some()))
                                    && !is_saddr_zero_off
                                    && !is_same_blk_same_guard;
                                if is_guarded_clear {
                                    // Guarded constant miss-clear (`if (miss) inst_off = -1 / 0`)
                                    // preserves the tied-dst `old` address value on active hit lanes.
                                    if let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first() {
                                        if let Some(old) = dinst.read(dst_reg) {
                                            work.push((old, allow_off));
                                        }
                                    }
                                } else if allow_off && k < 128 {
                                    off_accum += k;
                                }
                            }
                        } else {
                            let prop_off = allow_off && dn != "s_mov_b64";
                            for rv in srcs {
                                work.push((rv, prop_off));
                            }
                        }
                    }
                    "v_readlane_b32" | "v_bfe_u32" => {
                        if let Fields::Valu(vf) = &dinst.fields {
                            if let Some(RayVal::Value(rv)) =
                                vf.src.first().and_then(|op| operand_ray_val(dinst, op))
                            {
                                work.push((rv, false));
                            }
                        }
                    }
                    "s_bfe_u32" => {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            if let Some(RayVal::Value(rv)) =
                                src.first().and_then(|op| operand_ray_val(dinst, op))
                            {
                                work.push((rv, false));
                            }
                        }
                    }
                    "v_cndmask_b32" | "v_add_co_ci_u32" | "v_alignbit_b32" => {
                        if let Fields::Valu(vf) = &dinst.fields {
                            for op in vf.src.iter().take(2) {
                                if let Some(RayVal::Value(rv)) = operand_ray_val(dinst, op) {
                                    work.push((rv, false));
                                }
                            }
                        }
                    }
                    "s_cselect_b32" | "s_cselect_b64" | "s_addc_u32" => {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            for op in src.iter().take(2) {
                                match *op {
                                    Operand::Scalar { code, dwords } if code <= 105 => {
                                        for k in 0..dwords {
                                            if let Some(rv) = dinst.read(Reg::S(code + k)) {
                                                work.push((rv, false));
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    "v_lshlrev_b64" => {
                        // Left-shift low output depends strictly on the low 32-bit input (`src[1]`),
                        // never on the zero-extended high dword (`v_mov_b32 v_hi, 0`).
                        if let Fields::Valu(vf) = &dinst.fields {
                            if let Some(op) = vf.src.get(1) {
                                match *op {
                                    Operand::Vector { reg, .. } => {
                                        if let Some(rv) = dinst.read(Reg::V(reg)) {
                                            work.push((rv, false));
                                        }
                                    }
                                    Operand::Scalar { code, .. } if code <= 105 => {
                                        if let Some(rv) = dinst.read(Reg::S(code)) {
                                            work.push((rv, false));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    "s_lshl_b64" => {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            if let Some(Operand::Scalar { code, .. }) = src.first() {
                                if *code <= 105 {
                                    if let Some(rv) = dinst.read(Reg::S(*code)) {
                                        work.push((rv, false));
                                    }
                                }
                            }
                        }
                    }
                    "s_lshr_b64" | "v_lshrrev_b64"
                    | "v_lshrrev_b32" | "s_lshr_b32" | "v_lshlrev_b32" | "s_lshl_b32"
                    | "s_and_b32" | "v_and_b32" | "s_and_b64" | "s_or_b64"
                    | "v_mul_u32_u24" | "v_mul_lo_u32" => {
                        for rv in real_src_reads(p, dinst) {
                            work.push((rv, false));
                        }
                    }
                    _ => {
                        if st.guards[db][di].is_some()
                            && !(db == site.0 && st.guards[db][di] == st.guards[site.0][site.1])
                            && let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first()
                            && let Some(old) = dinst.read(dst_reg)
                        {
                            // Guarded non-address VALU overwrite on disjoint lanes (e.g. `!hit`
                            // `v_min_f32` / `v_add_f32`) preserves tied-dst `old` on active hit lanes.
                            work.push((old, allow_off));
                        } else if trace_stops && stops.len() < 8 {
                            stops.push(format!("{dn}@B{db}.i{di}"));
                        }
                    }
                }
            }
            Def::Phi(pb, pi) => {
                // Only trace phis that unify address temps inside small blocks.
                for &arg in &p.blocks[pb].phis[pi].args {
                    work.push((arg, false));
                }
            }
            Def::Input(reg) => {
                if trace_stops && stops.len() < 8 {
                    stops.push(format!("in({reg:?})"));
                }
            }
        }
    }

    Some(TracedBvhAddr {
        off_accum,
        found_tlas,
        found_inst_ptrs,
        found_tri_ptrs,
        found_blas_sites,
        found_blas_qs,
        saw_prim_index_formula,
        saw_prim_index_delta,
        tri_vert_off_val,
        stops,
        chain,
    })
}

/// Traces a `global_load_*` address inside a callback or post-loop block to classify it
/// as an `InstanceNode` or `TriangleNode` access.
#[allow(clippy::too_many_arguments)]
fn classify_bvh_global_load(
    p: &Program,
    st: &crate::structure::Structured,
    emit_st: Option<&crate::structure::Structured>,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    tlas_loads: &HashSet<Site>,
    inst_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    blas_base_loads: &HashMap<Value, (Site, BTreeSet<usize>)>,
    site: Site,
) -> Option<(Vec<AttrField>, BTreeSet<usize>, Vec<Site>)> {
    let inst = &p.blocks[site.0].insts[site.1];
    let name = inst.name();
    let dwords: u32 = match name {
        "global_load_dword" => 1,
        "global_load_dwordx2" => 2,
        "global_load_dwordx3" => 3,
        "global_load_dwordx4" => 4,
        _ => {
            if why_enabled() {
                eprintln!("[HW-RT] classify_bvh_global_load B{}.i{}: unsupported op {name}", site.0, site.1);
            }
            return None;
        }
    };
    let Some(tr) = trace_bvh_load_addr(
        p,
        st,
        emit_st,
        du,
        tlas_loads,
        inst_ptr_map,
        tri_ptr_map,
        blas_base_loads,
        site,
        dwords,
    ) else {
        if why_enabled() {
            eprintln!(
                "[HW-RT] classify_bvh_global_load B{}.i{}: failed addr/offset parse ({:?})",
                site.0, site.1, inst.fields
            );
        }
        return None;
    };

    // Case 1: TriangleNode / BLAS load (`found_blas_sites` non-empty).
    if !tr.found_blas_sites.is_empty() {
        let mut qs = tr.found_blas_qs;
        qs.extend(&tr.found_tri_ptrs);
        if qs.is_empty() {
            if why_enabled() {
                eprintln!(
                    "[HW-RT] classify_bvh_global_load B{}.i{}: case1-blas empty qs off={} dw={}",
                    site.0, site.1, tr.off_accum, dwords
                );
            }
            return None;
        }
        if (tr.saw_prim_index_formula || (tr.saw_prim_index_delta && tr.off_accum == 52)) && dwords == 1 {
            return Some((vec![AttrField::PrimitiveIndex], qs, tr.found_blas_sites));
        }
        if tr.off_accum == 48 && dwords == 1 {
            // Verify EVERY reachable consumer shifts right by >= 8 (only reads GeometryIndex, not tri_flags!).
            let dst_v = inst.writes.first()?.1;
            if all_uses_shift_ge_8(p, st, cfg, loop_idx, du, meets, dst_v) {
                return Some((vec![AttrField::GeometryIndexShl8], qs, tr.found_blas_sites));
            }
            if why_enabled() {
                eprintln!("[HW-RT] classify_bvh_global_load B{}.i{}: tri+48 failed all_uses_shift_ge_8", site.0, site.1);
            }
            return None;
        }
        if tr.off_accum == 60 && dwords == 1 {
            if tr.found_tri_ptrs.is_empty() {
                return Some((vec![AttrField::SynthBlasHeader], qs, tr.found_blas_sites));
            }
            return Some((vec![AttrField::SynthTriId], qs, tr.found_blas_sites));
        }
        if dwords == 3 && !tr.found_tri_ptrs.is_empty() {
            let off_rv = if let Some(ov) = tr.tri_vert_off_val {
                Some(RayVal::Value(ov))
            } else if matches!(tr.off_accum, 0 | 12 | 24) {
                Some(RayVal::Const(tr.off_accum))
            } else {
                None
            };
            if let Some(off) = off_rv {
                return Some((
                    vec![
                        AttrField::SynthTriVertexComp { off, comp: 0 },
                        AttrField::SynthTriVertexComp { off, comp: 1 },
                        AttrField::SynthTriVertexComp { off, comp: 2 },
                    ],
                    qs,
                    tr.found_blas_sites,
                ));
            }
        }
        if why_enabled() {
            eprintln!(
                "[HW-RT] classify_bvh_global_load B{}.i{}: case1-blas unmatched off={} dw={} qs={:?} tri={:?} blas={:?} prim={} delta={} stops={:?} chain=[{}]",
                site.0,
                site.1,
                tr.off_accum,
                dwords,
                qs,
                tr.found_tri_ptrs,
                tr.found_blas_sites,
                tr.saw_prim_index_formula,
                tr.saw_prim_index_delta,
                tr.stops,
                tr.chain.join(" -> "),
            );
        }
        return None;
    }

    // Case 2: InstanceNode load (`found_tlas` + `found_inst_ptrs` present).
    if tr.found_tlas && !tr.found_inst_ptrs.is_empty() {
        let mut fields = Vec::with_capacity(dwords as usize);
        for k in 0..dwords {
            let off = tr.off_accum + 4 * k;
            let field = match off {
                0..=44 if off % 4 == 0 && (off % 16) / 4 < 4 => AttrField::ObjectToWorld {
                    row: (off / 16) as u8,
                    col: ((off % 16) / 4) as u8,
                },
                48 => {
                    let dst_v = inst.writes.get(k as usize)?.1;
                    if !all_uses_within_low24(p, st, cfg, loop_idx, du, meets, dst_v) {
                        if why_enabled() {
                            eprintln!("[HW-RT] classify_bvh_global_load B{}.i{}: inst+48 failed all_uses_within_low24", site.0, site.1);
                        }
                        return None;
                    }
                    AttrField::InstanceId
                }
                52 => {
                    let dst_v = inst.writes.get(k as usize)?.1;
                    if !all_uses_within_low24(p, st, cfg, loop_idx, du, meets, dst_v) {
                        if why_enabled() {
                            eprintln!("[HW-RT] classify_bvh_global_load B{}.i{}: inst+52 failed all_uses_within_low24", site.0, site.1);
                        }
                        return None;
                    }
                    AttrField::InstanceContribution
                }
                64 => AttrField::WorldToObject { row: 0, col: 3 },
                68 => AttrField::WorldToObject { row: 1, col: 3 },
                72 => AttrField::WorldToObject { row: 2, col: 3 },
                76 => AttrField::WorldToObject { row: 0, col: 0 },
                80 => AttrField::WorldToObject { row: 0, col: 1 },
                84 => AttrField::WorldToObject { row: 0, col: 2 },
                88 => AttrField::WorldToObject { row: 1, col: 0 },
                92 => AttrField::WorldToObject { row: 1, col: 1 },
                96 => AttrField::WorldToObject { row: 1, col: 2 },
                100 => AttrField::WorldToObject { row: 2, col: 0 },
                104 => AttrField::WorldToObject { row: 2, col: 1 },
                108 => AttrField::WorldToObject { row: 2, col: 2 },
                112 => AttrField::InstanceIndex,
                _ => {
                    if why_enabled() {
                        eprintln!(
                            "[HW-RT] classify_bvh_global_load B{}.i{}: case2-inst unsupported off={} (base={}) dw={} inst={:?} stops={:?}",
                            site.0, site.1, off, tr.off_accum, dwords, tr.found_inst_ptrs, tr.stops
                        );
                    }
                    return None;
                }
            };
            fields.push(field);
        }
        return Some((fields, tr.found_inst_ptrs, Vec::new()));
    }

    if why_enabled() {
        let (addr_f, saddr_f, off_f) = match &inst.fields {
            Fields::Flat { addr, saddr, offset, .. } => (*addr, *saddr, *offset),
            _ => (None, None, 0),
        };
        eprintln!(
            "[HW-RT] classify_bvh_global_load B{}.i{}: unmatched off={} (imm={}) dw={} tlas={} inst={:?} tri={:?} blas={:?} prim={} delta={} addr={addr_f:?} saddr={saddr_f:?} stops={:?} chain=[{}]",
            site.0,
            site.1,
            tr.off_accum,
            off_f,
            dwords,
            tr.found_tlas,
            tr.found_inst_ptrs,
            tr.found_tri_ptrs,
            tr.found_blas_sites,
            tr.saw_prim_index_formula,
            tr.saw_prim_index_delta,
            tr.stops,
            tr.chain.join(" -> "),
        );
    }
    None
}

/// Returns true iff `v` is `12 * vertex_index` (`v_mul_u32_u24` / `v_mul_lo_u32` by constant 12).
fn is_mul12_vertex_offset(p: &Program, du: &DefUse, v: Value) -> bool {
    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[ii];
    if !matches!(inst.name(), "v_mul_u32_u24" | "v_mul_lo_u32") {
        return false;
    }
    let Fields::Valu(vf) = &inst.fields else {
        return false;
    };
    vf.src.iter().any(|op| operand_const(op) == Some(12))
}

/// Traces a triangle-pointer value back to `tri_ptr_map` through copies/selects/phis
/// and guarded partial-EXEC tied-dst overwrites (`st.guards[db][di].is_some()`).
fn trace_val_to_tri_ptr(
    p: &Program,
    st: &crate::structure::Structured,
    du: &DefUse,
    seeds: Vec<Value>,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    found_tri_ptrs: &mut BTreeSet<usize>,
) -> bool {
    let mut work = seeds;
    let mut seen = HashSet::new();
    let mut hit = false;
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if let Some(qs) = tri_ptr_map.get(&cur) {
            found_tri_ptrs.extend(qs);
            hit = true;
            continue;
        }
        match du.def.get(&cur).copied() {
            Some(Def::Inst(db, di, _)) => {
                let dinst = &p.blocks[db].insts[di];
                match dinst.name() {
                    "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                        let srcs = real_src_reads(p, dinst);
                        if srcs.is_empty()
                            && dinst.name() == "v_mov_b32"
                            && st.guards[db][di].is_some()
                            && matches!(inst_const_u32(dinst), Some(0 | 0xFFFF_FFFF))
                        {
                            if let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first() {
                                if let Some(old) = dinst.read(dst_reg) {
                                    work.push(old);
                                }
                            }
                        } else {
                            work.extend(srcs);
                        }
                    }
                    "v_cndmask_b32" => {
                        if let Fields::Valu(vf) = &dinst.fields {
                            for op in vf.src.iter().take(2) {
                                if let Some(RayVal::Value(rv)) = operand_ray_val(dinst, op) {
                                    work.push(rv);
                                }
                            }
                        }
                    }
                    "s_cselect_b32" => {
                        if let Fields::Sop { src, .. } = &dinst.fields {
                            for op in src.iter().take(2) {
                                if let Some(RayVal::Value(rv)) = operand_ray_val(dinst, op) {
                                    work.push(rv);
                                }
                            }
                        }
                    }
                    _ => {
                        if st.guards[db][di].is_some()
                            && let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first()
                            && let Some(old) = dinst.read(dst_reg)
                        {
                            work.push(old);
                        }
                    }
                }
            }
            Some(Def::Phi(pb, pi)) => {
                work.extend(p.blocks[pb].phis[pi].args.iter().copied());
            }
            _ => {}
        }
    }
    hit
}

/// Traces `k_val = (tri_ptr & 7)` (or `bfe(tri_ptr, 0, 3)`) back to `tri_ptr_map`.
fn trace_tri_kind_to_ptr(
    p: &Program,
    st: &crate::structure::Structured,
    du: &DefUse,
    k_val: Value,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    found_tri_ptrs: &mut BTreeSet<usize>,
) -> bool {
    let mut work = vec![k_val];
    let mut seen = HashSet::new();
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        match du.def.get(&cur).copied() {
            Some(Def::Inst(ab, ai, _)) => {
                let ainst = &p.blocks[ab].insts[ai];
                match (ainst.name(), &ainst.fields) {
                    ("v_and_b32", Fields::Valu(avf)) if avf.src.iter().any(|op| operand_const(op) == Some(7)) => {
                        if trace_val_to_tri_ptr(p, st, du, real_src_reads(p, ainst), tri_ptr_map, found_tri_ptrs) {
                            return true;
                        }
                    }
                    ("s_and_b32", Fields::Sop { src, .. }) if src.iter().any(|op| operand_const(op) == Some(7)) => {
                        if trace_val_to_tri_ptr(p, st, du, real_src_reads(p, ainst), tri_ptr_map, found_tri_ptrs) {
                            return true;
                        }
                    }
                    ("v_bfe_u32", Fields::Valu(avf))
                        if avf.src.get(1).and_then(operand_const) == Some(0)
                            && avf.src.get(2).and_then(operand_const) == Some(3) =>
                    {
                        if let Some(RayVal::Value(rv)) = avf.src.first().and_then(|op| operand_ray_val(ainst, op)) {
                            if trace_val_to_tri_ptr(p, st, du, vec![rv], tri_ptr_map, found_tri_ptrs) {
                                return true;
                            }
                        }
                    }
                    ("s_bfe_u32", Fields::Sop { src, .. })
                        if src.get(1).and_then(operand_const) == Some(3 << 16) =>
                    {
                        if let Some(RayVal::Value(rv)) = src.first().and_then(|op| operand_ray_val(ainst, op)) {
                            if trace_val_to_tri_ptr(p, st, du, vec![rv], tri_ptr_map, found_tri_ptrs) {
                                return true;
                            }
                        }
                    }
                    ("v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32", _) => {
                        work.extend(real_src_reads(p, ainst));
                    }
                    ("v_cndmask_b32", Fields::Valu(vf)) => {
                        for op in vf.src.iter().take(2) {
                            if let Some(RayVal::Value(rv)) = operand_ray_val(ainst, op) {
                                work.push(rv);
                            }
                        }
                    }
                    _ => {}
                }
            }
            Some(Def::Phi(pb, pi)) => {
                work.extend(p.blocks[pb].phis[pi].args.iter().copied());
            }
            _ => {}
        }
    }
    false
}

/// Checks whether `v` is the PrimitiveIndex 4-byte triangle-index delta `4 * (tri_ptr & 7)`
/// (to be added to a base offset of `52`):
/// - `v_lshlrev_b32(2, tri_ptr & 7)`
/// - `v_and_b32(28, v_lshlrev_b32(2, tri_ptr))`
/// - `v_cndmask_b32(0, delta, _)` / `v_cndmask_b32(0, 4, cmp(tri_ptr & 7))` (or swapped)
fn is_prim_index_delta_expr(
    p: &Program,
    st: &crate::structure::Structured,
    du: &DefUse,
    v: Value,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    found_tri_ptrs: &mut BTreeSet<usize>,
) -> bool {
    let check_raw_delta = |dv: Value, found: &mut BTreeSet<usize>| -> bool {
        let Some(Def::Inst(db, di, _)) = du.def.get(&dv).copied() else {
            return false;
        };
        let dinst = &p.blocks[db].insts[di];
        match (dinst.name(), &dinst.fields) {
            ("v_lshlrev_b32", Fields::Valu(vf)) if vf.src.first().and_then(operand_const) == Some(2) => {
                vf.src
                    .get(1)
                    .and_then(|op| operand_ray_val(dinst, op))
                    .is_some_and(|rv| match rv {
                        RayVal::Value(k_val) => trace_tri_kind_to_ptr(p, st, du, k_val, tri_ptr_map, found),
                        RayVal::Const(_) => false,
                    })
            }
            ("v_and_b32", Fields::Valu(vf)) if vf.src.iter().any(|op| operand_const(op) == Some(28)) => {
                for rv in real_src_reads(p, dinst) {
                    if let Some(Def::Inst(sb, si, _)) = du.def.get(&rv).copied() {
                        let sinst = &p.blocks[sb].insts[si];
                        if sinst.name() == "v_lshlrev_b32"
                            && matches!(&sinst.fields, Fields::Valu(svf) if svf.src.first().and_then(operand_const) == Some(2))
                        {
                            if let Fields::Valu(svf) = &sinst.fields {
                                if let Some(RayVal::Value(tp)) =
                                    svf.src.get(1).and_then(|op| operand_ray_val(sinst, op))
                                {
                                    if trace_val_to_tri_ptr(p, st, du, vec![tp], tri_ptr_map, found) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            }
            _ => false,
        }
    };

    if check_raw_delta(v, found_tri_ptrs) {
        return true;
    }

    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[ii];
    if inst.name() != "v_cndmask_b32" {
        return false;
    }
    let Fields::Valu(vf) = &inst.fields else {
        return false;
    };
    let eval_c = |rv: Option<RayVal>| -> Option<u32> {
        match rv? {
            RayVal::Const(k) => Some(k),
            RayVal::Value(x) => value_const_u32(p, du, x),
        }
    };
    let a0 = vf.src.first().and_then(|op| operand_ray_val(inst, op));
    let a1 = vf.src.get(1).and_then(|op| operand_ray_val(inst, op));
    if eval_c(a0) == Some(0) && let Some(RayVal::Value(sv)) = a1 && check_raw_delta(sv, found_tri_ptrs) {
        return true;
    }
    if eval_c(a1) == Some(0) && let Some(RayVal::Value(sv)) = a0 && check_raw_delta(sv, found_tri_ptrs) {
        return true;
    }
    if matches!((eval_c(a0), eval_c(a1)), (Some(0), Some(4)) | (Some(4), Some(0))) {
        if let Some(Operand::Scalar { code, .. }) = vf.src.get(2)
            && let Some(pv) = inst.read(Reg::S(*code))
            && let Some(Def::Inst(cb, ci, _)) = du.def.get(&pv).copied()
        {
            let cinst = &p.blocks[cb].insts[ci];
            for rv in real_src_reads(p, cinst) {
                if trace_tri_kind_to_ptr(p, st, du, rv, tri_ptr_map, found_tri_ptrs) {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks whether `v` is the PrimitiveIndex byte-offset formula (`52 + 4 * (tri_ptr & 7)`):
/// - `v_lshl_add_u32(tri_ptr & 7, 2, 52)`
/// - `v_add_nc_u32(52, delta)` / `v_add_co_u32(52, delta)` / `v_or_b32(52, delta)`
/// - `v_cndmask_b32(52, off52, cond)` (or swapped operands)
/// - `v_cndmask_b32(52, 56, pred)` / `v_cndmask_b32(56, 52, pred)` where `pred` tests `(tri_ptr & 7)`
fn is_prim_index_offset_expr(
    p: &Program,
    st: &crate::structure::Structured,
    du: &DefUse,
    v: Value,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    found_tri_ptrs: &mut BTreeSet<usize>,
) -> bool {
    let eval_c = |rv: Option<RayVal>| -> Option<u32> {
        match rv? {
            RayVal::Const(k) => Some(k),
            RayVal::Value(x) => value_const_u32(p, du, x),
        }
    };
    let check_off52 = |sv: Value, found: &mut BTreeSet<usize>| -> bool {
        let Some(Def::Inst(sb, si, _)) = du.def.get(&sv).copied() else {
            return false;
        };
        let sinst = &p.blocks[sb].insts[si];
        match (sinst.name(), &sinst.fields) {
            ("v_lshl_add_u32", Fields::Valu(svf)) => {
                let c1 = eval_c(svf.src.get(1).and_then(|op| operand_ray_val(sinst, op)));
                let c2 = eval_c(svf.src.get(2).and_then(|op| operand_ray_val(sinst, op)));
                if c1 != Some(2) || c2 != Some(52) {
                    return false;
                }
                let Some(RayVal::Value(k_val)) = svf.src.first().and_then(|op| operand_ray_val(sinst, op)) else {
                    return false;
                };
                trace_tri_kind_to_ptr(p, st, du, k_val, tri_ptr_map, found)
            }
            ("v_add_nc_u32" | "v_add_co_u32" | "v_or_b32", Fields::Valu(svf)) => {
                let a0 = svf.src.first().and_then(|op| operand_ray_val(sinst, op));
                let a1 = svf.src.get(1).and_then(|op| operand_ray_val(sinst, op));
                if eval_c(a0) == Some(52) && let Some(RayVal::Value(dv)) = a1 {
                    return is_prim_index_delta_expr(p, st, du, dv, tri_ptr_map, found);
                }
                if eval_c(a1) == Some(52) && let Some(RayVal::Value(dv)) = a0 {
                    return is_prim_index_delta_expr(p, st, du, dv, tri_ptr_map, found);
                }
                false
            }
            _ => false,
        }
    };

    if check_off52(v, found_tri_ptrs) {
        return true;
    }

    let Some(Def::Inst(b, ii, _)) = du.def.get(&v).copied() else {
        return false;
    };
    let inst = &p.blocks[b].insts[ii];
    if inst.name() != "v_cndmask_b32" {
        return false;
    }
    let Fields::Valu(vf) = &inst.fields else {
        return false;
    };
    let a0 = vf.src.first().and_then(|op| operand_ray_val(inst, op));
    let a1 = vf.src.get(1).and_then(|op| operand_ray_val(inst, op));
    if eval_c(a0) == Some(52) && let Some(RayVal::Value(sv)) = a1 && check_off52(sv, found_tri_ptrs) {
        return true;
    }
    if eval_c(a1) == Some(52) && let Some(RayVal::Value(sv)) = a0 && check_off52(sv, found_tri_ptrs) {
        return true;
    }
    if matches!((eval_c(a0), eval_c(a1)), (Some(52), Some(56)) | (Some(56), Some(52))) {
        if let Some(Operand::Scalar { code, .. }) = vf.src.get(2)
            && let Some(pv) = inst.read(Reg::S(*code))
            && let Some(Def::Inst(cb, ci, _)) = du.def.get(&pv).copied()
        {
            let cinst = &p.blocks[cb].insts[ci];
            for rv in real_src_reads(p, cinst) {
                if trace_tri_kind_to_ptr(p, st, du, rv, tri_ptr_map, found_tri_ptrs) {
                    return true;
                }
            }
        }
    }
    false
}

/// Checks if a `global_load_dword` loads `InstanceNode +60` (`BLAS_BASE_SHR8`).
fn is_inst_plus_60_load(
    p: &Program,
    st: &crate::structure::Structured,
    du: &DefUse,
    tlas_loads: &HashSet<Site>,
    inst_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    site: Site,
) -> Option<BTreeSet<usize>> {
    if p.blocks[site.0].insts[site.1].name() != "global_load_dword" {
        return None;
    }
    let empty_tri: HashMap<Value, BTreeSet<usize>> = HashMap::new();
    let empty_blas: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();
    let tr = trace_bvh_load_addr(
        p,
        st,
        None,
        du,
        tlas_loads,
        inst_ptr_map,
        &empty_tri,
        &empty_blas,
        site,
        1,
    )?;
    if tr.found_tlas && !tr.found_inst_ptrs.is_empty() && tr.off_accum == 60 {
        Some(tr.found_inst_ptrs)
    } else {
        None
    }
}

/// Verifies every reachable real (non-tied-dst) consumer of `v` reads only bits inside `0..24`
/// (never bits `24..31`), pruning BDD-infeasible dead register-reuse phi arms.
/// Tracks right-shift offsets so bit-field extractions such as `(inst_id >> 23) & 1` are proven within `0..24`.
#[allow(clippy::too_many_arguments)]
fn all_uses_within_low24(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    v: Value,
) -> bool {
    let mut work: Vec<(Value, u32)> = vec![(v, 0)];
    let mut seen: HashSet<(Value, u32)> = HashSet::new();
    let mut tainted: HashSet<Value> = HashSet::new();
    tainted.insert(v);
    while let Some((cur, shifted)) = work.pop() {
        if !seen.insert((cur, shifted)) {
            continue;
        }
        tainted.insert(cur);
        for u in du.uses.get(&cur).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, pred_idx) => {
                    let pred = p.blocks[pb].preds[pred_idx];
                    if let Some((_, then_pred, merge)) = else_flip_info(p, pred)
                        && merge == pb
                        && let Some(Def::Phi(epb, epi)) = du.def.get(&cur).copied()
                        && epb == pred
                    {
                        let pblk = &p.blocks[pred];
                        if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
                            if !tainted.contains(&pblk.phis[epi].args[tpos]) {
                                continue;
                            }
                        }
                    }
                    let pv = p.blocks[pb].phis[pi].value;
                    tainted.insert(pv);
                    work.push((pv, shifted));
                }
                Use::Inst(b, ii) => {
                    let inst = &p.blocks[b].insts[ii];
                    if !real_src_reads(p, inst).contains(&cur) {
                        continue;
                    }
                    if is_phi_taint_infeasible_at(
                        p,
                        st,
                        cfg,
                        loop_idx,
                        du,
                        cur,
                        b,
                        st.guards[b][ii].map(|g| (g, true)),
                        &tainted,
                        meets,
                    ) {
                        continue;
                    }
                    match (inst.name(), &inst.fields) {
                        ("v_and_b32", Fields::Valu(vf)) => {
                            let ok = vf.src.iter().any(|op| {
                                let m = match operand_ray_val(inst, op) {
                                    Some(RayVal::Const(m)) => Some(m),
                                    Some(RayVal::Value(mv)) if mv != cur => value_const_u32(p, du, mv),
                                    _ => None,
                                };
                                m.is_some_and(|mask| {
                                    let top = if mask == 0 { 0 } else { 32 - mask.leading_zeros() };
                                    shifted.saturating_add(top) <= 24
                                })
                            });
                            if !ok {
                                return false;
                            }
                        }
                        ("s_and_b32", Fields::Sop { src, .. }) => {
                            let ok = src.iter().any(|op| {
                                let m = match operand_ray_val(inst, op) {
                                    Some(RayVal::Const(m)) => Some(m),
                                    Some(RayVal::Value(mv)) if mv != cur => value_const_u32(p, du, mv),
                                    _ => None,
                                };
                                m.is_some_and(|mask| {
                                    let top = if mask == 0 { 0 } else { 32 - mask.leading_zeros() };
                                    shifted.saturating_add(top) <= 24
                                })
                            });
                            if !ok {
                                return false;
                            }
                        }
                        ("v_lshrrev_b32", Fields::Valu(vf)) => {
                            let sh = vf.src.first().and_then(operand_const).unwrap_or(32);
                            if shifted.saturating_add(sh) >= 24 {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, shifted + sh));
                            }
                        }
                        ("s_lshr_b32", Fields::Sop { src, .. }) => {
                            let sh = src.get(1).and_then(operand_const).unwrap_or(32);
                            if shifted.saturating_add(sh) >= 24 {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, shifted + sh));
                            }
                        }
                        ("v_bfe_u32" | "v_bfe_i32", Fields::Valu(vf)) => {
                            let start = vf.src.get(1).and_then(operand_const).unwrap_or(32);
                            let width = vf.src.get(2).and_then(operand_const).unwrap_or(32);
                            if shifted.saturating_add(start).saturating_add(width) > 24 {
                                return false;
                            }
                        }
                        ("s_bfe_u32" | "s_bfe_i32", Fields::Sop { src, .. }) => {
                            let packed = src.get(1).and_then(operand_const).unwrap_or(u32::MAX);
                            let start = packed & 0x1f;
                            let width = (packed >> 16) & 0x7f;
                            if shifted.saturating_add(start).saturating_add(width) > 24 {
                                return false;
                            }
                        }
                        ("v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32", _) => {
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, shifted));
                            }
                        }
                        ("v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32"
                        | "v_mul_lo_u32" | "v_or_b32" | "v_xor_b32", _)
                            if shifted == 0 =>
                        {
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, 0));
                            }
                        }
                        ("v_cndmask_b32", Fields::Valu(vf)) => {
                            let is_data = vf.src.iter().take(2).any(|op| operand_ray_val(inst, op) == Some(RayVal::Value(cur)));
                            if !is_data {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, shifted));
                            }
                        }
                        ("s_cselect_b32", Fields::Sop { src, .. }) => {
                            let is_data = src.iter().take(2).any(|op| operand_ray_val(inst, op) == Some(RayVal::Value(cur)));
                            if !is_data {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                tainted.insert(w);
                                work.push((w, shifted));
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
    }
    true
}

/// Verifies every reachable real (non-tied-dst) consumer of `tri[+48]` shifts right by `>= 8`
/// (reads only `GeometryIndex`), pruning BDD-infeasible dead register-reuse phi arms.
#[allow(clippy::too_many_arguments)]
fn all_uses_shift_ge_8(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    v: Value,
) -> bool {
    let mut work = vec![v];
    let mut seen = HashSet::new();
    seen.insert(v);
    let mut popped = HashSet::new();
    while let Some(cur) = work.pop() {
        if !popped.insert(cur) {
            continue;
        }
        for u in du.uses.get(&cur).into_iter().flatten() {
            match *u {
                Use::Phi(pb, pi, pred_idx) => {
                    let pred = p.blocks[pb].preds[pred_idx];
                    if let Some((_, then_pred, merge)) = else_flip_info(p, pred)
                        && merge == pb
                        && let Some(Def::Phi(epb, epi)) = du.def.get(&cur).copied()
                        && epb == pred
                    {
                        let pblk = &p.blocks[pred];
                        if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
                            if !seen.contains(&pblk.phis[epi].args[tpos]) {
                                continue;
                            }
                        }
                    }
                    let pv = p.blocks[pb].phis[pi].value;
                    if seen.insert(pv) {
                        work.push(pv);
                    }
                }
                Use::Inst(b, ii) => {
                    let inst = &p.blocks[b].insts[ii];
                    if !real_src_reads(p, inst).contains(&cur) {
                        continue;
                    }
                    if is_phi_taint_infeasible_at(
                        p,
                        st,
                        cfg,
                        loop_idx,
                        du,
                        cur,
                        b,
                        st.guards[b][ii].map(|g| (g, true)),
                        &seen,
                        meets,
                    ) {
                        continue;
                    }
                    match (inst.name(), &inst.fields) {
                        ("v_lshrrev_b32", Fields::Valu(vf)) => {
                            if vf.src.first().and_then(operand_const).is_none_or(|sh| sh < 8) {
                                return false;
                            }
                        }
                        ("s_lshr_b32", Fields::Sop { src, .. }) => {
                            if src.get(1).and_then(operand_const).is_none_or(|sh| sh < 8) {
                                return false;
                            }
                        }
                        ("v_bfe_u32" | "v_bfe_i32", Fields::Valu(vf)) => {
                            if vf.src.get(1).and_then(operand_const).is_none_or(|st| st < 8) {
                                return false;
                            }
                        }
                        ("s_bfe_u32" | "s_bfe_i32", Fields::Sop { src, .. }) => {
                            let start = src.get(1).and_then(operand_const).map(|x| x & 0x1f);
                            if start.is_none_or(|st| st < 8) {
                                return false;
                            }
                        }
                        ("v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32", _) => {
                            if let Some(&(_, w)) = inst.writes.first() {
                                if seen.insert(w) {
                                    work.push(w);
                                }
                            }
                        }
                        ("v_cndmask_b32", Fields::Valu(vf)) => {
                            let is_data = vf.src.iter().take(2).any(|op| operand_ray_val(inst, op) == Some(RayVal::Value(cur)));
                            if !is_data {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                if seen.insert(w) {
                                    work.push(w);
                                }
                            }
                        }
                        ("s_cselect_b32", Fields::Sop { src, .. }) => {
                            let is_data = src.iter().take(2).any(|op| operand_ray_val(inst, op) == Some(RayVal::Value(cur)));
                            if !is_data {
                                return false;
                            }
                            if let Some(&(_, w)) = inst.writes.first() {
                                if seen.insert(w) {
                                    work.push(w);
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
    }
    true
}

/// Classifies all `global_load_*` inside callback blocks `cb_blocks` (before `end_stop` in `cb_end`).
#[allow(clippy::too_many_arguments)]
fn classify_callback_bvh_loads(
    parts: &Parts,
    analysis_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    tlas_load: Site,
    cb_blocks: &[usize],
    cb_end: usize,
    end_stop: usize,
    cand_inst_ptr: Option<Value>,
    cand_tri_ptr: Option<Value>,
    cb_attr_loads: &mut HashMap<Site, AttrLoad>,
    cb_eliminated: &mut HashSet<Site>,
) -> Result<(), String> {
    let p = parts.p;
    let st = analysis_st;
    let mut tlas_loads = HashSet::new();
    tlas_loads.insert(tlas_load);
    let mut inst_ptr_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
    let mut tri_ptr_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
    let q0: BTreeSet<usize> = std::iter::once(0).collect();
    if let Some(ip) = cand_inst_ptr {
        inst_ptr_map.insert(ip, q0.clone());
    }
    if let Some(tp) = cand_tri_ptr {
        tri_ptr_map.insert(tp, q0.clone());
    }
    // Also seed Template B's pre-computed outer `inst_addr = S(12..13) + TLAS` (B12 i5..i8) if used in callback!
    // In Template B `B49`/`B50`/`B54`, `inst_addr` is built directly from `S(12..13) = (S(94) >> 3) << 6` + `TLAS`!
    // Notice `S(94)` IS `cand_inst_ptr` so tracing backward through `S(12..13)` automatically reaches `cand_inst_ptr`!
    // Pass 1: find all `inst+60` BLAS_BASE_SHR8 loads inside callback.
    let mut blas_base_loads: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();
    for &b in cb_blocks {
        let limit = if b == cb_end { end_stop } else { p.blocks[b].insts.len() };
        for (ii, inst) in p.blocks[b].insts[..limit].iter().enumerate() {
            if !inst.name().starts_with("global_load_") {
                continue;
            }
            if let Some(qs) = is_inst_plus_60_load(p, st, du, &tlas_loads, &inst_ptr_map, (b, ii)) {
                if let Some(&(_, w)) = inst.writes.first() {
                    blas_base_loads.insert(w, ((b, ii), qs));
                }
            }
        }
    }
    // Pass 2: classify all other `global_load_*` inside callback.
    let cb_loops = cfg.natural_loops(p);
    let cb_loop_idx = LoopIndex::build(p.blocks.len(), &cb_loops);
    let mut cb_meets = crate::structure::FastMeets::default();
    let mut used_blas_sites: HashSet<Site> = HashSet::new();
    for &b in cb_blocks {
        let limit = if b == cb_end { end_stop } else { p.blocks[b].insts.len() };
        for (ii, inst) in p.blocks[b].insts[..limit].iter().enumerate() {
            if !inst.name().starts_with("global_load_") {
                continue;
            }
            if blas_base_loads.values().any(|(s, _)| *s == (b, ii)) {
                continue;
            }
            // Only replace `MEMORY`-tracked BVH loads (leave `CODE` / root-SRV loads alone).
            if !parts.res.scalar.iter().any(|&(s, a)| s == (b, ii) && a.param == crate::resource::MEMORY) {
                continue;
            }
            let Some((fields, _, blas_sites_used)) = classify_bvh_global_load(
                p,
                st,
                None,
                cfg,
                &cb_loop_idx,
                du,
                &mut cb_meets,
                &tlas_loads,
                &inst_ptr_map,
                &tri_ptr_map,
                &blas_base_loads,
                (b, ii),
            ) else {
                return Err(format!("unclassified global_load in callback B{b}.i{ii}"));
            };
            used_blas_sites.extend(blas_sites_used);
            cb_attr_loads.insert(
                (b, ii),
                AttrLoad {
                    source: AttrSource::Single(0),
                    candidate: true,
                    header_dominates: true,
                    fields,
                },
            );
        }
    }
    // Eliminate every `inst+60` load whose only consumers were the replaced triangle loads.
    for (bv, (bsite, _)) in &blas_base_loads {
        if !used_blas_sites.contains(bsite) {
            return Err(format!("unused/escaped inst+60 load in callback B{}.i{}", bsite.0, bsite.1));
        }
        let no_skipped: HashSet<usize> = HashSet::new();
        if let Err(esc) = only_feeds_sites(p, st, cfg, &cb_loop_idx, du, &mut cb_meets, *bv, cb_attr_loads, &no_skipped) {
            return Err(format!("inst+60 load escapes in callback B{}.i{} ({esc})", bsite.0, bsite.1));
        }
        cb_eliminated.insert(*bsite);
    }
    Ok(())
}

/// Checks if all real (non-tied-dst) uses of `v` outside `all_skipped` transitively terminate
/// solely at sites in `replaced_loads`.
#[allow(clippy::too_many_arguments)]
fn only_feeds_sites(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    v: Value,
    replaced_loads: &HashMap<Site, AttrLoad>,
    all_skipped: &HashSet<usize>,
) -> Result<(), String> {
    let mut work = vec![v];
    let mut seen = HashSet::new();
    seen.insert(v);
    let mut popped = HashSet::new();
    while let Some(cur) = work.pop() {
        if !popped.insert(cur) {
            continue;
        }
        for u in du.uses.get(&cur).into_iter().flatten() {
            match *u {
                Use::Inst(b, ii) => {
                    if all_skipped.contains(&b) || replaced_loads.contains_key(&(b, ii)) {
                        continue;
                    }
                    let inst = &p.blocks[b].insts[ii];
                    // Ignore dead tied-dst reads (e.g. a later unrelated guarded/unguarded write to the same VGPR).
                    if !real_src_reads(p, inst).contains(&cur) {
                        continue;
                    }
                    // If `cur` is a phi whose tainted incoming arms are all BDD-infeasible at `(b, ii)`,
                    // then no active lane executing `(b, ii)` can observe the tainted value.
                    if is_phi_taint_infeasible_at(
                        p,
                        st,
                        cfg,
                        loop_idx,
                        du,
                        cur,
                        b,
                        st.guards[b][ii].map(|g| (g, true)),
                        &seen,
                        meets,
                    ) {
                        continue;
                    }
                    if matches!(
                        inst.name(),
                        "v_lshlrev_b64"
                            | "v_lshlrev_b32"
                            | "v_lshrrev_b32"
                            | "v_add_co_u32"
                            | "v_add_co_ci_u32"
                            | "v_add_nc_u32"
                            | "v_add3_u32"
                            | "v_lshl_add_u32"
                            | "v_lshl_or_b32"
                            | "v_and_or_b32"
                            | "v_add_lshl_u32"
                            | "v_or_b32"
                            | "v_or3_b32"
                            | "v_and_b32"
                            | "v_bfe_u32"
                            | "v_alignbit_b32"
                            | "v_mov_b32"
                            | "v_cndmask_b32"
                            | "v_readfirstlane_b32"
                            | "v_readlane_b32"
                            | "s_lshl_b64"
                            | "s_lshl_b32"
                            | "s_lshr_b32"
                            | "s_add_u32"
                            | "s_add_i32"
                            | "s_addc_u32"
                            | "s_lshl1_add_u32"
                            | "s_lshl2_add_u32"
                            | "s_lshl3_add_u32"
                            | "s_lshl4_add_u32"
                            | "s_or_b32"
                            | "s_or_b64"
                            | "s_and_b32"
                            | "s_and_b64"
                            | "s_bfe_u32"
                            | "s_mov_b32"
                            | "s_mov_b64"
                            | "s_cselect_b32"
                            | "s_cselect_b64"
                    ) {
                        for &(r, w) in &inst.writes {
                            if !matches!(r, Reg::S(106 | 107 | 126 | 127) | Reg::Scc) {
                                if seen.insert(w) {
                                    work.push(w);
                                }
                            }
                        }
                    } else {
                        return Err(format!("{} B{b}.i{ii} v{}", inst.name(), cur.0));
                    }
                }
                Use::Phi(b, pi, pred_idx) => {
                    if all_skipped.contains(&b) {
                        continue;
                    }
                    // Prune dead `if_pred` arm crossing `else_blk -> merge`!
                    let pred = p.blocks[b].preds[pred_idx];
                    if let Some((_, then_pred, merge)) = else_flip_info(p, pred)
                        && merge == b
                        && let Some(Def::Phi(epb, epi)) = du.def.get(&cur).copied()
                        && epb == pred
                    {
                        let pblk = &p.blocks[pred];
                        if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
                            if !seen.contains(&pblk.phis[epi].args[tpos]) {
                                continue;
                            }
                        }
                    }
                    if cur != v
                        && is_phi_taint_infeasible_on_edge(
                            p, st, cfg, loop_idx, du, cur, pred, b, &seen, meets,
                        )
                    {
                        continue;
                    }
                    let pv = p.blocks[b].phis[pi].value;
                    if seen.insert(pv) {
                        work.push(pv);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Checks if a dominating branch between `pb` and `use_blk` tests a phi `phi_c` in `pb`
/// against a constant in a way that is contradicted by `phi_c.args[pred_idx]`.
fn is_const_phi_arm_contradicted(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    pb: usize,
    pred_idx: usize,
    use_blk: usize,
) -> bool {
    const_phi_arm_contradiction(p, cfg, du, pb, pred_idx, use_blk).is_some()
}

/// Returns `Some((branch_blk, phi_arm_value))` when a dominating branch `branch_blk` between
/// `pb` and `use_blk` tests a phi `phi_c` in `pb` against a constant contradicted by
/// `phi_c.args[pred_idx]`.
fn const_phi_arm_contradiction(
    p: &Program,
    cfg: &Cfg,
    du: &DefUse,
    pb: usize,
    pred_idx: usize,
    use_blk: usize,
) -> Option<(usize, Value)> {
    // Walk up the dominator tree from `use_blk` to `pb`, inspecting single-edge branch entries.
    let mut cur = use_blk;
    while cur != pb {
        let parent = cfg.idom[cur];
        if parent == cur || parent >= p.blocks.len() {
            break;
        }
        // Only assert the branch condition if EVERY path into `cur` goes through the `parent -> cur`
        // edge (or `cur` is the `else_flip` of `parent`).
        let (branch_blk, expect_true) = match p.blocks[parent].exit {
            crate::ir::Exit::Branch { taken, not_taken }
                if p.blocks[cur].preds.len() == 1 && p.blocks[cur].preds[0] == parent =>
            {
                if cur == not_taken {
                    (parent, true)
                } else if cur == taken {
                    (parent, false)
                } else {
                    cur = parent;
                    continue;
                }
            }
            _ => {
                if let Some((if_pred, _, _)) = else_flip_info(p, cur)
                    && cfg.dominates(pb, if_pred)
                {
                    (if_pred, false)
                } else {
                    cur = parent;
                    continue;
                }
            }
        };
        // Find the exec/branch-driving compare in `branch_blk` (scanning backward from the end).
        let binsts = &p.blocks[branch_blk].insts;
        for inst in binsts.iter().rev() {
            let n = inst.name();
            let (cmp_inst, invert) = if n.starts_with("v_cmpx_") {
                (Some(inst), false)
            } else if matches!(n, "s_and_saveexec_b32" | "s_and_saveexec_b64") {
                let mut found = (None, false);
                if let Some(mv) = real_src_reads(p, inst).into_iter().next() {
                    if let Some(Def::Inst(db, di, _)) = du.def.get(&mv).copied() {
                        let dinst = &p.blocks[db].insts[di];
                        if dinst.name().starts_with("v_cmp_") {
                            found = (Some(dinst), false);
                        } else if matches!(dinst.name(), "s_xor_b32" | "s_not_b32" | "s_xor_b64" | "s_not_b64") {
                            let is_not = dinst.name().starts_with("s_not_")
                                || matches!(&dinst.fields, Fields::Sop { src, .. } if src.iter().any(|op| operand_const(op) == Some(0xFFFF_FFFF)));
                            if is_not {
                                if let Some(xv) = real_src_reads(p, dinst).into_iter().next() {
                                    if let Some(Def::Inst(cb, ci, _)) = du.def.get(&xv).copied() {
                                        let cinst = &p.blocks[cb].insts[ci];
                                        if cinst.name().starts_with("v_cmp_") {
                                            found = (Some(cinst), true);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                found
            } else if matches!(n, "s_cbranch_execz" | "s_cbranch_execnz" | "s_nop") {
                continue;
            } else {
                break;
            };
            let Some(cinst) = cmp_inst else { break };
            let Fields::Valu(vf) = &cinst.fields else { break };
            if vf.src.len() < 2 {
                break;
            }
            let a0 = operand_ray_val(cinst, &vf.src[0]);
            let a1 = operand_ray_val(cinst, &vf.src[1]);
            // Resolve either operand to a constant `k` and the other to a phi `phi_c` in `pb`.
            let resolve_const = |rv: Option<RayVal>| -> Option<u32> {
                match rv? {
                    RayVal::Const(k) => Some(k),
                    RayVal::Value(v) => value_const_u32(p, du, v),
                }
            };
            let resolve_pb_phi = |rv: Option<RayVal>| -> Option<usize> {
                let RayVal::Value(mut v) = rv? else { return None };
                for _ in 0..4 {
                    match du.def.get(&v).copied()? {
                        Def::Phi(fpb, fpi) if fpb == pb => return Some(fpi),
                        Def::Inst(db, di, _) if matches!(p.blocks[db].insts[di].name(), "v_mov_b32" | "s_mov_b32") => {
                            v = real_src_reads(p, &p.blocks[db].insts[di]).into_iter().next()?;
                        }
                        _ => return None,
                    }
                }
                None
            };
            let (lhs_const, rhs_phi, swapped) = if let (Some(k), Some(pi)) = (resolve_const(a0), resolve_pb_phi(a1)) {
                (k, pi, false)
            } else if let (Some(k), Some(pi)) = (resolve_const(a1), resolve_pb_phi(a0)) {
                (k, pi, true)
            } else {
                break;
            };
            let Some(arm_val) = value_const_u32(p, du, p.blocks[pb].phis[rhs_phi].args[pred_idx]) else {
                break;
            };
            // Evaluate compare `(lhs op rhs)` where `lhs = if swapped { arm_val } else { lhs_const }`,
            // `rhs = if swapped { lhs_const } else { arm_val }`.
            let (l, r) = if swapped { (arm_val, lhs_const) } else { (lhs_const, arm_val) };
            let cmp_res = match cinst.name() {
                "v_cmpx_eq_u32" | "v_cmp_eq_u32" | "v_cmpx_eq_i32" | "v_cmp_eq_i32" => Some(l == r),
                "v_cmpx_ne_u32" | "v_cmp_ne_u32" | "v_cmpx_ne_i32" | "v_cmp_ne_i32" => Some(l != r),
                "v_cmpx_lt_u32" | "v_cmp_lt_u32" => Some(l < r),
                "v_cmpx_le_u32" | "v_cmp_le_u32" => Some(l <= r),
                "v_cmpx_gt_u32" | "v_cmp_gt_u32" => Some(l > r),
                "v_cmpx_ge_u32" | "v_cmp_ge_u32" => Some(l >= r),
                "v_cmpx_lt_i32" | "v_cmp_lt_i32" => Some((l as i32) < (r as i32)),
                "v_cmpx_le_i32" | "v_cmp_le_i32" => Some((l as i32) <= (r as i32)),
                "v_cmpx_gt_i32" | "v_cmp_gt_i32" => Some((l as i32) > (r as i32)),
                "v_cmpx_ge_i32" | "v_cmp_ge_i32" => Some((l as i32) >= (r as i32)),
                _ => None,
            };
            if let Some(raw) = cmp_res {
                let effective = if invert { !raw } else { raw };
                if effective != expect_true {
                    return Some((branch_blk, p.blocks[pb].phis[rhs_phi].args[pred_idx]));
                }
            }
            break;
        }
        cur = parent;
    }
    None
}

/// Quick filter: only phis and guarded VGPR instructions can be proven taint-infeasible.
fn is_infeasibility_candidate(
    st: &crate::structure::Structured,
    du: &DefUse,
    cur: Value,
) -> bool {
    match du.def.get(&cur).copied() {
        Some(Def::Phi(..)) => true,
        Some(Def::Inst(db, di, Reg::V(_))) => st.guards[db][di].is_some(),
        _ => false,
    }
}

/// Returns true iff `cur` is a phi in `pb` dominating `use_blk`, and every incoming arm of `cur`
/// whose value is in `tainted` arrives along a forward edge `pred -> pb` whose `edge_conditions`
/// are immutable at `pb` and BDD-infeasible under `(st.reach[use_blk], use_guard)`, OR contradicted
/// by a constant-phi branch dominating `use_blk`, OR recursively infeasible through an earlier phi.
#[allow(clippy::too_many_arguments)]
fn is_phi_taint_infeasible_at(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    cur: Value,
    use_blk: usize,
    use_guard: Option<(crate::structure::Bool, bool)>,
    tainted: &HashSet<Value>,
    meets: &mut crate::structure::FastMeets,
) -> bool {
    if !is_infeasibility_candidate(st, du, cur) {
        return false;
    }
    let mut memo: HashMap<Value, bool> = HashMap::new();
    let mut budget: u32 = 128;
    is_phi_taint_infeasible_rec(
        p,
        st,
        cfg,
        loop_idx,
        du,
        cur,
        use_blk,
        use_guard,
        tainted,
        meets,
        0,
        &mut memo,
        &mut budget,
    )
}

/// Checks if every tainted incoming arm of `cur` is BDD-infeasible on the CFG edge `pred -> succ`.
#[allow(clippy::too_many_arguments)]
fn is_phi_taint_infeasible_on_edge(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    cur: Value,
    pred: usize,
    succ: usize,
    tainted: &HashSet<Value>,
    meets: &mut crate::structure::FastMeets,
) -> bool {
    if !is_infeasibility_candidate(st, du, cur) {
        return false;
    }
    let branch_guard = edge_conditions(st, pred, succ)
        .into_iter()
        .find(|&(bv, pol)| !(pol && bv == st.reach[pred]));
    is_phi_taint_infeasible_at(
        p,
        st,
        cfg,
        loop_idx,
        du,
        cur,
        pred,
        branch_guard,
        tainted,
        meets,
    )
}

#[allow(clippy::too_many_arguments)]
fn is_phi_taint_infeasible_rec(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    cur: Value,
    use_blk: usize,
    use_guard: Option<(crate::structure::Bool, bool)>,
    tainted: &HashSet<Value>,
    meets: &mut crate::structure::FastMeets,
    depth: u8,
    memo: &mut HashMap<Value, bool>,
    budget: &mut u32,
) -> bool {
    if let Some(&cached) = memo.get(&cur) {
        return cached;
    }
    if depth >= 8 || *budget == 0 {
        return false;
    }
    *budget -= 1;
    let ur = st.reach[use_blk];
    let (pb, pi) = match du.def.get(&cur).copied() {
        Some(Def::Phi(pb, pi)) => (pb, pi),
        Some(Def::Inst(db, di, wreg)) => {
            if !matches!(wreg, Reg::V(_)) || !cfg.dominates(db, use_blk) {
                memo.insert(cur, false);
                return false;
            }
            let Some(g) = st.guards[db][di] else {
                memo.insert(cur, false);
                return false;
            };
            let inst = &p.blocks[db].insts[di];
            let Some(old) = inst.read(wreg) else {
                memo.insert(cur, false);
                return false;
            };
            if !tainted.contains(&old)
                || real_src_reads(p, inst).iter().any(|rv| tainted.contains(rv))
            {
                memo.insert(cur, false);
                return false;
            }
            if conds_immutable_at(st, du, loop_idx, db, &[(g, false)]) {
                let mut terms = vec![(g, false)];
                if ur != crate::structure::Bool::TRUE {
                    terms.push((ur, true));
                }
                if let Some((ug, pol)) = use_guard {
                    terms.push((ug, pol));
                }
                if !st.bools.meet_fast(&terms, 2048, meets) {
                    memo.insert(cur, true);
                    return true;
                }
            }
            memo.insert(cur, false);
            let res = is_phi_taint_infeasible_rec(
                p,
                st,
                cfg,
                loop_idx,
                du,
                old,
                use_blk,
                use_guard,
                tainted,
                meets,
                depth + 1,
                memo,
                budget,
            );
            memo.insert(cur, res);
            return res;
        }
        _ => {
            memo.insert(cur, false);
            return false;
        }
    };
    if !cfg.dominates(pb, use_blk) {
        memo.insert(cur, false);
        return false;
    }
    memo.insert(cur, false);
    let blk = &p.blocks[pb];
    let mut saw_tainted = false;
    for (pred_idx, &arg) in blk.phis[pi].args.iter().enumerate() {
        if !tainted.contains(&arg) {
            continue;
        }
        saw_tainted = true;
        let pred = blk.preds[pred_idx];
        if cfg.rpo[pred] >= cfg.rpo[pb] {
            return false;
        }
        // Check 1: BDD edge infeasibility.
        let mut arm_infeasible = false;
        let edge = edge_conditions(st, pred, pb);
        if !edge.is_empty() && conds_immutable_at(st, du, loop_idx, pb, &edge) {
            let mut terms = edge;
            if ur != crate::structure::Bool::TRUE {
                terms.push((ur, true));
            }
            if let Some((g, pol)) = use_guard {
                terms.push((g, pol));
            }
            if !st.bools.meet_fast(&terms, 2048, meets) {
                arm_infeasible = true;
            }
        }
        // Check 2: Constant-phi dominating branch contradiction.
        if !arm_infeasible && is_const_phi_arm_contradicted(p, cfg, du, pb, pred_idx, use_blk) {
            arm_infeasible = true;
        }
        // Check 3: Multi-hop phi / guarded tied-dst recursion (e.g. `B200 -> B249 -> B253`).
        if !arm_infeasible
            && matches!(du.def.get(&arg), Some(Def::Phi(..) | Def::Inst(..)))
            && is_phi_taint_infeasible_rec(
                p,
                st,
                cfg,
                loop_idx,
                du,
                arg,
                use_blk,
                use_guard,
                tainted,
                meets,
                depth + 1,
                memo,
                budget,
            )
        {
            arm_infeasible = true;
        }
        if !arm_infeasible {
            return false;
        }
    }
    memo.insert(cur, saw_tainted);
    saw_tainted
}

/// Checks if `rv` is a header/inner-header phi tracking committed `HitKind` (`front_face`),
/// updated via `v_cndmask_b32(rv, front_face, cb_commit_mask)` at `ii >= end_stop` in `cb_end`.
#[allow(clippy::too_many_arguments)]
fn check_committed_front_face_phi(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    cb_end: usize,
    end_stop: usize,
    cb_commit_mask: Value,
    commit_on_true: bool,
    front_face: Value,
    rv: Value,
) -> Option<RayVal> {
    let Some(Def::Phi(pb, pi)) = du.def.get(&rv).copied() else {
        return None;
    };
    let phi = &p.blocks[pb].phis[pi];
    let init_arg = if pb == header {
        let epos = p.blocks[pb].preds.iter().position(|&pr| pr == entry_pred)?;
        phi.args[epos]
    } else if let Some(ref inlp) = region.inner
        && pb == inlp.header
    {
        let epos = p.blocks[pb].preds.iter().position(|pr| !inlp.blocks.contains(pr))?;
        phi.args[epos]
    } else {
        return None;
    };
    let init = resolve_entry_ray_val_all_lanes(
        p,
        analysis_st,
        emit_st,
        cfg,
        du,
        header,
        entry_pred,
        region_blocks,
        init_arg,
    )?;
    for inst in &p.blocks[cb_end].insts[end_stop..] {
        if inst.name() != "v_cndmask_b32" || !real_src_reads(p, inst).contains(&cb_commit_mask) {
            continue;
        }
        let Fields::Valu(vf) = &inst.fields else { continue };
        if vf.src.len() < 3 {
            continue;
        }
        let a0 = operand_ray_val(inst, &vf.src[0]);
        let a1 = operand_ray_val(inst, &vf.src[1]);
        let (keep, upd) = if commit_on_true { (a0, a1) } else { (a1, a0) };
        if keep == Some(RayVal::Value(rv)) && upd == Some(RayVal::Value(front_face)) {
            return Some(init);
        }
    }
    None
}

/// Returns every VGPR output `w` of a partial-EXEC guarded instruction `(b, ii)` that
/// preserves `cur` on inactive (`!guard`) lanes via `select(guard, new_val, cur)`.
fn guarded_tied_dst_outputs(
    st: &crate::structure::Structured,
    inst: &crate::ir::Inst,
    b: usize,
    ii: usize,
    cur: Value,
) -> Vec<Value> {
    if st.guards[b][ii].is_none() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for &(r, w) in &inst.writes {
        if matches!(r, Reg::V(_)) && w != cur && inst.read(r) == Some(cur) {
            out.push(w);
        }
    }
    out
}

/// Collects callback address-computation instructions whose outputs ONLY feed replaced
/// `cb_attr_loads` / `cb_eliminated` inside the lowered callback prefix (`cb_set`, `ui < end_stop`).
#[allow(clippy::too_many_arguments)]
fn collect_callback_dead_addr_insts(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    cb_set: &HashSet<usize>,
    cb_end: usize,
    end_stop: usize,
    cb_attr_loads: &HashMap<Site, AttrLoad>,
    cb_eliminated: &HashSet<Site>,
    protected: &HashSet<Value>,
) -> HashSet<Site> {
    let mut dead: HashSet<Site> = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cb_set {
            let limit = if b == cb_end { end_stop } else { p.blocks[b].insts.len() };
            for (ii, inst) in p.blocks[b].insts[..limit].iter().enumerate() {
                if cb_attr_loads.contains_key(&(b, ii)) || cb_eliminated.contains(&(b, ii)) || dead.contains(&(b, ii)) {
                    continue;
                }
                let n = inst.name();
                if !matches!(
                    n,
                    "s_and_b32" | "s_and_b64" | "s_or_b32" | "s_or_b64" | "s_add_u32" | "s_add_i32"
                        | "s_addc_u32" | "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64"
                        | "s_lshl_b64" | "s_lshl_b32" | "s_lshr_b32" | "s_bfe_u32"
                        | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32"
                        | "v_mov_b32" | "v_or_b32" | "v_or3_b32" | "v_and_b32" | "v_and_or_b32"
                        | "v_lshrrev_b32" | "v_lshlrev_b32" | "v_lshlrev_b64" | "v_bfe_u32"
                        | "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_alignbit_b32"
                        | "v_add_co_u32" | "v_add_co_ci_u32" | "v_add_nc_u32" | "v_add3_u32"
                        | "v_cmp_gt_u32" | "v_cndmask_b32"
                ) {
                    continue;
                }
                if inst.writes.is_empty() {
                    continue;
                }
                // Check if every written non-EXEC/SCC value has all its real lowered uses strictly
                // inside `cb_attr_loads U cb_eliminated U dead` (uses outside `cb_set` or after
                // `end_stop` in `cb_end` belong to skipped traversal merge code; live outputs
                // crossing `end_stop`/`merge_blk` are listed in `protected`).
                let mut has_any_replaced_use = false;
                let mut all_dead = true;
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::S(126 | 127) | Reg::Scc) {
                        continue;
                    }
                    let mut uwork = vec![w];
                    let mut tainted = HashSet::new();
                    tainted.insert(w);
                    let mut popped = HashSet::new();
                    while let Some(cur_u) = uwork.pop() {
                        if !popped.insert(cur_u) {
                            continue;
                        }
                        if protected.contains(&cur_u) {
                            all_dead = false;
                            continue;
                        }
                        for u in du.uses.get(&cur_u).into_iter().flatten() {
                            match *u {
                                Use::Inst(ub, ui) => {
                                    if !cb_set.contains(&ub) || (ub == cb_end && ui >= end_stop) {
                                        continue;
                                    }
                                    let uinst = &p.blocks[ub].insts[ui];
                                    let is_real = real_src_reads(p, uinst).contains(&cur_u);
                                    let passthroughs = guarded_tied_dst_outputs(st, uinst, ub, ui, cur_u);
                                    if cb_attr_loads.contains_key(&(ub, ui))
                                        || cb_eliminated.contains(&(ub, ui))
                                        || dead.contains(&(ub, ui))
                                    {
                                        if is_real
                                            && !is_phi_taint_infeasible_at(
                                                p,
                                                st,
                                                cfg,
                                                loop_idx,
                                                du,
                                                cur_u,
                                                ub,
                                                st.guards[ub][ui].map(|g| (g, true)),
                                                &tainted,
                                                meets,
                                            )
                                        {
                                            has_any_replaced_use = true;
                                        }
                                        if !passthroughs.is_empty()
                                            && !is_phi_taint_infeasible_at(
                                                p,
                                                st,
                                                cfg,
                                                loop_idx,
                                                du,
                                                cur_u,
                                                ub,
                                                st.guards[ub][ui].map(|g| (g, false)),
                                                &tainted,
                                                meets,
                                            )
                                        {
                                            for pw in passthroughs {
                                                if tainted.insert(pw) {
                                                    uwork.push(pw);
                                                }
                                            }
                                        }
                                    } else {
                                        if is_real
                                            && !is_phi_taint_infeasible_at(
                                                p,
                                                st,
                                                cfg,
                                                loop_idx,
                                                du,
                                                cur_u,
                                                ub,
                                                st.guards[ub][ui].map(|g| (g, true)),
                                                &tainted,
                                                meets,
                                            )
                                        {
                                            all_dead = false;
                                        }
                                        if !passthroughs.is_empty()
                                            && !is_phi_taint_infeasible_at(
                                                p,
                                                st,
                                                cfg,
                                                loop_idx,
                                                du,
                                                cur_u,
                                                ub,
                                                st.guards[ub][ui].map(|g| (g, false)),
                                                &tainted,
                                                meets,
                                            )
                                        {
                                            for pw in passthroughs {
                                                if tainted.insert(pw) {
                                                    uwork.push(pw);
                                                }
                                            }
                                        }
                                    }
                                }
                                Use::Phi(pb, pi, pred_idx) => {
                                    if cb_set.contains(&pb) {
                                        let pred = p.blocks[pb].preds[pred_idx];
                                        if let Some((_, then_pred, merge)) = else_flip_info(p, pred)
                                            && merge == pb
                                            && let Some(Def::Phi(epb, epi)) = du.def.get(&cur_u).copied()
                                            && epb == pred
                                        {
                                            let pblk = &p.blocks[pred];
                                            if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
                                                if !tainted.contains(&pblk.phis[epi].args[tpos]) {
                                                    continue;
                                                }
                                            }
                                        }
                                        let pv = p.blocks[pb].phis[pi].value;
                                        if tainted.insert(pv) {
                                            uwork.push(pv);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if all_dead && has_any_replaced_use {
                    dead.insert((b, ii));
                    changed = true;
                }
            }
        }
    }
    dead
}

/// Checks whether `v` is a loop-carried accumulator header phi updated only in `cb_set`.
/// Handles both outer-header (Template A) and inner-header (Template B) loop-carried phis,
/// plus commit-predicated `v_cndmask_b32(header_phi, new_val, cb_commit_mask)` at `ii >= end_stop`.
#[allow(clippy::too_many_arguments)]
fn check_callback_accumulator(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    cb_set: &HashSet<usize>,
    cb_end: usize,
    end_stop: usize,
    cb_commit_mask: Value,
    commit_on_true: bool,
    merge_blk: usize,
    cb_eliminated: &HashSet<Site>,
    v: Value,
) -> Option<CallbackAccum> {
    let Some(Def::Phi(pb, pi)) = du.def.get(&v).copied() else {
        return None;
    };
    let phi = &p.blocks[pb].phis[pi];
    let (init_arg, outer_phi) = if pb == header {
        let epos = p.blocks[pb].preds.iter().position(|&pr| pr == entry_pred)?;
        (phi.args[epos], None)
    } else if let Some(ref inlp) = region.inner
        && pb == inlp.header
    {
        let epos = p.blocks[pb].preds.iter().position(|pr| !inlp.blocks.contains(pr))?;
        let ia = phi.args[epos];
        let op = matches!(du.def.get(&ia), Some(&Def::Phi(opb, _)) if opb == header).then_some(ia);
        (ia, op)
    } else {
        return None;
    };
    let init = resolve_entry_ray_val_all_lanes(
        p,
        analysis_st,
        emit_st,
        cfg,
        du,
        header,
        entry_pred,
        region_blocks,
        init_arg,
    )?;
    let d_pos = p.blocks[merge_blk].preds.iter().position(|&pr| !cb_set.contains(&pr))?;
    let c_pos = p.blocks[merge_blk].preds.iter().position(|&pr| pr == cb_end)?;

    let is_avail_at_end_stop = |val: Value| -> bool {
        if val == v {
            return true;
        }
        match du.def.get(&val).copied() {
            Some(Def::Phi(db, _)) => {
                (cb_set.contains(&db) && cfg.dominates(db, cb_end))
                    || (!region_blocks.contains(&db) && cfg.dominates(db, header))
            }
            Some(Def::Inst(db, ii, _)) => {
                !cb_eliminated.contains(&(db, ii))
                    && ((cb_set.contains(&db)
                        && cfg.dominates(db, cb_end)
                        && (db != cb_end || ii < end_stop))
                        || (!region_blocks.contains(&db) && cfg.dominates(db, header)))
            }
            Some(Def::Input(_)) => true,
            None => false,
        }
    };

    let resolve_back = |raw_back: Value| -> Option<(RayVal, bool)> {
        if is_avail_at_end_stop(raw_back) {
            return Some((RayVal::Value(raw_back), false));
        }
        if let Some(Def::Inst(db, ii, _)) = du.def.get(&raw_back).copied() {
            if db == cb_end && ii >= end_stop {
                let inst = &p.blocks[db].insts[ii];
                if inst.name() == "v_cndmask_b32" && real_src_reads(p, inst).contains(&cb_commit_mask) {
                    if let Fields::Valu(vf) = &inst.fields {
                        if vf.src.len() >= 3 {
                            let a0 = operand_ray_val(inst, &vf.src[0])?;
                            let a1 = operand_ray_val(inst, &vf.src[1])?;
                            let (keep, upd) = if commit_on_true { (a0, a1) } else { (a1, a0) };
                            if keep == RayVal::Value(v) {
                                let ok = match upd {
                                    RayVal::Const(_) => true,
                                    RayVal::Value(uv) => is_avail_at_end_stop(uv),
                                };
                                if ok {
                                    return Some((upd, true));
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    };

    for pass in 0..2 {
        for mphi in &p.blocks[merge_blk].phis {
            if pass == 0 && mphi.reg != phi.reg {
                continue;
            }
            if mphi.args[d_pos] != v {
                continue;
            }
            let merge_back_val = mphi.args[c_pos];
            if merge_back_val == v {
                continue;
            }
            if let Some((back_val, on_commit_only)) = resolve_back(merge_back_val) {
                return Some(CallbackAccum {
                    header_phi: v,
                    outer_phi,
                    init,
                    back_val,
                    merge_back_val,
                    on_commit_only,
                });
            }
        }
    }
    None
}

/// Classifies a single live-out value `v` defined inside `region_blocks`.
#[allow(clippy::too_many_arguments)]
fn classify_live_out(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    region: &BvhRegion,
    region_blocks: &HashSet<usize>,
    header: usize,
    entry_pred: usize,
    v: Value,
    reg: Reg,
    hit_t: Value,
    bary_u: Option<Value>,
    bary_v: Option<Value>,
    front_face: Option<Value>,
    tmax_phis: &HashSet<Value>,
    callback: Option<&Callback>,
    is_template_a: bool,
    meta_loads: &[(Site, [Value; 4])],
    tb_inst_aliases: &HashSet<Value>,
    tb_tri_aliases: &HashSet<Value>,
) -> Option<LiveOutKind> {
    // 1. Direct loop-invariant passthrough of a constant or pre-loop dominating value?
    if let Some(rv) = resolve_loop_invariant_val(p, analysis_st, emit_st, cfg, du, header, region_blocks, v) {
        return Some(LiveOutKind::Passthrough(rv));
    }
    // 2. Check callback accumulators.
    if let Some(cb) = callback {
        for (idx, acc) in cb.accums.iter().enumerate() {
            let mut seeds = vec![acc.header_phi, acc.merge_back_val];
            if let Some(op) = acc.outer_phi {
                seeds.push(op);
            }
            if let RayVal::Value(bv) = acc.back_val {
                seeds.push(bv);
            }
            if seeds.contains(&v) || traces_only_to(p, du, region_blocks, v, &seeds) {
                return Some(LiveOutKind::CallbackAccum(idx));
            }
        }
    }

    // 3. Collect all non-phi leaf definitions reaching `v` inside `region_blocks` (plus header-entry `init`).
    // Use BFS pushing `v_cndmask_b32` src0 (keep/old arm) before src1 (update/candidate arm),
    // and track `v`'s OWN register header-phi entry arg (`own_reg_init`) separately from sibling
    // candidate scratch phis so `cand_inst_ptr` / `cand_tri_ptr` never overwrite `v`'s pre-loop init.
    let mut leaves: Vec<Value> = Vec::new();
    let mut cndmasks: Vec<Value> = Vec::new();
    let mut inits: Vec<RayVal> = Vec::new();
    let mut non_cand_inits: Vec<RayVal> = Vec::new();
    let mut own_reg_init: Option<RayVal> = None;
    let cand_ptrs = [
        callback.and_then(|cb| cb.cand_inst_ptr),
        callback.and_then(|cb| cb.cand_tri_ptr),
    ];
    let mut work: VecDeque<Value> = VecDeque::new();
    work.push_back(v);
    let mut seen = HashSet::new();
    while let Some(cur) = work.pop_front() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(db) = du.def_block(cur) else { continue };
        if !region_blocks.contains(&db) {
            if let Some(rv) = resolve_entry_ray_val_all_lanes(
                p,
                analysis_st,
                emit_st,
                cfg,
                du,
                header,
                entry_pred,
                region_blocks,
                cur,
            ) {
                inits.push(rv);
                if !cand_ptrs.contains(&Some(cur)) {
                    non_cand_inits.push(rv);
                }
            }
            continue;
        }
        match du.def.get(&cur).copied()? {
            Def::Phi(pb, pi) => {
                if pb == header {
                    if let Some(ep) = p.blocks[pb].preds.iter().position(|&pr| pr == entry_pred) {
                        if let Some(rv) = resolve_entry_ray_val_all_lanes(
                            p,
                            analysis_st,
                            emit_st,
                            cfg,
                            du,
                            header,
                            entry_pred,
                            region_blocks,
                            p.blocks[pb].phis[pi].args[ep],
                        ) {
                            if p.blocks[pb].phis[pi].reg == reg && own_reg_init.is_none() {
                                own_reg_init = Some(rv);
                            }
                            if !cand_ptrs.contains(&Some(cur)) {
                                non_cand_inits.push(rv);
                            }
                            inits.push(rv);
                        }
                    }
                    for (idx, &arg) in p.blocks[pb].phis[pi].args.iter().enumerate() {
                        if p.blocks[pb].preds[idx] != entry_pred {
                            work.push_back(arg);
                        }
                    }
                } else {
                    for &arg in &p.blocks[pb].phis[pi].args {
                        work.push_back(arg);
                    }
                }
            }
            Def::Inst(b, ii, _) => {
                let inst = &p.blocks[b].insts[ii];
                match inst.name() {
                    "v_mov_b32" | "s_mov_b32" => {
                        if let Some(src) = real_src_reads(p, inst).into_iter().next() {
                            work.push_back(src);
                        } else {
                            leaves.push(cur);
                        }
                    }
                    "v_cndmask_b32" => {
                        cndmasks.push(cur);
                        let Fields::Valu(vf) = &inst.fields else {
                            leaves.push(cur);
                            continue;
                        };
                        let mut pushed = false;
                        for op in vf.src.iter().take(2) {
                            if let Some(RayVal::Value(rv)) = operand_ray_val(inst, op) {
                                work.push_back(rv);
                                pushed = true;
                            }
                        }
                        if !pushed {
                            leaves.push(cur);
                        }
                    }
                    _ => leaves.push(cur),
                }
            }
            Def::Input(_) => {}
        }
    }

    let direct_header_init = if own_reg_init.is_none() {
        p.blocks[header]
            .phis
            .iter()
            .find(|phi| phi.reg == reg)
            .and_then(|hphi| {
                let ep = p.blocks[header].preds.iter().position(|&pr| pr == entry_pred)?;
                resolve_entry_ray_val_all_lanes(
                    p,
                    analysis_st,
                    emit_st,
                    cfg,
                    du,
                    header,
                    entry_pred,
                    region_blocks,
                    hphi.args[ep],
                )
            })
    } else {
        None
    };
    let init = own_reg_init
        .or(direct_header_init)
        .or_else(|| non_cand_inits.first().copied())
        .or_else(|| inits.first().copied())
        .unwrap_or(RayVal::Const(0));

    // Check against known hit attributes!
    if leaves.contains(&hit_t) || tmax_phis.contains(&v) {
        return Some(LiveOutKind::CommittedRayT { init });
    }
    if bary_u.is_some_and(|bu| leaves.contains(&bu)) {
        return Some(LiveOutKind::CommittedBaryU { init });
    }
    if bary_v.is_some_and(|bv| leaves.contains(&bv)) {
        return Some(LiveOutKind::CommittedBaryV { init });
    }
    if front_face.is_some_and(|ff| leaves.contains(&ff)) {
        return Some(LiveOutKind::CommittedFrontFace { init });
    }

    // Check if `v` is the iteration counter (`s_add_i32(iter, 1)` or `v_add_nc_u32(1, iter)`)
    // or iteration overflow flag (`v_cndmask_b32(0, -1, iter >= max)`).
    if is_iter_counter(p, du, &leaves, region_blocks) {
        return Some(LiveOutKind::IterCounter);
    }
    if is_iter_overflow(p, du, &leaves, &cndmasks, &inits, v, region_blocks) {
        return Some(LiveOutKind::IterOverflow);
    }

    // Check if `v` is CommittedInstPtr or CommittedTriPtr!
    if let Some(cb) = callback {
        if cb.cand_inst_ptr.is_some_and(|ip| seen.contains(&ip) || leaves.contains(&ip)) {
            return Some(LiveOutKind::CommittedInstPtr { init });
        }
        if cb.cand_tri_ptr.is_some_and(|tp| seen.contains(&tp) || leaves.contains(&tp)) {
            return Some(LiveOutKind::CommittedTriPtr { init });
        }
    }
    // Pure-opaque InstPtr / TriPtr detection:
    // - Template A: in `B17` (the `global_load_dwordx4` block), `v_cndmask_b32(old, cur_node, is_inst)`
    //   sets `cur_inst_ptr` (when `node_type == 6`), and `v_cndmask_b32(cur_node, old, is_inst)`
    //   sets `cur_tri_ptr` (when `node_type != 6`)!
    // - Template B: `cur_inst_ptr` is the outer node pointer `S(94)`, and `cur_tri_ptr` is the
    //   inner node pointer copied in `B37 i18`!
    if is_template_a {
        // Look at `B17` (block containing `global_load_dwordx4` at `inst+48`):
        // ONLY match `v_cndmask_b32` whose predicate is `v_cmp_eq_u32 [6, node_type]`.
        if let Some(&(meta_site, _)) = meta_loads.first() {
            let b17 = meta_site.0;
            for inst in &p.blocks[b17].insts {
                if inst.name() == "v_cndmask_b32" {
                    let Some(&(_, w)) = inst.writes.first() else { continue };
                    if !seen.contains(&w) {
                        continue;
                    }
                    let Fields::Valu(vf) = &inst.fields else { continue };
                    let pred_is_node6 = vf.src.get(2).and_then(|op| match *op {
                        Operand::Scalar { code, .. } => inst.read(Reg::S(code)),
                        _ => None,
                    }).is_some_and(|pv| {
                        matches!(du.def.get(&pv), Some(&Def::Inst(cb, ci, _))
                            if p.blocks[cb].insts[ci].name() == "v_cmp_eq_u32"
                                && matches!(&p.blocks[cb].insts[ci].fields, Fields::Valu(cvf)
                                    if cvf.src.iter().any(|op| operand_const(op) == Some(6))))
                    });
                    if !pred_is_node6 {
                        continue;
                    }
                    let s0_is_phi = vf.src.first().and_then(|op| operand_ray_val(inst, op))
                        .is_some_and(|rv| matches!(rv, RayVal::Value(sv) if matches!(du.def.get(&sv), Some(Def::Phi(pb, _)) if *pb == header) || matches!(du.def.get(&sv), Some(Def::Inst(db, _, _)) if *db != b17)));
                    let s1_is_phi = vf.src.get(1).and_then(|op| operand_ray_val(inst, op))
                        .is_some_and(|rv| matches!(rv, RayVal::Value(sv) if matches!(du.def.get(&sv), Some(Def::Phi(pb, _)) if *pb == header)));
                    if s1_is_phi && !s0_is_phi {
                        return Some(LiveOutKind::CommittedTriPtr { init });
                    } else {
                        return Some(LiveOutKind::CommittedInstPtr { init });
                    }
                }
            }
        }
    } else {
        // Template B: match strictly against the exact outer SGPR instance-node aliases
        // and inner VGPR triangle-node aliases.
        let _ = region;
        let is_inst = seen.iter().any(|sv| tb_inst_aliases.contains(sv));
        let is_tri = seen.iter().any(|sv| tb_tri_aliases.contains(sv));
        if is_inst && !is_tri {
            return Some(LiveOutKind::CommittedInstPtr { init });
        }
        if is_tri && !is_inst {
            return Some(LiveOutKind::CommittedTriPtr { init });
        }
    }

    None
}

fn traces_only_to(
    p: &Program,
    du: &DefUse,
    region_blocks: &HashSet<usize>,
    v: Value,
    targets: &[Value],
) -> bool {
    let mut work = vec![v];
    let mut seen = HashSet::new();
    let mut hit = false;
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if targets.contains(&cur) {
            hit = true;
            continue;
        }
        let Some(db) = du.def_block(cur) else { return false };
        if !region_blocks.contains(&db) {
            continue;
        }
        match du.def.get(&cur).copied() {
            Some(Def::Phi(pb, pi)) => {
                for &arg in &p.blocks[pb].phis[pi].args {
                    work.push(arg);
                }
            }
            Some(Def::Inst(b, ii, _)) if matches!(p.blocks[b].insts[ii].name(), "v_mov_b32" | "s_mov_b32") => {
                for rv in real_src_reads(p, &p.blocks[b].insts[ii]) {
                    work.push(rv);
                }
            }
            _ => return false,
        }
    }
    hit
}

fn is_iter_counter(p: &Program, du: &DefUse, leaves: &[Value], region_blocks: &HashSet<usize>) -> bool {
    !leaves.is_empty()
        && leaves.iter().all(|&lv| {
            let Some(Def::Inst(b, ii, _)) = du.def.get(&lv).copied() else {
                return false;
            };
            if !region_blocks.contains(&b) {
                return false;
            }
            let inst = &p.blocks[b].insts[ii];
            match (inst.name(), &inst.fields) {
                ("s_add_i32", Fields::Sop { src, .. }) => src.iter().any(|op| operand_const(op) == Some(1)),
                ("v_add_nc_u32", Fields::Valu(vf)) => vf.src.iter().any(|op| operand_const(op) == Some(1)),
                _ => false,
            }
        })
}

fn is_iter_cap_pred(p: &Program, du: &DefUse, pred_v: Value, region_blocks: &HashSet<usize>) -> bool {
    let mut work = vec![pred_v];
    let mut seen = HashSet::new();
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let Some(Def::Inst(b, ii, _)) = du.def.get(&cur).copied() else {
            continue;
        };
        if !region_blocks.contains(&b) {
            continue;
        }
        let inst = &p.blocks[b].insts[ii];
        let n = inst.name();
        if n.starts_with("v_cmp_") || n.starts_with("s_cmp_") {
            let ops: &[Operand] = match &inst.fields {
                Fields::Valu(vf) => &vf.src,
                Fields::Sop { src, .. } => src,
                _ => &[],
            };
            let has_large_const = ops.iter().any(|op| {
                let c = match operand_ray_val(inst, op) {
                    Some(RayVal::Const(k)) => Some(k),
                    Some(RayVal::Value(rv)) => value_const_u32(p, du, rv),
                    None => None,
                };
                c.is_some_and(|k| (1024..=0x0010_0000).contains(&k))
            });
            if has_large_const {
                return true;
            }
        } else if matches!(n, "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_mov_b32") {
            work.extend(real_src_reads(p, inst));
        }
    }
    false
}

fn is_iter_overflow(
    p: &Program,
    du: &DefUse,
    leaves: &[Value],
    cndmasks: &[Value],
    inits: &[RayVal],
    v: Value,
    region_blocks: &HashSet<usize>,
) -> bool {
    // Matches `v_cndmask_b32(0, -1, iter >= max)` (or swapped) or
    // `v_cndmask_b32(prev_zero_init, -1, iter >= max)` where `prev` starts at 0.
    for &cand in std::iter::once(&v).chain(leaves.iter()) {
        let Some(Def::Inst(b, ii, _)) = du.def.get(&cand).copied() else {
            continue;
        };
        let inst = &p.blocks[b].insts[ii];
        if inst.name() == "v_cndmask_b32" {
            if let Fields::Valu(vf) = &inst.fields {
                if matches!(
                    (vf.src.first().and_then(operand_const), vf.src.get(1).and_then(operand_const)),
                    (Some(0), Some(0xFFFF_FFFF))
                        | (Some(0xFFFF_FFFF), Some(0))
                        | (Some(0), Some(1))
                        | (Some(1), Some(0))
                ) {
                    return true;
                }
            }
        }
    }
    if leaves.is_empty()
        && !cndmasks.is_empty()
        && inits.iter().all(|iv| match *iv {
            RayVal::Const(0) => true,
            RayVal::Value(iv_v) => value_const_u32(p, du, iv_v) == Some(0),
            _ => false,
        })
    {
        let all_iter_cap = cndmasks.iter().all(|&cm| {
            let Some(Def::Inst(b, ii, _)) = du.def.get(&cm).copied() else {
                return false;
            };
            let inst = &p.blocks[b].insts[ii];
            let Fields::Valu(vf) = &inst.fields else {
                return false;
            };
            let c0 = vf.src.first().and_then(operand_const);
            let c1 = vf.src.get(1).and_then(operand_const);
            let sets_flag = matches!(c0, Some(0xFFFF_FFFF | 1)) || matches!(c1, Some(0xFFFF_FFFF | 1));
            let pred_ok = matches!(vf.src.get(2), Some(Operand::Scalar { code, .. }) if inst.read(Reg::S(*code)).is_some_and(|pv| is_iter_cap_pred(p, du, pv, region_blocks)));
            sets_flag && pred_ok
        });
        if all_iter_cap {
            return true;
        }
    }
    false
}

struct PostQueryInfo<'a> {
    qi: usize,
    tlas_load: Site,
    inst_ptr_vals: &'a HashSet<Value>,
    tri_ptr_vals: &'a HashSet<Value>,
}

/// Verifies ALL post-loop consumers of every lifted query's `CommittedInstPtr` and
/// `CommittedTriPtr`, classifying BVH metadata `global_load_*` into `AttrLoad`s and
/// intermediate `inst+60` loads into `eliminated_sites`. Fails closed on any unproven use!
#[allow(clippy::too_many_arguments)]
fn verify_post_loop_consumers(
    parts: &Parts,
    analysis_st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    queries: &[PostQueryInfo<'_>],
    all_skipped: &HashSet<usize>,
) -> Result<(HashMap<Site, AttrLoad>, HashSet<Site>), (Vec<usize>, String)> {
    let p = parts.p;
    let st = analysis_st;
    let mut tlas_loads: HashSet<Site> = HashSet::new();
    let mut inst_ptr_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
    let mut tri_ptr_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();

    for pq in queries {
        tlas_loads.insert(pq.tlas_load);
        for &v in pq.inst_ptr_vals {
            inst_ptr_map.entry(v).or_default().insert(pq.qi);
        }
        for &v in pq.tri_ptr_vals {
            tri_ptr_map.entry(v).or_default().insert(pq.qi);
        }
    }

    // Forward-propagate `inst_ptr_map` and `tri_ptr_map` through phis, moves, cndmasks,
    // and guarded tied-dst overwrites outside `all_skipped` (e.g. `WithFar` merges & exec-flips).
    let inst_ptr_seeds: HashSet<Value> = inst_ptr_map.keys().copied().collect();
    let tri_ptr_seeds: HashSet<Value> = tri_ptr_map.keys().copied().collect();
    propagate_ptr_provenance(
        p,
        st,
        cfg,
        loop_idx,
        du,
        meets,
        all_skipped,
        &inst_ptr_seeds,
        &mut inst_ptr_map,
    );
    propagate_ptr_provenance(
        p,
        st,
        cfg,
        loop_idx,
        du,
        meets,
        all_skipped,
        &tri_ptr_seeds,
        &mut tri_ptr_map,
    );

    // Pass 1: find all post-loop `inst+60` (`BLAS_BASE_SHR8`) loads.
    let mut blas_base_loads: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();
    let mut blas_sites: HashMap<Site, (Value, BTreeSet<usize>)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if all_skipped.contains(&b) {
            continue;
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            if !inst.name().starts_with("global_load_") {
                continue;
            }
            if let Some(qs) = is_inst_plus_60_load(p, st, du, &tlas_loads, &inst_ptr_map, (b, ii)) {
                if let Some(&(_, w)) = inst.writes.first() {
                    blas_base_loads.insert(w, ((b, ii), qs.clone()));
                    blas_sites.insert((b, ii), (w, qs));
                }
            }
        }
    }

    // Pass 2: find and classify ALL post-loop `global_load_*` consuming `inst_ptr`, `tri_ptr`, or `blas_base_loads`.
    let mut attr_loads: HashMap<Site, AttrLoad> = HashMap::new();
    let mut used_blas_sites: HashSet<Site> = HashSet::new();

    // Collect every site reachable forward from `inst_ptr_map`, `tri_ptr_map`, or `blas_base_loads`.
    let mut ptr_consumer_loads: Vec<(Site, BTreeSet<usize>, Value)> = Vec::new();
    for (is_tri, map, seeds) in [
        (false, &inst_ptr_map, &inst_ptr_seeds),
        (true, &tri_ptr_map, &tri_ptr_seeds),
    ] {
        let _ = is_tri;
        let map_keys: HashSet<Value> = map.keys().copied().collect();
        for (&pv, qs) in map {
            // Check every direct/transitive non-copy use of `pv` outside `all_skipped`!
            let mut work = vec![pv];
            let mut seen = HashSet::new();
            // Values produced by guarded constant miss-clears (`v_mov_b32 v, 0/-1` under guard `gd`):
            // carry BVH pointer taint ONLY on `!gd` lanes (where tied-dst `old` survives).
            let mut guarded_clear_neg: HashMap<Value, (usize, crate::structure::Bool)> =
                HashMap::new();
            while let Some(cur) = work.pop() {
                if !seen.insert(cur) {
                    continue;
                }
                let cur_clear_neg = guarded_clear_neg.get(&cur).copied();
                for u in du.uses.get(&cur).into_iter().flatten() {
                    match *u {
                        Use::Phi(pb, pi, pred_idx) => {
                            if all_skipped.contains(&pb) {
                                continue;
                            }
                            // Prune dead `if_pred` arm crossing `else_blk -> merge`!
                            if is_dead_else_flip_edge(p, du, cur, pb, pred_idx, map) {
                                continue;
                            }
                            let pred = p.blocks[pb].preds[pred_idx];
                            if !seeds.contains(&cur)
                                && (is_phi_taint_infeasible_on_edge(
                                    p, st, cfg, loop_idx, du, cur, pred, pb, &map_keys, meets,
                                ) || is_phi_taint_infeasible_on_edge(
                                    p, st, cfg, loop_idx, du, cur, pred, pb, &seen, meets,
                                ))
                            {
                                continue;
                            }
                            if let Some((def_b, gd)) = cur_clear_neg {
                                let edge = edge_conditions(st, pred, pb);
                                if cfg.dominates(def_b, pred)
                                    && cfg.rpo[def_b] <= cfg.rpo[pred]
                                    && bool_valid_forward(st, cfg, du, loop_idx, gd, def_b, pred)
                                    && !edge.is_empty()
                                    && edge.iter().all(|&(ev, _)| {
                                        bool_valid_forward(st, cfg, du, loop_idx, ev, def_b, pred)
                                    })
                                {
                                    let mut terms = edge;
                                    terms.push((gd, false));
                                    if !st.bools.meet_fast(&terms, 2048, meets) {
                                        continue;
                                    }
                                }
                            }
                            let phi_v = p.blocks[pb].phis[pi].value;
                            if inst_ptr_map.contains_key(&phi_v) || tri_ptr_map.contains_key(&phi_v) {
                                continue;
                            }
                            work.push(phi_v);
                        }
                        Use::Inst(ub, ui) => {
                            if all_skipped.contains(&ub) {
                                continue;
                            }
                            let uinst = &p.blocks[ub].insts[ui];
                            if !real_src_reads(p, uinst).contains(&cur) {
                                // Guarded constant miss-clear (`v_mov_b32 v_off, 0 / -1` under
                                // partial EXEC) preserves tied-dst `old` (`cur`) on `!guard` hit
                                // lanes while writing a non-pointer sentinel on `guard` miss lanes.
                                let eff_gd = st.guards[ub][ui].or_else(|| {
                                    (parts.st.guards[ub][ui].is_some()
                                        && st.reach[ub] != crate::structure::Bool::TRUE)
                                        .then_some(st.reach[ub])
                                });
                                if uinst.name() == "v_mov_b32"
                                    && matches!(inst_const_u32(uinst), Some(0 | 0xFFFF_FFFF))
                                    && let Some(gd) = eff_gd
                                    && let Some(&(dst_reg @ Reg::V(_), w)) = uinst.writes.first()
                                    && uinst.read(dst_reg) == Some(cur)
                                    && !is_phi_taint_infeasible_at(
                                        p,
                                        st,
                                        cfg,
                                        loop_idx,
                                        du,
                                        cur,
                                        ub,
                                        Some((gd, false)),
                                        &map_keys,
                                        meets,
                                    )
                                    && !is_phi_taint_infeasible_at(
                                        p,
                                        st,
                                        cfg,
                                        loop_idx,
                                        du,
                                        cur,
                                        ub,
                                        Some((gd, false)),
                                        &seen,
                                        meets,
                                    )
                                {
                                    guarded_clear_neg.insert(w, (ub, gd));
                                    if !inst_ptr_map.contains_key(&w)
                                        && !tri_ptr_map.contains_key(&w)
                                    {
                                        work.push(w);
                                    }
                                }
                                continue;
                            }
                            if let Some((def_b, gd)) = cur_clear_neg
                                && cfg.dominates(def_b, ub)
                                && cfg.rpo[def_b] <= cfg.rpo[ub]
                                && bool_valid_forward(st, cfg, du, loop_idx, gd, def_b, ub)
                            {
                                let mut terms = Vec::with_capacity(3);
                                if st.reach[ub] != crate::structure::Bool::TRUE {
                                    terms.push((st.reach[ub], true));
                                }
                                if let Some(ug) = st.guards[ub][ui] {
                                    terms.push((ug, true));
                                }
                                terms.push((gd, false));
                                if !st.bools.meet_fast(&terms, 2048, meets) {
                                    continue;
                                }
                            }
                            // BDD-exact dead-arm check: if `cur` is a phi whose tainted incoming arms
                            // are ALL BDD-infeasible at `(ub, ui)` (e.g. `else` body reading a VGPR
                            // that was only a BVH ptr in `then`), no lane at `(ub, ui)` observes a ptr!
                            if is_phi_taint_infeasible_at(
                                p,
                                st,
                                cfg,
                                loop_idx,
                                du,
                                cur,
                                ub,
                                st.guards[ub][ui].map(|g| (g, true)),
                                &map_keys,
                                meets,
                            ) || is_phi_taint_infeasible_at(
                                p,
                                st,
                                cfg,
                                loop_idx,
                                du,
                                cur,
                                ub,
                                st.guards[ub][ui].map(|g| (g, true)),
                                &seen,
                                meets,
                            ) {
                                continue;
                            }
                            let un = uinst.name();
                            // Allowed direct scalar/hit tests on raw pointer (`== 0`, `!= 0`, `== -1`, `!= -1`):
                            if matches!(
                                un,
                                "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
                                    | "s_cmp_eq_u32" | "s_cmp_lg_u32"
                            ) {
                                let ops: &[Operand] = match &uinst.fields {
                                    Fields::Valu(vf) => &vf.src,
                                    Fields::Sop { src, .. } => src,
                                    _ => &[],
                                };
                                let ok = ops.iter().any(|op| {
                                    matches!(operand_const(op), Some(0 | 0xFFFF_FFFF))
                                });
                                if ok {
                                    continue;
                                }
                                return Err((
                                    qs.iter().copied().collect(),
                                    format!("post-loop non-zero compare on BVH ptr in B{ub}.i{ui}"),
                                ));
                            }
                            // Signed sign-bit hit-vs-miss test (`ptr < 0` / `ptr >= 0`, exact because hit tag
                            // `((q_idx + 1) << 3)` is non-negative and miss sentinel `-1` is negative).
                            if matches!(
                                un,
                                "v_cmp_lt_i32" | "v_cmpx_lt_i32" | "v_cmp_ge_i32" | "v_cmpx_ge_i32"
                                    | "v_cmp_gt_i32" | "v_cmpx_gt_i32" | "v_cmp_le_i32" | "v_cmpx_le_i32"
                                    | "s_cmp_lt_i32" | "s_cmp_ge_i32" | "s_cmp_gt_i32" | "s_cmp_le_i32"
                            ) {
                                let ops: &[Operand] = match &uinst.fields {
                                    Fields::Valu(vf) => &vf.src,
                                    Fields::Sop { src, .. } => src,
                                    _ => &[],
                                };
                                let ok = ops.iter().any(|op| {
                                    let c = match operand_ray_val(uinst, op) {
                                        Some(RayVal::Const(k)) => Some(k),
                                        Some(RayVal::Value(rv)) if rv != cur => value_const_u32(p, du, rv),
                                        _ => None,
                                    };
                                    matches!(c, Some(0 | 0xFFFF_FFFF))
                                });
                                if ok {
                                    continue;
                                }
                            }
                            // Low-3-bit node-type hit test (`(ptr & 7) < 4`, exact because hit tag has
                            // low 3 bits == 0 < 4 and miss sentinel `-1` has low 3 bits == 7 >= 4).
                            if matches!(
                                un,
                                "v_cmp_gt_u32" | "v_cmpx_gt_u32" | "v_cmp_lt_u32" | "v_cmpx_lt_u32"
                                    | "v_cmp_ge_u32" | "v_cmpx_ge_u32" | "v_cmp_le_u32" | "v_cmpx_le_u32"
                            ) {
                                let ops: &[Operand] = match &uinst.fields {
                                    Fields::Valu(vf) => &vf.src,
                                    _ => &[],
                                };
                                let is_low3_cmp = ops.iter().any(|op| matches!(operand_const(op), Some(2 | 3 | 4)))
                                    && matches!(du.def.get(&cur), Some(&Def::Inst(ab, ai, _))
                                        if p.blocks[ab].insts[ai].name() == "v_and_b32"
                                            && matches!(&p.blocks[ab].insts[ai].fields, Fields::Valu(avf)
                                                if avf.src.iter().any(|op| operand_const(op) == Some(7))));
                                if is_low3_cmp {
                                    if un.starts_with("v_cmpx_") {
                                        continue;
                                    }
                                    // For `v_cmp_lt_u32(v29, 4)` / `v_cmp_gt_u32(4, v29)` guarding hit vs miss
                                    // (`v29 = ptr & 7`), allow as terminal hit predicate unless it feeds a
                                    // `v_cndmask_b32` PrimitiveIndex offset!
                                    let is_hit_test = ops.iter().any(|op| operand_const(op) == Some(4));
                                    if is_hit_test {
                                        continue;
                                    }
                                }
                            }
                            if un.starts_with("global_load_") {
                                if !blas_sites.contains_key(&(ub, ui)) {
                                    ptr_consumer_loads.push(((ub, ui), qs.clone(), pv));
                                }
                                continue;
                            }
                            if matches!(
                                un,
                                "v_mov_b32" | "s_mov_b32" | "s_mov_b64" | "v_cndmask_b32"
                                    | "s_cselect_b32" | "s_cselect_b64" | "v_readfirstlane_b32"
                                    | "v_readlane_b32" | "v_lshrrev_b32" | "s_lshr_b32"
                                    | "v_lshlrev_b64" | "s_lshl_b64" | "s_lshl_b32"
                                    | "v_add_co_u32" | "v_add_co_ci_u32" | "v_add_nc_u32"
                                    | "v_add3_u32" | "s_add_u32" | "s_add_i32" | "s_addc_u32"
                                    | "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
                                    | "s_lshl4_add_u32" | "v_or_b32" | "s_or_b32" | "s_or_b64"
                                    | "v_and_b32" | "s_and_b32" | "s_and_b64" | "v_and_or_b32"
                                    | "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32"
                                    | "v_cmp_gt_u32" | "v_lshlrev_b32" | "v_bfe_u32" | "s_bfe_u32"
                                    | "v_or3_b32" | "v_alignbit_b32" | "v_mul_u32_u24"
                                    | "v_mad_u32_u24" | "v_mad_u64_u32"
                            ) {
                                for &(r, w) in &uinst.writes {
                                    if !matches!(r, Reg::S(126 | 127) | Reg::Scc) {
                                        if !inst_ptr_map.contains_key(&w) && !tri_ptr_map.contains_key(&w) {
                                            work.push(w);
                                        }
                                    }
                                }
                                continue;
                            }
                            return Err((
                                qs.iter().copied().collect(),
                                format!("post-loop unproven consumer {un} of BVH ptr in B{ub}.i{ui}"),
                            ));
                        }
                    }
                }
            }
        }
    }

    // Also include any `global_load_*` consuming `blas_base_loads` directly (such as `[blas_base + 60]`
    // BLAS header loads or `WithFar`-merged triangle loads crossing phis/selects/split shifts).
    for (bv, (bsite, qs)) in &blas_base_loads {
        let mut work = vec![*bv];
        let mut seen = HashSet::new();
        seen.insert(*bv);
        let mut popped = HashSet::new();
        while let Some(cur) = work.pop() {
            if !popped.insert(cur) {
                continue;
            }
            for u in du.uses.get(&cur).into_iter().flatten() {
                match *u {
                    Use::Phi(pb, pi, pred_idx) => {
                        if all_skipped.contains(&pb) {
                            continue;
                        }
                        let pred = p.blocks[pb].preds[pred_idx];
                        if let Some((_, then_pred, merge)) = else_flip_info(p, pred)
                            && merge == pb
                            && let Some(Def::Phi(epb, epi)) = du.def.get(&cur).copied()
                            && epb == pred
                        {
                            let pblk = &p.blocks[pred];
                            if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
                                if !seen.contains(&pblk.phis[epi].args[tpos]) {
                                    continue;
                                }
                            }
                        }
                        if cur != *bv
                            && is_phi_taint_infeasible_on_edge(
                                p, st, cfg, loop_idx, du, cur, pred, pb, &seen, meets,
                            )
                        {
                            continue;
                        }
                        let pv = p.blocks[pb].phis[pi].value;
                        if seen.insert(pv) {
                            work.push(pv);
                        }
                    }
                    Use::Inst(ub, ui) => {
                        if all_skipped.contains(&ub) || (ub, ui) == *bsite {
                            continue;
                        }
                        let uinst = &p.blocks[ub].insts[ui];
                        if !real_src_reads(p, uinst).contains(&cur) {
                            continue;
                        }
                        if is_phi_taint_infeasible_at(
                            p,
                            st,
                            cfg,
                            loop_idx,
                            du,
                            cur,
                            ub,
                            st.guards[ub][ui].map(|g| (g, true)),
                            &seen,
                            meets,
                        ) {
                            continue;
                        }
                        let un = uinst.name();
                        if un.starts_with("global_load_") {
                            if !blas_sites.contains_key(&(ub, ui)) {
                                ptr_consumer_loads.push(((ub, ui), qs.clone(), *bv));
                            }
                            continue;
                        }
                        if matches!(
                            un,
                            "v_lshlrev_b64"
                                | "v_lshlrev_b32"
                                | "v_lshrrev_b32"
                                | "v_add_co_u32"
                                | "v_add_co_ci_u32"
                                | "v_add_nc_u32"
                                | "v_add3_u32"
                                | "v_lshl_add_u32"
                                | "v_lshl_or_b32"
                                | "v_and_or_b32"
                                | "v_add_lshl_u32"
                                | "v_or_b32"
                                | "v_or3_b32"
                                | "v_and_b32"
                                | "v_bfe_u32"
                                | "v_alignbit_b32"
                                | "v_mov_b32"
                                | "v_cndmask_b32"
                                | "v_readfirstlane_b32"
                                | "v_readlane_b32"
                                | "s_lshl_b64"
                                | "s_lshl_b32"
                                | "s_lshr_b32"
                                | "s_add_u32"
                                | "s_add_i32"
                                | "s_addc_u32"
                                | "s_lshl1_add_u32"
                                | "s_lshl2_add_u32"
                                | "s_lshl3_add_u32"
                                | "s_lshl4_add_u32"
                                | "s_or_b32"
                                | "s_or_b64"
                                | "s_and_b32"
                                | "s_and_b64"
                                | "s_bfe_u32"
                                | "s_mov_b32"
                                | "s_mov_b64"
                                | "s_cselect_b32"
                                | "s_cselect_b64"
                        ) {
                            for &(r, w) in &uinst.writes {
                                if !matches!(r, Reg::S(106 | 107 | 126 | 127) | Reg::Scc) {
                                    if seen.insert(w) {
                                        work.push(w);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Deduplicate and classify every consumer `global_load_*`.
    let mut seen_sites: HashSet<Site> = HashSet::new();
    for (site, qs, selector_v) in ptr_consumer_loads {
        if !seen_sites.insert(site) {
            continue;
        }
        let Some((fields, load_qs, blas_sites_used)) = classify_bvh_global_load(
            p,
            st,
            Some(parts.st),
            cfg,
            loop_idx,
            du,
            meets,
            &tlas_loads,
            &inst_ptr_map,
            &tri_ptr_map,
            &blas_base_loads,
            site,
        ) else {
            let lname = p.blocks[site.0].insts[site.1].name();
            return Err((
                qs.iter().copied().collect(),
                format!("post-loop unsupported BVH {lname} at B{}.i{}", site.0, site.1),
            ));
        };
        used_blas_sites.extend(blas_sites_used);
        let source = if load_qs.len() == 1 {
            AttrSource::Single(*load_qs.iter().next().unwrap())
        } else if fields
            .iter()
            .all(|f| matches!(f, AttrField::SynthBlasHeader | AttrField::SynthTriId))
        {
            AttrSource::Single(*load_qs.iter().next().unwrap())
        } else {
            // Find the exact dominating selector Value carrying the merged query_id for `load_qs`.
            let valid_fallback = (inst_ptr_map.get(&selector_v).is_some_and(|sqs| load_qs.is_subset(sqs))
                || tri_ptr_map.get(&selector_v).is_some_and(|sqs| load_qs.is_subset(sqs)))
                && du.def_block(selector_v).is_some_and(|db| cfg.dominates(db, site.0));
            let Some(sel) = find_merged_selector(
                p,
                st,
                cfg,
                du,
                site,
                &inst_ptr_map,
                &tri_ptr_map,
                &blas_base_loads,
                &load_qs,
            )
            .or_else(|| valid_fallback.then_some(selector_v))
            else {
                if why_enabled() {
                    let areads: Vec<u32> = real_src_reads(p, &p.blocks[site.0].insts[site.1])
                        .into_iter()
                        .map(|rv| rv.0)
                        .collect();
                    eprintln!(
                        "[HW-RT] missing_selector B{}.i{}: load_qs={load_qs:?} fields={fields:?} sel_v=v{} reads={areads:?}",
                        site.0, site.1, selector_v.0
                    );
                }
                return Err((
                    load_qs.into_iter().collect(),
                    format!("post-loop merged BVH load missing selector at B{}.i{}", site.0, site.1),
                ));
            };
            AttrSource::Merged {
                selector: sel,
                queries: load_qs.into_iter().collect(),
            }
        };
        attr_loads.insert(
            site,
            AttrLoad {
                source,
                candidate: false,
                header_dominates: false,
                fields,
            },
        );
    }

    // Verify every `inst+60` load feeds ONLY replaced `attr_loads` and mark it eliminated.
    let mut elim_sites: HashSet<Site> = HashSet::new();
    for (bsite, (bv, qs)) in blas_sites {
        if !used_blas_sites.contains(&bsite) {
            return Err((
                qs.into_iter().collect(),
                format!("post-loop unused inst+60 load at B{}.i{}", bsite.0, bsite.1),
            ));
        }
        if let Err(esc) = only_feeds_sites(p, st, cfg, loop_idx, du, meets, bv, &attr_loads, all_skipped) {
            return Err((
                qs.into_iter().collect(),
                format!("post-loop inst+60 load escapes at B{}.i{} ({esc})", bsite.0, bsite.1),
            ));
        }
        elim_sites.insert(bsite);
    }

    Ok((attr_loads, elim_sites))
}

/// Returns true if `cur` is a phi in an `else`-flip block `eb` whose `then_pred` arm is NOT in `map`
/// (i.e. `cur` only carries pointer provenance from `if_pred`, which never flows along `eb -> merge`),
/// and `(pb, pred_idx)` is the `eb -> merge` phi edge.
fn is_dead_else_flip_edge(
    p: &Program,
    du: &DefUse,
    cur: Value,
    pb: usize,
    pred_idx: usize,
    map: &HashMap<Value, BTreeSet<usize>>,
) -> bool {
    let pred = p.blocks[pb].preds[pred_idx];
    let Some((_, then_pred, merge)) = else_flip_info(p, pred) else {
        return false;
    };
    if merge != pb {
        return false;
    }
    let Some(Def::Phi(epb, epi)) = du.def.get(&cur).copied() else {
        return false;
    };
    if epb != pred {
        return false;
    }
    let pblk = &p.blocks[pred];
    if let Some(tpos) = pblk.preds.iter().position(|&pr| pr == then_pred) {
        let then_arg = pblk.phis[epi].args[tpos];
        return !map.contains_key(&then_arg);
    }
    false
}

/// Propagates `CommittedInstPtr` / `CommittedTriPtr` provenance through phis, moves, selects,
/// and guarded partial-EXEC tied-dst overwrites (where `!guard` lanes retain the original pointer).
#[allow(clippy::too_many_arguments)]
fn propagate_ptr_provenance(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    loop_idx: &LoopIndex,
    du: &DefUse,
    meets: &mut crate::structure::FastMeets,
    all_skipped: &HashSet<usize>,
    seeds: &HashSet<Value>,
    map: &mut HashMap<Value, BTreeSet<usize>>,
) {
    let mut map_keys: HashSet<Value> = map.keys().copied().collect();
    let mut work: VecDeque<Value> = map.keys().copied().collect();
    let mut in_work: HashSet<Value> = map_keys.clone();
    // Uses pruned as dead/infeasible; rechecked only after `work` drains if `map_keys` grew.
    let mut pruned: Vec<(Value, Use)> = Vec::new();
    let mut pruned_set: HashSet<(Value, Use)> = HashSet::new();
    let mut last_recheck_keys = map_keys.len();

    let step_use = |v: Value,
                        u: Use,
                        map: &mut HashMap<Value, BTreeSet<usize>>,
                        map_keys: &mut HashSet<Value>,
                        work: &mut VecDeque<Value>,
                        in_work: &mut HashSet<Value>,
                        pruned: &mut Vec<(Value, Use)>,
                        pruned_set: &mut HashSet<(Value, Use)>,
                        meets: &mut crate::structure::FastMeets|
     -> bool {
        let Some(qs) = map.get(&v).cloned() else {
            return false;
        };
        match u {
            Use::Phi(pb, pi, pred_idx) if !all_skipped.contains(&pb) => {
                let pv = p.blocks[pb].phis[pi].value;
                if map.get(&pv).is_some_and(|e| qs.is_subset(e)) {
                    return false;
                }
                if is_dead_else_flip_edge(p, du, v, pb, pred_idx, map) {
                    if pruned_set.insert((v, u)) {
                        pruned.push((v, u));
                    }
                    return false;
                }
                let pred = p.blocks[pb].preds[pred_idx];
                if !seeds.contains(&v)
                    && is_phi_taint_infeasible_on_edge(
                        p, st, cfg, loop_idx, du, v, pred, pb, map_keys, meets,
                    )
                {
                    if pruned_set.insert((v, u)) {
                        pruned.push((v, u));
                    }
                    return false;
                }
                let entry = map.entry(pv).or_default();
                let before = entry.len();
                entry.extend(&qs);
                if entry.len() > before {
                    map_keys.insert(pv);
                    if in_work.insert(pv) {
                        work.push_back(pv);
                    }
                    return true;
                }
                false
            }
            Use::Inst(ub, ui) if !all_skipped.contains(&ub) => {
                let inst = &p.blocks[ub].insts[ui];
                let direct_copy = matches!(inst.name(), "v_mov_b32" | "s_mov_b32" | "v_cndmask_b32")
                    && real_src_reads(p, inst).contains(&v);
                if direct_copy {
                    if let Some(&(_, w)) = inst.writes.first() {
                        if map.get(&w).is_some_and(|e| qs.is_subset(e)) {
                            return false;
                        }
                        if !seeds.contains(&v)
                            && is_phi_taint_infeasible_at(
                                p,
                                st,
                                cfg,
                                loop_idx,
                                du,
                                v,
                                ub,
                                st.guards[ub][ui].map(|g| (g, true)),
                                map_keys,
                                meets,
                            )
                        {
                            if pruned_set.insert((v, u)) {
                                pruned.push((v, u));
                            }
                            return false;
                        }
                        let entry = map.entry(w).or_default();
                        let before = entry.len();
                        entry.extend(&qs);
                        if entry.len() > before {
                            map_keys.insert(w);
                            if in_work.insert(w) {
                                work.push_back(w);
                            }
                            return true;
                        }
                    }
                    false
                } else if let Some(gd) = st.guards[ub][ui]
                    && inst.name() == "v_mov_b32"
                    && matches!(inst_const_u32(inst), Some(0 | 0xFFFF_FFFF))
                {
                    let any_new = inst.writes.iter().any(|&(dst_reg, w)| {
                        matches!(dst_reg, Reg::V(_))
                            && inst.reads.iter().any(|&(rr, rv)| rr == dst_reg && rv == v)
                            && !map.get(&w).is_some_and(|e| qs.is_subset(e))
                    });
                    if !any_new {
                        return false;
                    }
                    if !seeds.contains(&v)
                        && is_phi_taint_infeasible_at(
                            p,
                            st,
                            cfg,
                            loop_idx,
                            du,
                            v,
                            ub,
                            Some((gd, false)),
                            map_keys,
                            meets,
                        )
                    {
                        if pruned_set.insert((v, u)) {
                            pruned.push((v, u));
                        }
                        return false;
                    }
                    let mut grew = false;
                    // Guarded constant miss-clear (`if (miss) v = 0`) keeps `v` on `!guard` (hit) lanes.
                    for &(dst_reg, w) in &inst.writes {
                        if matches!(dst_reg, Reg::V(_))
                            && inst.reads.iter().any(|&(rr, rv)| rr == dst_reg && rv == v)
                        {
                            let entry = map.entry(w).or_default();
                            let before = entry.len();
                            entry.extend(&qs);
                            if entry.len() > before {
                                map_keys.insert(w);
                                if in_work.insert(w) {
                                    work.push_back(w);
                                }
                                grew = true;
                            }
                        }
                    }
                    grew
                } else {
                    false
                }
            }
            _ => false,
        }
    };

    loop {
        while let Some(v) = work.pop_front() {
            in_work.remove(&v);
            for &u in du.uses.get(&v).into_iter().flatten() {
                step_use(
                    v,
                    u,
                    map,
                    &mut map_keys,
                    &mut work,
                    &mut in_work,
                    &mut pruned,
                    &mut pruned_set,
                    meets,
                );
            }
        }
        if pruned.is_empty() || map_keys.len() == last_recheck_keys {
            break;
        }
        last_recheck_keys = map_keys.len();
        let old_pruned = std::mem::take(&mut pruned);
        pruned_set.clear();
        let mut reopened = false;
        for (v, u) in old_pruned {
            if step_use(
                v,
                u,
                map,
                &mut map_keys,
                &mut work,
                &mut in_work,
                &mut pruned,
                &mut pruned_set,
                meets,
            ) {
                reopened = true;
            }
        }
        if !reopened {
            break;
        }
    }
}

/// Finds a dominating merged pointer `Value` (whose provenance covers `load_qs`) feeding `site`.
/// Supports direct merged pointers, guarded tied-dst bypass, sibling phis in the same merge block
/// with matching per-arm query provenance, and sibling `v_cndmask_b32` sharing the same predicate.
#[allow(clippy::too_many_arguments)]
fn find_merged_selector(
    p: &Program,
    st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    site: Site,
    inst_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    tri_ptr_map: &HashMap<Value, BTreeSet<usize>>,
    blas_base_loads: &HashMap<Value, (Site, BTreeSet<usize>)>,
    load_qs: &BTreeSet<usize>,
) -> Option<Value> {
    let ptr_qs = |val: Value| -> Option<&BTreeSet<usize>> {
        inst_ptr_map.get(&val).or_else(|| tri_ptr_map.get(&val))
    };
    let collect_arm_qs = |seed: Value| -> BTreeSet<usize> {
        let mut out = BTreeSet::new();
        let mut w = vec![seed];
        let mut s = HashSet::new();
        while let Some(cur) = w.pop() {
            if !s.insert(cur) || s.len() > 64 {
                continue;
            }
            if let Some(qs) = ptr_qs(cur) {
                out.extend(qs);
                continue;
            }
            if let Some((_, qs)) = blas_base_loads.get(&cur) {
                out.extend(qs);
                continue;
            }
            match du.def.get(&cur).copied() {
                Some(Def::Inst(db, di, _)) => {
                    let dinst = &p.blocks[db].insts[di];
                    if dinst.name() == "v_lshlrev_b64" {
                        if let Fields::Valu(vf) = &dinst.fields {
                            if let Some(Operand::Vector { reg, .. }) = vf.src.get(1) {
                                if let Some(rv) = dinst.read(Reg::V(*reg)) {
                                    w.push(rv);
                                }
                            }
                        }
                    } else {
                        let rs = real_src_reads(p, dinst);
                        if rs.is_empty() && st.guards[db][di].is_some() {
                            if let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first() {
                                if let Some(old) = dinst.read(dst_reg) {
                                    w.push(old);
                                }
                            }
                        } else {
                            w.extend(rs);
                        }
                    }
                }
                Some(Def::Phi(pb, pi)) => {
                    w.extend(p.blocks[pb].phis[pi].args.iter().copied());
                }
                _ => {}
            }
        }
        out
    };

    let inst = &p.blocks[site.0].insts[site.1];
    let mut work = real_src_reads(p, inst);
    let mut seen = HashSet::new();
    let mut superset_cand: Option<Value> = None;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        let dom_ok = du.def_block(v).is_some_and(|db| cfg.dominates(db, site.0));
        if dom_ok {
            if let Some(qs) = ptr_qs(v) {
                if qs == load_qs {
                    return Some(v);
                }
                if superset_cand.is_none() && load_qs.is_subset(qs) {
                    superset_cand = Some(v);
                }
            }
        }
        match du.def.get(&v).copied() {
            Some(Def::Inst(db, di, _)) => {
                let dinst = &p.blocks[db].insts[di];
                // Check sibling `v_cndmask_b32` in the same dominating block with the same predicate.
                if dom_ok && dinst.name() == "v_cndmask_b32" {
                    if let Fields::Valu(vf) = &dinst.fields {
                        if let Some(Operand::Scalar { code, .. }) = vf.src.get(2)
                            && let Some(pred_v) = dinst.read(Reg::S(*code))
                        {
                            let a0_qs = vf
                                .src
                                .first()
                                .and_then(|op| operand_ray_val(dinst, op))
                                .map(|rv| match rv {
                                    RayVal::Value(av) => collect_arm_qs(av),
                                    RayVal::Const(_) => BTreeSet::new(),
                                })
                                .unwrap_or_default();
                            let a1_qs = vf
                                .src
                                .get(1)
                                .and_then(|op| operand_ray_val(dinst, op))
                                .map(|rv| match rv {
                                    RayVal::Value(av) => collect_arm_qs(av),
                                    RayVal::Const(_) => BTreeSet::new(),
                                })
                                .unwrap_or_default();
                            if !a0_qs.is_empty() || !a1_qs.is_empty() {
                                for sib in &p.blocks[db].insts {
                                    if sib.name() != "v_cndmask_b32" {
                                        continue;
                                    }
                                    let Some(&(_, sw)) = sib.writes.first() else { continue };
                                    let Some(sqs) = ptr_qs(sw) else { continue };
                                    if !load_qs.is_subset(sqs) {
                                        continue;
                                    }
                                    let Fields::Valu(svf) = &sib.fields else { continue };
                                    let same_pred = matches!(svf.src.get(2), Some(Operand::Scalar { code: sc, .. }) if sib.read(Reg::S(*sc)) == Some(pred_v));
                                    if !same_pred {
                                        continue;
                                    }
                                    let s0_ok = a0_qs.is_empty()
                                        || matches!(svf.src.first().and_then(|op| operand_ray_val(sib, op)), Some(RayVal::Value(s0)) if ptr_qs(s0).is_some_and(|q| a0_qs.is_subset(q)));
                                    let s1_ok = a1_qs.is_empty()
                                        || matches!(svf.src.get(1).and_then(|op| operand_ray_val(sib, op)), Some(RayVal::Value(s1)) if ptr_qs(s1).is_some_and(|q| a1_qs.is_subset(q)));
                                    if s0_ok && s1_ok {
                                        if sqs == load_qs {
                                            return Some(sw);
                                        }
                                        superset_cand.get_or_insert(sw);
                                    }
                                }
                            }
                        }
                    }
                }
                if dinst.name() == "v_lshlrev_b64" {
                    if let Fields::Valu(vf) = &dinst.fields {
                        if let Some(Operand::Vector { reg, .. }) = vf.src.get(1) {
                            if let Some(rv) = dinst.read(Reg::V(*reg)) {
                                work.push(rv);
                            }
                        }
                    }
                } else {
                    let rs = real_src_reads(p, dinst);
                    if st.guards[db][di].is_some()
                        && !(db == site.0 && st.guards[db][di] == st.guards[site.0][site.1])
                        && let Some(&(dst_reg @ Reg::V(_), _)) = dinst.writes.first()
                        && let Some(old) = dinst.read(dst_reg)
                    {
                        work.push(old);
                    }
                    work.extend(rs);
                }
            }
            Some(Def::Phi(pb, pi)) if dom_ok => {
                // Check sibling phis in the same dominating merge block whose per-arm pointer
                // provenance matches `phi.args[k]` on every arm carrying a BVH query.
                let addr_phi = &p.blocks[pb].phis[pi];
                let arm_qs: Vec<BTreeSet<usize>> =
                    addr_phi.args.iter().map(|&a| collect_arm_qs(a)).collect();
                if arm_qs.iter().any(|q| !q.is_empty()) {
                    for sib in &p.blocks[pb].phis {
                        let Some(sqs) = ptr_qs(sib.value) else { continue };
                        if !load_qs.is_subset(sqs) || sib.args.len() != addr_phi.args.len() {
                            continue;
                        }
                        let arms_match = arm_qs.iter().enumerate().all(|(k, aq)| {
                            aq.is_empty()
                                || ptr_qs(sib.args[k]).is_some_and(|sq| aq.is_subset(sq))
                        });
                        if arms_match {
                            if sqs == load_qs {
                                return Some(sib.value);
                            }
                            superset_cand.get_or_insert(sib.value);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    superset_cand
}

/// Resolves the pre-loop entry value of a VGPR `reg` known to be observed only on
/// inactive lanes (`!header_active`) that never modify `reg` inside `region_blocks`.
#[allow(clippy::too_many_arguments)]
fn resolve_inactive_vgpr_init(
    p: &Program,
    analysis_st: &crate::structure::Structured,
    emit_st: &crate::structure::Structured,
    cfg: &Cfg,
    du: &DefUse,
    header: usize,
    entry_pred: usize,
    region_blocks: &HashSet<usize>,
    v: Value,
    reg: Reg,
) -> Option<RayVal> {
    let v_blk = du.def_block(v);
    let dominates_v = |rv: RayVal| -> bool {
        match rv {
            RayVal::Const(_) => true,
            RayVal::Value(iv) => match (du.def_block(iv), v_blk) {
                (Some(db), Some(vb)) => cfg.dominates(db, vb),
                _ => true,
            },
        }
    };
    if let Some(hphi) = p.blocks[header].phis.iter().find(|phi| phi.reg == reg) {
        if let Some(ep) = p.blocks[header].preds.iter().position(|&pr| pr == entry_pred) {
            if let Some(rv) = resolve_entry_ray_val_all_lanes(
                p,
                analysis_st,
                emit_st,
                cfg,
                du,
                header,
                entry_pred,
                region_blocks,
                hphi.args[ep],
            ) && dominates_v(rv)
            {
                return Some(rv);
            }
        }
    }
    // Fallback when `header` has no phi for `reg` (or entry_pred def does not dominate `v`):
    // trace phis and tied-dst `old` reads of `reg` back to a unique dominating pre-loop value.
    let mut work = vec![v];
    let mut seen = HashSet::new();
    let mut init: Option<RayVal> = None;
    while let Some(cur) = work.pop() {
        if !seen.insert(cur) {
            continue;
        }
        if !du.def_block(cur).is_some_and(|db| region_blocks.contains(&db)) {
            let rv = resolve_entry_ray_val_all_lanes(
                p,
                analysis_st,
                emit_st,
                cfg,
                du,
                header,
                entry_pred,
                region_blocks,
                cur,
            )?;
            if !dominates_v(rv) {
                return None;
            }
            match init {
                None => init = Some(rv),
                Some(prev) if prev == rv => {}
                Some(_) => return None,
            }
            continue;
        }
        match du.def.get(&cur).copied()? {
            Def::Phi(pb, pi) => {
                if pb == header {
                    let ep = p.blocks[pb].preds.iter().position(|&pr| pr == entry_pred)?;
                    work.push(p.blocks[pb].phis[pi].args[ep]);
                } else {
                    for &arg in &p.blocks[pb].phis[pi].args {
                        work.push(arg);
                    }
                }
            }
            Def::Inst(ib, ii, wreg) if wreg == reg => {
                let old = p.blocks[ib].insts[ii].read(reg)?;
                work.push(old);
            }
            _ => return None,
        }
    }
    init
}

/// Returns the data-operand register reads of an address-computing instruction
/// (excluding lane indices on `v_readlane_b32`, select predicates on `v_cndmask_b32`
/// / `s_cselect_b32`, EXEC, SCC, and tied-dst reads).
fn tlas_addr_data_reads(inst: &Inst) -> Vec<Value> {
    let name = inst.name();
    let mut out = Vec::new();
    let mut push_op = |op: &Operand| match *op {
        Operand::Scalar { code, dwords } if code <= 105 => {
            for k in 0..dwords {
                if let Some(rv) = inst.read(Reg::S(code + k)) {
                    if !out.contains(&rv) {
                        out.push(rv);
                    }
                }
            }
        }
        Operand::Vector { reg, dwords } => {
            for k in 0..dwords {
                if let Some(rv) = inst.read(Reg::V(reg + k)) {
                    if !out.contains(&rv) {
                        out.push(rv);
                    }
                }
            }
        }
        _ => {}
    };
    match &inst.fields {
        Fields::Sop { src, .. } => {
            let limit = if name == "s_cselect_b32" { 2 } else { src.len() };
            for op in src.iter().take(limit) {
                push_op(op);
            }
        }
        Fields::Valu(vf) => {
            let limit = match name {
                "v_readlane_b32" => 1,
                "v_cndmask_b32" => 2,
                _ => vf.src.len(),
            };
            for op in vf.src.iter().take(limit) {
                push_op(op);
            }
        }
        _ => {}
    }
    out
}

/// Returns whether `target` is reachable from `start` along forward CFG edges
/// (bounded by `cfg.rpo[target]`).
fn forward_reachable(p: &Program, cfg: &Cfg, start: usize, target: usize) -> bool {
    if start == target {
        return true;
    }
    let limit = cfg.rpo[target];
    if limit == usize::MAX || cfg.rpo[start] >= limit {
        return false;
    }
    let mut work = vec![start];
    let mut seen = HashSet::new();
    seen.insert(start);
    while let Some(cur) = work.pop() {
        for succ in p.blocks[cur].exit.successors() {
            if succ == target {
                return true;
            }
            if succ < cfg.rpo.len()
                && cfg.rpo[succ] > cfg.rpo[cur]
                && cfg.rpo[succ] < limit
                && seen.insert(succ)
            {
                work.push(succ);
            }
        }
    }
    false
}

/// Checks whether every guard compare in `guard_blocks` gates only lifted BVH loop(s):
/// among the private branch arms of the guard (successors not reachable from another
/// successor of the same branch, excluding the skip/merge target), at least one arm
/// dominates a lifted header and no arm dominates any unlifted BVH loop header.
fn guards_only_lifted_loops(
    p: &Program,
    cfg: &Cfg,
    guard_blocks: &[usize],
    plan: &Plan,
    unlifted_headers: &HashSet<usize>,
) -> bool {
    if unlifted_headers.is_empty() {
        return true;
    }
    for &gb in guard_blocks {
        let mut br_blk = gb;
        for _ in 0..4 {
            match p.blocks[br_blk].exit {
                crate::ir::Exit::Jump(next) if next != br_blk => br_blk = next,
                _ => break,
            }
        }
        let succs: Vec<usize> = p.blocks[br_blk]
            .exit
            .successors()
            .into_iter()
            .filter(|&s| s < cfg.rpo.len() && cfg.rpo[s] != usize::MAX && cfg.rpo[s] > cfg.rpo[br_blk])
            .collect();
        if succs.is_empty() {
            return false;
        }
        // Keep only private branch arms (exclude skip/merge targets reachable from another arm).
        let arms: Vec<usize> = succs
            .iter()
            .copied()
            .filter(|&s| !succs.iter().any(|&other| other != s && forward_reachable(p, cfg, other, s)))
            .collect();
        if arms.is_empty() {
            return false;
        }
        let gates_lifted = arms
            .iter()
            .any(|&s| plan.by_header.keys().any(|&lh| cfg.dominates(s, lh)));
        let gates_unlifted = arms
            .iter()
            .any(|&s| unlifted_headers.iter().any(|&uh| cfg.dominates(s, uh)));
        if !gates_lifted || gates_unlifted {
            return false;
        }
    }
    true
}

/// Eliminates dead Template A `[TLAS + 48]` pre-loop root loads or replaces Template B
/// `[TLAS + 48]` empty-TLAS guard loads with constant `1` once the loops consuming or
/// guarded by them have been lifted.
fn collect_preloop_tlas_header_loads(
    parts: &Parts,
    cfg: &Cfg,
    du: &DefUse,
    regions: &[BvhRegion],
    lifted_tlas_loads: &HashSet<Site>,
    plan: &mut Plan,
) {
    let p = parts.p;
    let unlifted_headers: HashSet<usize> = regions
        .iter()
        .map(|r| r.outer.header)
        .filter(|h| !plan.by_header.contains_key(h))
        .collect();
    for &(site, addr) in &parts.res.scalar {
        if addr.param != crate::resource::MEMORY || !plan.is_live_site(site.0, site.1) {
            continue;
        }
        let inst = &p.blocks[site.0].insts[site.1];
        let name = inst.name();
        if !matches!(name, "global_load_dword" | "s_load_dword") {
            continue;
        }
        let is_off48 = match inst.fields {
            Fields::Flat { offset, .. } => offset == 48 || addr_has_or_const(p, du, inst, 48),
            Fields::Smem { offset, .. } => offset == 48 || addr_has_or_const(p, du, inst, 48),
            _ => false,
        };
        if !is_off48 {
            continue;
        }
        // Trace address reads back to see if this load reads `[TLAS + 48]` from a lifted TLAS.
        let mut work = real_src_reads(p, inst);
        let mut seen = HashSet::new();
        let mut hits_lifted_tlas = false;
        let mut hits_other_load = false;
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            match du.def.get(&v).copied() {
                Some(Def::Phi(pb, pi)) => {
                    for &arg in &p.blocks[pb].phis[pi].args {
                        work.push(arg);
                    }
                }
                Some(Def::Inst(db, di, _)) => {
                    if lifted_tlas_loads.contains(&(db, di)) {
                        hits_lifted_tlas = true;
                        continue;
                    }
                    let dinst = &p.blocks[db].insts[di];
                    if matches!(dinst.fields, Fields::Flat { .. } | Fields::Smem { .. }) {
                        hits_other_load = true;
                        continue;
                    }
                    if matches!(
                        dinst.name(),
                        "s_and_b32"
                            | "v_and_b32"
                            | "s_or_b32"
                            | "v_or_b32"
                            | "s_mov_b32"
                            | "s_mov_b64"
                            | "v_mov_b32"
                            | "v_mov_b64"
                            | "v_readfirstlane_b32"
                            | "v_readlane_b32"
                            | "v_cndmask_b32"
                            | "s_cselect_b32"
                            | "s_lshl_b64"
                            | "s_lshr_b64"
                            | "v_lshlrev_b64"
                            | "v_lshrrev_b64"
                            | "s_add_u32"
                            | "s_addc_u32"
                            | "v_add_co_u32"
                            | "v_add_co_ci_u32"
                    ) {
                        for rv in tlas_addr_data_reads(dinst) {
                            work.push(rv);
                        }
                    }
                }
                _ => {}
            }
        }
        if !hits_lifted_tlas || hits_other_load {
            continue;
        }
        let Some(&(_, w)) = inst.writes.first() else { continue };
        // Check all transitive uses of `w`:
        // - If all uses are inside eliminated/skipped blocks -> `eliminated_sites`!
        // - If used ONLY by zero-compare guards (`s_cmp_gt_i32` / `v_cmp_gt_i32` / etc.)
        //   gating lifted loop(s) -> `const_replacements -> 1`!
        let mut all_in_skipped = true;
        let mut all_guard_cmp = true;
        let mut guard_blocks: Vec<usize> = Vec::new();
        let mut uwork = vec![w];
        let mut useen = HashSet::new();
        while let Some(cur) = uwork.pop() {
            if !useen.insert(cur) {
                continue;
            }
            let uses = du.uses.get(&cur).map(Vec::as_slice).unwrap_or(&[]);
            for u in uses {
                match *u {
                    Use::Phi(pb, _, _) => {
                        if !plan.skipped_blocks.contains(&pb) && !plan.by_header.contains_key(&pb) {
                            all_in_skipped = false;
                            all_guard_cmp = false;
                        }
                    }
                    Use::Inst(ub, ui) => {
                        if !plan.is_live_site(ub, ui) {
                            continue;
                        }
                        let uinst = &p.blocks[ub].insts[ui];
                        if !real_src_reads(p, uinst).contains(&cur) {
                            continue;
                        }
                        all_in_skipped = false;
                        let uname = uinst.name();
                        if matches!(uname, "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32") {
                            if let Some(&(_, cw)) = uinst.writes.first() {
                                uwork.push(cw);
                            } else {
                                all_guard_cmp = false;
                            }
                        } else if matches!(
                            uname,
                            "s_cmp_gt_i32"
                                | "s_cmp_lg_u32"
                                | "s_cmp_eq_u32"
                                | "s_cmp_lt_i32"
                                | "s_cmp_ge_i32"
                                | "s_cmp_le_i32"
                                | "v_cmp_gt_i32"
                                | "v_cmp_ne_u32"
                                | "v_cmp_eq_u32"
                                | "v_cmp_lt_i32"
                                | "v_cmp_ge_i32"
                                | "v_cmp_le_i32"
                                | "v_cmpx_gt_i32"
                                | "v_cmpx_ne_u32"
                                | "v_cmpx_eq_u32"
                                | "v_cmpx_lt_i32"
                        ) {
                            let ops: &[Operand] = match &uinst.fields {
                                Fields::Sop { src, .. } => src,
                                Fields::Valu(vf) => &vf.src,
                                _ => &[],
                            };
                            let cmp_zero = ops.iter().any(|op| {
                                operand_const(op) == Some(0)
                                    || operand_ray_val(uinst, op).is_some_and(|rv| {
                                        matches!(
                                            rv,
                                            RayVal::Value(ov)
                                                if ov != cur && value_const_u32(p, du, ov) == Some(0)
                                        )
                                    })
                            });
                            if cmp_zero {
                                if !guard_blocks.contains(&ub) {
                                    guard_blocks.push(ub);
                                }
                            } else {
                                all_guard_cmp = false;
                            }
                        } else {
                            all_guard_cmp = false;
                        }
                    }
                }
            }
        }
        if all_in_skipped {
            plan.eliminated_sites.insert(site);
        } else if all_guard_cmp
            && !guard_blocks.is_empty()
            && guards_only_lifted_loops(p, cfg, &guard_blocks, plan, &unlifted_headers)
        {
            plan.const_replacements.insert(site, 1);
        }
    }
}

/// Returns whether BDD `b` is satisfiable when `target` is forced to `val`.
fn bdd_sat_with(bools: &Bools, b: Bool, target: Atom, val: bool) -> bool {
    let mut memo: HashMap<Bool, bool> = HashMap::new();
    fn go(bools: &Bools, b: Bool, target: Atom, val: bool, memo: &mut HashMap<Bool, bool>) -> bool {
        if b == Bool::FALSE {
            return false;
        }
        if b == Bool::TRUE {
            return true;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let Some((atom, lo, hi)) = bools.node(b) else {
            return false;
        };
        let r = if atom == target {
            go(bools, if val { hi } else { lo }, target, val, memo)
        } else {
            go(bools, lo, target, val, memo) || go(bools, hi, target, val, memo)
        };
        memo.insert(b, r);
        r
    }
    go(bools, b, target, val, &mut memo)
}

impl<'a> Lower<'a> {
    fn eval_ray_val_i32(&mut self, rv: RayVal, offset: usize) -> Result<V, Stop> {
        match rv {
            RayVal::Const(k) => Ok(self.s.m.i32(k)),
            RayVal::Value(v) => self.i32_of(v).map_err(|w| unsupported(offset, w)),
        }
    }

    fn eval_ray_val_f32(&mut self, rv: RayVal, offset: usize) -> Result<V, Stop> {
        let bits = self.eval_ray_val_i32(rv, offset)?;
        Ok(self.as_float(bits))
    }

    /// Evaluates an `AttrField` directly from `rq` in block `blk`, returning its `i32` bit pattern.
    fn emit_rq_field(&mut self, blk: usize, rq: V, candidate: bool, field: AttrField) -> V {
        let prev = self.cur;
        self.cur = blk;
        let out = match field {
            AttrField::InstanceId => self.s.rq_state_scalar_i32(
                blk,
                if candidate {
                    rq_op::CANDIDATE_INSTANCE_ID
                } else {
                    rq_op::COMMITTED_INSTANCE_ID
                },
                rq,
            ),
            AttrField::InstanceContribution => self.s.rq_state_scalar_i32(
                blk,
                if candidate {
                    rq_op::CANDIDATE_INSTANCE_CONTRIBUTION
                } else {
                    rq_op::COMMITTED_INSTANCE_CONTRIBUTION
                },
                rq,
            ),
            AttrField::InstanceIndex => self.s.rq_state_scalar_i32(
                blk,
                if candidate {
                    rq_op::CANDIDATE_INSTANCE_INDEX
                } else {
                    rq_op::COMMITTED_INSTANCE_INDEX
                },
                rq,
            ),
            AttrField::PrimitiveIndex => self.s.rq_state_scalar_i32(
                blk,
                if candidate {
                    rq_op::CANDIDATE_PRIMITIVE_INDEX
                } else {
                    rq_op::COMMITTED_PRIMITIVE_INDEX
                },
                rq,
            ),
            AttrField::GeometryIndexShl8 => {
                let g = self.s.rq_state_scalar_i32(
                    blk,
                    if candidate {
                        rq_op::CANDIDATE_GEOMETRY_INDEX
                    } else {
                        rq_op::COMMITTED_GEOMETRY_INDEX
                    },
                    rq,
                );
                let k8 = self.s.m.i32(8);
                self.s.m.bin(blk, Bin::Shl, g, k8)
            }
            AttrField::ObjectToWorld { row, col } => {
                let f = self.s.rq_state_matrix_f32(
                    blk,
                    if candidate {
                        rq_op::CANDIDATE_OBJ_TO_WORLD_3X4
                    } else {
                        rq_op::COMMITTED_OBJ_TO_WORLD_3X4
                    },
                    rq,
                    u32::from(row),
                    col,
                );
                self.as_int(f)
            }
            AttrField::WorldToObject { row, col } => {
                let f = self.s.rq_state_matrix_f32(
                    blk,
                    if candidate {
                        rq_op::CANDIDATE_WORLD_TO_OBJ_3X4
                    } else {
                        rq_op::COMMITTED_WORLD_TO_OBJ_3X4
                    },
                    rq,
                    u32::from(row),
                    col,
                );
                self.as_int(f)
            }
            AttrField::SynthBlasHeader => self.s.m.i32(0x00FF_FFFF),
            AttrField::SynthTriId => self.s.m.i32(0x0909_0909),
            AttrField::SynthTriVertexComp { .. } => {
                unreachable!("SynthTriVertexComp emitted via emit_rq_fields_into")
            }
        };
        self.cur = prev;
        out
    }

    /// Synthesizes a branchless Duff (2017) orthonormal tangent pair `(t1, t2)` around the
    /// unit object-space geometric normal `n` facing the ray on FrontFace (`cross(t1, t2) = n`).
    fn emit_synth_tri_basis(&mut self, blk: usize, rq: V, candidate: bool) -> ([V; 3], [V; 3]) {
        let dir_op = if candidate {
            rq_op::CANDIDATE_OBJ_RAY_DIRECTION
        } else {
            rq_op::COMMITTED_OBJ_RAY_DIRECTION
        };
        let ff_op = if candidate {
            rq_op::CANDIDATE_TRIANGLE_FRONT_FACE
        } else {
            rq_op::COMMITTED_TRIANGLE_FRONT_FACE
        };
        let dx = self.s.rq_state_vector_f32(blk, dir_op, rq, 0);
        let dy = self.s.rq_state_vector_f32(blk, dir_op, rq, 1);
        let dz = self.s.rq_state_vector_f32(blk, dir_op, rq, 2);
        let ff = self.s.rq_state_scalar_i1(blk, ff_op, rq);

        let f32t = self.s.t.f32;
        let f0 = self.s.m.f32(0.0f32.to_bits());
        let f1 = self.s.m.f32(1.0f32.to_bits());
        let fm1 = self.s.m.f32((-1.0f32).to_bits());
        let eps = self.s.m.f32(1e-20f32.to_bits());

        let dx2 = self.s.m.bin(blk, Bin::Mul, dx, dx);
        let dy2 = self.s.m.bin(blk, Bin::Mul, dy, dy);
        let dz2 = self.s.m.bin(blk, Bin::Mul, dz, dz);
        let lxy = self.s.m.bin(blk, Bin::Add, dx2, dy2);
        let len2 = self.s.m.bin(blk, Bin::Add, lxy, dz2);
        let len2_safe = self
            .s
            .op(blk, "binary.f32", Attr::ReadNone, f32t, 35, &[len2, eps]);
        let inv_len = self
            .s
            .op(blk, "unary.f32", Attr::ReadNone, f32t, 25, &[len2_safe]);
        let neg_inv = self.s.m.bin(blk, Bin::Sub, f0, inv_len);
        let scale = self.s.m.select(blk, ff, neg_inv, inv_len);
        let nx = self.s.m.bin(blk, Bin::Mul, dx, scale);
        let ny = self.s.m.bin(blk, Bin::Mul, dy, scale);
        let nz = self.s.m.bin(blk, Bin::Mul, dz, scale);

        let nz_ge0 = self.s.m.cmp(blk, pred::OGE, nz, f0);
        let s = self.s.m.select(blk, nz_ge0, f1, fm1);
        let denom = self.s.m.bin(blk, Bin::Add, s, nz);
        let a = self.s.m.bin(blk, Bin::FDivRcp, fm1, denom);
        let nxy = self.s.m.bin(blk, Bin::Mul, nx, ny);
        let b = self.s.m.bin(blk, Bin::Mul, nxy, a);

        let nx2 = self.s.m.bin(blk, Bin::Mul, nx, nx);
        let snx2 = self.s.m.bin(blk, Bin::Mul, s, nx2);
        let snx2a = self.s.m.bin(blk, Bin::Mul, snx2, a);
        let t1x = self.s.m.bin(blk, Bin::Add, f1, snx2a);
        let t1y = self.s.m.bin(blk, Bin::Mul, s, b);
        let snx = self.s.m.bin(blk, Bin::Mul, s, nx);
        let t1z = self.s.m.bin(blk, Bin::Sub, f0, snx);

        let ny2 = self.s.m.bin(blk, Bin::Mul, ny, ny);
        let ny2a = self.s.m.bin(blk, Bin::Mul, ny2, a);
        let t2y = self.s.m.bin(blk, Bin::Add, s, ny2a);
        let t2z = self.s.m.bin(blk, Bin::Sub, f0, ny);

        ([t1x, t1y, t1z], [b, t2y, t2z])
    }

    /// Emits all `AttrField`s of a single replaced BVH load inside `blk`, caching any
    /// synthetic triangle basis across the 3 components of a `global_load_dwordx3`.
    fn emit_rq_fields_in_blk(
        &mut self,
        blk: usize,
        rq: V,
        candidate: bool,
        fields: &[AttrField],
        off_v: Option<V>,
    ) -> Vec<V> {
        let mut basis: Option<([V; 3], [V; 3])> = None;
        let prev = self.cur;
        self.cur = blk;
        let mut out = Vec::with_capacity(fields.len());
        for &field in fields {
            let v = match field {
                AttrField::SynthTriVertexComp { off, comp } => {
                    let (t1, t2) = *basis
                        .get_or_insert_with(|| self.emit_synth_tri_basis(blk, rq, candidate));
                    let f0 = self.s.m.f32(0.0f32.to_bits());
                    let c = usize::from(comp);
                    let fval = match off {
                        RayVal::Const(0) => f0,
                        RayVal::Const(12) => t1[c],
                        RayVal::Const(_) => t2[c],
                        RayVal::Value(_) => {
                            let ov = off_v.expect("pre-evaluated vertex offset");
                            let k0 = self.s.m.i32(0);
                            let k12 = self.s.m.i32(12);
                            let is0 = self.s.m.cmp(blk, pred::EQ, ov, k0);
                            let is12 = self.s.m.cmp(blk, pred::EQ, ov, k12);
                            let t12 = self.s.m.select(blk, is12, t1[c], t2[c]);
                            self.s.m.select(blk, is0, f0, t12)
                        }
                    };
                    self.as_int(fval)
                }
                other => self.emit_rq_field(blk, rq, candidate, other),
            };
            out.push(v);
        }
        self.cur = prev;
        out
    }

    /// Seeds external `st.bools` atoms referenced inside callback blocks `cb.blocks` that were
    /// defined in skipped traversal blocks `q.skipped_blocks`, using exact BDD implication from
    /// `cb.entry`'s entry `EXEC` condition.
    fn seed_cb_external_bools(&mut self, q: &LiftedQuery, cb: &Callback) {
        let p = self.x.p;
        let st = self.x.st;
        let cb_set: HashSet<usize> = cb.blocks.iter().copied().collect();
        // Collect entry-EXEC conditions known to hold on entry to `cb.entry`.
        let mut conds: Vec<(Bool, bool)> = Vec::new();
        if st.reach[cb.entry] != Bool::TRUE && st.reach[cb.entry] != Bool::FALSE {
            conds.push((st.reach[cb.entry], true));
        }
        if let Some(&dispatch) = p.blocks[cb.entry].preds.first() {
            if let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[dispatch]
            {
                if taken == cb.entry {
                    conds.push((when, true));
                } else if not_taken == cb.entry {
                    conds.push((when, false));
                }
            }
        }
        // Also inspect saved entry EXEC mask in `cb.entry` (first `s_mov_b32/b64 s <- exec` or
        // `s_and_saveexec_*` occurring before any instruction modifies EXEC).
        for inst in &p.blocks[cb.entry].insts {
            match inst.name() {
                "s_mov_b32" | "s_mov_b64" => {
                    let reads_exec = matches!(
                        &inst.fields,
                        Fields::Sop { src, .. }
                            if src.first().is_some_and(|op| matches!(op, Operand::Scalar { code, .. } if *code == EXEC || *code == EXEC + 1))
                    );
                    if reads_exec {
                        if let Some(&(_, w)) = inst
                            .writes
                            .iter()
                            .find(|&&(r, _)| !matches!(r, Reg::S(126 | 127) | Reg::Scc))
                        {
                            if let Some(&bv) = st.masks.get(&w) {
                                conds.push((bv, true));
                                break;
                            }
                        }
                    }
                }
                "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                    if let Some(&(_, w)) = inst
                        .writes
                        .iter()
                        .find(|&&(r, _)| !matches!(r, Reg::S(126 | 127) | Reg::Scc))
                    {
                        if let Some(&bv) = st.masks.get(&w) {
                            conds.push((bv, true));
                            break;
                        }
                    }
                }
                _ => {}
            }
            if inst.writes.iter().any(|&(r, _)| matches!(r, Reg::S(126 | 127))) {
                break;
            }
        }

        // Collect all `Atom`s appearing in guards, exits, masks, and phi_masks inside `cb.blocks`.
        let mut atoms: HashSet<Atom> = HashSet::new();
        let mut collect = |bv: Bool| {
            for a in st.bools.support(bv) {
                atoms.insert(a);
            }
        };
        for &b in &cb.blocks {
            let limit = if b == cb.end {
                cb.end_stop
            } else {
                p.blocks[b].insts.len()
            };
            for &g in &st.guards[b][..limit] {
                if let Some(bv) = g {
                    collect(bv);
                }
            }
            if b != cb.end {
                if let LaneExit::Branch { when, .. } = st.exits[b] {
                    collect(when);
                }
            }
            if b != cb.entry {
                for phi in &p.blocks[b].phis {
                    if let Some(args) = st.phi_masks.get(&phi.value) {
                        for &bv in args {
                            collect(bv);
                        }
                    }
                }
            }
            for inst in &p.blocks[b].insts[..limit] {
                for &(_, r) in &inst.reads {
                    if let Some(&bv) = st.masks.get(&r) {
                        collect(bv);
                    }
                }
            }
        }

        for atom in atoms {
            let av = match atom {
                Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) | Atom::Opaque(v) => {
                    v
                }
                Atom::Constant(_) => continue,
            };
            let Some(&db) = self.def_block.get(&av) else {
                continue;
            };
            if !q.skipped_blocks.contains(&db) || cb_set.contains(&db) {
                continue;
            }
            let mut forced: Option<bool> = None;
            for &(bv, expect_true) in &conds {
                if expect_true {
                    let sat_f = bdd_sat_with(&st.bools, bv, atom, false);
                    let sat_t = bdd_sat_with(&st.bools, bv, atom, true);
                    if !sat_f && sat_t {
                        forced = Some(true);
                        break;
                    } else if !sat_t && sat_f {
                        forced = Some(false);
                        break;
                    }
                } else {
                    // `!bv` holds: if forcing `atom = false` forces `bv` to be always true (i.e. `!bv` false),
                    // skip unless clearly implied; check exact `!bv` via checking `sat` of `!bv`?
                    // `entry_exec` saved in `cb.entry` directly encodes `expect_true`, covering all cases.
                }
            }
            // Fallback for header EXEC phi when no saved EXEC was in `cb.entry`.
            if forced.is_none()
                && matches!(atom, Atom::Phi(v) if p.blocks[q.header].phis.iter().any(|ph| ph.value == v && matches!(ph.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)))
            {
                forced = Some(true);
            }
            if let Some(val) = forced {
                let bval = self.s.m.bool(val);
                match atom {
                    Atom::Lane(v) => {
                        self.lane_bits.insert(v, bval);
                    }
                    Atom::Uniform(v) => {
                        self.vals.insert(v, Val::Bit(bval));
                    }
                    Atom::Phi(v) => {
                        self.mask_phis.insert(v, bval);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Lowers lifted BVH loop `q_idx` at `q.header` into SM 6.6 `RayQuery` DXIL.
    /// In paired-lane Wave64 mode, called once for lane 0 (`terminate_to_exit = false`)
    /// and once for lane 1 (`terminate_to_exit = true`).
    pub(super) fn emit_ray_query(&mut self, q_idx: usize, terminate_to_exit: bool) -> Result<(), Stop> {
        let q = self.rq_plan.queries[q_idx].clone();
        let offset = self.x.p.blocks[q.header].offset;
        let header_blk = self.cur;

        // Allocate synthetic root SRV TLAS handle and inline RayQuery handle in entry block.
        let tlas_h = self.s.root_tlas_handle(q.tlas_slot);
        let rq = self.s.allocate_ray_query(q.const_ray_flags);
        self.rq_handles.insert(q_idx, rq);

        // Evaluate ray parameters in `header_blk` (before any entry guard branch).
        let origin = [
            self.eval_ray_val_f32(q.origin[0], offset)?,
            self.eval_ray_val_f32(q.origin[1], offset)?,
            self.eval_ray_val_f32(q.origin[2], offset)?,
        ];
        let direction = [
            self.eval_ray_val_f32(q.direction[0], offset)?,
            self.eval_ray_val_f32(q.direction[1], offset)?,
            self.eval_ray_val_f32(q.direction[2], offset)?,
        ];
        let t_min = self.eval_ray_val_f32(q.t_min, offset)?;
        let t_max = self.eval_ray_val_f32(q.t_max, offset)?;
        let raw_mask = self.eval_ray_val_i32(q.instance_mask, offset)?;
        let kff = self.s.m.i32(0xFF);
        let instance_mask = self.s.m.bin(header_blk, Bin::And, raw_mask, kff);

        let mut ray_flags = self.s.m.i32(q.const_ray_flags);
        if let Some(dc) = q.dyn_cull_flags {
            let d = self.i32_of(dc).map_err(|w| unsupported(offset, w))?;
            let km = self.s.m.i32(0x30);
            let bits = self.s.m.bin(header_blk, Bin::And, d, km);
            ray_flags = self.s.m.bin(header_blk, Bin::Or, ray_flags, bits);
        }
        if let Some(do_) = q.dyn_opaque_flags {
            let d = self.i32_of(do_).map_err(|w| unsupported(offset, w))?;
            let km = self.s.m.i32(0x03);
            let bits = self.s.m.bin(header_blk, Bin::And, d, km);
            ray_flags = self.s.m.bin(header_blk, Bin::Or, ray_flags, bits);
        }
        if let Some(ds) = q.dyn_skip_opaque_flags {
            let d = self.i32_of(ds).map_err(|w| unsupported(offset, w))?;
            let km = self.s.m.i32(0xC0);
            let bits = self.s.m.bin(header_blk, Bin::And, d, km);
            ray_flags = self.s.m.bin(header_blk, Bin::Or, ray_flags, bits);
        }

        // Pre-evaluate live-out initial values and callback accumulator initial values in `header_blk`.
        let mut live_inits: Vec<V> = Vec::with_capacity(q.live_outs.len());
        let zero = self.s.m.i32(0);
        for &(_, kind) in &q.live_outs {
            let init_v = match kind {
                LiveOutKind::CommittedRayT { init }
                | LiveOutKind::CommittedBaryU { init }
                | LiveOutKind::CommittedBaryV { init }
                | LiveOutKind::CommittedFrontFace { init }
                | LiveOutKind::CommittedInstPtr { init }
                | LiveOutKind::CommittedTriPtr { init }
                | LiveOutKind::Passthrough(init) => self.eval_ray_val_i32(init, offset)?,
                LiveOutKind::CallbackAccum(k) => {
                    let init_rv = q
                        .callback
                        .as_ref()
                        .and_then(|cb| cb.accums.get(k))
                        .map(|a| a.init)
                        .unwrap_or(RayVal::Const(0));
                    self.eval_ray_val_i32(init_rv, offset)?
                }
                LiveOutKind::IterOverflow | LiveOutKind::IterCounter | LiveOutKind::DeadScratch => {
                    zero
                }
            };
            live_inits.push(init_v);
        }

        let accum_inits: Vec<V> = if let Some(ref cb) = q.callback {
            let mut v = Vec::with_capacity(cb.accums.len());
            for acc in &cb.accums {
                v.push(self.eval_ray_val_i32(acc.init, offset)?);
            }
            v
        } else {
            Vec::new()
        };

        // Determine entry lane guard (`partial_active` and any non-TRUE header entry EXEC mask).
        let mut entry_guard = self.partial_active;
        if let Some(exec_phi) = self.x.p.blocks[q.header]
            .phis
            .iter()
            .find(|ph| matches!(ph.reg, Reg::S(c) if c == EXEC || c == EXEC + 1))
        {
            if let Some(mask_args) = self.x.st.phi_masks.get(&exec_phi.value) {
                // Find the unique non-skipped entry predecessor of `q.header`.
                if let Some(epos) = self.x.p.blocks[q.header]
                    .preds
                    .iter()
                    .position(|pr| !q.skipped_blocks.contains(pr))
                {
                    let em = mask_args[epos];
                    if em != Bool::TRUE {
                        let g = self.boolean(em, header_blk).map_err(|w| unsupported(offset, w))?;
                        entry_guard = Some(match entry_guard {
                            Some(a) => self.s.m.bin(header_blk, Bin::And, a, g),
                            None => g,
                        });
                    }
                }
            }
        }
        // Guard against NaN, inverted, or zero-length rays (`t_min < t_max` and every ray
        // component ordered) matching the console's half-open `[t_min, t_max)` triangle hit
        // test so zero-length rays (`t_min == t_max`) skip `TraceRayInline` instead of
        // falsely self-hitting under DXR 1.1's closed `[t_min, t_max]` interval.
        let mut ray_valid = self.s.m.cmp(header_blk, pred::OLT, t_min, t_max);
        for &v in origin.iter().chain(&direction) {
            let ordered = self.s.m.cmp(header_blk, pred::ORD, v, v);
            ray_valid = self.s.m.bin(header_blk, Bin::And, ray_valid, ordered);
        }
        entry_guard = Some(match entry_guard {
            Some(a) => self.s.m.bin(header_blk, Bin::And, a, ray_valid),
            None => ray_valid,
        });
        self.rq_active.insert(q_idx, entry_guard);

        let (trace_blk, guarded_done_blk) = if let Some(g) = entry_guard {
            let tb = self.s.m.new_block();
            let db = self.s.m.new_block();
            self.s.m.terminate(header_blk, Term::CondBr(g, tb, db));
            (tb, Some(db))
        } else {
            (header_blk, None)
        };

        // Start inline ray traversal.
        self.cur = trace_blk;
        self.s.rq_trace_inline(
            trace_blk,
            rq,
            tlas_h,
            ray_flags,
            instance_mask,
            origin,
            t_min,
            direction,
            t_max,
        );

        let proceed_head = self.s.m.new_block();
        let proceed_body = self.s.m.new_block();
        let proceed_exit = self.s.m.new_block();
        self.s.m.terminate(trace_blk, Term::Br(proceed_head));

        let i32t = self.s.t.i32;
        let accum_phis: Vec<V> = (0..accum_inits.len())
            .map(|_| self.s.m.phi(proceed_head, i32t))
            .collect();
        let cont = self.s.rq_proceed(proceed_head, rq);
        self.s
            .m
            .terminate(proceed_head, Term::CondBr(cont, proceed_body, proceed_exit));

        if let Some(ref cb) = q.callback {
            let proceed_latch = self.s.m.new_block();
            // DXR 1.1: confirm candidate is a non-opaque triangle (`CandidateType() == 0`).
            let cand_type = self.s.rq_state_scalar_i32(proceed_body, rq_op::CANDIDATE_TYPE, rq);
            let is_tri = self.s.m.cmp(proceed_body, pred::EQ, cand_type, zero);
            let cand_start = self.s.m.new_block();
            self.s
                .m
                .terminate(proceed_body, Term::CondBr(is_tri, cand_start, proceed_latch));

            let (cb_end_tail, do_commit, accum_backs) = if let Some(commit_on_ff) = cb.inline_ff_min_t {
                self.cur = cand_start;
                let ff = self.s.rq_state_scalar_i1(
                    cand_start,
                    rq_op::CANDIDATE_TRIANGLE_FRONT_FACE,
                    rq,
                );
                let cand_t = self.s.rq_state_scalar_f32(
                    cand_start,
                    rq_op::CANDIDATE_TRIANGLE_RAY_T,
                    rq,
                );
                let acc_f = self.as_float(accum_phis[0]);
                let min_f = self.max_min(false, acc_f, cand_t);
                let min_i = self.as_int(min_f);
                let bt = self.s.m.bool(true);
                let not_ff = self.s.m.bin(cand_start, Bin::Xor, ff, bt);
                let (do_c, track_c) = if commit_on_ff { (ff, not_ff) } else { (not_ff, ff) };
                let next_acc = self.s.m.select(cand_start, track_c, min_i, accum_phis[0]);
                (cand_start, do_c, vec![next_acc])
            } else {
                let cb_setup = if cb.needs_instance_waterfall {
                    // Wave-uniformize on `CandidateInstanceIndex()` so `v_readfirstlane_b32` on
                    // instance metadata inside the callback is sound.
                    let wf_head = self.s.m.new_block();
                    let setup = self.s.m.new_block();
                    self.s.m.terminate(cand_start, Term::Br(wf_head));
                    let key =
                        self.s
                            .rq_state_scalar_i32(wf_head, rq_op::CANDIDATE_INSTANCE_INDEX, rq);
                    self.s.flags |= flags::WAVE_OPS;
                    let first =
                        self.s
                            .op(wf_head, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[key]);
                    let eq = self.s.m.cmp(wf_head, pred::EQ, key, first);
                    self.s.m.terminate(wf_head, Term::CondBr(eq, setup, wf_head));
                    setup
                } else {
                    cand_start
                };

                // Seed candidate values and external bool atoms in `cb_setup`.
                self.cur = cb_setup;
                if let Some(v) = cb.cand_ray_t {
                    let f = self
                        .s
                        .rq_state_scalar_f32(cb_setup, rq_op::CANDIDATE_TRIANGLE_RAY_T, rq);
                    let x = self.as_int(f);
                    self.vals.insert(v, Val::I32(x));
                }
                if let Some(v) = cb.cand_bary_u {
                    let f = self.s.rq_state_vector_f32(
                        cb_setup,
                        rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                        rq,
                        0,
                    );
                    let x = self.as_int(f);
                    self.vals.insert(v, Val::I32(x));
                }
                if let Some(v) = cb.cand_bary_v {
                    let f = self.s.rq_state_vector_f32(
                        cb_setup,
                        rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS,
                        rq,
                        1,
                    );
                    let x = self.as_int(f);
                    self.vals.insert(v, Val::I32(x));
                }
                if let Some(v) = cb.cand_front_face {
                    let ff = self.s.rq_state_scalar_i1(
                        cb_setup,
                        rq_op::CANDIDATE_TRIANGLE_FRONT_FACE,
                        rq,
                    );
                    let kfe = self.s.m.i32(0xFE);
                    let kff_hit = self.s.m.i32(0xFF);
                    let hk = self.s.m.select(cb_setup, ff, kfe, kff_hit);
                    self.vals.insert(v, Val::I32(hk));
                }
                let q_id = self.s.m.i32(((q_idx + 1) as u32) << 3);
                if let Some(v) = cb.cand_inst_ptr {
                    self.vals.insert(v, Val::I32(q_id));
                }
                if let Some(v) = cb.cand_tri_ptr {
                    self.vals.insert(v, Val::I32(q_id));
                }
                if let Some(v) = cb.committed_ray_t_phi {
                    let f = self.s.rq_state_scalar_f32(cb_setup, rq_op::COMMITTED_RAY_T, rq);
                    let x = self.as_int(f);
                    self.vals.insert(v, Val::I32(x));
                }
                if let Some((v, init_rv)) = cb.committed_front_face_phi {
                    let status = self
                        .s
                        .rq_state_scalar_i32(cb_setup, rq_op::COMMITTED_STATUS, rq);
                    let k1 = self.s.m.i32(1);
                    let has_hit = self.s.m.cmp(cb_setup, pred::EQ, status, k1);
                    let ff = self.s.rq_state_scalar_i1(
                        cb_setup,
                        rq_op::COMMITTED_TRIANGLE_FRONT_FACE,
                        rq,
                    );
                    let kfe = self.s.m.i32(0xFE);
                    let kff_hit = self.s.m.i32(0xFF);
                    let hk = self.s.m.select(cb_setup, ff, kfe, kff_hit);
                    let init_i = self.eval_ray_val_i32(init_rv, offset)?;
                    let x = self.s.m.select(cb_setup, has_hit, hk, init_i);
                    self.vals.insert(v, Val::I32(x));
                }
                for &(sv, rv) in &cb.seeded_consts {
                    let x = self.eval_ray_val_i32(rv, offset)?;
                    self.vals.insert(sv, Val::I32(x));
                }
                for (k, acc) in cb.accums.iter().enumerate() {
                    self.vals.insert(acc.header_phi, Val::I32(accum_phis[k]));
                    if let Some(op) = acc.outer_phi {
                        self.vals.insert(op, Val::I32(accum_phis[k]));
                    }
                }
                self.seed_cb_external_bools(&q, cb);

                // Any remaining non-EXEC/SCC values defined in `q.skipped_blocks` that appear
                // in `cb.blocks` phis or guarded tied-dst reads (e.g. under wave-wide / paired
                // lowering) were already proved unobservable by `detect_callback_and_commit_mode`
                // on per-lane `analysis_st`; seed them to `0` so guarded selects and local phis
                // stay valid SSA.
                let cb_set: HashSet<usize> = cb.blocks.iter().copied().collect();
                for &b in &cb.blocks {
                    if b != cb.entry {
                        for phi in &self.x.p.blocks[b].phis {
                            if matches!(phi.reg, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                || phi.reg == Reg::Scc
                            {
                                continue;
                            }
                            for &arg in &phi.args {
                                if !self.vals.contains_key(&arg)
                                    && self
                                        .def_block
                                        .get(&arg)
                                        .is_some_and(|db| q.skipped_blocks.contains(db))
                                {
                                    self.vals.insert(arg, Val::I32(zero));
                                }
                            }
                        }
                    }
                    let limit = if b == cb.end {
                        cb.end_stop
                    } else {
                        self.x.p.blocks[b].insts.len()
                    };
                    for inst in &self.x.p.blocks[b].insts[..limit] {
                        for &(r, rv) in &inst.reads {
                            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1)
                                || r == Reg::Scc
                            {
                                continue;
                            }
                            if !self.vals.contains_key(&rv)
                                && self
                                    .def_block
                                    .get(&rv)
                                    .is_some_and(|db| q.skipped_blocks.contains(db))
                            {
                                self.vals.insert(rv, Val::I32(zero));
                            }
                        }
                    }
                }

                // Allocate DXIL blocks for all `cb.blocks` and register any internal loop counters.
                for &b in &cb.blocks {
                    self.block[b] = Some(self.s.m.new_block());
                }
                for &b in &cb.blocks {
                    let is_inner_hdr = self.x.p.blocks[b]
                        .preds
                        .iter()
                        .any(|&pr| cb_set.contains(&pr) && self.rpo[b] <= self.rpo[pr]);
                    if is_inner_hdr {
                        let blk = self.block[b].expect("cb block");
                        let phi = self.s.m.phi(blk, i32t);
                        self.counters.insert(b, (phi, Vec::new()));
                    }
                }
                self.s
                    .m
                    .terminate(cb_setup, Term::Br(self.block[cb.entry].expect("cb entry")));

                // Lower each callback IR block in RPO order.
                // In paired-lane Wave64 mode, isolate `self.twin` so callback-internal branches
                // and phis lower independently for the current lane, then fill and clean up
                // `cb_set`-local state before the sibling lane lowers `cb.blocks`.
                let saved_twin = self.twin.take();
                let saved_halves = if saved_twin.is_some() {
                    self.halves.take()
                } else {
                    None
                };
                let mut cb_res: Result<(), Stop> = Ok(());
                for &b in &cb.blocks {
                    self.cur = self.block[b].expect("cb block");
                    self.cur_ir = b;
                    if b != cb.entry {
                        self.block_phis(b);
                    }
                    let limit = if b == cb.end {
                        cb.end_stop
                    } else {
                        self.x.p.blocks[b].insts.len()
                    };
                    for ii in 0..limit {
                        if let Err(e) = self.inst(b, ii) {
                            cb_res = Err(e);
                            break;
                        }
                    }
                    if cb_res.is_err() {
                        break;
                    }
                    self.block_done();
                    self.tail[b] = Some(self.cur);
                    if b != cb.end {
                        if let Err(e) = self.exit(b) {
                            cb_res = Err(e);
                            break;
                        }
                    }
                }
                let tail = self.cur;
                // Evaluate commit condition and callback accumulator back-values at `cb.end`
                // BEFORE filling `cb_set` phis so any phi in `cb.end` is recorded in `read_phis`.
                let mut end_vals: Option<(V, Vec<V>)> = None;
                if cb_res.is_ok() {
                    self.cur = tail;
                    let eval_end = (|| -> Result<(V, Vec<V>), Stop> {
                        let do_c = match cb.commit_cond {
                            CommitCond::EqConst { val, target } => {
                                let x = self.i32_of(val).map_err(|w| unsupported(offset, w))?;
                                let t = self.s.m.i32(target);
                                self.s.m.cmp(tail, pred::EQ, x, t)
                            }
                            CommitCond::NeConst { val, target } => {
                                let x = self.i32_of(val).map_err(|w| unsupported(offset, w))?;
                                let t = self.s.m.i32(target);
                                self.s.m.cmp(tail, pred::NE, x, t)
                            }
                        };
                        let mut backs = Vec::with_capacity(cb.accums.len());
                        for (k, acc) in cb.accums.iter().enumerate() {
                            let raw = self
                                .eval_ray_val_i32(acc.back_val, offset)
                                .map_err(|_| {
                                    unsupported(offset, "callback accumulator unavailable at end_stop")
                                })?;
                            let bv = if acc.on_commit_only {
                                self.s.m.select(tail, do_c, raw, accum_phis[k])
                            } else {
                                raw
                            };
                            backs.push(bv);
                        }
                        Ok((do_c, backs))
                    })();
                    match eval_end {
                        Ok(v) => end_vals = Some(v),
                        Err(e) => cb_res = Err(e),
                    }
                }
                if cb_res.is_ok() && saved_twin.is_some() {
                    cb_res = self.fill_phis_filtered(Some(&cb_set));
                }
                if saved_twin.is_some() {
                    for &b in &cb.blocks {
                        self.block[b] = None;
                        self.tail[b] = None;
                    }
                    self.edges
                        .retain(|&(f, t), _| !cb_set.contains(&f) && !cb_set.contains(&t));
                    self.halves = saved_halves;
                    self.twin = saved_twin;
                }
                cb_res?;
                let (do_c, backs) = end_vals.expect("evaluated when cb_res is Ok");
                (tail, do_c, backs)
            };
            let commit_blk = self.s.m.new_block();
            let cb_after = self.s.m.new_block();
            self.s
                .m
                .terminate(cb_end_tail, Term::CondBr(do_commit, commit_blk, cb_after));
            self.s.rq_commit_non_opaque_triangle(commit_blk, rq);
            if cb.abort_on_commit {
                self.s.rq_abort(commit_blk, rq);
            }
            self.s.m.terminate(commit_blk, Term::Br(cb_after));
            self.s.m.terminate(cb_after, Term::Br(proceed_latch));

            // Join accumulator values in `proceed_latch` and wire `proceed_head` phis.
            for (k, &aphi) in accum_phis.iter().enumerate() {
                let lphi = self.s.m.phi(proceed_latch, i32t);
                self.s.m.set_phi(
                    lphi,
                    vec![(aphi, proceed_body), (accum_backs[k], cb_after)],
                );
                self.s.m.set_phi(
                    aphi,
                    vec![(accum_inits[k], trace_blk), (lphi, proceed_latch)],
                );
            }
            self.s.m.terminate(proceed_latch, Term::Br(proceed_head));
        } else {
            self.s.m.terminate(proceed_body, Term::Br(proceed_head));
        }

        // Materialize committed hit results in `proceed_exit`.
        self.cur = proceed_exit;
        let status = self
            .s
            .rq_state_scalar_i32(proceed_exit, rq_op::COMMITTED_STATUS, rq);
        let k1 = self.s.m.i32(1);
        let has_hit = self.s.m.cmp(proceed_exit, pred::EQ, status, k1);
        let q_id = self.s.m.i32(((q_idx + 1) as u32) << 3);

        let mut committed_ray_t: Option<V> = None;
        let mut committed_bary_u: Option<V> = None;
        let mut committed_bary_v: Option<V> = None;
        let mut committed_ff: Option<V> = None;

        let mut traced_vals: Vec<V> = Vec::with_capacity(q.live_outs.len());
        for (idx, &(_, kind)) in q.live_outs.iter().enumerate() {
            let init_v = live_inits[idx];
            let tv = match kind {
                LiveOutKind::CommittedRayT { .. } => {
                    let rt = *committed_ray_t.get_or_insert_with(|| {
                        let f = self
                            .s
                            .rq_state_scalar_f32(proceed_exit, rq_op::COMMITTED_RAY_T, rq);
                        self.as_int(f)
                    });
                    self.s.m.select(proceed_exit, has_hit, rt, init_v)
                }
                LiveOutKind::CommittedBaryU { .. } => {
                    let bu = *committed_bary_u.get_or_insert_with(|| {
                        let f = self.s.rq_state_vector_f32(
                            proceed_exit,
                            rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                            rq,
                            0,
                        );
                        self.as_int(f)
                    });
                    self.s.m.select(proceed_exit, has_hit, bu, init_v)
                }
                LiveOutKind::CommittedBaryV { .. } => {
                    let bv = *committed_bary_v.get_or_insert_with(|| {
                        let f = self.s.rq_state_vector_f32(
                            proceed_exit,
                            rq_op::COMMITTED_TRIANGLE_BARYCENTRICS,
                            rq,
                            1,
                        );
                        self.as_int(f)
                    });
                    self.s.m.select(proceed_exit, has_hit, bv, init_v)
                }
                LiveOutKind::CommittedFrontFace { .. } => {
                    let hk = *committed_ff.get_or_insert_with(|| {
                        let ff = self.s.rq_state_scalar_i1(
                            proceed_exit,
                            rq_op::COMMITTED_TRIANGLE_FRONT_FACE,
                            rq,
                        );
                        let kfe = self.s.m.i32(0xFE);
                        let kff_hit = self.s.m.i32(0xFF);
                        self.s.m.select(proceed_exit, ff, kfe, kff_hit)
                    });
                    self.s.m.select(proceed_exit, has_hit, hk, init_v)
                }
                LiveOutKind::CommittedInstPtr { .. } | LiveOutKind::CommittedTriPtr { .. } => {
                    self.s.m.select(proceed_exit, has_hit, q_id, init_v)
                }
                LiveOutKind::IterOverflow | LiveOutKind::DeadScratch => zero,
                LiveOutKind::IterCounter => k1,
                LiveOutKind::CallbackAccum(k) => accum_phis.get(k).copied().unwrap_or(init_v),
                LiveOutKind::Passthrough(_) => init_v,
            };
            traced_vals.push(tv);
        }

        let done_blk = if let Some(db) = guarded_done_blk {
            self.s.m.terminate(proceed_exit, Term::Br(db));
            for (idx, &(v, _)) in q.live_outs.iter().enumerate() {
                let phi = self.s.m.phi(db, i32t);
                self.s
                    .m
                    .set_phi(phi, vec![(traced_vals[idx], proceed_exit), (live_inits[idx], header_blk)]);
                self.vals.insert(v, Val::I32(phi));
            }
            db
        } else {
            for (idx, &(v, _)) in q.live_outs.iter().enumerate() {
                self.vals.insert(v, Val::I32(traced_vals[idx]));
            }
            proceed_exit
        };

        // Wire exit from `done_blk` to `q.exit_target` as `q.canonical_exit_pred`
        // (in paired-lane mode, lane 0 leaves `done_blk` open so lane 1 chains directly from it).
        self.cur = done_blk;
        if terminate_to_exit {
            self.tail[q.canonical_exit_pred] = Some(done_blk);
            let target_blk = self.block[q.exit_target].expect("reachable exit_target");
            if self.counters.contains_key(&q.exit_target)
                && self.rpo[q.exit_target] <= self.rpo[q.canonical_exit_pred]
            {
                let ok = self.count_iteration(q.exit_target, pred::IULT);
                let abort = self.abort_block();
                self.s
                    .m
                    .terminate(done_blk, Term::CondBr(ok, target_blk, abort));
            } else {
                self.enter_loop(q.canonical_exit_pred, q.exit_target, done_blk);
                self.s.m.terminate(done_blk, Term::Br(target_blk));
            }
        }
        Ok(())
    }

    /// Replaces a BVH metadata `global_load_*` instruction with native `RayQuery` state calls.
    pub(super) fn emit_attr_load(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        attr: &AttrLoad,
    ) -> Result<(), Stop> {
        let offset = inst.machine.offset;
        let Fields::Flat {
            dst: Some(Operand::Vector { reg: dst_reg, .. }),
            ..
        } = inst.fields
        else {
            return Err(unsupported(offset, "attr_load without vector dst"));
        };
        let guard = self.guard(b, i).map_err(|w| unsupported(offset, w))?;
        let zero = self.s.m.i32(0);
        let n = attr.fields.len();
        let off_v = match attr.fields.first() {
            Some(&AttrField::SynthTriVertexComp {
                off: RayVal::Value(ov),
                ..
            }) => Some(self.i32_of(ov).map_err(|w| unsupported(offset, w))?),
            _ => None,
        };

        let vals: Vec<V> = match &attr.source {
            AttrSource::Single(qi) => {
                let rq = *self
                    .rq_handles
                    .get(qi)
                    .ok_or_else(|| unsupported(offset, "attr_load before ray query"))?;
                let rq_guard = if attr.candidate || !attr.header_dominates {
                    None
                } else {
                    self.rq_active.get(qi).copied().flatten()
                };
                let eff_guard = match (guard, rq_guard) {
                    (Some(a), Some(b)) => Some(self.s.m.bin(self.cur, Bin::And, a, b)),
                    (a, b) => a.or(b),
                };
                let gate = self.begin_guarded(eff_guard);
                let blk = self.cur;
                let emitted = self.emit_rq_fields_in_blk(blk, rq, attr.candidate, &attr.fields, off_v);
                let pairs: Vec<(V, V)> = emitted.into_iter().map(|v| (v, zero)).collect();
                self.end_guarded(gate, &pairs)
            }
            AttrSource::Merged { selector, queries } => {
                let sel = self.i32_of(*selector).map_err(|w| unsupported(offset, w))?;
                let gate = self.begin_guarded(guard);
                let merge_blk = self.s.m.new_block();
                let mut incoming: Vec<Vec<(V, usize)>> = vec![Vec::new(); n];
                let mut cur_test = self.cur;
                for &qi in queries {
                    let rq = *self
                        .rq_handles
                        .get(&qi)
                        .ok_or_else(|| unsupported(offset, "merged attr_load before ray query"))?;
                    // `sel == ((qi + 1) << 3)` is only produced when query `qi` executed
                    // `TraceRayInline` and committed a hit, so it strictly implies `qi` is active
                    // without referencing `rq_active` (which may live in a non-dominating branch).
                    let qid = self.s.m.i32(((qi + 1) as u32) << 3);
                    let matches_q = self.s.m.cmp(cur_test, pred::EQ, sel, qid);
                    let hit_blk = self.s.m.new_block();
                    let next_blk = self.s.m.new_block();
                    self.s
                        .m
                        .terminate(cur_test, Term::CondBr(matches_q, hit_blk, next_blk));
                    let emitted =
                        self.emit_rq_fields_in_blk(hit_blk, rq, attr.candidate, &attr.fields, off_v);
                    for (k, v) in emitted.into_iter().enumerate() {
                        incoming[k].push((v, hit_blk));
                    }
                    self.s.m.terminate(hit_blk, Term::Br(merge_blk));
                    cur_test = next_blk;
                }
                for inc in &mut incoming {
                    inc.push((zero, cur_test));
                }
                self.s.m.terminate(cur_test, Term::Br(merge_blk));
                self.cur = merge_blk;
                let i32t = self.s.t.i32;
                let mut pairs = Vec::with_capacity(n);
                for inc in incoming {
                    let phi = self.s.m.phi(merge_blk, i32t);
                    self.s.m.set_phi(phi, inc);
                    pairs.push((phi, zero));
                }
                self.end_guarded(gate, &pairs)
            }
        };

        for (k, &v) in vals.iter().enumerate() {
            self.write(inst, Reg::V(dst_reg + k as u8), v, guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{Shader, rq_op};
    use crate::emit::validator::Validator;

    #[test]
    fn dxil_ray_query_ops_pass_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([1, 1, 1]);
        let entry = s.entry;
        let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
        let uav = s.root_uav_handle(0);
        let rq = s.allocate_ray_query(0);

        let f0 = s.m.f32(0.0f32.to_bits());
        let f1 = s.m.f32(1.0f32.to_bits());
        let f100 = s.m.f32(100.0f32.to_bits());
        let flags = s.m.i32(4);
        let mask = s.m.i32(0xFF);
        s.rq_trace_inline(entry, rq, tlas, flags, mask, [f0, f0, f0], f0, [f0, f0, f1], f100);

        let loop_head = s.m.new_block();
        let loop_body = s.m.new_block();
        let commit_blk = s.m.new_block();
        let abort_blk = s.m.new_block();
        let loop_latch = s.m.new_block();
        let done = s.m.new_block();

        s.m.terminate(entry, crate::emit::bitcode::Term::Br(loop_head));
        let proceed = s.rq_proceed(loop_head, rq);
        s.m.terminate(
            loop_head,
            crate::emit::bitcode::Term::CondBr(proceed, loop_body, done),
        );

        let cand_t = s.rq_state_scalar_f32(loop_body, rq_op::CANDIDATE_TRIANGLE_RAY_T, rq);
        let cand_u = s.rq_state_vector_f32(loop_body, rq_op::CANDIDATE_TRIANGLE_BARYCENTRICS, rq, 0);
        let half = s.m.f32(0.5f32.to_bits());
        let take = s.m.cmp(loop_body, crate::emit::bitcode::pred::OGT, cand_u, half);
        let _ = cand_t;
        s.m.terminate(
            loop_body,
            crate::emit::bitcode::Term::CondBr(take, commit_blk, abort_blk),
        );

        s.rq_commit_non_opaque_triangle(commit_blk, rq);
        s.m.terminate(commit_blk, crate::emit::bitcode::Term::Br(loop_latch));

        s.rq_abort(abort_blk, rq);
        s.m.terminate(abort_blk, crate::emit::bitcode::Term::Br(loop_latch));

        s.m.terminate(loop_latch, crate::emit::bitcode::Term::Br(loop_head));

        let status = s.rq_state_scalar_i32(done, rq_op::COMMITTED_STATUS, rq);
        let ray_t = s.rq_state_scalar_f32(done, rq_op::COMMITTED_RAY_T, rq);
        let bary_v = s.rq_state_vector_f32(done, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, rq, 1);
        let ff = s.rq_state_scalar_i1(done, rq_op::COMMITTED_TRIANGLE_FRONT_FACE, rq);
        let inst_id = s.rq_state_scalar_i32(done, rq_op::COMMITTED_INSTANCE_ID, rq);
        let prim_id = s.rq_state_scalar_i32(done, rq_op::COMMITTED_PRIMITIVE_INDEX, rq);
        let m00 = s.rq_state_matrix_f32(done, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, rq, 0, 0);
        let t_bits = s.m.cast(done, crate::emit::bitcode::Cast::Bitcast, ray_t, s.t.i32);
        let b_bits = s.m.cast(done, crate::emit::bitcode::Cast::Bitcast, bary_v, s.t.i32);
        let m_bits = s.m.cast(done, crate::emit::bitcode::Cast::Bitcast, m00, s.t.i32);
        let ff_i32 = s.m.cast(done, crate::emit::bitcode::Cast::ZExt, ff, s.t.i32);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, status, t_bits);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, a, b_bits);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, a, m_bits);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, a, ff_i32);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, a, inst_id);
        let a = s.m.bin(done, crate::emit::bitcode::Bin::Xor, a, prim_id);

        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        s.op(
            done,
            "rawBufferStore.i32",
            crate::emit::bitcode::Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, zero, undef, a, undef, undef, undef, mask1, align4],
        );
        s.m.terminate(done, crate::emit::bitcode::Term::Ret);

        let mut dxil = s.finish();
        let mut validator = Validator::load(None).expect("dxil.dll must load");
        validator
            .validate(&mut dxil)
            .expect("SM 6.6 RayQuery DXIL container must pass dxil.dll validation");
    }

    #[test]
    fn hw_rt_toggle_and_without_hw_rt_scope() {
        let prev = hw_rt();
        set_hw_rt(true);
        assert!(hw_rt());
        let inside = without_hw_rt(hw_rt);
        assert!(!inside);
        assert!(hw_rt());
        set_hw_rt(false);
        assert!(!hw_rt());
        set_hw_rt(prev);
    }

    #[test]
    fn empty_plan_reports_all_sites_live() {
        let plan = Plan::default();
        assert!(!plan.has_lifted_loops());
        assert!(plan.is_live_site(0, 0));
        assert!(plan.tlas_bindings.is_empty());
    }

    #[test]
    fn duff_synth_basis_is_orthonormal_and_faces_ray() {
        let dirs: [[f32; 3]; 7] = [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.57735026, -0.57735026, 0.57735026],
            [-0.25, 0.85, -0.46368092],
            [0.3, -0.4, 0.0],
        ];
        for d in dirs {
            for front_face in [true, false] {
                let len2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-20f32);
                let inv_len = 1.0f32 / len2.sqrt();
                let scale = if front_face { -inv_len } else { inv_len };
                let n = [d[0] * scale, d[1] * scale, d[2] * scale];
                let s = if n[2] >= 0.0 { 1.0f32 } else { -1.0f32 };
                let a = -1.0f32 / (s + n[2]);
                let b = n[0] * n[1] * a;
                let t1 = [1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]];
                let t2 = [b, s + n[1] * n[1] * a, -n[1]];
                let cross = [
                    t1[1] * t2[2] - t1[2] * t2[1],
                    t1[2] * t2[0] - t1[0] * t2[2],
                    t1[0] * t2[1] - t1[1] * t2[0],
                ];
                let len_t1 = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]).sqrt();
                let len_t2 = (t2[0] * t2[0] + t2[1] * t2[1] + t2[2] * t2[2]).sqrt();
                let dot_t = t1[0] * t2[0] + t1[1] * t2[1] + t1[2] * t2[2];
                assert!((len_t1 - 1.0).abs() < 1e-5, "t1 not unit: {len_t1}");
                assert!((len_t2 - 1.0).abs() < 1e-5, "t2 not unit: {len_t2}");
                assert!(dot_t.abs() < 1e-5, "t1/t2 not orthogonal: {dot_t}");
                for c in 0..3 {
                    assert!(
                        (cross[c] - n[c]).abs() < 1e-5,
                        "cross(t1, t2)[{c}]={} != n[{c}]={}",
                        cross[c],
                        n[c]
                    );
                }
                let nd = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
                if front_face {
                    assert!(nd < 0.0, "front_face normal must oppose ray dir: {nd}");
                } else {
                    assert!(nd > 0.0, "back_face normal must align with ray dir: {nd}");
                }
            }
        }
    }

    #[test]
    fn paired_lane_dual_ray_query_passes_dxil_validator() {
        let mut s = Shader::new(false);
        s.threads = Some([32, 1, 1]);
        s.wave_size = Some(32);
        let entry = s.entry;
        let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
        let uav = s.root_uav_handle(0);
        let rq0 = s.allocate_ray_query(0);
        let rq1 = s.allocate_ray_query(0);

        let f0 = s.m.f32(0.0f32.to_bits());
        let f1 = s.m.f32(1.0f32.to_bits());
        let f100 = s.m.f32(100.0f32.to_bits());
        let flags = s.m.i32(0);
        let mask = s.m.i32(0xFF);
        let zero = s.m.i32(0);
        let undef = s.m.undef(s.t.i32);

        // Lane 0: TraceRayInline + inline front-face min_t proceed loop -> chain into Lane 1.
        let emit_lane = |s: &mut Shader, start: usize, rq: V| -> (usize, V) {
            s.rq_trace_inline(start, rq, tlas, flags, mask, [f0, f0, f0], f0, [f0, f0, f1], f100);
            let head = s.m.new_block();
            let body = s.m.new_block();
            let commit = s.m.new_block();
            let latch = s.m.new_block();
            let exit = s.m.new_block();
            s.m.terminate(start, crate::emit::bitcode::Term::Br(head));
            let acc_phi = s.m.phi(head, s.t.f32);
            let cont = s.rq_proceed(head, rq);
            s.m.terminate(head, crate::emit::bitcode::Term::CondBr(cont, body, exit));
            let ff = s.rq_state_scalar_i1(body, rq_op::CANDIDATE_TRIANGLE_FRONT_FACE, rq);
            let cand_t = s.rq_state_scalar_f32(body, rq_op::CANDIDATE_TRIANGLE_RAY_T, rq);
            let min_t = s.op(
                body,
                "binary.f32",
                crate::emit::bitcode::Attr::ReadNone,
                s.t.f32,
                36,
                &[acc_phi, cand_t],
            );
            let next_acc = s.m.select(body, ff, acc_phi, min_t);
            s.m.terminate(body, crate::emit::bitcode::Term::CondBr(ff, commit, latch));
            s.rq_commit_non_opaque_triangle(commit, rq);
            s.m.terminate(commit, crate::emit::bitcode::Term::Br(latch));
            s.m.set_phi(acc_phi, vec![(f100, start), (next_acc, latch)]);
            s.m.terminate(latch, crate::emit::bitcode::Term::Br(head));
            let obj_dx = s.rq_state_vector_f32(exit, rq_op::COMMITTED_OBJ_RAY_DIRECTION, rq, 0);
            let sum = s.m.bin(exit, crate::emit::bitcode::Bin::Add, acc_phi, obj_dx);
            let bits = s.m.cast(exit, crate::emit::bitcode::Cast::Bitcast, sum, s.t.i32);
            (exit, bits)
        };

        let (done0, res0) = emit_lane(&mut s, entry, rq0);
        let (done1, res1) = emit_lane(&mut s, done0, rq1);
        let out = s.m.bin(done1, crate::emit::bitcode::Bin::Xor, res0, res1);
        let mask1 = s.m.i8(1);
        let align4 = s.m.i32(4);
        s.op(
            done1,
            "rawBufferStore.i32",
            crate::emit::bitcode::Attr::NoUnwind,
            s.t.void,
            140,
            &[uav, zero, undef, out, undef, undef, undef, mask1, align4],
        );
        s.m.terminate(done1, crate::emit::bitcode::Term::Ret);

        let mut dxil = s.finish();
        let mut validator = Validator::load(None).expect("dxil.dll must load");
        validator
            .validate(&mut dxil)
            .expect("paired-lane dual RayQuery DXIL container must pass dxil.dll validation");
    }

    #[test]
    fn guards_only_lifted_loops_distinguishes_sequential_lifted_and_unlifted_loops() {
        use crate::ir::{Block, Exit};
        // CFG:
        // B0 (guard1) -> Branch(taken=B3 [skip loop1], not_taken=B1 [pre1])
        // B1 (pre1)   -> Jump(B2)
        // B2 (loop1, lifted) -> Branch(taken=B2, not_taken=B3)
        // B3 (guard2) -> Branch(taken=B6 [skip loop2], not_taken=B4 [pre2])
        // B4 (pre2)   -> Jump(B5)
        // B5 (loop2, unlifted) -> Branch(taken=B5, not_taken=B6)
        // B6 (end)    -> End
        let mk_blk = |preds: Vec<usize>, exit: Exit| Block {
            offset: 0,
            preds,
            phis: Vec::new(),
            insts: Vec::new(),
            exit,
        };
        let p = Program {
            wave64: false,
            vgprs: 0,
            blocks: vec![
                mk_blk(vec![], Exit::Branch { taken: 3, not_taken: 1 }),
                mk_blk(vec![0], Exit::Jump(2)),
                mk_blk(vec![1, 2], Exit::Branch { taken: 2, not_taken: 3 }),
                mk_blk(vec![0, 2], Exit::Branch { taken: 6, not_taken: 4 }),
                mk_blk(vec![3], Exit::Jump(5)),
                mk_blk(vec![4, 5], Exit::Branch { taken: 5, not_taken: 6 }),
                mk_blk(vec![3, 5], Exit::End),
            ],
            inputs: Vec::new(),
        };
        let cfg = Cfg::build(&p);
        let mut plan = Plan::default();
        plan.by_header.insert(2, 0);
        let mut unlifted = HashSet::new();
        unlifted.insert(5);

        assert!(
            guards_only_lifted_loops(&p, &cfg, &[0], &plan, &unlifted),
            "guard B0 of lifted loop B2 must be replaced even when sequential unlifted loop B5 follows"
        );
        assert!(
            !guards_only_lifted_loops(&p, &cfg, &[3], &plan, &unlifted),
            "guard B3 of unlifted loop B5 must NOT be replaced"
        );
    }

    #[test]
    fn hwrt5_prim_offset_and_cndmask_shift8_match() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit};

        let mk_valu = |encoding: Encoding,
                       opcode: u16,
                       dst: u8,
                       src: Vec<Operand>,
                       reads: Vec<(Reg, Value)>,
                       wval: Value| Inst {
            machine: Instruction::new(0, encoding, opcode, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: dst, dwords: 1 }),
                src,
                ..Valu::default()
            }),
            reads,
            writes: vec![(Reg::V(dst), wval)],
        };

        // v0 = tri_ptr (input), v1 = v0 & 7, v2 = (v1 << 2) + 52 (direct form),
        // v3 = tri[+48] (input), v4 = cndmask(0, v3, vcc), v5 = v4 >> 8,
        // v6 = tri[+48] bad (input), v7 = v6 + 1 (unshifted -> must fail).
        let v_tri = Value(0);
        let v_k = Value(1);
        let v_off = Value(2);
        let v_geom_ok = Value(3);
        let v_geom_sel = Value(4);
        let v_geom_sh = Value(5);
        let v_geom_bad = Value(6);
        let v_geom_bad_use = Value(7);
        let s_mask = Value(8);

        let p = Program {
            wave64: false,
            vgprs: 8,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    mk_valu(
                        Encoding::Vop2,
                        0x01b, // v_and_b32
                        1,
                        vec![Operand::Literal(7), Operand::Vector { reg: 0, dwords: 1 }],
                        vec![(Reg::V(0), v_tri)],
                        v_k,
                    ),
                    mk_valu(
                        Encoding::Vop3,
                        0x346, // v_lshl_add_u32
                        2,
                        vec![
                            Operand::Vector { reg: 1, dwords: 1 },
                            Operand::Literal(2),
                            Operand::Literal(52),
                        ],
                        vec![(Reg::V(1), v_k)],
                        v_off,
                    ),
                    mk_valu(
                        Encoding::Vop2,
                        0x001, // v_cndmask_b32
                        4,
                        vec![
                            Operand::Literal(0),
                            Operand::Vector { reg: 3, dwords: 1 },
                            Operand::Scalar { code: 106, dwords: 1 },
                        ],
                        vec![(Reg::V(3), v_geom_ok), (Reg::S(106), s_mask)],
                        v_geom_sel,
                    ),
                    mk_valu(
                        Encoding::Vop2,
                        0x016, // v_lshrrev_b32
                        5,
                        vec![Operand::Literal(8), Operand::Vector { reg: 4, dwords: 1 }],
                        vec![(Reg::V(4), v_geom_sel)],
                        v_geom_sh,
                    ),
                    mk_valu(
                        Encoding::Vop2,
                        0x025, // v_add_nc_u32
                        7,
                        vec![Operand::Literal(1), Operand::Vector { reg: 6, dwords: 1 }],
                        vec![(Reg::V(6), v_geom_bad)],
                        v_geom_bad_use,
                    ),
                ],
                exit: Exit::End,
            }],
            inputs: vec![
                (Reg::V(0), v_tri),
                (Reg::V(3), v_geom_ok),
                (Reg::V(6), v_geom_bad),
                (Reg::S(106), s_mask),
            ],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let st = crate::structure::structure(&p).expect("trivial single-block CFG must structure");
        let mut meets = crate::structure::FastMeets::default();

        let mut tri_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        tri_map.insert(v_tri, std::iter::once(0).collect());
        let mut found_qs = BTreeSet::new();
        assert!(
            is_prim_index_offset_expr(&p, &st, &du, v_off, &tri_map, &mut found_qs),
            "direct v_lshl_add_u32(tri_ptr & 7, 2, 52) must classify as PrimitiveIndex offset"
        );
        assert!(found_qs.contains(&0));

        assert!(
            all_uses_shift_ge_8(&p, &st, &cfg, &loop_idx, &du, &mut meets, v_geom_ok),
            "tri+48 flowing through v_cndmask_b32 into v_lshrrev_b32 8 must pass all_uses_shift_ge_8"
        );
        assert!(
            !all_uses_shift_ge_8(&p, &st, &cfg, &loop_idx, &du, &mut meets, v_geom_bad),
            "unshifted tri+48 consumer must still be rejected by all_uses_shift_ge_8"
        );
    }

    #[test]
    fn hwrt5_2_saddr_multi_blas_and_prim_delta() {
        use crate::gfx10::{Cache, Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit};

        let mk_valu = |encoding: Encoding,
                       opcode: u16,
                       dst: u8,
                       src: Vec<Operand>,
                       reads: Vec<(Reg, Value)>,
                       wval: Value| Inst {
            machine: Instruction::new(0, encoding, opcode, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: dst, dwords: 1 }),
                src,
                ..Valu::default()
            }),
            reads,
            writes: vec![(Reg::V(dst), wval)],
        };

        // Inputs: v0 = inst_ptr, v1 = tri_ptr, s[0:1] = tlas_src, v2 = blas_a, v3 = blas_b, s106 = vcc.
        let v_inst = Value(0);
        let v_tri = Value(1);
        let s_tlas_lo = Value(2);
        let s_tlas_hi = Value(3);
        let v_blas_a = Value(4);
        let v_blas_b = Value(5);
        let s_mask = Value(6);
        let v_inst_off = Value(7);
        let v_inst60_dst = Value(8);
        let v_blas_sel = Value(9);
        let v_tri_k = Value(10);
        let v_tri_addr = Value(11);
        let v_prim_addr = Value(12);
        let v_prim_dst = Value(13);

        // i0: s_load_dwordx2 s[2:3] (TLAS VA)
        let i0_tlas = Inst {
            machine: Instruction::new(0, Encoding::Smem, 0x001, Vec::new()),
            fields: Fields::Smem {
                data: Some(Operand::Scalar { code: 2, dwords: 2 }),
                base: Operand::Scalar { code: 0, dwords: 2 },
                offset: 0,
                soffset: Operand::Literal(0),
                cache: Cache::default(),
            },
            reads: Vec::new(),
            writes: vec![(Reg::S(2), s_tlas_lo), (Reg::S(3), s_tlas_hi)],
        };
        // i1: v_lshlrev_b32 v7, 3, v0 (instance offset)
        let i1_off = mk_valu(
            Encoding::Vop2,
            0x01a, // v_lshlrev_b32
            7,
            vec![Operand::Literal(3), Operand::Vector { reg: 0, dwords: 1 }],
            vec![(Reg::V(0), v_inst)],
            v_inst_off,
        );
        // i2: global_load_dword v8, v7, s[2:3] offset:60 (saddr-addressed inst+60!)
        let i2_inst60 = Inst {
            machine: Instruction::new(0, Encoding::Global, 0x00c, Vec::new()),
            fields: Fields::Flat {
                dst: Some(Operand::Vector { reg: 8, dwords: 1 }),
                addr: Some(Operand::Vector { reg: 7, dwords: 1 }),
                data: None,
                saddr: Some(Operand::Scalar { code: 2, dwords: 2 }),
                offset: 60,
                lds: false,
                cache: Cache::default(),
            },
            reads: vec![
                (Reg::V(7), v_inst_off),
                (Reg::S(2), s_tlas_lo),
                (Reg::S(3), s_tlas_hi),
            ],
            writes: vec![(Reg::V(8), v_inst60_dst)],
        };
        // i3: v_cndmask_b32 v9, v2, v3, vcc (merges two BLAS base loads)
        let i3_blas_sel = mk_valu(
            Encoding::Vop2,
            0x001, // v_cndmask_b32
            9,
            vec![
                Operand::Vector { reg: 2, dwords: 1 },
                Operand::Vector { reg: 3, dwords: 1 },
                Operand::Scalar { code: 106, dwords: 1 },
            ],
            vec![
                (Reg::V(2), v_blas_a),
                (Reg::V(3), v_blas_b),
                (Reg::S(106), s_mask),
            ],
            v_blas_sel,
        );
        // i4: v_and_b32 v10, 7, v1 (tri kind)
        let i4_kind = mk_valu(
            Encoding::Vop2,
            0x01b, // v_and_b32
            10,
            vec![Operand::Literal(7), Operand::Vector { reg: 1, dwords: 1 }],
            vec![(Reg::V(1), v_tri)],
            v_tri_k,
        );
        // i5: v_add_nc_u32 v11, v9, v1 (tri base addr from merged blas_sel + tri_ptr)
        let i5_tri_addr = mk_valu(
            Encoding::Vop2,
            0x025, // v_add_nc_u32
            11,
            vec![
                Operand::Vector { reg: 9, dwords: 1 },
                Operand::Vector { reg: 1, dwords: 1 },
            ],
            vec![(Reg::V(9), v_blas_sel), (Reg::V(1), v_tri)],
            v_tri_addr,
        );
        // i6: v_lshl_add_u32 v12, v10, 2, v11 (tri_addr + 4*(tri_ptr&7))
        let i6_prim_addr = mk_valu(
            Encoding::Vop3,
            0x346, // v_lshl_add_u32
            12,
            vec![
                Operand::Vector { reg: 10, dwords: 1 },
                Operand::Literal(2),
                Operand::Vector { reg: 11, dwords: 1 },
            ],
            vec![(Reg::V(10), v_tri_k), (Reg::V(11), v_tri_addr)],
            v_prim_addr,
        );
        // i7: global_load_dword v13, v[12:13], off offset:52 (PrimitiveIndex with imm offset:52!)
        let i7_prim_load = Inst {
            machine: Instruction::new(0, Encoding::Global, 0x00c, Vec::new()),
            fields: Fields::Flat {
                dst: Some(Operand::Vector { reg: 13, dwords: 1 }),
                addr: Some(Operand::Vector { reg: 12, dwords: 2 }),
                data: None,
                saddr: None,
                offset: 52,
                lds: false,
                cache: Cache::default(),
            },
            reads: vec![(Reg::V(12), v_prim_addr)],
            writes: vec![(Reg::V(13), v_prim_dst)],
        };

        let p = Program {
            wave64: false,
            vgprs: 16,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    i0_tlas,
                    i1_off,
                    i2_inst60,
                    i3_blas_sel,
                    i4_kind,
                    i5_tri_addr,
                    i6_prim_addr,
                    i7_prim_load,
                ],
                exit: Exit::End,
            }],
            inputs: vec![
                (Reg::V(0), v_inst),
                (Reg::V(1), v_tri),
                (Reg::V(2), v_blas_a),
                (Reg::V(3), v_blas_b),
                (Reg::S(106), s_mask),
            ],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let st = crate::structure::structure(&p).expect("single-block CFG must structure");
        let mut meets = crate::structure::FastMeets::default();

        let mut tlas_loads = HashSet::new();
        tlas_loads.insert((0, 0));
        let mut inst_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        inst_map.insert(v_inst, std::iter::once(0).collect());
        let mut tri_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        tri_map.insert(v_tri, [0, 1].into_iter().collect());
        let mut blas_map: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();
        blas_map.insert(v_blas_a, ((99, 1), std::iter::once(0).collect()));
        blas_map.insert(v_blas_b, ((99, 2), std::iter::once(1).collect()));

        let qs60 = is_inst_plus_60_load(&p, &st, &du, &tlas_loads, &inst_map, (0, 2));
        assert_eq!(
            qs60,
            Some(std::iter::once(0).collect()),
            "saddr-addressed global_load_dword offset:60 must be classified as inst+60"
        );

        let (fields, qs, blas_used) = classify_bvh_global_load(
            &p,
            &st,
            None,
            &cfg,
            &loop_idx,
            &du,
            &mut meets,
            &tlas_loads,
            &inst_map,
            &tri_map,
            &blas_map,
            (0, 7),
        )
        .expect("v_lshl_add_u32(tri_kind, 2, tri_addr) + offset:52 over merged BLAS must classify as PrimitiveIndex");
        assert!(matches!(fields.as_slice(), [AttrField::PrimitiveIndex]));
        assert_eq!(qs, [0, 1].into_iter().collect());
        assert!(blas_used.contains(&(99, 1)) && blas_used.contains(&(99, 2)));
    }

    #[test]
    fn hwrt5_3_low_dword_b64_guarded_tied_dst_and_all_skipped() {
        use crate::gfx10::{Cache, Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit};

        let mk_valu = |encoding: Encoding,
                       opcode: u16,
                       dst: u8,
                       dst_dw: u8,
                       src: Vec<Operand>,
                       reads: Vec<(Reg, Value)>,
                       writes: Vec<(Reg, Value)>| Inst {
            machine: Instruction::new(0, encoding, opcode, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: dst, dwords: dst_dw }),
                src,
                ..Valu::default()
            }),
            reads,
            writes,
        };

        // Block 0:
        //   v0 = inst_ptr, v1 = tri_ptr, v2 = stale_blas, v3 = blas_live, v4 = float_src
        //   i0: s_load_dwordx2 s[2:3] (TLAS VA)
        //   i1: v_mov_b32 v2, 0 (unguarded zero-ext hi word; tied-dst old=stale_blas must NOT taint v_lshlrev_b64!)
        //   i2: v_lshlrev_b64 v[6:7], 6, v[0:1] (uses v0 lo and v2 hi mapped via reg 1->2? Use v[1:2] with v1=inst_ptr!)
        // Let's keep registers exact:
        //   v1 = inst_ptr, v2 = stale_blas (overwritten by i1: v_mov_b32 v2, 0), v3 = tri_ptr, v4 = float_src, v5 = blas_live.
        let v_inst = Value(0);
        let v_stale_blas = Value(1);
        let v_tri = Value(2);
        let v_float = Value(3);
        let v_blas_live = Value(4);
        let s_tlas_lo = Value(5);
        let s_tlas_hi = Value(6);
        let v_zero_hi = Value(7);
        let v_shl_lo = Value(8);
        let v_shl_hi = Value(9);
        let v_inst_addr = Value(10);
        let v_inst_idx_dst = Value(11);
        let v_tri_guarded = Value(12);
        let v_tri_k = Value(13);
        let v_prim_off = Value(14);
        let v_esc_use = Value(15);

        let i0_tlas = Inst {
            machine: Instruction::new(0, Encoding::Smem, 0x001, Vec::new()),
            fields: Fields::Smem {
                data: Some(Operand::Scalar { code: 2, dwords: 2 }),
                base: Operand::Scalar { code: 0, dwords: 2 },
                offset: 0,
                soffset: Operand::Literal(0),
                cache: Cache::default(),
            },
            reads: Vec::new(),
            writes: vec![(Reg::S(2), s_tlas_lo), (Reg::S(3), s_tlas_hi)],
        };
        // i1: unguarded v_mov_b32 v2, 0 (with tied-dst old = v_stale_blas)
        let i1_zero_hi = mk_valu(
            Encoding::Vop1,
            0x001, // v_mov_b32
            2,
            1,
            vec![Operand::Literal(0)],
            vec![(Reg::V(2), v_stale_blas)],
            vec![(Reg::V(2), v_zero_hi)],
        );
        // i2: v_lshlrev_b64 v[6:7], 6, v[1:2] (v1=inst_ptr, v2=0)
        let i2_shl64 = mk_valu(
            Encoding::Vop3,
            0x2ff, // v_lshlrev_b64
            6,
            2,
            vec![Operand::Literal(6), Operand::Vector { reg: 1, dwords: 2 }],
            vec![(Reg::V(1), v_inst), (Reg::V(2), v_zero_hi)],
            vec![(Reg::V(6), v_shl_lo), (Reg::V(7), v_shl_hi)],
        );
        // i3: v_add_nc_u32 v8, s2, v6
        let i3_addr = mk_valu(
            Encoding::Vop2,
            0x025, // v_add_nc_u32
            8,
            1,
            vec![
                Operand::Scalar { code: 2, dwords: 1 },
                Operand::Vector { reg: 6, dwords: 1 },
            ],
            vec![(Reg::S(2), s_tlas_lo), (Reg::V(6), v_shl_lo)],
            vec![(Reg::V(8), v_inst_addr)],
        );
        // i4: global_load_dword v9, v[8:9], off offset:112 (must classify as InstanceIndex, NOT case1-blas!)
        let i4_load112 = Inst {
            machine: Instruction::new(0, Encoding::Global, 0x00c, Vec::new()),
            fields: Fields::Flat {
                dst: Some(Operand::Vector { reg: 9, dwords: 1 }),
                addr: Some(Operand::Vector { reg: 8, dwords: 2 }),
                data: None,
                saddr: None,
                offset: 112,
                lds: false,
                cache: Cache::default(),
            },
            reads: vec![(Reg::V(8), v_inst_addr)],
            writes: vec![(Reg::V(9), v_inst_idx_dst)],
        };
        // i5: guarded v_add_f32 v3, v4, v4 (overwrites v3 on !hit lanes; tied-dst old = v_tri!)
        let i5_guarded_f32 = mk_valu(
            Encoding::Vop2,
            0x003, // v_add_f32
            3,
            1,
            vec![
                Operand::Vector { reg: 4, dwords: 1 },
                Operand::Vector { reg: 4, dwords: 1 },
            ],
            vec![(Reg::V(4), v_float), (Reg::V(3), v_tri)],
            vec![(Reg::V(3), v_tri_guarded)],
        );
        // i6: v_and_b32 v10, 7, v3 (reads v_tri_guarded)
        let i6_kind = mk_valu(
            Encoding::Vop2,
            0x01b, // v_and_b32
            10,
            1,
            vec![Operand::Literal(7), Operand::Vector { reg: 3, dwords: 1 }],
            vec![(Reg::V(3), v_tri_guarded)],
            vec![(Reg::V(10), v_tri_k)],
        );
        // i7: v_lshl_add_u32 v11, v10, 2, 52
        let i7_prim_off = mk_valu(
            Encoding::Vop3,
            0x346, // v_lshl_add_u32
            11,
            1,
            vec![
                Operand::Vector { reg: 10, dwords: 1 },
                Operand::Literal(2),
                Operand::Literal(52),
            ],
            vec![(Reg::V(10), v_tri_k)],
            vec![(Reg::V(11), v_prim_off)],
        );

        // Block 1 (simulates a lifted loop block in `all_skipped` consuming v_blas_live):
        let b1_use = mk_valu(
            Encoding::Vop2,
            0x01d, // v_xor_b32
            12,
            1,
            vec![
                Operand::Vector { reg: 5, dwords: 1 },
                Operand::Literal(1),
            ],
            vec![(Reg::V(5), v_blas_live)],
            vec![(Reg::V(12), v_esc_use)],
        );

        let p = Program {
            wave64: false,
            vgprs: 16,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: vec![
                        i0_tlas,
                        i1_zero_hi,
                        i2_shl64,
                        i3_addr,
                        i4_load112,
                        i5_guarded_f32,
                        i6_kind,
                        i7_prim_off,
                    ],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 32,
                    preds: vec![0],
                    phis: Vec::new(),
                    insts: vec![b1_use],
                    exit: Exit::End,
                },
            ],
            inputs: vec![
                (Reg::V(1), v_inst),
                (Reg::V(2), v_stale_blas),
                (Reg::V(3), v_tri),
                (Reg::V(4), v_float),
                (Reg::V(5), v_blas_live),
            ],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let mut st = crate::structure::structure(&p).expect("2-block CFG must structure");
        // Mark i5 (v_add_f32) as partial-EXEC guarded so its tied-dst old (`v_tri`) survives on !guard lanes.
        st.guards[0][5] = Some(Bool::TRUE);
        let mut meets = crate::structure::FastMeets::default();

        let mut tlas_loads = HashSet::new();
        tlas_loads.insert((0, 0));
        let mut inst_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        inst_map.insert(v_inst, std::iter::once(0).collect());
        let mut tri_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        tri_map.insert(v_tri, std::iter::once(0).collect());
        let mut blas_map: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();
        blas_map.insert(v_stale_blas, ((50, 1), std::iter::once(9).collect()));

        let (fields, qs, blas_used) = classify_bvh_global_load(
            &p,
            &st,
            None,
            &cfg,
            &loop_idx,
            &du,
            &mut meets,
            &tlas_loads,
            &inst_map,
            &tri_map,
            &blas_map,
            (0, 4),
        )
        .expect("v_lshlrev_b64 must trace low dword only and ignore stale_blas in zero-extended hi dword");
        assert!(matches!(fields.as_slice(), [AttrField::InstanceIndex]));
        assert_eq!(qs, std::iter::once(0).collect());
        assert!(blas_used.is_empty());

        let mut found_tri = BTreeSet::new();
        assert!(
            is_prim_index_offset_expr(&p, &st, &du, v_prim_off, &tri_map, &mut found_tri),
            "is_prim_index_offset_expr must trace tri_ptr past guarded v_add_f32 tied-dst overwrite"
        );
        assert!(found_tri.contains(&0));

        let empty_replaced: HashMap<Site, AttrLoad> = HashMap::new();
        let empty_skipped: HashSet<usize> = HashSet::new();
        assert!(
            only_feeds_sites(&p, &st, &cfg, &loop_idx, &du, &mut meets, v_blas_live, &empty_replaced, &empty_skipped).is_err(),
            "real escape in unskipped block B1 must still be rejected by only_feeds_sites"
        );
        let skipped_b1: HashSet<usize> = std::iter::once(1).collect();
        assert!(
            only_feeds_sites(&p, &st, &cfg, &loop_idx, &du, &mut meets, v_blas_live, &empty_replaced, &skipped_b1).is_ok(),
            "dead use inside lifted all_skipped block B1 must be ignored by only_feeds_sites"
        );
    }

    #[test]
    fn hwrt5_4_dead_addr_preserves_guarded_tied_dst_commit_cond() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit};

        let mk_valu = |encoding: Encoding,
                       opcode: u16,
                       dst: u8,
                       src: Vec<Operand>,
                       reads: Vec<(Reg, Value)>,
                       writes: Vec<(Reg, Value)>| Inst {
            machine: Instruction::new(0, encoding, opcode, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: dst, dwords: 1 }),
                src,
                ..Valu::default()
            }),
            reads,
            writes,
        };

        let v_base = Value(0);
        let s_cond = Value(1);
        let v_dec = Value(2);
        let v_addr = Value(3);
        let v_elim_out = Value(4);
        let v_final = Value(5);

        // i0: v_cndmask_b32 v1, 0, -1, s0 (computes live commit decision v_dec)
        let i0_cnd = mk_valu(
            Encoding::Vop2,
            0x001, // v_cndmask_b32
            1,
            vec![
                Operand::Literal(0),
                Operand::Literal(0xFFFF_FFFF),
                Operand::Scalar { code: 0, dwords: 1 },
            ],
            vec![(Reg::S(0), s_cond)],
            vec![(Reg::V(1), v_dec)],
        );
        // i1: v_lshl_add_u32 v2, v0, 2, 52 (genuine dead addr temp feeding eliminated i2)
        let i1_addr = mk_valu(
            Encoding::Vop3,
            0x346, // v_lshl_add_u32
            2,
            vec![
                Operand::Vector { reg: 0, dwords: 1 },
                Operand::Literal(2),
                Operand::Literal(52),
            ],
            vec![(Reg::V(0), v_base)],
            vec![(Reg::V(2), v_addr)],
        );
        // i2: guarded eliminated op sharing v1 (tied-dst old = v_dec, real src = v_addr)
        let i2_elim = mk_valu(
            Encoding::Vop1,
            0x001, // v_mov_b32
            1,
            vec![Operand::Vector { reg: 2, dwords: 1 }],
            vec![(Reg::V(2), v_addr), (Reg::V(1), v_dec)],
            vec![(Reg::V(1), v_elim_out)],
        );
        // i3: guarded cb_end clear `v_mov_b32 v1, 0` preserving v_elim_out on !guard -> v_final (protected)
        let i3_clear = mk_valu(
            Encoding::Vop1,
            0x001, // v_mov_b32
            1,
            vec![Operand::Literal(0)],
            vec![(Reg::V(1), v_elim_out)],
            vec![(Reg::V(1), v_final)],
        );

        let p = Program {
            wave64: false,
            vgprs: 8,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![i0_cnd, i1_addr, i2_elim, i3_clear],
                exit: Exit::End,
            }],
            inputs: vec![(Reg::V(0), v_base), (Reg::S(0), s_cond)],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let mut st = crate::structure::structure(&p).expect("1-block CFG must structure");
        st.guards[0][2] = Some(Bool::FALSE);
        st.guards[0][3] = Some(Bool::FALSE);
        let mut meets = crate::structure::FastMeets::default();

        let cb_set: HashSet<usize> = std::iter::once(0).collect();
        let cb_attr_loads: HashMap<Site, AttrLoad> = HashMap::new();
        let cb_eliminated: HashSet<Site> = std::iter::once((0, 2)).collect();
        let protected: HashSet<Value> = std::iter::once(v_final).collect();

        let dead = collect_callback_dead_addr_insts(
            &p,
            &st,
            &cfg,
            &loop_idx,
            &du,
            &mut meets,
            &cb_set,
            0,
            4,
            &cb_attr_loads,
            &cb_eliminated,
            &protected,
        );
        assert!(
            !dead.contains(&(0, 0)),
            "live v_cndmask_b32 commit decision reaching protected via guarded tied-dst must NOT be eliminated"
        );
        assert!(
            dead.contains(&(0, 1)),
            "genuine dead address computation only feeding eliminated site must still be eliminated"
        );
    }

    #[test]
    fn hwrt5_4_loop_invariant_val_rejects_mutated_header_phi() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit, Phi};

        let mk_valu = |encoding: Encoding,
                       opcode: u16,
                       dst: u8,
                       src: Vec<Operand>,
                       reads: Vec<(Reg, Value)>,
                       writes: Vec<(Reg, Value)>| Inst {
            machine: Instruction::new(0, encoding, opcode, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: dst, dwords: 1 }),
                src,
                ..Valu::default()
            }),
            reads,
            writes,
        };

        let v_cand_t = Value(0);
        let v_init_acc = Value(1);
        let v_init_inv = Value(2);
        let v_acc_phi = Value(3);
        let v_inv_phi = Value(4);
        let v_acc_next = Value(5);

        let i0_acc_init = mk_valu(
            Encoding::Vop1,
            0x001, // v_mov_b32
            1,
            vec![Operand::Literal(0x461c_4000)], // 10000.0f
            Vec::new(),
            vec![(Reg::V(1), v_init_acc)],
        );
        let i1_inv_init = mk_valu(
            Encoding::Vop1,
            0x001, // v_mov_b32
            2,
            vec![Operand::Literal(42)],
            Vec::new(),
            vec![(Reg::V(2), v_init_inv)],
        );
        let b1_min = mk_valu(
            Encoding::Vop2,
            0x00f, // v_min_f32
            1,
            vec![
                Operand::Vector { reg: 1, dwords: 1 },
                Operand::Vector { reg: 3, dwords: 1 },
            ],
            vec![(Reg::V(1), v_acc_phi), (Reg::V(3), v_cand_t)],
            vec![(Reg::V(1), v_acc_next)],
        );

        let p = Program {
            wave64: false,
            vgprs: 8,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: vec![i0_acc_init, i1_inv_init],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 16,
                    preds: vec![0, 1],
                    phis: vec![
                        Phi {
                            reg: Reg::V(1),
                            value: v_acc_phi,
                            args: vec![v_init_acc, v_acc_next],
                        },
                        Phi {
                            reg: Reg::V(2),
                            value: v_inv_phi,
                            args: vec![v_init_inv, v_inv_phi],
                        },
                    ],
                    insts: vec![b1_min],
                    exit: Exit::Branch {
                        taken: 2,
                        not_taken: 1,
                    },
                },
                Block {
                    offset: 32,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: vec![(Reg::V(3), v_cand_t)],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let st = crate::structure::structure(&p).expect("2-block loop CFG must structure");
        let region_blocks: HashSet<usize> = std::iter::once(1).collect();

        assert_eq!(
            resolve_entry_ray_val(&p, &cfg, &du, 1, 0, &region_blocks, v_acc_phi),
            Some(RayVal::Const(0x461c_4000)),
            "resolve_entry_ray_val intentionally extracts the entry-edge initializer"
        );
        assert_eq!(
            resolve_loop_invariant_val(&p, &st, &st, &cfg, &du, 1, &region_blocks, v_acc_phi),
            None,
            "resolve_loop_invariant_val MUST reject mutated loop-carried accumulator header phi"
        );
        assert_eq!(
            resolve_loop_invariant_val(&p, &st, &st, &cfg, &du, 1, &region_blocks, v_inv_phi),
            Some(RayVal::Const(42)),
            "resolve_loop_invariant_val must still accept truly loop-invariant header phi"
        );
    }

    #[test]
    fn hwrt5_5_guarded_v_mov_const_preserved_for_all_lanes() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit, Phi};

        let v_near_tri = Value(0);
        let v_cleared_tri = Value(1);
        let v_loop_phi = Value(2);

        let i0_clear = Inst {
            machine: Instruction::new(0, Encoding::Vop1, 0x001, Vec::new()), // v_mov_b32 v1, 0
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 1, dwords: 1 }),
                src: vec![Operand::Literal(0)],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(1), v_near_tri)],
            writes: vec![(Reg::V(1), v_cleared_tri)],
        };

        let p = Program {
            wave64: false,
            vgprs: 4,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: vec![i0_clear],
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 16,
                    preds: vec![0, 1],
                    phis: vec![Phi {
                        reg: Reg::V(1),
                        value: v_loop_phi,
                        args: vec![v_cleared_tri, v_loop_phi],
                    }],
                    insts: Vec::new(),
                    exit: Exit::Branch {
                        taken: 2,
                        not_taken: 1,
                    },
                },
                Block {
                    offset: 32,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: vec![(Reg::V(1), v_near_tri)],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let st = crate::structure::structure(&p).expect("CFG must structure");
        let mut emit_st = st.clone();
        emit_st.guards[0][0] = Some(Bool::FALSE); // Guarded in emit_st only (paired Near+Far).
        let region_blocks: HashSet<usize> = std::iter::once(1).collect();

        assert_eq!(
            resolve_entry_ray_val_all_lanes(&p, &st, &emit_st, &cfg, &du, 1, 0, &region_blocks, v_loop_phi),
            Some(RayVal::Value(v_cleared_tri)),
            "guarded v_mov_b32 v1, 0 MUST NOT fold to Const(0) so inactive Near-hit lanes keep v_near_tri"
        );
        assert_eq!(
            resolve_loop_invariant_val(&p, &st, &emit_st, &cfg, &du, 1, &region_blocks, v_loop_phi),
            Some(RayVal::Value(v_cleared_tri)),
            "resolve_loop_invariant_val must also preserve guarded pre-loop v_mov_b32 as Value"
        );
    }

    #[test]
    fn hwrt5_5_classify_live_out_picks_own_reg_header_init_over_cand_ptr() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit, Phi};

        // v1 = CommittedInstPtr (pre-loop Near inst_ptr = Value(0))
        // v2 = cand_inst_ptr (pre-loop Far root scratch = Value(1))
        // Inside header B1: v1_upd = v_cndmask_b32(v1_phi, v2_phi, commit)
        let v_near_inst = Value(0);
        let v_far_scratch = Value(1);
        let s_commit = Value(2);
        let v_inst_phi = Value(3);
        let v_cand_phi = Value(4);
        let v_inst_upd = Value(5);
        let v_hit_t = Value(6);

        let i_cnd = Inst {
            machine: Instruction::new(16, Encoding::Vop2, 0x001, Vec::new()), // v_cndmask_b32
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 1, dwords: 1 }),
                src: vec![
                    Operand::Vector { reg: 1, dwords: 1 },
                    Operand::Vector { reg: 2, dwords: 1 },
                    Operand::Scalar { code: 0, dwords: 1 },
                ],
                ..Valu::default()
            }),
            reads: vec![
                (Reg::V(1), v_inst_phi),
                (Reg::V(2), v_cand_phi),
                (Reg::S(0), s_commit),
            ],
            writes: vec![(Reg::V(1), v_inst_upd)],
        };

        let p = Program {
            wave64: false,
            vgprs: 4,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 16,
                    preds: vec![0, 1],
                    phis: vec![
                        Phi {
                            reg: Reg::V(1),
                            value: v_inst_phi,
                            args: vec![v_near_inst, v_inst_upd],
                        },
                        Phi {
                            reg: Reg::V(2),
                            value: v_cand_phi,
                            args: vec![v_far_scratch, v_cand_phi],
                        },
                    ],
                    insts: vec![i_cnd],
                    exit: Exit::Branch {
                        taken: 2,
                        not_taken: 1,
                    },
                },
                Block {
                    offset: 32,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::End,
                },
            ],
            inputs: vec![
                (Reg::V(1), v_near_inst),
                (Reg::V(2), v_far_scratch),
                (Reg::S(0), s_commit),
                (Reg::V(3), v_hit_t),
            ],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let st = crate::structure::structure(&p).expect("CFG must structure");
        let region_blocks: HashSet<usize> = std::iter::once(1).collect();
        let region = BvhRegion {
            outer: NatLoop {
                header: 1,
                blocks: std::iter::once(1).collect(),
                entries: vec![0],
                exits: vec![2],
                latches: vec![1],
            },
            inner: None,
            bvh_sites: Vec::new(),
        };
        let cb = Callback {
            entry: 1,
            end: 1,
            blocks: vec![1],
            end_stop: 0,
            inline_ff_min_t: None,
            cand_ray_t: None,
            cand_bary_u: None,
            cand_bary_v: None,
            cand_front_face: None,
            cand_inst_ptr: Some(v_cand_phi),
            cand_tri_ptr: None,
            committed_ray_t_phi: None,
            committed_front_face_phi: None,
            needs_instance_waterfall: false,
            commit_cond: CommitCond::NeConst { val: s_commit, target: 0 },
            abort_on_commit: false,
            accums: Vec::new(),
            seeded_consts: Vec::new(),
        };
        let empty = HashSet::new();
        let kind = classify_live_out(
            &p,
            &st,
            &st,
            &cfg,
            &du,
            &region,
            &region_blocks,
            1,
            0,
            v_inst_upd,
            Reg::V(1),
            v_hit_t,
            None,
            None,
            None,
            &empty,
            Some(&cb),
            true,
            &[],
            &empty,
            &empty,
        );
        assert_eq!(
            kind,
            Some(LiveOutKind::CommittedInstPtr {
                init: RayVal::Value(v_near_inst),
            }),
            "CommittedInstPtr MUST pick v1's own header init (v_near_inst), never cand_inst_ptr's v_far_scratch"
        );
    }

    #[test]
    fn hwrt5_5_emit_st_guarded_tied_old_stays_live_not_dead_scratch() {
        use crate::gfx10::{Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit, Phi};

        // B0 -> B1 (region) -> B2 (post-region guarded write in emit_st) -> B3 (sink).
        // Inside B1, v1 carries pre-loop v_near_tmax; in B2, v1 = v_mov_b32(v_far_tmax)
        // with tied-dst old = v1_loop_phi, unguarded in analysis_st but guarded in emit_st.
        let v_near_tmax = Value(0);
        let v_far_tmax = Value(1);
        let v_loop_phi = Value(2);
        let v_post_sel = Value(3);
        let v_sink_out = Value(4);

        let b2_mov = Inst {
            machine: Instruction::new(32, Encoding::Vop1, 0x001, Vec::new()), // v_mov_b32 v1, v2
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 1, dwords: 1 }),
                src: vec![Operand::Vector { reg: 2, dwords: 1 }],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(2), v_far_tmax), (Reg::V(1), v_loop_phi)],
            writes: vec![(Reg::V(1), v_post_sel)],
        };
        let b3_sink = Inst {
            machine: Instruction::new(48, Encoding::Exp, 0, Vec::new()),
            fields: Fields::Exp {
                target: 0,
                done: true,
                compr: false,
                vm: false,
                src: [
                    Some(Operand::Vector { reg: 1, dwords: 1 }),
                    None,
                    None,
                    None,
                ],
            },
            reads: vec![(Reg::V(1), v_post_sel)],
            writes: vec![(Reg::V(3), v_sink_out)],
        };

        let p = Program {
            wave64: false,
            vgprs: 4,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: Vec::new(),
                    phis: Vec::new(),
                    insts: Vec::new(),
                    exit: Exit::Jump(1),
                },
                Block {
                    offset: 16,
                    preds: vec![0, 1],
                    phis: vec![Phi {
                        reg: Reg::V(1),
                        value: v_loop_phi,
                        args: vec![v_near_tmax, v_loop_phi],
                    }],
                    insts: Vec::new(),
                    exit: Exit::Branch {
                        taken: 2,
                        not_taken: 1,
                    },
                },
                Block {
                    offset: 32,
                    preds: vec![1],
                    phis: Vec::new(),
                    insts: vec![b2_mov],
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 48,
                    preds: vec![2],
                    phis: Vec::new(),
                    insts: vec![b3_sink],
                    exit: Exit::End,
                },
            ],
            inputs: vec![(Reg::V(1), v_near_tmax), (Reg::V(2), v_far_tmax)],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let st = crate::structure::structure(&p).expect("CFG must structure");
        let mut emit_st = st.clone();
        emit_st.guards[2][0] = Some(Bool::FALSE); // Guarded in emit_st only!
        let mut meets = crate::structure::FastMeets::default();
        let region: HashSet<usize> = std::iter::once(1).collect();
        let other_ignored: HashSet<usize> = HashSet::new();
        let phi_mask_users: HashMap<Value, Vec<Value>> = HashMap::new();

        let (real_out, tied_out, _, _) = live_outs_of_region(
            &p,
            &st,
            &emit_st,
            &cfg,
            &loop_idx,
            &du,
            &phi_mask_users,
            &mut meets,
            1,
            0,
            &region,
            &other_ignored,
            &[],
        );
        assert!(
            real_out.iter().any(|&(v, _)| v == v_loop_phi),
            "tied-dst old of emit_st-guarded instruction MUST be real_live, not zeroed as DeadScratch"
        );
        assert!(
            !tied_out.iter().any(|&(v, _)| v == v_loop_phi),
            "v_loop_phi must NOT be classified into tied_out/DeadScratch"
        );

        // Also test two consecutive emit_st-guarded writes to V(1) in B2 (same block,
        // non-TRUE st.reach[2]): with extra_roots=[v_post_sel2], the 2nd write pushes
        // v_post_sel with old_ctx={blk:2, reach:TRUE, neg0:Some(gd)}, which MUST NOT
        // trigger same_block_active on the 1st write and demote v_loop_phi!
        let mut p2 = p.clone();
        let v_post_sel2 = Value(5);
        p2.blocks[2].insts.push(Inst {
            machine: Instruction::new(36, Encoding::Vop1, 0x001, Vec::new()),
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 1, dwords: 1 }),
                src: vec![Operand::Vector { reg: 2, dwords: 1 }],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(2), v_far_tmax), (Reg::V(1), v_post_sel)],
            writes: vec![(Reg::V(1), v_post_sel2)],
        });
        p2.blocks[3].insts.clear();
        let du2 = DefUse::build(&p2);
        let cfg2 = Cfg::build(&p2);
        let loops2 = cfg2.natural_loops(&p2);
        let loop_idx2 = LoopIndex::build(p2.blocks.len(), &loops2);
        let mut st2 = crate::structure::structure(&p2).expect("CFG must structure");
        st2.reach[2] = Bool::FALSE;
        let mut emit_st2 = st2.clone();
        emit_st2.guards[2] = vec![Some(Bool::FALSE), Some(Bool::FALSE)];
        let mut meets2 = crate::structure::FastMeets::default();
        let (real_out2, tied_out2, _, _) = live_outs_of_region(
            &p2,
            &st2,
            &emit_st2,
            &cfg2,
            &loop_idx2,
            &du2,
            &phi_mask_users,
            &mut meets2,
            1,
            0,
            &region,
            &other_ignored,
            &[(v_post_sel2, DemandCtx::TOP)],
        );
        assert!(
            real_out2.iter().any(|&(v, _)| v == v_loop_phi),
            "2nd emit_st-guarded write in same block MUST NOT demote 1st write's tied-dst old to DeadScratch"
        );
        assert!(
            !tied_out2.iter().any(|&(v, _)| v == v_loop_phi),
            "v_loop_phi must stay out of tied_out across chained same-block emit_st guards"
        );
    }

    #[test]
    fn hwrt5_5_guarded_neg1_clear_traces_instance_index_112() {
        use crate::gfx10::{Cache, Encoding, Instruction, Valu};
        use crate::ir::{Block, Exit};

        // Mirrors Site 3 (+112) in ee98fc5f/fb8e97e0:
        //   i0: s_load_dwordx2 tlas_lo/hi
        //   i1: v_lshrrev_b32 v2, 3, v_inst_ptr
        //   i2: v_lshlrev_b64 v[4:5], 6, v[2:3]
        //   i3: v_mov_b32 v4, -1  (guarded miss-clear, tied old = v4 from i2)
        //   i4: v_or_b32 v6, tlas_lo, 112
        //   i5: v_add_nc_u32 v7, v6, v4
        //   i6: global_load_dword v9, v[7:8], off
        let v_inst_ptr = Value(0);
        let s_tlas_lo = Value(1);
        let s_tlas_hi = Value(2);
        let v_shr3 = Value(3);
        let v_zero = Value(4);
        let v_off_lo = Value(5);
        let v_off_hi = Value(6);
        let v_cleared_lo = Value(7);
        let v_tlas_112 = Value(8);
        let v_addr_lo = Value(9);
        let v_addr_hi = Value(10);
        let v_loaded = Value(11);

        let i0_tlas = Inst {
            machine: Instruction::new(0, Encoding::Smem, 0x001, Vec::new()),
            fields: Fields::Smem {
                data: Some(Operand::Scalar { code: 4, dwords: 2 }),
                base: Operand::Scalar { code: 0, dwords: 2 },
                offset: 0,
                soffset: Operand::Literal(0),
                cache: Cache::default(),
            },
            reads: Vec::new(),
            writes: vec![(Reg::S(4), s_tlas_lo), (Reg::S(5), s_tlas_hi)],
        };
        let i1_shr3 = Inst {
            machine: Instruction::new(4, Encoding::Vop2, 0x016, Vec::new()), // v_lshrrev_b32
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 2, dwords: 1 }),
                src: vec![Operand::Literal(3), Operand::Vector { reg: 1, dwords: 1 }],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(1), v_inst_ptr)],
            writes: vec![(Reg::V(2), v_shr3)],
        };
        let i2_shl6 = Inst {
            machine: Instruction::new(8, Encoding::Vop3, 0x2ff, Vec::new()), // v_lshlrev_b64
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 4, dwords: 2 }),
                src: vec![Operand::Literal(6), Operand::Vector { reg: 2, dwords: 2 }],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(2), v_shr3), (Reg::V(3), v_zero)],
            writes: vec![(Reg::V(4), v_off_lo), (Reg::V(5), v_off_hi)],
        };
        let i3_clear_neg1 = Inst {
            machine: Instruction::new(12, Encoding::Vop1, 0x001, Vec::new()), // v_mov_b32 v4, -1
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 4, dwords: 1 }),
                src: vec![Operand::Literal(0xFFFF_FFFF)],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(4), v_off_lo)],
            writes: vec![(Reg::V(4), v_cleared_lo)],
        };
        let i4_or112 = Inst {
            machine: Instruction::new(16, Encoding::Vop2, 0x01c, Vec::new()), // v_or_b32
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 6, dwords: 1 }),
                src: vec![Operand::Scalar { code: 4, dwords: 1 }, Operand::Literal(112)],
                ..Valu::default()
            }),
            reads: vec![(Reg::S(4), s_tlas_lo)],
            writes: vec![(Reg::V(6), v_tlas_112)],
        };
        let i5_add = Inst {
            machine: Instruction::new(20, Encoding::Vop2, 0x025, Vec::new()), // v_add_nc_u32
            fields: Fields::Valu(Valu {
                dst: Some(Operand::Vector { reg: 7, dwords: 1 }),
                src: vec![
                    Operand::Vector { reg: 6, dwords: 1 },
                    Operand::Vector { reg: 4, dwords: 1 },
                ],
                ..Valu::default()
            }),
            reads: vec![(Reg::V(6), v_tlas_112), (Reg::V(4), v_cleared_lo)],
            writes: vec![(Reg::V(7), v_addr_lo)],
        };
        let i6_load = Inst {
            machine: Instruction::new(24, Encoding::Global, 0x00c, Vec::new()), // global_load_dword
            fields: Fields::Flat {
                dst: Some(Operand::Vector { reg: 9, dwords: 1 }),
                addr: Some(Operand::Vector { reg: 7, dwords: 2 }),
                saddr: None,
                data: None,
                offset: 0,
                lds: false,
                cache: Cache::default(),
            },
            reads: vec![(Reg::V(7), v_addr_lo), (Reg::V(8), v_addr_hi)],
            writes: vec![(Reg::V(9), v_loaded)],
        };

        let p = Program {
            wave64: false,
            vgprs: 12,
            blocks: vec![Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: vec![
                    i0_tlas,
                    i1_shr3,
                    i2_shl6,
                    i3_clear_neg1,
                    i4_or112,
                    i5_add,
                    i6_load,
                ],
                exit: Exit::End,
            }],
            inputs: vec![
                (Reg::V(1), v_inst_ptr),
                (Reg::V(3), v_zero),
                (Reg::V(8), v_addr_hi),
            ],
        };

        let du = DefUse::build(&p);
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let mut st = crate::structure::structure(&p).expect("CFG must structure");
        st.guards[0][3] = Some(Bool::FALSE); // Guarded miss-clear on i3; i6 is unguarded.
        let mut meets = crate::structure::FastMeets::default();

        let tlas_loads: HashSet<Site> = std::iter::once((0, 0)).collect();
        let mut inst_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        inst_map.insert(v_inst_ptr, std::iter::once(3).collect());
        let tri_map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        let blas_map: HashMap<Value, (Site, BTreeSet<usize>)> = HashMap::new();

        let (fields, qs, _) = classify_bvh_global_load(
            &p,
            &st,
            Some(&st),
            &cfg,
            &loop_idx,
            &du,
            &mut meets,
            &tlas_loads,
            &inst_map,
            &tri_map,
            &blas_map,
            (0, 6),
        )
        .expect("(tlas | 112) + guarded(-1, inst_off) MUST classify as AttrField::InstanceIndex");
        assert!(matches!(fields.as_slice(), [AttrField::InstanceIndex]));
        assert_eq!(qs, std::iter::once(3).collect());
    }

    #[test]
    fn hwrt5_5_unwidened_init_roots_ignore_widened_only_dead_live_out() {
        let v_dead_out = Value(6394);
        let v_dead_init = Value(4540);
        let v_live_out = Value(7001);
        let v_live_init = Value(5001);

        let live_outs = vec![
            (
                v_dead_out,
                LiveOutKind::CommittedTriPtr {
                    init: RayVal::Value(v_dead_init),
                },
            ),
            (
                v_live_out,
                LiveOutKind::Passthrough(RayVal::Value(v_live_init)),
            ),
        ];

        let mut live_ctxs: HashMap<Value, Vec<DemandCtx>> = HashMap::new();
        live_ctxs.insert(v_dead_out, vec![DemandCtx::TOP]);
        live_ctxs.insert(v_live_out, vec![DemandCtx::TOP]);

        let sharp_ctx = DemandCtx::at(10, Bool::FALSE, None);
        let mut uw_ctxs: HashMap<Value, Vec<DemandCtx>> = HashMap::new();
        uw_ctxs.insert(v_live_out, vec![sharp_ctx]);

        let fallback = [DemandCtx::at(5, Bool::TRUE, None)];
        let mut extra: HashMap<Value, Vec<DemandCtx>> = HashMap::new();
        let mut unwidened: HashMap<Value, Vec<DemandCtx>> = HashMap::new();

        let changed = propagate_live_out_init_roots(
            &live_outs,
            None,
            &live_ctxs,
            Some(&uw_ctxs),
            &fallback,
            true,
            &mut extra,
            &mut unwidened,
        );
        assert!(changed);
        assert_eq!(
            extra.get(&v_dead_init),
            Some(&vec![DemandCtx::TOP]),
            "widened map must still track v_dead_init so SSA Passthrough stays defined"
        );
        assert!(
            !unwidened.contains_key(&v_dead_init),
            "live-out absent from exact unwidened uw_ctxs MUST NOT poison unwidened_live_init_roots with TOP"
        );
        assert_eq!(
            unwidened.get(&v_live_init),
            Some(&vec![sharp_ctx]),
            "live-out present in uw_ctxs must propagate its exact unwidened DemandCtx"
        );
    }

    #[test]
    fn hwrt5_6_propagate_ptr_provenance_prunes_bdd_infeasible_phi_edge() {
        use crate::gfx10::{Encoding, Fields, Instruction, Operand};
        use crate::ir::{Block, Exit, Inst, Phi};

        // Real structured CFG mirroring CS_GatherAlphaVBuffer_WithFar (46e83e5586308594):
        //   B0: s_cmp_lg_u32 s20, 0; s_cbranch_scc0 -> taken=B2 (miss: ptr), not_taken=B1 (hit: attr)
        //   B3: v_merged = phi [v_attr@B1, v_ptr@B2]; s_cbranch_scc0 -> taken=B5 (miss), not_taken=B4 (hit)
        //   B6: v_out_clean = phi [v_merged@B4, v_const@B5]   (MUST NOT inherit ptr provenance)
        //       v_out_dirty = phi [v_const@B4,  v_merged@B5]  (MUST inherit ptr provenance)
        let v_ptr = Value(1);
        let v_attr = Value(2);
        let v_const = Value(3);
        let s_cond = Value(4);
        let scc_hit = Value(5);
        let v_merged = Value(6);
        let v_out_clean = Value(7);
        let v_out_dirty = Value(8);

        let cmp_hit = Inst {
            machine: Instruction::new(0, Encoding::Sopc, 0x007, Vec::new()), // s_cmp_lg_u32
            fields: Fields::Sop {
                dst: None,
                src: vec![Operand::Scalar { code: 20, dwords: 1 }, Operand::Literal(0)],
                imm: None,
            },
            reads: vec![(Reg::S(20), s_cond)],
            writes: vec![(Reg::Scc, scc_hit)],
        };
        let mk_br_scc0 = |off: usize| Inst {
            machine: Instruction::new(off, Encoding::Sopp, 0x004, Vec::new()), // s_cbranch_scc0
            fields: Fields::Sopp { imm: 0 },
            reads: vec![(Reg::Scc, scc_hit)],
            writes: Vec::new(),
        };

        let p = Program {
            wave64: false,
            vgprs: 16,
            blocks: vec![
                Block {
                    offset: 0,
                    preds: vec![],
                    phis: vec![],
                    insts: vec![cmp_hit, mk_br_scc0(4)],
                    exit: Exit::Branch { taken: 2, not_taken: 1 },
                },
                Block {
                    offset: 8,
                    preds: vec![0],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 12,
                    preds: vec![0],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::Jump(3),
                },
                Block {
                    offset: 16,
                    preds: vec![1, 2],
                    phis: vec![Phi {
                        reg: Reg::V(10),
                        value: v_merged,
                        args: vec![v_attr, v_ptr],
                    }],
                    insts: vec![mk_br_scc0(16)],
                    exit: Exit::Branch { taken: 5, not_taken: 4 },
                },
                Block {
                    offset: 20,
                    preds: vec![3],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::Jump(6),
                },
                Block {
                    offset: 24,
                    preds: vec![3],
                    phis: vec![],
                    insts: vec![],
                    exit: Exit::Jump(6),
                },
                Block {
                    offset: 28,
                    preds: vec![4, 5],
                    phis: vec![
                        Phi {
                            reg: Reg::V(10),
                            value: v_out_clean,
                            args: vec![v_merged, v_const],
                        },
                        Phi {
                            reg: Reg::V(11),
                            value: v_out_dirty,
                            args: vec![v_const, v_merged],
                        },
                    ],
                    insts: vec![],
                    exit: Exit::End,
                },
            ],
            inputs: vec![
                (Reg::V(10), v_ptr),
                (Reg::V(12), v_attr),
                (Reg::V(13), v_const),
                (Reg::S(20), s_cond),
            ],
        };

        let st = crate::structure::structure(&p).expect("CFG must structure");
        let cfg = Cfg::build(&p);
        let loops = cfg.natural_loops(&p);
        let loop_idx = LoopIndex::build(p.blocks.len(), &loops);
        let du = DefUse::build(&p);
        let mut meets = crate::structure::FastMeets::default();
        let skipped = HashSet::new();
        let mut seeds = HashSet::new();
        seeds.insert(v_ptr);
        let mut map: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        map.insert(v_ptr, std::iter::once(1).collect());

        propagate_ptr_provenance(
            &p,
            &st,
            &cfg,
            &loop_idx,
            &du,
            &mut meets,
            &skipped,
            &seeds,
            &mut map,
        );

        assert!(map.contains_key(&v_merged), "v_merged carries ptr on B2 (miss) arm");
        assert!(
            !map.contains_key(&v_out_clean),
            "B4 -> B6 has hit=true contradicting B2 -> B3 (hit=false); v_out_clean must stay untainted"
        );
        assert!(
            map.contains_key(&v_out_dirty),
            "B5 -> B6 has hit=false matching B2 -> B3; v_out_dirty must still inherit ptr provenance"
        );
    }

    #[test]
    fn p0_3_detect_pre_tri_const_cull_opaque_detects_both_polarities() {
        use crate::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
        use crate::ir::{Block, Exit, Inst};

        let mk_prog = |cmp_op: u16| -> Program {
            let v_tri_hdr = Value(1);
            let v_inst_bits = Value(2);
            let v_opq = Value(3);
            let s_mask = Value(4);
            let s_exec_in = Value(5);
            let s_exec_out = Value(6);
            let s_save = Value(7);
            let and_or = Inst {
                machine: Instruction::new(0, Encoding::Vop3, 0x371, Vec::new()), // v_and_or_b32
                fields: Fields::Valu(Valu {
                    dst: Some(Operand::Vector { reg: 10, dwords: 1 }),
                    carry: None,
                    src: vec![
                        Operand::Vector { reg: 1, dwords: 1 },
                        Operand::Const(129), // inline 1
                        Operand::Vector { reg: 2, dwords: 1 },
                    ],
                    neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                }),
                reads: vec![(Reg::V(1), v_tri_hdr), (Reg::V(2), v_inst_bits)],
                writes: vec![(Reg::V(10), v_opq)],
            };
            let cmp = Inst {
                machine: Instruction::new(8, Encoding::Vopc, cmp_op, Vec::new()), // v_cmp_eq_u32 / v_cmp_ne_u32
                fields: Fields::Valu(Valu {
                    dst: Some(Operand::Scalar { code: VCC, dwords: 1 }),
                    carry: None,
                    src: vec![Operand::Const(129), Operand::Vector { reg: 10, dwords: 1 }],
                    neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                }),
                reads: vec![(Reg::V(10), v_opq)],
                writes: vec![(Reg::S(VCC), s_mask)],
            };
            let save_exec = Inst {
                machine: Instruction::new(12, Encoding::Sop1, 0x03C, Vec::new()), // s_and_saveexec_b32
                fields: Fields::Sop {
                    dst: Some(Operand::Scalar { code: 20, dwords: 1 }),
                    src: vec![Operand::Scalar { code: VCC, dwords: 1 }],
                    imm: None,
                },
                reads: vec![(Reg::S(VCC), s_mask), (Reg::S(EXEC), s_exec_in)],
                writes: vec![(Reg::S(20), s_save), (Reg::S(EXEC), s_exec_out)],
            };
            let br_execz = Inst {
                machine: Instruction::new(16, Encoding::Sopp, 0x008, Vec::new()), // s_cbranch_execz
                fields: Fields::Sopp { imm: 0 },
                reads: vec![(Reg::S(EXEC), s_exec_out)],
                writes: Vec::new(),
            };
            Program {
                wave64: false,
                vgprs: 16,
                blocks: vec![
                    Block {
                        offset: 0,
                        preds: vec![],
                        phis: vec![],
                        insts: vec![and_or, cmp, save_exec, br_execz],
                        exit: Exit::Branch { taken: 2, not_taken: 1 },
                    },
                    Block { offset: 20, preds: vec![0], phis: vec![], insts: vec![], exit: Exit::Jump(3) },
                    Block { offset: 24, preds: vec![0], phis: vec![], insts: vec![], exit: Exit::Jump(3) },
                    Block { offset: 28, preds: vec![1, 2], phis: vec![], insts: vec![], exit: Exit::End },
                ],
                inputs: vec![
                    (Reg::V(1), v_tri_hdr),
                    (Reg::V(2), v_inst_bits),
                    (Reg::S(EXEC), s_exec_in),
                ],
            }
        };

        let region_blocks: HashSet<usize> = [0, 1, 2, 3].into_iter().collect();
        // v_cmp_eq_u32 (opcode 0x0C2): skips non-opaque -> RAY_FLAG_CULL_NON_OPAQUE (0x80)
        let p_eq = mk_prog(0x0C2);
        let du_eq = DefUse::build(&p_eq);
        assert_eq!(
            detect_pre_tri_const_cull_opaque(&p_eq, &du_eq, &region_blocks, 1),
            RAY_FLAG_CULL_NON_OPAQUE
        );
        // v_cmp_ne_u32 (opcode 0x0C5): skips opaque -> RAY_FLAG_CULL_OPAQUE (0x40)
        let p_ne = mk_prog(0x0C5);
        let du_ne = DefUse::build(&p_ne);
        assert_eq!(
            detect_pre_tri_const_cull_opaque(&p_ne, &du_ne, &region_blocks, 1),
            RAY_FLAG_CULL_OPAQUE
        );
    }

    #[test]
    fn p0_4_detect_pure_opaque_accept_first_template_b_inner_latch_ssa() {
        use crate::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
        use crate::ir::{Block, Exit, Inst, Phi};

        let mk_case = |tri_sets_stop: bool| -> (Program, BvhRegion, HashSet<usize>) {
            let s_hit = Value(1);
            let s_iter = Value(2);
            let v_tri_state = Value(3);
            let v_merged = Value(4);
            let v_latch_state = Value(5);
            let s_exec_out = Value(6);
            let tri_insts = if tri_sets_stop {
                vec![Inst {
                    machine: Instruction::new(0, Encoding::Vop3, 0x101, Vec::new()), // v_cndmask_b32
                    fields: Fields::Valu(Valu {
                        dst: Some(Operand::Vector { reg: 57, dwords: 1 }),
                        carry: None,
                        src: vec![
                            Operand::Const(131), // 3 (continue on miss)
                            Operand::Const(128), // 0 (stop on hit)
                            Operand::Scalar { code: VCC, dwords: 1 },
                        ],
                        neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                    }),
                    reads: vec![(Reg::S(VCC), s_hit)],
                    writes: vec![(Reg::V(57), v_tri_state)],
                }]
            } else {
                vec![Inst {
                    machine: Instruction::new(0, Encoding::Vop1, 0x001, Vec::new()), // v_mov_b32 v57, 3
                    fields: Fields::Valu(Valu {
                        dst: Some(Operand::Vector { reg: 57, dwords: 1 }),
                        carry: None,
                        src: vec![Operand::Const(131)],
                        neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                    }),
                    reads: vec![],
                    writes: vec![(Reg::V(57), v_tri_state)],
                }]
            };
            // Inner latch copies v57 into a DIFFERENT VGPR v30 via v_cndmask_b32(0, v57, iter_ok)
            // and tests v_cmpx_ne_u32(3, v30) while outer latch B3 is an empty wrapper block.
            let latch_cnd = Inst {
                machine: Instruction::new(16, Encoding::Vop3, 0x101, Vec::new()), // v_cndmask_b32
                fields: Fields::Valu(Valu {
                    dst: Some(Operand::Vector { reg: 30, dwords: 1 }),
                    carry: None,
                    src: vec![
                        Operand::Const(128),
                        Operand::Vector { reg: 57, dwords: 1 },
                        Operand::Scalar { code: 20, dwords: 1 },
                    ],
                    neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                }),
                reads: vec![(Reg::V(57), v_merged), (Reg::S(20), s_iter)],
                writes: vec![(Reg::V(30), v_latch_state)],
            };
            let latch_cmp = Inst {
                machine: Instruction::new(24, Encoding::Vopc, 0x0D5, Vec::new()), // v_cmpx_ne_u32
                fields: Fields::Valu(Valu {
                    dst: None,
                    carry: None,
                    src: vec![Operand::Const(131), Operand::Vector { reg: 30, dwords: 1 }],
                    neg: 0, abs: 0, neg_hi: 0, opsel: 0, opsel_hi: 0, clamp: false, omod: 0, sdwa: None, dpp: None,
                }),
                reads: vec![(Reg::V(30), v_latch_state)],
                writes: vec![(Reg::S(EXEC), s_exec_out)],
            };
            let p = Program {
                wave64: false,
                vgprs: 64,
                blocks: vec![
                    Block { offset: 0, preds: vec![], phis: vec![], insts: vec![], exit: Exit::Jump(1) },
                    Block { offset: 4, preds: vec![0, 2], phis: vec![], insts: tri_insts, exit: Exit::Jump(2) },
                    Block {
                        offset: 12,
                        preds: vec![1],
                        phis: vec![Phi { reg: Reg::V(57), value: v_merged, args: vec![v_tri_state] }],
                        insts: vec![latch_cnd, latch_cmp],
                        exit: Exit::Branch { taken: 1, not_taken: 3 },
                    },
                    Block { offset: 28, preds: vec![2], phis: vec![], insts: vec![], exit: Exit::Jump(0) },
                ],
                inputs: vec![(Reg::S(VCC), s_hit), (Reg::S(20), s_iter)],
            };
            let region = BvhRegion {
                outer: NatLoop {
                    header: 0,
                    blocks: [0, 1, 2, 3].into_iter().collect(),
                    latches: vec![3],
                    entries: vec![],
                    exits: vec![],
                },
                inner: Some(NatLoop {
                    header: 1,
                    blocks: [1, 2].into_iter().collect(),
                    latches: vec![2],
                    entries: vec![0],
                    exits: vec![3],
                }),
                bvh_sites: vec![],
            };
            (p, region, [0, 1, 2, 3].into_iter().collect())
        };

        let (p_hit, reg_hit, rblks) = mk_case(true);
        let du_hit = DefUse::build(&p_hit);
        assert!(
            detect_pure_opaque_accept_first(&p_hit, &du_hit, &reg_hit, &rblks, false, 1),
            "Template B Form B inner-latch 3/0 state SSA chain must detect ACCEPT_FIRST_HIT"
        );
        let (p_closest, reg_closest, rblks2) = mk_case(false);
        let du_closest = DefUse::build(&p_closest);
        assert!(
            !detect_pure_opaque_accept_first(&p_closest, &du_closest, &reg_closest, &rblks2, false, 1),
            "closest-hit tri_blk writing 3 must NOT falsely trigger ACCEPT_FIRST_HIT"
        );
    }
}

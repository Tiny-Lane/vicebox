//! Trace scalar and vector address expressions to resource roots and byte offsets.

use super::{Address, CODE, Known, MEMORY, RAW, Site, Sum, Term, Tracer};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Reg, Value};
use crate::native::{HwStage, RootType};

impl<'a> Tracer<'a> {
    fn sum_known(&self, t: Term, known: Option<&Known>) -> Sum {
        let mut v = match t {
            Term::Const(c) => {
                return Sum {
                    base: None,
                    offset: c,
                    dynamic: None,
                };
            }
            Term::Value(v) => v,
        };
        for _ in 0..64 {
            let Some(old) = self.skipped_vgpr(v, known) else {
                break;
            };
            v = old;
        }
        let dynamic = Sum {
            base: None,
            offset: 0,
            dynamic: Some(v),
        };
        if let Some(reg) = self.inputs[v.0 as usize] {
            return match self.param_of(reg) {
                Some((_, 0)) => Sum {
                    base: Some(v),
                    offset: 0,
                    dynamic: None,
                },
                _ => dynamic,
            };
        }
        if self.getpc(v).is_some() {
            return Sum {
                base: Some(v),
                offset: 0,
                dynamic: None,
            };
        }
        // Paths that each add an index to a table in the code and meet before one
        // load: the join itself is the computed term. Lowering gives every
        // `s_getpc_b64` its own offset in the code as its value, so the join is the
        // byte in the code whichever table a path took ([`Self::address`] adds no
        // base to it).
        if let Some(pc) = self.code_join_known(v, known) {
            return Sum {
                base: Some(pc),
                offset: 0,
                dynamic: Some(v),
            };
        }
        // An address computed in VGPRs and taken from the first lane (a
        // table in the code indexed by a value held per lane, or a table
        // offset held per lane, the console's waterfall): the sum of what
        // the lanes hold. Loads at one offset in different loops (each with
        // its own `v_readfirstlane_b32`) then have one address, which is
        // what tells lowering that they read one descriptor. With
        // `read_first_lane` a first-lane read of an index alone stays the
        // computed term ([`Self::first_lane_offset`]).
        if let Some(lane) = self.first_lane(v) {
            let lane_known = self.defs[v.0 as usize].and_then(|s| self.site_known(s));
            let per_lane =
                self.sum_known(self.vorigin_known(lane, lane_known.as_ref()), lane_known.as_ref());
            return if per_lane.base.is_some() || !self.read_first_lane.get() {
                per_lane
            } else {
                dynamic
            };
        }
        if let Some([a, b, c]) = self.vadd3_known(v, known) {
            let (x, y, z) = (
                self.sum_known(a, known),
                self.sum_known(b, known),
                self.sum_known(c, known),
            );
            let bases = usize::from(x.base.is_some())
                + usize::from(y.base.is_some())
                + usize::from(z.base.is_some());
            let dyns = usize::from(x.dynamic.is_some())
                + usize::from(y.dynamic.is_some())
                + usize::from(z.dynamic.is_some());
            if bases <= 1 && dyns <= 1 {
                return Sum {
                    base: x.base.or(y.base).or(z.base),
                    offset: x.offset.wrapping_add(y.offset).wrapping_add(z.offset),
                    dynamic: x.dynamic.or(y.dynamic).or(z.dynamic),
                };
            }
            return dynamic;
        }
        if let Some((shifted, shift_amt, addend)) = self.lshl_add_known(v, known) {
            let mut acc = self.sum_known(addend, known);
            match (shifted, shift_amt) {
                (Term::Const(val), Term::Const(amt)) => {
                    acc.offset = acc.offset.wrapping_add(val.wrapping_shl(amt & 31));
                    return acc;
                }
                _ => {
                    // Only fold fused `(idx << k) + base` for heap/table bases
                    // where lowering computes the slot from the instruction's
                    // own operands rather than adding `Address::dynamic` again.
                    if let Some(base) = acc.base
                        && acc.dynamic.is_none()
                        && self.is_heap_or_table_base(base)
                    {
                        return Sum {
                            base: Some(base),
                            offset: acc.offset,
                            dynamic: Some(v),
                        };
                    }
                    return dynamic;
                }
            }
        }
        let Some([a, b]) = self
            .sop2(v, &["s_add_u32", "s_add_i32"])
            .map(|(_, t)| t)
            .or_else(|| self.vadd_known(v, known))
        else {
            return dynamic;
        };
        let (x, y) = (self.sum_known(a, known), self.sum_known(b, known));
        if x.base.is_some() && y.base.is_some() || x.dynamic.is_some() && y.dynamic.is_some() {
            return dynamic;
        }
        Sum {
            base: x.base.or(y.base),
            offset: x.offset.wrapping_add(y.offset),
            dynamic: x.dynamic.or(y.dynamic),
        }
    }

    fn is_heap_or_table_base(&self, base: Value) -> bool {
        let Some(reg) = self.inputs[base.0 as usize] else {
            return false;
        };
        let Some((param, 0)) = self.param_of(reg) else {
            return false;
        };
        matches!(
            self.layout.get(param).map(|p| p.root),
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)
        )
    }

    /// `v_add3_u32` writing `v`: `src0 + src1 + src2`.
    fn vadd3_known(&self, v: Value, known: Option<&Known>) -> Option<[Term; 3]> {
        if !self.runs_value(v, known) {
            return None;
        }
        let inst = self.def(v)?;
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if inst.name() != "v_add3_u32"
            || inst.write(Reg::V(match f.dst? {
                Operand::Vector { reg, .. } => reg,
                _ => return None,
            })) != Some(v)
            || f.abs != 0
            || f.neg != 0
            || f.sdwa.is_some()
            || f.dpp.is_some()
        {
            return None;
        }
        Some([
            self.vterm_known(inst, f.src.first()?, known)?,
            self.vterm_known(inst, f.src.get(1)?, known)?,
            self.vterm_known(inst, f.src.get(2)?, known)?,
        ])
    }

    /// Fused shift-and-add (`s_lshl1..4_add_u32` or `v_lshl_add_u32`) writing `v`:
    /// `(shifted << shift_amt) + addend`.
    fn lshl_add_known(&self, v: Value, known: Option<&Known>) -> Option<(Term, Term, Term)> {
        let inst = self.def(v)?;
        if let Some(k) = match inst.name() {
            "s_lshl1_add_u32" => Some(1u32),
            "s_lshl2_add_u32" => Some(2u32),
            "s_lshl3_add_u32" => Some(3u32),
            "s_lshl4_add_u32" => Some(4u32),
            _ => None,
        } {
            let (_, [src0, src1]) = self.sop2(v, &[inst.name()])?;
            return Some((src0, Term::Const(k), src1));
        }
        if !self.runs_value(v, known) {
            return None;
        }
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if inst.name() != "v_lshl_add_u32"
            || inst.write(Reg::V(match f.dst? {
                Operand::Vector { reg, .. } => reg,
                _ => return None,
            })) != Some(v)
            || f.abs != 0
            || f.neg != 0
            || f.sdwa.is_some()
            || f.dpp.is_some()
        {
            return None;
        }
        Some((
            self.vterm_known(inst, f.src.first()?, known)?,
            self.vterm_known(inst, f.src.get(1)?, known)?,
            self.vterm_known(inst, f.src.get(2)?, known)?,
        ))
    }

    /// For a join `v` whose every incoming value adds to an `s_getpc_b64` low
    /// dword: the first of those (one level of joins only). The paths may add
    /// to different ones: two tables in the code, one picked by control flow
    /// (the title's fog reconstruction reads its sample offsets from
    /// one of two tables, by the sample's number; refused, the lit frame was
    /// multiplied by a fog transmittance nothing had written).
    fn code_join_known(&self, v: Value, known: Option<&Known>) -> Option<Value> {
        let (b, i) = self.phis[v.0 as usize]?;
        let mut base = None;
        for &a in &self.p.blocks[b].phis[i].args {
            let Term::Value(x) = self.vorigin_known(a, known) else {
                return None;
            };
            if x == v {
                continue;
            }
            let pc = self.code_base_known(x, 4, known)?;
            base = base.or(Some(pc));
        }
        base
    }

    /// `t` is the high dword of an `s_getpc_b64`, or `s_addc_u32`s of one:
    /// the carry may be added in steps (the counter's high dword plus 0
    /// where the table's offset is added, then plus the index's high dword).
    fn code_high(&self, t: Term) -> bool {
        self.code_high_in(t, 4)
    }

    /// [`Self::code_high`], at most `depth` additions deep.
    fn code_high_in(&self, t: Term, depth: u32) -> bool {
        let Term::Value(x) = t else { return false };
        if self.def(x).is_some_and(|i| {
            i.name() == "s_getpc_b64" && i.writes.get(1).is_some_and(|w| w.1 == x)
        }) {
            return true;
        }
        depth > 0
            && self.sop2(x, &["s_addc_u32"]).is_some_and(|(_, [p, q])| {
                self.code_high_in(p, depth - 1) || self.code_high_in(q, depth - 1)
            })
    }

    /// The `s_getpc_b64` low dword among the terms `v` adds up (`depth`
    /// additions deep; joins are not followed).
    fn code_base_known(&self, v: Value, depth: u32, known: Option<&Known>) -> Option<Value> {
        if self.getpc(v).is_some() {
            return Some(v);
        }
        // Computed in VGPRs and taken from the first lane.
        if let Some(lane) = self.first_lane(v) {
            let lane_known = self.defs[v.0 as usize].and_then(|s| self.site_known(s));
            return match self.vorigin_known(lane, lane_known.as_ref()) {
                Term::Value(x) => self.code_base_known(x, depth, lane_known.as_ref()),
                Term::Const(_) => None,
            };
        }
        if depth == 0 || self.phis[v.0 as usize].is_some() {
            return None;
        }
        let terms = self
            .sop2(v, &["s_add_u32", "s_add_i32"])
            .map(|(_, t)| t)
            .or_else(|| self.vadd_known(v, known))?;
        terms.into_iter().find_map(|t| match t {
            Term::Value(x) => self.code_base_known(x, depth - 1, known),
            Term::Const(_) => None,
        })
    }

    /// `t` is `want` or an `s_addc_u32` of it.
    fn is_high(&self, t: Term, want: Term) -> bool {
        if t == want {
            return true;
        }
        match t {
            Term::Value(x) => self
                .sop2(x, &["s_addc_u32"])
                .is_some_and(|(_, [p, q])| p == want || q == want),
            Term::Const(_) => false,
        }
    }

    /// The VGPR value `v_readfirstlane_b32` reads to write the scalar `v`.
    pub(super) fn first_lane(&self, v: Value) -> Option<Value> {
        let inst = self.def(v)?;
        if inst.name() != "v_readfirstlane_b32" || inst.writes.first()?.1 != v {
            return None;
        }
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if f.abs != 0 || f.neg != 0 || f.sdwa.is_some() || f.dpp.is_some() {
            return None;
        }
        match *f.src.first()? {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)),
            _ => None,
        }
    }

    /// The `s_getpc_b64` writing `lo` as its low dword.
    fn getpc(&self, lo: Value) -> Option<&'a Inst> {
        let inst = self.def(lo)?;
        (inst.name() == "s_getpc_b64" && inst.writes.first().is_some_and(|w| w.1 == lo))
            .then_some(inst)
    }

    /// The operands of a VALU addition (`v_add_co_u32`, `v_add_nc_u32`)
    /// writing `v`, through VGPR copies of scalars.
    fn vadd_known(&self, v: Value, known: Option<&Known>) -> Option<[Term; 2]> {
        if !self.runs_value(v, known) {
            return None;
        }
        let inst = self.def(v)?;
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if !matches!(inst.name(), "v_add_co_u32" | "v_add_nc_u32")
            || f.dst.is_none_or(|d| !matches!(d, Operand::Vector { .. }))
            || inst.write(Reg::V(match f.dst? {
                Operand::Vector { reg, .. } => reg,
                _ => return None,
            })) != Some(v)
            || f.abs != 0
            || f.neg != 0
            || f.sdwa.is_some()
            || f.dpp.is_some()
        {
            return None;
        }
        Some([
            self.vterm_known(inst, f.src.first()?, known)?,
            self.vterm_known(inst, f.src.get(1)?, known)?,
        ])
    }

    /// The origin of a VALU operand.
    fn vterm_known(&self, inst: &Inst, op: &Operand, known: Option<&Known>) -> Option<Term> {
        match *op {
            Operand::Vector { reg, .. } => {
                Some(self.vorigin_known(inst.read(Reg::V(reg))?, known))
            }
            op => self.term(inst, &op),
        }
    }

    /// A VGPR value's origin through `v_mov_b32` copies, skipping guarded VGPR
    /// writes that active lanes in `known` cannot execute and stopping at
    /// partially guarded writes.
    pub(super) fn vorigin_known(&self, mut v: Value, known: Option<&Known>) -> Term {
        for _ in 0..64 {
            if let Some(old) = self.skipped_vgpr(v, known) {
                v = old;
                continue;
            }
            if !self.runs_value(v, known) {
                return Term::Value(v);
            }
            if let Some(inst) = self.def(v)
                && inst.name() == "v_mov_b32"
                && let Fields::Valu(f) = &inst.fields
                && f.abs == 0
                && f.neg == 0
                && f.sdwa.is_none()
                && f.dpp.is_none()
                && let Some(src) = f.src.first()
            {
                match *src {
                    Operand::Vector { reg, .. } => {
                        if let Some(prev) = inst.read(Reg::V(reg))
                            && prev != v
                        {
                            v = prev;
                            continue;
                        }
                    }
                    op => {
                        if let Some(t) = self.term(inst, &op) {
                            return t;
                        }
                    }
                }
            }
            break;
        }
        self.origin(v)
    }

    /// The address of an access that traces to no root parameter (`why`
    /// says how it failed): title memory at the address as it stands, in a
    /// compute program.
    pub(super) fn by_address(&self, why: &'static str) -> Result<Address, &'static str> {
        if self.stage == HwStage::Cs && RAW.contains(&why) {
            Ok(Address {
                param: MEMORY,
                offset: 0,
                dynamic: None,
            })
        } else {
            Err(why)
        }
    }

    /// A global memory address: an SGPR pair plus a VGPR offset, or a VGPR
    /// pair.
    pub(super) fn flat_address(
        &self,
        site: Site,
        inst: &Inst,
        addr: Option<&Operand>,
        saddr: Option<&Operand>,
        offset: i16,
    ) -> Result<Address, &'static str> {
        let known = self.site_known(site);
        let Some(&Operand::Vector { reg, .. }) = addr else {
            return Err("a global address not in VGPRs");
        };
        let off = offset as i32 as u32;
        match saddr {
            Some(&Operand::Scalar { code, .. }) if code != NULL => {
                let word = |k| Some(self.origin(inst.read(Reg::S(code + k))?));
                let (Some(lo), Some(hi)) = (word(0), word(1)) else {
                    return Err("an address not in SGPRs");
                };
                let v = inst.read(Reg::V(reg)).ok_or("a global address")?;
                let mut extra =
                    self.sum_known(self.vorigin_known(v, known.as_ref()), known.as_ref());
                if extra.base.is_some() {
                    return Err("an offset from a root parameter");
                }
                extra.offset = extra.offset.wrapping_add(off);
                self.address_known(lo, hi, extra, known.as_ref())
            }
            _ => {
                let word = |k| {
                    inst.read(Reg::V(reg + k))
                        .map(|v| self.vorigin_known(v, known.as_ref()))
                };
                let (Some(lo), Some(hi)) = (word(0), word(1)) else {
                    return Err("a global address");
                };
                self.address_known(
                    lo,
                    hi,
                    Sum {
                        base: None,
                        offset: off,
                        dynamic: None,
                    },
                    known.as_ref(),
                )
            }
        }
    }

    /// The address `lo` and `hi` hold, plus `extra` (an instruction's
    /// immediate and offset register).
    pub(super) fn address(&self, lo: Term, hi: Term, extra: Sum) -> Result<Address, &'static str> {
        let known = self.at.get().and_then(|s| self.site_known(s));
        self.address_known(lo, hi, extra, known.as_ref())
    }

    fn address_known(
        &self,
        lo: Term,
        hi: Term,
        extra: Sum,
        known: Option<&Known>,
    ) -> Result<Address, &'static str> {
        // The high half as the lanes that read through the address hold
        // it, where that is a constant or what a register held on entry
        // (the code clears a table address's high half inside a branch
        // and uses the address after the join).
        let hi = match self.live(hi) {
            t @ Term::Const(_) => t,
            Term::Value(v) if self.inputs[v.0 as usize].is_some() => Term::Value(v),
            _ => hi,
        };
        let s = self.sum_known(lo, known);
        if s.dynamic.is_some() && extra.dynamic.is_some() {
            return Err("an address with two computed terms");
        }
        let base = s.base.ok_or_else(|| self.why_no_base(s.dynamic))?;
        if let Some(pc) = self.getpc(base) {
            // A table in the code: the base is the next instruction's offset.
            let high = pc.writes.get(1).map(|w| w.1);
            if !self.high_half_known(hi, high, known)
                && !high.is_some_and(|h| self.carried_known(hi, Term::Value(h), known))
            {
                return Err("an address with an untracked high half");
            }
            // A join of paths into tables in the code is the byte in the code
            // already: each path's `s_getpc_b64` counts as its own offset.
            let joined = s.dynamic.is_some_and(|d| self.code_join_known(d, known).is_some());
            let first = if joined { 0 } else { pc.machine.offset as u32 + 4 };
            return Ok(Address {
                param: CODE,
                offset: first.wrapping_add(s.offset).wrapping_add(extra.offset),
                dynamic: s.dynamic.or(extra.dynamic),
            });
        }
        let reg = self.inputs[base.0 as usize].ok_or("an address not from a root parameter")?;
        let (param, _) = self
            .param_of(reg)
            .ok_or("an address not from a root parameter")?;
        let high = match self.layout[param].root {
            RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap => None,
            RootType::Descriptor => {
                let high = Reg::S(self.stage.user_sgpr(self.layout[param].user_data) + 1);
                let input = self.p.inputs.iter().find(|i| i.0 == high);
                Some(input.ok_or("a root descriptor without its high half")?.1)
            }
            _ => return Err("an address from a root parameter that is no address"),
        };
        // shortcut: with a computed term, a high half that adds anything (with
        // carry) to the base's high half (0 for heap/table, entry SGPR for a
        // root descriptor) is taken as the carry of that term (offsets < 4 GB).
        let dynamic = s.dynamic.or(extra.dynamic);
        let want_hi = high.map_or(Term::Const(0), Term::Value);
        if !self.high_half_known(hi, high, known)
            && !(dynamic.is_some() && self.carried_known(hi, want_hi, known))
        {
            return Err("an address with an untracked high half");
        }
        Ok(Address {
            param,
            offset: s.offset.wrapping_add(extra.offset),
            dynamic: s.dynamic.or(extra.dynamic),
        })
    }

    /// `hi` is `high` (0 for a table/heap), possibly plus a carry of 0
    /// (scalar `s_addc_u32` or vector `v_add_co_ci_u32`, including through
    /// `v_readfirstlane_b32`).
    fn high_half_known(&self, hi: Term, high: Option<Value>, known: Option<&Known>) -> bool {
        let want = high.map_or(Term::Const(0), Term::Value);
        let zero = Term::Const(0);
        let is_zero_carry = |t: Term, k: Option<&Known>| -> bool {
            let Term::Value(v) = t else { return false };
            if self
                .sop2(v, &["s_addc_u32"])
                .is_some_and(|(_, [a, b])| (a == want && b == zero) || (b == want && a == zero))
            {
                return true;
            }
            if !self.runs_value(v, k) {
                return false;
            }
            let Some(inst) = self.def(v) else {
                return false;
            };
            let Fields::Valu(f) = &inst.fields else {
                return false;
            };
            if inst.name() == "v_add_co_ci_u32" && f.src.len() >= 2 {
                if let (Some(a), Some(b)) = (
                    self.vterm_known(inst, &f.src[0], k),
                    self.vterm_known(inst, &f.src[1], k),
                ) {
                    return (a == want && b == zero) || (b == want && a == zero);
                }
            }
            false
        };
        if hi == want || is_zero_carry(hi, known) {
            return true;
        }
        if let Term::Value(v) = hi
            && let Some(lane) = self.first_lane(v)
        {
            let lane_known = self.defs[v.0 as usize].and_then(|s| self.site_known(s));
            let origin = self.vorigin_known(lane, lane_known.as_ref());
            return origin == want || is_zero_carry(origin, lane_known.as_ref());
        }
        false
    }

    /// `hi` adds something (with carry) to `want` (a root descriptor's high
    /// SGPR, a `getpc` high dword, or `0` for a heap/table): `s_addc_u32` or
    /// `v_add_co_ci_u32` with `want` as an operand (possibly through phis or
    /// `v_readfirstlane_b32`).
    fn carried_known(&self, hi: Term, want: Term, known: Option<&Known>) -> bool {
        self.carried_in_known(hi, want, 8, known)
    }

    fn carried_in_known(
        &self,
        hi: Term,
        want: Term,
        depth: u32,
        known: Option<&Known>,
    ) -> bool {
        if hi == want {
            return true;
        }
        let Term::Value(v) = hi else { return false };
        if depth == 0 {
            return false;
        }
        // A join ([`Self::code_join_known`]): every path carries into the base's high half.
        if let Some((b, i)) = self.phis[v.0 as usize] {
            let allow_code = matches!(want, Term::Value(_));
            let high_of = |t: Term| self.is_high(t, want) || (allow_code && self.code_high(t));
            return self.p.blocks[b].phis[i].args.iter().all(|&a| {
                let t = self.vorigin_known(a, known);
                if t == Term::Value(v) || high_of(t) {
                    return true;
                }
                let Term::Value(x) = t else {
                    return false;
                };
                // Computed in VGPRs and taken from the first lane.
                let (x, k_owned) = if let Some(lane) = self.first_lane(x) {
                    let lk = self.defs[x.0 as usize].and_then(|s| self.site_known(s));
                    match self.vorigin_known(lane, lk.as_ref()) {
                        Term::Value(y) => (y, lk),
                        Term::Const(c) => return Term::Const(c) == want,
                    }
                } else {
                    (x, None)
                };
                let eff_k = k_owned.as_ref().or(known);
                if !self.runs_value(x, eff_k) {
                    return false;
                }
                let Some(inst) = self.def(x) else {
                    return false;
                };
                let Fields::Valu(f) = &inst.fields else {
                    return false;
                };
                inst.name() == "v_add_co_ci_u32"
                    && f.src[..2.min(f.src.len())]
                        .iter()
                        .any(|o| self.vterm_known(inst, o, eff_k).is_some_and(high_of))
            });
        }
        if let Some(lane) = self.first_lane(v) {
            let lane_known = self.defs[v.0 as usize].and_then(|s| self.site_known(s));
            return self.carried_in_known(
                self.vorigin_known(lane, lane_known.as_ref()),
                want,
                depth - 1,
                lane_known.as_ref(),
            );
        }
        if let Some((_, [a, b])) = self.sop2(v, &["s_addc_u32"]) {
            return self.carried_in_known(a, want, depth - 1, known)
                || self.carried_in_known(b, want, depth - 1, known);
        }
        if !self.runs_value(v, known) {
            return false;
        }
        let Some(inst) = self.def(v) else {
            return false;
        };
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        inst.name() == "v_add_co_ci_u32"
            && f.src[..2.min(f.src.len())].iter().any(|o| {
                self.vterm_known(inst, o, known)
                    .is_some_and(|t| self.carried_in_known(t, want, depth - 1, known))
            })
    }

    fn why_no_base(&self, dynamic: Option<Value>) -> &'static str {
        let Some(v) = dynamic else {
            return "a constant address";
        };
        if self.inputs[v.0 as usize].is_some() {
            return "an address in an SGPR that is no root parameter";
        }
        if self
            .leaves(v)
            .any(|l| self.def(l).is_some_and(|i| i.name() == "s_getpc_b64"))
        {
            return "an address relative to the program counter";
        }
        match self.def(v).map(|i| i.name()) {
            Some(n) if n.starts_with("s_load_") => "an address loaded from memory",
            None => "an address from a phi",
            _ => "an address not from a root parameter",
        }
    }

    /// The terms of the additions that compute `v`.
    fn leaves(&self, v: Value) -> Box<dyn Iterator<Item = Value> + '_> {
        match self.sop2(v, &["s_add_u32", "s_add_i32"]) {
            Some((_, terms)) => Box::new(terms.into_iter().flat_map(move |t| match t {
                Term::Value(x) => self.leaves(x),
                Term::Const(_) => Box::new(std::iter::empty()),
            })),
            None => Box::new(std::iter::once(v)),
        }
    }

    pub(super) fn smem_address(
        &self,
        site: Site,
        inst: &Inst,
        base: &Operand,
        offset: i32,
        soffset: &Operand,
    ) -> Result<Address, &'static str> {
        let known = self.site_known(site);
        let Operand::Scalar { code, .. } = *base else {
            return Err("an address not in SGPRs");
        };
        let word = |k| Some(self.origin(inst.read(Reg::S(code + k))?));
        let (Some(lo), Some(hi)) = (word(0), word(1)) else {
            return Err("an address not in SGPRs");
        };
        let mut extra = self.sum_known(
            self.term(inst, soffset)
                .ok_or("an unknown offset operand")?,
            known.as_ref(),
        );
        if extra.base.is_some() {
            return Err("an offset from a root parameter");
        }
        extra.offset = extra.offset.wrapping_add(offset as u32);
        self.address_known(lo, hi, extra, known.as_ref())
    }

}
